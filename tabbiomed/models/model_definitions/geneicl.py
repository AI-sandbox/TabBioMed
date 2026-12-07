"""GeneICL v1.1.0 with frozen seed-0 checkpoints, support-fitted PCA and a raw-input log1p check."""

import numpy as np
import torch
from loguru import logger

from tabbiomed.models.base_model import BaseModel, ModelArgs
from tabbiomed.models.checkpoints import resolve_checkpoint


_MODES = {
    "binary": "classification",
    "classification": "classification",
    "regression": "regression",
    "multiregression": "regression",
}
_CHECKPOINTS = {
    "classification": "C20RFbal_s0.pt",
    "regression": "R20RFs20Yv_s0.pt",
}
# GeneICL expects log1p-CPM inputs; upstream ``GeneICL.fit`` warns above this maximum.
_RAW_INPUT_MAX = 20.0


def class_readouts(num_classes):
    """Return the v1.1.0 readouts for the dataset's class count."""
    if num_classes <= 2:
        return ("native",)
    if num_classes <= 6:
        return ("native", "ovr", "ovo")
    if num_classes <= 10:
        return ("native", "ovr")
    return ("ovr",)


class GeneICL(BaseModel):
    """Run one fixed GeneICL inference configuration selected by TabBioMed."""

    @classmethod
    def get_base_params(cls, args):
        if args.objective not in _MODES:
            raise ValueError(f"GeneICL does not support objective={args.objective!r}")
        return {
            **cls.get_default_params(),
            "checkpoint": _CHECKPOINTS[_MODES[args.objective]],
            "custom_model_dir": None,
        }

    @classmethod
    def get_default_params(cls):
        return {"pca_whiten": 0.5, "gene_limit": None, "class_readout": None}

    @classmethod
    def configure_parameters(cls, parameters, args, supplied):
        if (
            parameters["class_readout"] is None
            and _MODES[args.objective] == "classification"
        ):
            parameters["class_readout"] = class_readouts(args.num_classes)[0]
        return parameters

    @classmethod
    def validate_parameters(cls, parameters, args):
        super().validate_parameters(parameters, args)
        mode = _MODES[args.objective]
        checkpoint = _CHECKPOINTS[mode]
        if parameters["checkpoint"] != checkpoint:
            raise ValueError(f"{cls.__name__} requires checkpoint={checkpoint!r}")
        if parameters["pca_whiten"] not in (0.25, 0.5, 0.75):
            raise ValueError("GeneICL pca_whiten must be 0.25, 0.5, or 0.75")
        if parameters["gene_limit"] not in (None, 5000):
            raise ValueError("GeneICL gene_limit must be None or 5000")
        readouts = (
            class_readouts(args.num_classes) if mode == "classification" else (None,)
        )
        if parameters["class_readout"] not in readouts:
            raise ValueError(f"GeneICL class_readout must be one of {readouts}")

    def __init__(self, params, args: ModelArgs):
        super().__init__(params, args)

        try:
            from geneicl import Runner
        except ImportError as error:
            raise ImportError(
                "GeneICL requires geneicl==1.1.0. See docs/models.md for setup."
            ) from error

        device = "cpu"
        if args.use_gpu:
            if torch.cuda.is_available():
                device = f"cuda:{args.gpu_ids[0]}" if args.gpu_ids else "cuda"
            else:
                logger.warning(
                    "GeneICL: GPU requested but CUDA is unavailable. Using CPU."
                )

        checkpoint = resolve_checkpoint(
            "geneicl", params["checkpoint"], params["custom_model_dir"]
        )
        # Only the fixed-view Runner primitives are used for predictions.
        self.model = Runner(checkpoint, device=device, inference="fast")
        self._is_classification = _MODES[args.objective] == "classification"
        self._views = (
            (params["pca_whiten"], params["gene_limit"], None),
            (params["pca_whiten"], params["gene_limit"], 1.0),
        )

    @classmethod
    def needs_missing_value_imputation(cls) -> bool:
        """GeneICL imputes nonfinite values using the support-set means."""
        return False

    @classmethod
    def needs_cat_encoding(cls) -> bool:
        """GeneICL expects numeric features."""
        return True

    @classmethod
    def needs_scaling(cls) -> bool:
        """GeneICL applies its feature transform and PCA internally."""
        return False

    @classmethod
    def supports_native_multioutput(cls) -> bool:
        """Fit a separate regressor per target through BaseModel."""
        return False

    @classmethod
    def uses_validation_during_fit(cls) -> bool:
        """Store the labeled support set for in-context prediction."""
        return False

    def _inputs(self, X):
        """Apply the support-set log1p decision, then GeneICL's array layout."""
        if self._log_input:
            X = np.log1p(np.asarray(X, dtype=np.float32))
        return self.model._prep(X)

    def fit(self, X, y, X_val=None, y_val=None):
        """Store features and one target per support row.

        Support rows whose finite values exceed the upstream raw-count threshold and are
        all nonnegative are treated as raw intensities: they and every query are log1p
        transformed.
        """
        X = np.asarray(X)
        finite = X[np.isfinite(X)]
        self._log_input = bool(
            finite.size and finite.max() > _RAW_INPUT_MAX and finite.min() >= 0
        )
        if self._log_input:
            logger.info("GeneICL: support looks like raw intensities; applying log1p.")
        self._X = self._inputs(X)
        y = np.asarray(y).reshape(len(X))
        if self._is_classification:
            self._classes, self._y = np.unique(y, return_inverse=True)
        else:
            self._y = np.asarray(y, dtype=np.float64)
        return [], []

    def predict_proba(self, X):
        """Decode both fixed views with the configured classification readout."""
        num_classes = len(self._classes)
        if num_classes == 1:
            probabilities = np.ones((len(X), 1))
        else:
            probabilities = self.model._decode(
                self.params["class_readout"],
                self._views,
                self._X,
                self._y,
                self._inputs(X),
                num_classes,
            )
        return self._align_class_probabilities(probabilities, self._classes)

    def predict(self, X):
        if self._is_classification or getattr(self, "_output_models_", None):
            return super().predict(X)
        self.predictions = self.model._reg(
            self._views, self._X, self._y, self._inputs(X)
        )
        return self.predictions


def validation_configs(dataset):
    """Every non-Default GeneICL configuration applicable to ``dataset``."""
    from itertools import product

    from tabbiomed.data import dataset_info
    from tabbiomed.models import get_search_space

    metadata = dataset_info(dataset)["metadata"]
    space = get_search_space("GeneICL")
    gene_limits = [
        limit
        for limit in space["gene_limit"]["choices"]
        if limit is None or limit < metadata["num_features"]
    ]
    readouts = (
        class_readouts(metadata["num_classes"])
        if metadata["task"] in ("binary", "classification")
        else (None,)
    )
    default = {**GeneICL.get_default_params(), "class_readout": readouts[0]}
    configs = [
        dict(pca_whiten=whiten, gene_limit=limit, class_readout=readout)
        for whiten, limit, readout in product(
            space["pca_whiten"]["choices"], gene_limits, readouts
        )
    ]
    return [config for config in configs if config != default]

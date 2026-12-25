"""PRTS (Prior-trained RNA-seq Task Solver) with the frozen Thinking preset."""

from pathlib import Path

import numpy as np
import torch
from loguru import logger

from tabbiomed.models.base_model import BaseModel, ModelArgs
from tabbiomed.models.checkpoints import resolve_checkpoint


CHECKPOINT_FAMILY = "prts"
CHECKPOINT_FILE = "prts.pt"
MAX_NATIVE_CLASSES = 64
DEFAULT_MAX_CELLS = 24_000_000
VALID_PRESETS = ("thinking", "off")
VALID_SCALES = ("auto", "counts", "linear", "log2", "ln", "centred", "ratio")
VALID_REG_POINTS = ("mean", "median")
_SEMANTICS = {
    "binary": "binary",
    "classification": "multiclass",
    "regression": "regression",
    "multiregression": "regression",
}


class PRTS(BaseModel):
    """Frozen PRTS in-context inference for classification and regression."""

    @classmethod
    def get_base_params(cls, args):
        if args.objective not in _SEMANTICS:
            raise ValueError(f"PRTS does not support objective={args.objective!r}")
        return {
            **cls.get_default_params(),
            "custom_model_dir": None,
        }

    @classmethod
    def get_default_params(cls):
        return {
            "preset": "thinking",
            "scale": "auto",
            "reg_point": "mean",
            "bf16": True,
            "max_cells": DEFAULT_MAX_CELLS,
        }

    @classmethod
    def validate_parameters(cls, parameters, args):
        super().validate_parameters(parameters, args)
        if parameters["preset"] not in VALID_PRESETS:
            raise ValueError(f"PRTS preset must be one of {VALID_PRESETS}")
        if parameters["scale"] not in VALID_SCALES:
            raise ValueError(f"PRTS scale must be one of {VALID_SCALES}")
        if parameters["reg_point"] not in VALID_REG_POINTS:
            raise ValueError(f"PRTS reg_point must be one of {VALID_REG_POINTS}")
        if type(parameters["bf16"]) is not bool:
            raise ValueError("PRTS bf16 must be a boolean")
        max_cells = parameters["max_cells"]
        if max_cells is not None and (type(max_cells) is not int or max_cells < 1):
            raise ValueError("PRTS max_cells must be a positive integer or None")
        custom_dir = parameters["custom_model_dir"]
        if custom_dir is not None and not isinstance(custom_dir, (str, Path)):
            raise ValueError("PRTS custom_model_dir must be a path or None")

    def __init__(self, params, args: ModelArgs):
        super().__init__(params, args)
        self._is_classification = args.objective in ("binary", "classification")
        self._resolved_scale = None
        self._X = None
        self._y = None
        self._classes = None

    @classmethod
    def needs_missing_value_imputation(cls) -> bool:
        """PRTS natively masks NaN cells in its tokenizer and preprocessing."""
        return False

    @classmethod
    def needs_cat_encoding(cls) -> bool:
        """PRTS expects numeric feature matrices."""
        return True

    @classmethod
    def needs_scaling(cls) -> bool:
        """PRTS standardizes and soft-clips every column on the support rows."""
        return False

    @classmethod
    def supports_native_multioutput(cls) -> bool:
        """Fit a separate regressor per target through BaseModel."""
        return False

    @classmethod
    def uses_validation_during_fit(cls) -> bool:
        """Store the labeled support set for in-context prediction."""
        return False

    @staticmethod
    def _as_float64(X):
        values = np.asarray(X, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(f"PRTS expects a 2D feature array, got shape {values.shape}")
        if np.isinf(values).any():
            values = np.where(np.isinf(values), np.nan, values)
        return values

    def _task_id(self) -> str:
        dataset = getattr(self.args, "dataset", "task")
        seed = getattr(self.args, "seed", 42)
        return f"{dataset}:{seed}"

    def _ensure_model(self):
        if self.model is not None:
            return self.model
        try:
            from prts import load
        except ImportError as error:
            raise ImportError(
                "PRTS requires the prts package. See docs/models.md for setup."
            ) from error

        device = "cpu"
        if self.args.use_gpu:
            if torch.cuda.is_available():
                device = f"cuda:{self.args.gpu_ids[0]}" if self.args.gpu_ids else "cuda"
            else:
                logger.warning("PRTS: GPU requested but CUDA is unavailable. Using CPU.")

        checkpoint = resolve_checkpoint(
            CHECKPOINT_FAMILY, CHECKPOINT_FILE, self.params["custom_model_dir"]
        )
        self.model = load(checkpoint, device=device, bf16=self.params["bf16"])
        return self.model

    def _transform_inputs(self, X, *, detect_from_support: bool = False) -> np.ndarray:
        try:
            from prts.core.task import detect_scale, to_ln
        except ImportError as error:
            raise ImportError(
                "PRTS requires the prts package. See docs/models.md for setup."
            ) from error

        values = self._as_float64(X)
        if detect_from_support:
            scale = self.params["scale"]
            if scale == "auto":
                scale = detect_scale(values)
                logger.info(f"PRTS: detected support expression scale {scale!r}.")
            self._resolved_scale = scale
        if self._resolved_scale is None:
            raise RuntimeError("PRTS must be fitted before transforming query rows")
        return to_ln(values, self._resolved_scale, sample_axis=0).astype(np.float32)

    def fit(self, X, y, X_val=None, y_val=None):
        """Load the frozen checkpoint and store the natural-log support table."""
        self._ensure_model()
        self._X = self._transform_inputs(X, detect_from_support=True)
        y = np.asarray(y).reshape(len(self._X))
        if self._is_classification:
            self._classes, self._y = np.unique(y, return_inverse=True)
            if len(self._classes) > MAX_NATIVE_CLASSES:
                raise ValueError(
                    f"PRTS supports at most {MAX_NATIVE_CLASSES} classes, "
                    f"got {len(self._classes)}"
                )
        else:
            self._classes = None
            self._y = np.asarray(y, dtype=np.float32)
        return [], []

    def _predict_task(self, X):
        from prts.core.model import PRESETS, predict as prts_predict
        from prts.core.task import Task

        if self._X is None:
            raise RuntimeError("PRTS must be fitted before calling predict")
        X_query = self._transform_inputs(X, detect_from_support=False)
        if self._is_classification:
            semantic = "binary" if len(self._classes) == 2 else "multiclass"
            classes = tuple(range(len(self._classes)))
        else:
            semantic = "regression"
            classes = None
        task = Task(
            task_id=self._task_id(),
            semantic=semantic,
            genes=np.arange(self._X.shape[1], dtype=np.int64),
            X_support=self._X,
            X_query=X_query,
            y_support=self._y,
            support_ids=np.arange(len(self._X)),
            query_ids=np.arange(len(X_query)),
            classes=classes,
        )
        preset = PRESETS[self.params["preset"]]
        prediction = prts_predict(
            self._ensure_model(),
            task,
            preset=preset,
            max_cells=self.params["max_cells"],
        )
        return task, prediction

    def predict_proba(self, X):
        """Return class probabilities aligned to TabBioMed's zero-based class order."""
        if not self._is_classification:
            raise ValueError("predict_proba is only supported for classification tasks")
        if self._X is None:
            raise RuntimeError("PRTS must be fitted before calling predict_proba")
        n_query = len(X)
        if len(self._classes) == 1:
            probabilities = np.ones((n_query, 1), dtype=np.float64)
            return self._align_class_probabilities(probabilities, self._classes)
        task, prediction = self._predict_task(X)
        probabilities = np.asarray(
            prediction.probs[:, : task.n_classes], dtype=np.float64
        )
        return self._align_class_probabilities(probabilities, self._classes)

    def predict(self, X):
        """Predict class labels or continuous targets."""
        if self._is_classification or getattr(self, "_output_models_", None):
            return super().predict(X)
        _, prediction = self._predict_task(X)
        if self.params["reg_point"] == "mean":
            from prts.network.distributions import QuantileDistribution

            dist = prediction.dist
            q_dist = QuantileDistribution(
                torch.from_numpy(dist.q),
                torch.from_numpy(dist.loc),
                torch.from_numpy(dist.scale),
            )
            self.predictions = q_dist.mean().double().cpu().numpy().reshape(-1)
        else:
            self.predictions = np.asarray(prediction.score, dtype=np.float64).reshape(
                -1
            )
        return self.predictions

"""TabPFN-3 with TabArena's Default configuration."""

import numpy as np
import pandas as pd
import torch

from .base_model import BaseModel
from .checkpoints import resolve_checkpoint


class TabPFN3(BaseModel):
    optional_parameters = ("custom_model_dir",)

    @classmethod
    def needs_missing_value_imputation(cls):
        return False

    @classmethod
    def needs_cat_encoding(cls):
        return False

    @classmethod
    def needs_scaling(cls):
        return False

    @classmethod
    def supports_native_multioutput(cls):
        return False

    @classmethod
    def get_base_params(cls, args):
        kind = (
            "classifier"
            if args.objective in ("binary", "classification")
            else "regressor"
        )
        return {"checkpoint": f"tabpfn-v3-{kind}-v3_default.ckpt"}

    @classmethod
    def get_default_params(cls):
        return {
            "random_state": 0,
            "ignore_pretraining_limits": True,
            "inference_batch_size": 150_000,
        }

    def fit(self, X, y, X_val=None, y_val=None):
        from tabpfn import TabPFNClassifier, TabPFNRegressor

        device = "cpu"
        if self.args.use_gpu:
            if not torch.cuda.is_available():
                raise RuntimeError("TabPFN-3 requested a GPU but CUDA is unavailable")
            device = f"cuda:{self.args.gpu_ids[0]}" if self.args.gpu_ids else "cuda"

        params = dict(self.params)
        checkpoint = params.pop("checkpoint")
        directory = params.pop("custom_model_dir", None)
        self._batch_size = params.pop("inference_batch_size")
        if not isinstance(self._batch_size, int) or self._batch_size < 1:
            raise ValueError("inference_batch_size must be a positive integer")

        estimator = (
            TabPFNClassifier
            if self.args.objective in ("binary", "classification")
            else TabPFNRegressor
        )
        self.model = estimator(
            **params,
            model_path=resolve_checkpoint("tabpfn_3", checkpoint, directory),
            device=device,
            categorical_features_indices=(
                None if self.args.cat_idx is None else list(self.args.cat_idx)
            ),
        )
        self.model.fit(pd.DataFrame(X), y)
        return [], []

    def _predict_batches(self, X, method):
        frame = pd.DataFrame(X)
        predict = getattr(self.model, method)
        if len(frame) <= self._batch_size:
            return np.asarray(predict(frame))
        return np.concatenate(
            [
                predict(frame.iloc[start : start + self._batch_size])
                for start in range(0, len(frame), self._batch_size)
            ],
            axis=0,
        )

    def predict(self, X):
        if hasattr(self, "_output_models_") or self.args.objective in (
            "binary",
            "classification",
        ):
            return super().predict(X)
        self.predictions = self._predict_batches(X, "predict")
        return self.predictions

    def predict_proba(self, X):
        return self._align_class_probabilities(
            self._predict_batches(X, "predict_proba"), self.model.classes_
        )

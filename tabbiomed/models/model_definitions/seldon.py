"""Seldon and Seldon-Mini with their released classification and regression recipes."""

import numpy as np
import pandas as pd

from ..base_model import BaseModel


class Seldon(BaseModel):
    checkpoint = "seldon"
    revision = "290b8e3e6f3d5748c02d2414742cc4b4f9ac01d3"

    @classmethod
    def get_default_params(cls):
        return {}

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

    def _features(self, X):
        if not self.args.cat_idx and X.dtype.kind != "O":
            return X
        frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])], copy=False)
        if X.dtype.kind == "O":
            frame = frame.infer_objects(copy=False)
        for index in self.args.cat_idx or ():
            name = f"x{index}"
            frame[name] = frame[name].astype("category")
        return frame

    def fit(self, X, y, X_val=None, y_val=None):
        from neuralk_oss import SeldonClassifier, SeldonRegressor

        regression = self.args.objective in ("regression", "multiregression")
        estimator = SeldonRegressor if regression else SeldonClassifier
        device = f"cuda:{(self.args.gpu_ids or [0])[0]}" if self.args.use_gpu else "cpu"
        self.model = estimator.from_pretrained(
            self.checkpoint, revision=self.revision, device=device, random_state=self.args.seed,
        )
        self.model.fit(self._features(X), np.asarray(y).reshape(-1))
        return [], []

    def predict_proba(self, X):
        return super().predict_proba(self._features(X))

    def predict(self, X):
        if self.args.objective in ("regression", "multiregression") and not hasattr(self, "_output_models_"):
            self.predictions = self.model.predict(self._features(X))
            return self.predictions
        return super().predict(X)


class SeldonMini(Seldon):
    checkpoint = "seldon-mini"
    revision = "67d1672fa193a82d9bf5a3b8f921fa5c9587c280"

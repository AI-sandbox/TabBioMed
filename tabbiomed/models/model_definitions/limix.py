"""LimiX-2-1016 with TabArena's Default in-context inference settings."""

import json
import warnings
from importlib import resources

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import f_classif, f_regression

from tabbiomed.models.base_model import BaseModel
from tabbiomed.models.checkpoints import resolve_checkpoint


_MAX_CELLS = 10_000_000
_MAX_ROWS = 30_000
_MAX_FEATURES = 500
_NATIVE_CLASSES = 10


def _feature_frame(X, cat_idx):
    frame = pd.DataFrame(X, copy=False)
    casts = {}
    for col, dtype in frame.dtypes.items():
        if col in cat_idx:
            if dtype != object:
                casts[col] = object
        elif not pd.api.types.is_numeric_dtype(dtype):
            casts[col] = np.float64
    return frame.astype(casts, copy=False) if casts else frame


def _top_features(frame, y, classification, cat_idx):
    """Rank training features in blocks to limit working memory on wide tables."""
    score_fn = f_classif if classification else f_regression
    scores = np.empty(frame.shape[1])
    for start in range(0, len(scores), 64):
        block = _feature_frame(frame.iloc[:, start : start + 64], cat_idx)
        numeric = np.empty(block.shape, dtype=np.float64)
        for i, (_, column) in enumerate(block.items()):
            if pd.api.types.is_numeric_dtype(column.dtype):
                values = column.to_numpy(dtype=float, na_value=np.nan)
            else:
                codes, _ = pd.factorize(column)
                values = np.where(codes < 0, np.nan, codes)
            finite = np.isfinite(values)
            fill = np.median(values[finite]) if finite.any() else 0.0
            numeric[:, i] = np.where(finite, values, fill)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.filterwarnings("ignore", message="Features .* are constant")
            scores[start : start + block.shape[1]] = score_fn(numeric, y)[0]
    scores = np.nan_to_num(scores, nan=0.0, neginf=0.0)
    return np.sort(np.argsort(-scores, kind="stable")[:_MAX_FEATURES])


def _sample_rows(y, n_keep, classification, seed):
    rng = np.random.default_rng(seed)
    if classification:
        _, labels, counts = np.unique(y, return_inverse=True, return_counts=True)
        if n_keep >= len(counts):
            quota = np.maximum(1, counts * n_keep // len(y))
            while quota.sum() > n_keep:
                quota[quota.argmax()] -= 1
            while quota.sum() < n_keep:
                quota[(counts - quota).argmax()] += 1
            return np.sort(
                np.concatenate(
                    [
                        rng.choice(np.flatnonzero(labels == k), size=n, replace=False)
                        for k, n in enumerate(quota)
                    ]
                )
            )
    return np.sort(rng.choice(len(y), size=n_keep, replace=False))


def _predict(predictor, train, targets, query, task):
    values = predictor.predict(train, targets, query, task_type=task)
    if isinstance(values, torch.Tensor):
        values = values.detach().float().cpu().numpy()
    values = np.asarray(values, dtype=np.float32)
    if task == "Regression":
        return values.reshape(len(query))
    return values.reshape(len(query), -1)


class _CodeClassifier(ClassifierMixin, BaseEstimator):
    """One output code uses the same frozen network with its own context labels."""

    def __init__(self, predictor, columns, cat_idx):
        self.predictor = predictor
        self.columns = columns
        self.cat_idx = cat_idx

    def __sklearn_clone__(self):
        # The output codes run sequentially and can share the checkpoint.
        return type(self)(self.predictor, self.columns, self.cat_idx)

    def _frame(self, X):
        return _feature_frame(pd.DataFrame(X, columns=self.columns), self.cat_idx)

    def fit(self, X, y):
        self.train_ = self._frame(X)
        self.classes_, self.labels_ = np.unique(y, return_inverse=True)
        return self

    def predict_proba(self, X):
        if len(self.classes_) == 1:
            return np.ones((len(X), 1), dtype=np.float32)
        return _predict(
            self.predictor, self.train_, self.labels_, self._frame(X), "Classification"
        )


class LimiX2(BaseModel):
    @classmethod
    def get_default_params(cls):
        return {"custom_model_dir": None}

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

    def fit(self, X, y, X_val=None, y_val=None):
        self.__dict__.pop("_output_models_", None)
        self.model = None
        self.classification_ = self.args.objective in ("binary", "classification")
        self.cat_idx_ = frozenset(self.args.cat_idx or ())
        frame = pd.DataFrame(X, copy=False)
        y = np.asarray(y).reshape(-1)
        self.bounded_ = frame.size > _MAX_CELLS
        self.columns_ = slice(None)
        if self.bounded_:
            if frame.shape[1] > _MAX_FEATURES:
                self.columns_ = _top_features(
                    frame, y, self.classification_, self.cat_idx_
                )
                frame = frame.iloc[:, self.columns_]
            n_keep = min(_MAX_ROWS, _MAX_CELLS // frame.shape[1])
            if len(y) > n_keep:
                rows = _sample_rows(y, n_keep, self.classification_, self.args.seed)
                frame, y = frame.iloc[rows], y[rows]
        self.train_ = _feature_frame(frame, self.cat_idx_)
        self.targets_ = y
        if self.classification_:
            self.classes_, self.targets_ = np.unique(y, return_inverse=True)
        if np.all(self.targets_ == self.targets_[0]):
            return [], []

        self.model = self._predictor()
        if self.classification_ and len(self.classes_) > _NATIVE_CLASSES:
            from tabpfn_extensions.many_class import ManyClassClassifier

            self.model = ManyClassClassifier(
                estimator=_CodeClassifier(
                    self.model, self.train_.columns, self.cat_idx_
                ),
                alphabet_size=_NATIVE_CLASSES,
                random_state=self.args.seed,
            ).fit(self.train_, self.targets_)
        return [], []

    def _predictor(self):
        from .limix_backend import FittedLimiXPredictor

        task = "cls" if self.classification_ else "reg"
        recipe = resources.files("ldm_limix.config").joinpath(
            f"{task}_default_noretrieval_v2.json"
        )
        device = "cpu"
        if self.args.use_gpu and torch.cuda.is_available():
            device = f"cuda:{self.args.gpu_ids[0]}" if self.args.gpu_ids else "cuda"
        path = resolve_checkpoint(
            "limix_2_1016", "LimiX-2-1016.ckpt", self.params.get("custom_model_dir")
        )
        batching = (
            {"test_batch_mode": "fixed", "test_batch_size": 4096}
            if self.bounded_
            else {}
        )
        return FittedLimiXPredictor(
            device=torch.device(device),
            model_path=str(path),
            inference_config=json.loads(recipe.read_text()),
            seed=self.args.seed,
            preprocess_num_jobs=self.args.num_cpus,
            softmax_temperature=0.9 if self.classification_ else 1.0,
            use_data_cache=False,
            **batching,
        )

    def _query(self, X):
        frame = pd.DataFrame(X, copy=False).iloc[:, self.columns_]
        return _feature_frame(frame, self.cat_idx_)

    def predict_proba(self, X):
        if len(self.classes_) == 1:
            probabilities = np.ones((len(X), 1), dtype=np.float32)
        elif len(self.classes_) > _NATIVE_CLASSES:
            probabilities = self.model.predict_proba(self._query(X))
        else:
            probabilities = _predict(
                self.model, self.train_, self.targets_, self._query(X), "Classification"
            )
        return self._align_class_probabilities(probabilities, self.classes_)

    def predict(self, X):
        if hasattr(self, "_output_models_") or self.classification_:
            return super().predict(X)
        if self.model is None:
            self.predictions = np.full(len(X), self.targets_[0])
        else:
            self.predictions = _predict(
                self.model,
                self.train_,
                self.targets_,
                self._query(X),
                "Regression",
            )
        return self.predictions

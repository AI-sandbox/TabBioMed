"""LightPFN-2 inference and one-time preflight for a benchmark GPU."""

import argparse
import json
import warnings

import numpy as np
import pandas as pd

from .base_model import BaseModel


WEIGHTS = {
    "repo_id": "ueuegio/LightPFN",
    "revision": "9bada8372358f06ff6db9a4e283f59c6928929ba",
}


def _backend():
    import lightpfn

    if lightpfn.__version__ != "2.0.1":
        raise ImportError("LightPFN-2 requires lightpfn==2.0.1")
    return lightpfn


class LightPFN2(BaseModel):
    @classmethod
    def get_default_params(cls):
        return {
            "n_estimators": 8,
            "max_context": "auto",
            "max_features": 500,
            "cache_context": True,
        }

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
        if X.dtype.kind not in "OUS":
            return X
        # LightPFN learns string vocabularies from DataFrame columns at fit.
        # Restore the numeric dtypes lost when mixed rows were stored as objects.
        frame = pd.DataFrame(X, copy=False)
        for column in np.flatnonzero(~self._categorical):
            frame[column] = pd.to_numeric(frame[column])
        return frame

    def fit(self, X, y, X_val=None, y_val=None):
        backend = _backend()
        classifier = self.args.objective in ("binary", "classification")
        estimator = (
            backend.LightPFNClassifier if classifier else backend.LightPFNRegressor
        )
        device = f"cuda:{(self.args.gpu_ids or [0])[0]}" if self.args.use_gpu else "cpu"
        self.model = estimator(
            **WEIGHTS,
            **self.params,
            device=device,
            random_state=self.args.seed,
            n_threads=self.args.num_cpus,
        )
        self._categorical = np.isin(np.arange(X.shape[1]), self.args.cat_idx)
        self.model.fit(
            self._features(X), np.asarray(y).reshape(-1), cat=self._categorical
        )
        return [], []

    def predict_proba(self, X):
        return super().predict_proba(self._features(X))

    def predict(self, X):
        if self.args.objective in ("regression", "multiregression") and not hasattr(
            self, "_output_models_"
        ):
            return super().predict(self._features(X))
        return super().predict(X)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prefetch", "warmup"))
    args = parser.parse_args(argv)
    backend = _backend()
    if args.action == "prefetch":
        from huggingface_hub import snapshot_download

        files = [
            f"{task}/{name}"
            for task in ("classifier", "regressor")
            for name in ("config.json", "model.safetensors")
        ]
        print(snapshot_download(**WEIGHTS, allow_patterns=files))
        return

    import torch
    import triton

    # The benchmark uses the compiled CUDA path. Surface silent eager fallbacks here.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="LightPFN Triton kernel .* failed", category=RuntimeWarning
        )
        weights = {**WEIGHTS, "local_files_only": True}
        summary = backend.warmup(
            "cuda:0",
            classifier_kwargs=weights,
            regressor_kwargs=weights,
            n_estimators=LightPFN2.get_default_params()["n_estimators"],
        )
    print(
        json.dumps(
            {
                **summary,
                **WEIGHTS,
                "gpu": torch.cuda.get_device_name(0),
                "lightpfn": backend.__version__,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "triton": triton.__version__,
            }
        )
    )
    if not summary["fits"] or summary["skipped"]:
        raise RuntimeError("LightPFN-2 GPU warm-up did not complete all synthetic fits")


if __name__ == "__main__":
    main()

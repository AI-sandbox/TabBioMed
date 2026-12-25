"""Default-only TabPOINT inference for classification and regression.

Official repository: https://github.com/rgklab/tabpoint
Weights: https://huggingface.co/kingofabs/tabpoint (gated, CC BY-NC 4.0)
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from ..base_model import BaseModel
from ..checkpoints import resolve_checkpoint


CHECKPOINT_FAMILY = "tabpoint"
HF_REPO = "kingofabs/tabpoint"
HF_REVISION = "a1086a03f8cad284b420938a80de3176525696c0"
WEIGHTS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"
FLASH_ATTENTION_MIN_ROWS = 2048


def _resolve_checkpoint_dir(custom_model_dir: str | Path | None = None) -> str:
    """Resolve the local weights folder containing model.safetensors and config.json."""
    weights = resolve_checkpoint(CHECKPOINT_FAMILY, WEIGHTS_FILENAME, custom_model_dir)
    folder = weights.parent
    config = folder / CONFIG_FILENAME
    if custom_model_dir is not None:
        if not config.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {config}")
        return str(folder)

    if not config.is_file():
        with FileLock(str(config) + ".lock"):
            if not config.is_file():
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    HF_REPO,
                    CONFIG_FILENAME,
                    revision=HF_REVISION,
                    local_dir=folder,
                )
    return str(folder)


def _resolve_device(args) -> str:
    if args.use_gpu:
        gpu_ids = getattr(args, "gpu_ids", None)
        return f"cuda:{gpu_ids[0]}" if gpu_ids else "cuda"
    return "cpu"


def _supports_flash_attention_4(device: str) -> bool:
    if str(device).startswith("cpu") or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    if major < 9:
        return False
    try:
        return importlib.util.find_spec("flash_attn.cute") is not None
    except ModuleNotFoundError:
        return False


def _configure_speed_options(tabpoint_module, device: str) -> None:
    if str(device).startswith("cpu"):
        return
    fa4_rows = FLASH_ATTENTION_MIN_ROWS if _supports_flash_attention_4(device) else 0
    tabpoint_module.set_speed_options(compile=True, flash_attention_from=fa4_rows)


def _coerce_numeric_column(values: np.ndarray):
    try:
        return pd.to_numeric(values)
    except (ValueError, TypeError):
        return pd.Series(values, dtype=object)


class TabPOINT(BaseModel):
    """Frozen TabPOINT in-context foundation model (Default-only)."""

    @classmethod
    def get_default_params(cls) -> dict[str, Any]:
        return {
            "mode": "default",
            "large_tables": "full",
            "column_subsets_below_rows": 0,
        }

    @classmethod
    def get_base_params(cls, args) -> dict[str, Any]:
        return {
            **cls.get_default_params(),
            "batch_rows": 16_000,
            "custom_model_dir": None,
        }

    @classmethod
    def validate_parameters(cls, parameters, args):
        super().validate_parameters(parameters, args)
        if parameters["mode"] not in ("default", "fast"):
            raise ValueError(
                f"mode must be 'default' or 'fast', got {parameters['mode']!r}"
            )
        if parameters["large_tables"] not in ("rule", "full"):
            raise ValueError(
                "large_tables must be 'rule' or 'full', "
                f"got {parameters['large_tables']!r}"
            )
        col_rows = parameters["column_subsets_below_rows"]
        if type(col_rows) is not int or col_rows < 0:
            raise ValueError(
                "column_subsets_below_rows must be a non-negative integer"
            )
        batch_rows = parameters["batch_rows"]
        if type(batch_rows) is not int or batch_rows < 1:
            raise ValueError("batch_rows must be a positive integer")

    @classmethod
    def needs_missing_value_imputation(cls) -> bool:
        return False

    @classmethod
    def needs_cat_encoding(cls) -> bool:
        return False

    @classmethod
    def needs_scaling(cls) -> bool:
        return False

    @classmethod
    def supports_native_multioutput(cls) -> bool:
        return False

    def __init__(self, params: dict[str, Any], args):
        super().__init__(params, args)
        self._categorical_indices = (
            [] if getattr(args, "cat_idx", None) is None else [int(i) for i in args.cat_idx]
        )

    @contextlib.contextmanager
    def _torch_threads(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(max(1, int(getattr(self.args, "num_cpus", 1))))
        try:
            yield
        finally:
            torch.set_num_threads(previous)

    def _prepare_features(self, X):
        """Restore categorical and numeric column dtypes expected by TabPOINT.

        TabPOINT identifies categorical columns from pandas ``category`` / ``object``
        dtypes. TabBioMed passes NumPy arrays where categoricals may be stored as
        integers or where numeric columns live inside a mixed ``object`` array.
        """
        categorical = set(self._categorical_indices)
        if isinstance(X, pd.DataFrame):
            if not categorical:
                return X
            casts = {
                X.columns[i]: "category"
                for i in categorical
                if 0 <= i < X.shape[1]
            }
            return X.astype(casts, copy=True) if casts else X

        arr = np.asarray(X)
        if not categorical and arr.dtype.kind not in "OUS":
            return arr
        if arr.dtype.kind in "OUS":
            return pd.DataFrame(
                {
                    i: pd.Categorical(arr[:, i])
                    if i in categorical
                    else _coerce_numeric_column(arr[:, i])
                    for i in range(arr.shape[1])
                }
            )
        frame = pd.DataFrame(arr, copy=False)
        casts = {i: "category" for i in categorical if 0 <= i < arr.shape[1]}
        return frame.astype(casts, copy=False) if casts else frame

    def fit(self, X, y, X_val=None, y_val=None):
        import tabpoint

        device = _resolve_device(self.args)
        checkpoint_dir = _resolve_checkpoint_dir(self.params["custom_model_dir"])
        _configure_speed_options(tabpoint, device)

        is_regression = self.args.objective in ("regression", "multiregression")
        estimator_cls = (
            tabpoint.TabPOINTRegressor if is_regression else tabpoint.TabPOINTClassifier
        )
        self.model = estimator_cls(
            mode=self.params["mode"],
            checkpoint=checkpoint_dir,
            device=device,
            batch_rows=self.params["batch_rows"],
            column_subsets_below_rows=self.params["column_subsets_below_rows"],
            large_tables=self.params["large_tables"],
        )
        y_1d = np.asarray(y).ravel()
        features = self._prepare_features(X)
        with self._torch_threads():
            tabpoint.load_weights(checkpoint_dir, device)
            self.model.fit(features, y_1d)
        return [], []

    def predict_proba(self, X) -> np.ndarray:
        assert self.model is not None, "Model must be fitted before predict_proba."
        features = self._prepare_features(X)
        with self._torch_threads():
            probabilities = self.model.predict_proba(features)
        return self._align_class_probabilities(probabilities, self.model.classes_)

    def predict(self, X) -> np.ndarray:
        if hasattr(self, "_output_models_") and self._output_models_:
            return super().predict(X)
        if self.args.objective in ("regression", "multiregression"):
            assert self.model is not None, "Model must be fitted before predict."
            features = self._prepare_features(X)
            with self._torch_threads():
                self.predictions = np.asarray(self.model.predict(features)).reshape(-1)
            return self.predictions
        return super().predict(X)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prefetch", "warmup"))
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    checkpoint_dir = _resolve_checkpoint_dir(args.checkpoint_dir)
    if args.action == "prefetch":
        print(checkpoint_dir)
        return

    import tabpoint

    _configure_speed_options(tabpoint, args.device)
    tabpoint.warm_up(checkpoint_dir, args.device)
    info = {
        "checkpoint_dir": checkpoint_dir,
        "repo_id": HF_REPO,
        "revision": HF_REVISION,
        "device": args.device,
        "speed_status": tabpoint.speed_status(),
        "tabpoint": getattr(tabpoint, "__version__", None),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available() and not str(args.device).startswith("cpu"):
        info["gpu"] = torch.cuda.get_device_name(args.device)
    try:
        import triton

        info["triton"] = triton.__version__
    except ImportError:
        info["triton"] = None
    print(json.dumps(info))


if __name__ == "__main__":
    main()

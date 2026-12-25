"""Worker entry point executed by the separate RefineICL-2 Python interpreter."""

from contextlib import redirect_stdout
from importlib.metadata import version
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd


EXPECTED_PACKAGE_VERSION = "2.0.0rc3"


def _normalize_object_categorical(series):
    non_null = series.dropna()
    types = {type(value) for value in non_null}
    if len(types) > 1 and not all(
        issubclass(kind, (int, float, np.number)) for kind in types
    ):
        return series.map(lambda value: np.nan if pd.isna(value) else str(value))
    return series


def build_frame(array, categories=(), category_dtypes=None):
    """Convert a TabBioMed feature array into a RefineICL-2 DataFrame."""
    cat_set = set(categories)
    frame = pd.DataFrame(
        array, columns=[str(index) for index in range(array.shape[1])], copy=False
    )
    fitted = {} if category_dtypes is None else None
    for index in range(array.shape[1]):
        column = str(index)
        series = frame[column]
        if index in cat_set:
            if category_dtypes is None:
                if series.dtype == object:
                    series = _normalize_object_categorical(series)
                categorical = pd.Categorical(series)
                fitted[column] = categorical.dtype
                frame[column] = categorical
            else:
                dtype = category_dtypes[column]
                if (
                    series.dtype == object
                    and len(dtype.categories)
                    and isinstance(dtype.categories[0], str)
                ):
                    series = series.map(
                        lambda value: np.nan if pd.isna(value) else str(value)
                    )
                frame[column] = pd.Categorical(series, dtype=dtype)
        elif series.dtype == object:
            frame[column] = pd.to_numeric(series)
        elif series.dtype.kind == "u" and series.dtype.itemsize > 1:
            frame[column] = series.astype(
                "int64" if series.dtype.itemsize < 8 else "float64"
            )
    return frame, (fitted if category_dtypes is None else category_dtypes)


def load_array(path, is_object):
    # The parent writes both the file and its dtype flag in a private directory.
    if not is_object:
        return np.load(path, allow_pickle=False, mmap_mode="c")
    return np.load(path, allow_pickle=True)


def serve(root, replies):
    import torch
    from refineicl import RefineICLClassifier, RefineICLRegressor
    from threadpoolctl import threadpool_limits

    installed = version("refineicl")
    if installed != EXPECTED_PACKAGE_VERSION:
        raise RuntimeError(
            f"The worker requires refineicl=={EXPECTED_PACKAGE_VERSION} (found {installed})"
        )
    estimator = None
    categories = ()
    category_dtypes = None
    jobs = 1
    for line in sys.stdin:
        try:
            request = json.loads(line)
            method = request["method"]
            reply = {}
            if method == "fit":
                categories = tuple(request["categories"])
                jobs = max(1, int(request.get("jobs") or 1))
                factory = (
                    RefineICLClassifier
                    if request["classifier"]
                    else RefineICLRegressor
                )
                estimator = factory(
                    thinking=bool(request["thinking"]),
                    device=request["device"],
                    random_state=int(request["seed"]),
                    model_dir=request["model_dir"],
                    cache_context=bool(request["cache_context"]),
                )
                X_raw = load_array(root / "train.npy", request["object_array"])
                y = load_array(root / "y.npy", request["y_object"])
                X, category_dtypes = build_frame(X_raw, categories)
                with threadpool_limits(limits=jobs):
                    estimator.fit(X, y)
                if request["classifier"]:
                    reply["classes"] = estimator.classes_.tolist()
            elif method in ("predict", "predict_proba"):
                X_raw = load_array(root / "test.npy", request["object_array"])
                X, _ = build_frame(X_raw, categories, category_dtypes)
                with threadpool_limits(limits=jobs):
                    predictions = np.asarray(getattr(estimator, method)(X))
                if not np.isfinite(predictions).all():
                    raise ValueError("Non-finite RefineICL-2 predictions")
                np.save(root / "result.npy", predictions, allow_pickle=False)
            else:
                raise ValueError(f"Unknown RefineICL-2 operation {method!r}")
        except Exception as error:
            traceback.print_exc()
            reply = {"error": f"{type(error).__name__}: {error}"}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(json.dumps(reply), file=replies, flush=True)


if __name__ == "__main__":
    replies = sys.stdout
    with redirect_stdout(sys.stderr):
        serve(Path(sys.argv[1]), replies)

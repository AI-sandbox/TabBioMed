"""Worker entry point executed by the separate TabSil Python interpreter."""

from contextlib import redirect_stdout
from importlib.metadata import version
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd


def load_array(path, is_object, categories=()):
    # The parent writes both the file and its dtype flag in a private directory.
    if not is_object:
        return np.load(path, allow_pickle=False, mmap_mode="c")
    array = np.load(path, allow_pickle=True)
    if array.ndim != 2:
        return array
    frame = pd.DataFrame(array)
    for column in frame.columns.difference(categories):
        try:
            frame[column] = pd.to_numeric(frame[column])
        except (TypeError, ValueError):
            pass
    return frame


def serve(root, replies):
    import torch
    from huggingface_hub import snapshot_download
    from tabsil import TabSilClassifier, TabSilRegressor

    if version("tabsil") != "0.2.5" or version("scikit-learn") != "1.7.2":
        raise RuntimeError("The worker requires tabsil==0.2.5 and scikit-learn==1.7.2")
    for line in sys.stdin:
        try:
            request = json.loads(line)
            method = request["method"]
            reply = {}
            if method == "fit":
                checkpoint = Path(snapshot_download(
                    "aiden-jeon/tabsil-1-5", revision="v1.5",
                    allow_patterns=["config.json", "model.safetensors"],
                ))
                if checkpoint.name != "dc1cdfafecbb6e0483309c3e7cf05f4b39777778":
                    raise ValueError("The TabSil v1.5 checkpoint revision has changed")
                categories = request["categories"]
                factory = TabSilClassifier if request["classifier"] else TabSilRegressor
                estimator = factory(
                    model=checkpoint, device=request["device"], n_jobs=request["jobs"],
                    categorical_features_indices=categories,
                )
                X = load_array(root / "train.npy", request["object_array"], categories)
                y = load_array(root / "y.npy", request["y_object"])
                estimator.fit(X, y)
                if request["classifier"]:
                    reply["classes"] = estimator.classes_.tolist()
            elif method in ("predict", "predict_proba"):
                X = load_array(root / "test.npy", request["object_array"], categories)
                predictions = getattr(estimator, method)(X)
                if not np.isfinite(predictions).all():
                    raise ValueError("Non-finite TabSil predictions")
                np.save(root / "result.npy", predictions, allow_pickle=False)
            else:
                raise ValueError(f"Unknown TabSil operation {method!r}")
        except Exception as error:
            traceback.print_exc()
            reply = {"error": f"{type(error).__name__}: {error}"}
        torch.cuda.empty_cache()
        print(json.dumps(reply), file=replies, flush=True)


if __name__ == "__main__":
    replies = sys.stdout
    with redirect_stdout(sys.stderr):
        serve(Path(sys.argv[1]), replies)

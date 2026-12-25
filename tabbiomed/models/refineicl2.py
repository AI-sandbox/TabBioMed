"""RefineICL-2 native inference with its estimator dependencies isolated from the benchmark."""

from copy import copy
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from weakref import finalize

import numpy as np

from .base_model import BaseModel
from .checkpoints import resolve_checkpoint


CHECKPOINT_FAMILY = "refineicl2"
WORKER_ENV_VAR = "TABBIOMED_REFINEICL_PYTHON"


def _close_worker(process, directory):
    try:
        process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    finally:
        process.stdout.close()
        directory.cleanup()


def _save_array(path, values):
    array = np.asarray(values)
    is_object = array.dtype == object
    np.save(path, array, allow_pickle=is_object)
    return is_object


class RefineICL2(BaseModel):
    required_parameters = ("thinking", "cache_context", "custom_model_dir")

    @classmethod
    def get_default_params(cls):
        return {
            "thinking": False,
            "cache_context": True,
        }

    @classmethod
    def get_base_params(cls, args):
        return {
            **cls.get_default_params(),
            "custom_model_dir": None,
        }

    @classmethod
    def validate_parameters(cls, parameters, args):
        super().validate_parameters(parameters, args)
        if type(parameters["thinking"]) is not bool:
            raise ValueError("thinking must be a boolean")
        if parameters["thinking"]:
            raise ValueError(
                "RefineICL-2 currently supports native mode (thinking=False) only"
            )
        if type(parameters["cache_context"]) is not bool:
            raise ValueError("cache_context must be a boolean")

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

    def _resolve_model_dir(self, classifier):
        task = "classification" if classifier else "regression"
        directory = self.params["custom_model_dir"]
        if directory is not None:
            candidate = Path(directory).expanduser()
            if (candidate / "model.safetensors").is_file() and (
                candidate / "config.json"
            ).is_file():
                return candidate
        weights = resolve_checkpoint(
            CHECKPOINT_FAMILY, f"weights/{task}/model.safetensors", directory
        )
        resolve_checkpoint(
            CHECKPOINT_FAMILY, f"weights/{task}/config.json", directory
        )
        return weights.parent

    def fit(self, X, y, X_val=None, y_val=None):
        python = os.environ.get(WORKER_ENV_VAR)
        if not python:
            raise ValueError(
                f"Set {WORKER_ENV_VAR} to the RefineICL-2 worker interpreter"
            )
        classifier = self.args.objective in ("binary", "classification")
        model_dir = self._resolve_model_dir(classifier)
        device = (
            f"cuda:{(self.args.gpu_ids or [0])[0]}" if self.args.use_gpu else "cpu"
        )
        if hasattr(self, "_cleanup"):
            self._cleanup()
        directory = TemporaryDirectory(prefix="tabbiomed-refineicl2-")
        self._root = Path(directory.name)
        script = Path(__file__).with_name("_refineicl2_worker.py")
        try:
            self._process = subprocess.Popen(
                [python, "-I", str(script), directory.name],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        except OSError:
            directory.cleanup()
            raise
        self._cleanup = finalize(self, _close_worker, self._process, directory)
        try:
            reply = self._call(
                "fit",
                X,
                y_object=_save_array(self._root / "y.npy", np.asarray(y).ravel()),
                classifier=classifier,
                thinking=self.params["thinking"],
                cache_context=self.params["cache_context"],
                model_dir=str(model_dir),
                categories=[int(i) for i in self.args.cat_idx or ()],
                jobs=self.args.num_cpus,
                seed=int(getattr(self.args, "seed", 0)),
                device=device,
            )
            self.classes_ = reply.get("classes")
        except BaseException:
            self._cleanup()
            raise
        return [], []

    def _fit_multioutput(self, X, y, X_val=None, y_val=None):
        # A fitted estimator owns live pipes. Keep its handle in this process.
        args = copy(self.args)
        args.objective, args.num_outputs = "regression", 1
        models = []
        for target in y.T:
            model = type(self)(self.input_parameters, args)
            model.fit(X, target)
            models.append(model)
        self._output_models_ = models
        return [], []

    def _call(self, method, X, **arguments):
        # Keep the fit memory map intact when the prediction input is written.
        path = self._root / ("train.npy" if method == "fit" else "test.npy")
        message = dict(method=method, object_array=_save_array(path, X), **arguments)
        self._process.stdin.write(json.dumps(message) + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"RefineICL-2 worker exited (status {self._process.wait()})"
            )
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def predict_proba(self, X):
        self._call("predict_proba", X)
        probabilities = np.load(self._root / "result.npy", allow_pickle=False)
        return self._align_class_probabilities(probabilities, self.classes_)

    def predict(self, X):
        if self.args.objective in ("binary", "classification") or hasattr(
            self, "_output_models_"
        ):
            return super().predict(X)
        self._call("predict", X)
        self.predictions = np.load(self._root / "result.npy", allow_pickle=False)
        return self.predictions

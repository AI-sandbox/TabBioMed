"""Frozen inference with the Lattice and Lattice-MT checkpoints."""

import numpy as np
import pandas as pd

from ..base_model import BaseModel
from ..checkpoints import resolve_checkpoint


class Lattice(BaseModel):
    model_size = "default"
    checkpoint_family = "lattice"
    default_use_lattice_mt = False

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
        return True

    @classmethod
    def get_base_params(cls, args):
        return {
            "batch_size": "auto",
            "n_estimators": 8,
            "random_state": args.seed,
            "custom_model_dir": None,
            "use_lattice_mt": cls.default_use_lattice_mt,
        }

    @classmethod
    def get_default_params(cls):
        return {"use_lattice_mt": cls.default_use_lattice_mt}

    @classmethod
    def validate_parameters(cls, parameters, args):
        super().validate_parameters(parameters, args)
        if type(parameters["use_lattice_mt"]) is not bool:
            raise ValueError("use_lattice_mt must be a boolean")

    def __init__(self, params, args):
        super().__init__(params, args)
        self._is_classification = args.objective in ("binary", "classification")
        self._categorical_indices = (
            None if args.cat_idx is None else list(args.cat_idx)
        )
        self._multioutput_classification = False
        self._output_models_ = []
        self.classes_ = None

    def _prepare_features(self, X):
        if not isinstance(X, np.ndarray) or X.dtype.kind != "O":
            return X
        frame = pd.DataFrame(X)
        if self._categorical_indices is None:
            return frame.infer_objects()
        categorical = set(self._categorical_indices)
        for index in frame.columns:
            if index not in categorical:
                frame[index] = frame[index].astype(np.float64)
        return frame

    def fit(self, X, y, X_val=None, y_val=None):
        y = np.asarray(y)
        multioutput = self._is_multioutput(y)
        self.model = None
        self._output_models_ = []
        self.predictions = None
        self.prediction_probabilities = None
        self.classes_ = None
        self._multioutput_classification = multioutput and self._is_classification
        target_type = "classification" if self._is_classification else "regression"

        if multioutput and not self.params["use_lattice_mt"]:
            result = self._fit_multioutput(X, y, output_objective=target_type)
            if self._multioutput_classification:
                self.classes_ = [member.model.classes_ for member in self._output_models_]
            return result

        device = "cpu"
        if self.args.use_gpu:
            gpu_ids = self.args.gpu_ids
            device = f"cuda:{gpu_ids[0]}" if gpu_ids else "cuda"

        directory = self.params["custom_model_dir"]
        if multioutput:
            from lattice_mt import LatticeMT

            model = LatticeMT(
                target_types=target_type,
                group_size=8,
                model_path=resolve_checkpoint("lattice_mt", "lattice-mt.pt", directory),
                categorical_indices=self._categorical_indices,
                device=device,
            )
        else:
            from lattice import LatticeClassifier, LatticeRegressor

            if self._is_classification:
                estimator, filename = LatticeClassifier, "cls.ckpt"
            else:
                estimator, filename = LatticeRegressor, "reg.ckpt"
            model = estimator(
                model_size=self.model_size,
                model_path=resolve_checkpoint(self.checkpoint_family, filename, directory),
                categorical_indices=self._categorical_indices,
                device=device,
                n_estimators=self.params["n_estimators"],
                batch_size=self.params["batch_size"],
                random_state=self.params["random_state"],
                n_jobs=self.args.num_cpus,
            )
            if y.ndim == 2 and y.shape[1] == 1:
                y = y[:, 0]
            if self._is_classification and y.dtype.kind == "O":
                y = pd.Series(y).infer_objects().to_numpy()

        model.fit(self._prepare_features(X), y)
        self.model = model
        if self._multioutput_classification:
            self.classes_ = [np.unique(column) for column in y.T]
        return [], []

    def predict(self, X):
        X = self._prepare_features(X)
        if not self._multioutput_classification:
            return super().predict(X)
        if self._output_models_:
            columns = {
                index: member.model.predict(X)
                for index, member in enumerate(self._output_models_)
            }
            self.predictions = pd.DataFrame(columns).to_numpy()
        else:
            self.predictions = self.model.predict(X)
        return self.predictions

    def predict_proba(self, X):
        X = self._prepare_features(X)
        if not self._multioutput_classification:
            return super().predict_proba(X)
        if self._output_models_:
            return [member.model.predict_proba(X) for member in self._output_models_]
        result = self.model.predict_multi_target(X)
        return [target.values for target in result.target_matrices]


class LatticeTiny(Lattice):
    model_size = "tiny"
    checkpoint_family = "lattice_tiny"

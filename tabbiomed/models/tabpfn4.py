"""TabPFN-4 models served by the Prior Labs API."""

from .base_model import BaseModel


class TabPFN4(BaseModel):
    @classmethod
    def get_default_params(cls):
        return {
            "model_path": "v4_default",
            "n_estimators": 4,
            "thinking_mode": False,
            "ignore_pretraining_limits": True,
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

    def fit(self, X, y, X_val=None, y_val=None):
        from tabpfn_client import TabPFNClassifier, TabPFNRegressor

        estimator = (
            TabPFNClassifier
            if self.args.objective in ("binary", "classification")
            else TabPFNRegressor
        )
        cat_indices = list(self.args.cat_idx) if self.args.cat_idx is not None else []
        self.model = estimator(
            **self.params,
            random_state=self.args.seed,
            categorical_features_indices=cat_indices or None,
        )
        return super().fit(X, y)

    def get_test_result_metadata(self):
        """Read the service version from each target's latest prediction response."""
        models = getattr(self, "_output_models_", [self])
        versions = []
        for model in models:
            metadata = getattr(model.model, "_last_meta", None) or {}
            versions.append(metadata.get("package_version"))
        return {"hosted_package_versions": versions}


class TabPFN4Thinking(TabPFN4):
    @classmethod
    def get_default_params(cls):
        return {
            **super().get_default_params(),
            "thinking_mode": True,
            "thinking_effort": "medium",
        }

    def get_test_result_metadata(self):
        metadata = super().get_test_result_metadata()
        outputs = getattr(self, "_output_models_", None)
        if outputs:
            metadata["hosted_timings_by_output"] = [
                output.model.get_timings() for output in outputs
            ]
        else:
            metadata["hosted_timings"] = self.model.get_timings()
        return metadata

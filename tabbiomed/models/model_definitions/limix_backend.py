"""Adapt the pinned LimiX backend for repeated in-context predictions."""

from copy import deepcopy
from logging import getLogger

from ldm_limix.inference.v2_0.preprocess import RebalanceFeatureDistribution
from ldm_limix.inference.v2_0.predictor import LimiXPredictor
from scipy.sparse.linalg import ArpackError
from sklearn.decomposition import TruncatedSVD


class _TruncatedSVDWithRetry(TruncatedSVD):
    def fit_transform(self, X, y=None):
        try:
            return super().fit_transform(X, y)
        except ArpackError:
            if self.algorithm != "arpack":
                raise
            getLogger(__name__).warning(
                "LimiX ARPACK failed on a %s x %s matrix. Retrying with randomized SVD.",
                *X.shape,
            )
            self.algorithm = "randomized"
            return super().fit_transform(X, y)


class _RebalanceWithSVDRetry(RebalanceFeatureDistribution):
    def _set(self, n_samples, n_features, categorical_features):
        worker, discrete = super()._set(n_samples, n_features, categorical_features)
        # The backend chooses the SVD rank when it builds the member's sklearn pipeline.
        for name, estimator in worker.get_params().items():
            if isinstance(estimator, TruncatedSVD) and estimator.algorithm == "arpack":
                retry = _TruncatedSVDWithRetry(**estimator.get_params(deep=False))
                worker.set_params(**{name: retry})
        return worker, discrete


class FittedLimiXPredictor(LimiXPredictor):
    def build_preprocess_pipeline(self):
        super().build_preprocess_pipeline()
        for pipeline, recipe in zip(
            self.preprocess_pipelines, self.inference_pipeline_config, strict=True
        ):
            for i, step in enumerate(pipeline):
                if (
                    isinstance(step, RebalanceFeatureDistribution)
                    and step.svd_tag == "svd"
                ):
                    pipeline[i] = _RebalanceWithSVDRetry(
                        **recipe["RebalanceFeatureDistribution"]
                    )

    def predict(
        self,
        x_train,
        y_train,
        x_test,
        task_type="Classification",
        unique_dataset_name=None,
    ):
        # Each query fits its own preprocessing using the same seeds and network.
        templates = self.preprocess_pipelines
        self.preprocess_pipelines = deepcopy(templates)
        try:
            return super().predict(
                x_train, y_train, x_test, task_type, unique_dataset_name
            )
        finally:
            self.preprocess_pipelines = templates
            if task_type == "Regression":
                self._reg_decode_x_train = None
                self._reg_decode_y_train = None
                self._reg_decode_y_train_ori = None

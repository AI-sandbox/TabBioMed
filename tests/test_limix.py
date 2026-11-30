import json
from importlib import resources
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from tabbiomed.models import get_model_spec, str2model
from tabbiomed.models.model_definitions import limix


class Predictor:
    def predict(self, train, y, query, task_type):
        self.train, self.y, self.query, self.task = train, y, query, task_type
        if task_type == "Regression":
            return torch.tensor(np.repeat(np.mean(y), len(query))).squeeze()
        weights = np.arange(1, len(np.unique(y)) + 1, dtype=float)
        return np.tile(weights / weights.sum(), (len(query), 1))


def make_model(objective, num_classes=None, cat_idx=()):
    args = SimpleNamespace(
        objective=objective,
        cat_idx=list(cat_idx),
        num_classes=num_classes,
        seed=42,
        num_cpus=1,
        use_gpu=False,
    )
    cls = str2model("limix")
    return cls(cls.resolve_parameters(cls.get_default_params(), args), args)


class LimiXIntegration(unittest.TestCase):
    def test_registration(self):
        spec = get_model_spec("limix")
        self.assertEqual(spec.name, "LimiX-2-1016")
        self.assertFalse(spec.hpo_enabled)
        self.assertTrue(spec.gpu)
        self.assertTrue(spec.requires_separate_env)

    @unittest.skipUnless(find_spec("ldm_limix"), "requires the limix extra")
    def test_fit_uses_packaged_classification_and_regression_recipes(self):
        from tabbiomed.models.model_definitions import limix_backend

        for objective, task in (("binary", "cls"), ("regression", "reg")):
            with (
                self.subTest(objective=objective),
                patch.object(limix, "resolve_checkpoint", return_value="model.ckpt"),
                patch.object(limix_backend, "FittedLimiXPredictor") as predictor,
            ):
                make_model(objective).fit([[0.0], [1.0]], [0, 1])
                recipe = resources.files("ldm_limix.config").joinpath(
                    f"{task}_default_noretrieval_v2.json"
                )
                self.assertEqual(
                    predictor.call_args.kwargs["inference_config"],
                    json.loads(recipe.read_text()),
                )

    def test_missing_classes_and_mixed_query(self):
        model = make_model("classification", 4, cat_idx=[1])
        native = Predictor()
        with patch.object(model, "_predictor", return_value=native) as load:
            model.fit([[1.0, "a"], [np.nan, "b"], [3.0, "a"]], [1, 3, 1])
            load.assert_called_once()
            model.predict([[2.0, "a"]])
            proba = model.predict_proba([[4.0, "new"]])
            load.assert_called_once()
        np.testing.assert_allclose(proba, [[0, 1 / 3, 0, 2 / 3]])
        np.testing.assert_equal(native.y, [0, 1, 0])
        self.assertTrue(pd.api.types.is_numeric_dtype(native.train[0]))
        self.assertEqual(native.train[1].dtype, object)
        self.assertTrue(np.isnan(native.train.iloc[1, 0]))
        self.assertEqual(native.query.iloc[0, 1], "new")

    def test_single_class_and_constant_targets(self):
        X = np.arange(8).reshape(4, 2)
        model = make_model("binary", 2)
        with patch.object(model, "_predictor", side_effect=AssertionError):
            model.fit(X, [1] * 4)
            np.testing.assert_equal(model.predict_proba(X[:1]), [[0, 1]])
        model = make_model("multiregression")
        model.fit_multioutput(X, np.tile([1.5, 3.5], (4, 1)))
        np.testing.assert_equal(model.predict(X[:1]), [[1.5, 3.5]])

    def test_wide_training_selects_features_and_samples_rows(self):
        model = make_model("regression")
        y = np.arange(12, dtype=float)
        X = np.column_stack((np.zeros(12), y, np.ones(12), -y))
        native = Predictor()
        with (
            patch.object(limix, "_MAX_CELLS", 20),
            patch.object(limix, "_MAX_FEATURES", 2),
            patch.object(limix, "_MAX_ROWS", 7),
            patch.object(model, "_predictor", return_value=native) as load,
        ):
            model.fit(X, y)
            load.assert_called_once()
            result = model.predict([[8, 20, 9, -20]])
            model.predict([[8, 20, 9, -20]])
            load.assert_called_once()
        self.assertEqual(result.shape, (1,))
        self.assertEqual(native.train.shape, (7, 2))
        self.assertEqual(list(native.train.columns), [1, 3])
        np.testing.assert_equal(native.query.to_numpy(), [[20, -20]])
        np.testing.assert_equal(native.y, native.train[1].to_numpy())

    def test_stratified_row_sample_preserves_rare_classes(self):
        y = np.repeat([0, 1, 2], [29, 2, 1])
        rows = limix._sample_rows(y, 9, True, 13)
        np.testing.assert_equal(np.unique(y[rows]), [0, 1, 2])
        np.testing.assert_equal(rows, np.unique(rows))
        np.testing.assert_equal(rows, limix._sample_rows(y, 9, True, 13))
        self.assertEqual(len(rows), 9)

    @unittest.skipUnless(find_spec("tabpfn_extensions"), "requires the limix extra")
    def test_output_coding_with_missing_and_unseen_categories(self):
        model = make_model("classification", 14, cat_idx=[1])
        labels = np.tile(np.arange(1, 13), 3)
        X = pd.DataFrame({0: labels.astype(float), 1: np.where(labels % 2, "a", "b")})
        X.iloc[0, 0] = np.nan
        from tabpfn_extensions.many_class import ManyClassClassifier

        with patch.object(model, "_predictor", return_value=Predictor()) as load:
            model.fit(X, labels)
            load.assert_called_once()
            self.assertIsInstance(model.model, ManyClassClassifier)
            with patch.object(ManyClassClassifier, "fit", side_effect=AssertionError):
                query = [[1.0, "new"], [np.nan, "a"]]
                probabilities = model.predict_proba(query)
                np.testing.assert_allclose(model.predict_proba(query), probabilities)
            model.fit(X, labels % 2)
            self.assertIsInstance(model.model, Predictor)
            self.assertEqual(load.call_count, 2)
        self.assertEqual(probabilities.shape, (2, 14))
        np.testing.assert_equal(probabilities[:, [0, 13]], 0.0)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-6)

    @unittest.skipUnless(find_spec("ldm_limix"), "requires the limix extra")
    def test_regression_member_retries_only_arpack_and_releases_query_state(self):
        from scipy.sparse.linalg import ArpackError
        from sklearn.decomposition import TruncatedSVD
        from tabbiomed.models.model_definitions import limix_backend as backend

        from ldm_limix.inference.v2_0 import preprocess

        X = np.random.default_rng(42).normal(size=(24, 4))
        train, test = X[:-2], X[-2:]
        algorithms = []
        sklearn_fit = TruncatedSVD.fit_transform

        def make_predictor(cls):
            return cls(
                device=torch.device("cpu"),
                model_path="unused",
                inference_config={
                    "pipelines": [
                        {
                            "RebalanceFeatureDistribution": {
                                "worker_tags": [None],
                                "svd_tag": "svd",
                            }
                        }
                    ]
                },
                preprocess_num_jobs=1,
            )

        def fit_svd(svd, X, y=None):
            algorithms.append(svd.algorithm)
            if svd.algorithm == "arpack":
                raise ArpackError(3)
            return sklearn_fit(svd, X, y)

        def score(
            native, x_train, y_train, x_test, task_type, unique_dataset_name=None
        ):
            self.assertIs(preprocess.TruncatedSVD, TruncatedSVD)
            step = next(
                s
                for s in native.preprocess_pipelines[0]
                if isinstance(s, preprocess.RebalanceFeatureDistribution)
            )
            native._reg_decode_x_train = x_train
            values, _ = step.fit_transform(
                np.vstack([x_train, x_test]), [], 7, y=y_train
            )
            return values[-len(x_test) :]

        with (
            patch(
                "ldm_limix.inference.v2_0.predictor._load_model_for_predictor",
                return_value=(None, {"num_buckets": 1}),
            ),
            patch.object(backend.LimiXPredictor, "predict", new=score),
            patch.object(TruncatedSVD, "fit_transform", new=fit_svd),
        ):
            existing = make_predictor(backend.LimiXPredictor)
            fitted = make_predictor(backend.FittedLimiXPredictor)
            templates = fitted.preprocess_pipelines
            result = fitted.predict(train, train[:, 0], test, "Regression")
            self.assertTrue(np.isfinite(result).all())
            self.assertEqual(algorithms, ["arpack", "randomized"])

            for plain in (existing, make_predictor(backend.LimiXPredictor)):
                with self.assertRaises(ArpackError):
                    plain.predict(train, train[:, 0], test, "Regression")
            self.assertEqual(algorithms, ["arpack", "randomized", "arpack", "arpack"])

            with patch.object(
                TruncatedSVD, "fit_transform", side_effect=ValueError("unrelated")
            ) as fail:
                with self.assertRaisesRegex(ValueError, "unrelated"):
                    fitted.predict(train, train[:, 0], test, "Regression")
                fail.assert_called_once()
        self.assertIs(preprocess.TruncatedSVD, TruncatedSVD)
        self.assertIs(fitted.preprocess_pipelines, templates)
        self.assertIsNone(fitted._reg_decode_x_train)

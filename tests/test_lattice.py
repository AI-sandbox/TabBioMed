import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pandas as pd

from tabbiomed.models import TASKS, get_model_spec, str2model
from tabbiomed.models.model_definitions import lattice


class LatticeTests(unittest.TestCase):
    def setUp(self):
        self.single = SimpleNamespace(LatticeClassifier=Mock(), LatticeRegressor=Mock())
        self.multi = SimpleNamespace(LatticeMT=Mock())
        self.enterContext(
            patch.dict("sys.modules", {"lattice": self.single, "lattice_mt": self.multi})
        )
        self.checkpoint = self.enterContext(
            patch.object(lattice, "resolve_checkpoint", return_value=Path("checkpoint"))
        )
        self.X = np.array([[1.5, "a"], [np.nan, "b"], [2.5, "a"]], dtype=object)
        self.query = np.array([[4.5, "unseen"], [1.0, None]], dtype=object)

    def wrapper(self, name, objective, *, params=None, gpu=False):
        cls = str2model(name)
        args = SimpleNamespace(
            objective=objective,
            num_classes=3 if objective == "classification" else None,
            num_outputs=2 if objective == "multiregression" else 1,
            num_cpus=1,
            cat_idx=[1],
            seed=42,
            use_gpu=gpu,
            gpu_ids=[2] if gpu else [],
        )
        return cls(cls.resolve_parameters(params or {}, args), args)

    def test_registration_and_defaults(self):
        for name in ("Lattice", "Lattice-tiny"):
            with self.subTest(name=name):
                spec = get_model_spec(name)
                self.assertEqual(spec.tasks, TASKS)
                self.assertTrue(spec.gpu)
                self.assertTrue(spec.requires_separate_env)
                self.assertFalse(spec.hpo_enabled)
                self.assertIsNone(spec.search_space)
                cls = str2model(name)
                self.assertEqual(cls.get_default_params(), {"use_lattice_mt": False})
                self.assertFalse(cls.uses_validation_during_fit())
                self.assertFalse(cls.needs_scaling())
                self.assertFalse(cls.needs_cat_encoding())
                self.assertFalse(cls.needs_missing_value_imputation())
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            self.wrapper("Lattice", "regression", params={"use_lattice_mt": "false"})

    def test_classifier_uses_native_preprocessing_and_aligns_probabilities(self):
        model = self.wrapper("Lattice", "classification", gpu=True)
        backend = self.single.LatticeClassifier.return_value
        backend.classes_ = np.array([2, 0])
        backend.predict_proba.return_value = np.array([[0.7, 0.3], [0.2, 0.8]])
        y = np.array([0, 2, 2])

        self.assertEqual(model.fit(self.X, y), ([], []))
        self.checkpoint.assert_called_once_with("lattice", "cls.ckpt", None)
        self.single.LatticeClassifier.assert_called_once_with(
            model_size="default", model_path=Path("checkpoint"), device="cuda:2",
            categorical_indices=[1], n_estimators=8, batch_size="auto", random_state=42,
            n_jobs=1,
        )
        features, labels = backend.fit.call_args.args
        self.assertIsInstance(features, pd.DataFrame)
        self.assertEqual(features[0].dtype.kind, "f")
        self.assertTrue(np.isnan(features[0].iloc[1]))
        self.assertEqual(features[1].tolist(), ["a", "b", "a"])
        np.testing.assert_array_equal(labels, y)
        np.testing.assert_allclose(model.predict_proba(self.query), [[0.3, 0, 0.7], [0.8, 0, 0.2]])
        np.testing.assert_array_equal(model.predict(self.query), [2, 0])
        self.assertEqual(backend.predict_proba.call_args.args[0][1].tolist(), ["unseen", None])

    def test_tiny_single_regression_with_switch_enabled(self):
        model = self.wrapper(
            "Lattice-tiny",
            "regression",
            params={"use_lattice_mt": True, "custom_model_dir": "local-weights"},
        )
        backend = self.single.LatticeRegressor.return_value
        backend.predict.return_value = np.array([0.4, 0.7])
        X = np.ones((3, 2))
        model.fit(X, np.array([[0.1], [0.2], [0.3]]))

        self.checkpoint.assert_called_once_with("lattice_tiny", "reg.ckpt", "local-weights")
        self.assertEqual(self.single.LatticeRegressor.call_args.kwargs["model_size"], "tiny")
        self.assertIs(backend.fit.call_args.args[0], X)
        self.assertEqual(backend.fit.call_args.args[1].shape, (3,))
        np.testing.assert_array_equal(model.predict(self.query), [0.4, 0.7])
        self.multi.LatticeMT.assert_not_called()

    def test_joint_regression_when_enabled_for_both_variants(self):
        y = np.array([[0.3, 1.5], [0.6, 2.5], [0.9, 3.5]])
        expected = np.array([[0.4, 1.7], [0.7, 2.7]])
        self.multi.LatticeMT.return_value.predict.return_value = expected
        for name in ("Lattice", "Lattice-tiny"):
            with self.subTest(name=name):
                model = self.wrapper(name, "multiregression", params={"use_lattice_mt": True})
                model.fit_multioutput(self.X, y, self.query, y[:2])
                self.assertEqual(self.checkpoint.call_args, call("lattice_mt", "lattice-mt.pt", None))
                self.assertEqual(self.multi.LatticeMT.call_args, call(
                    target_types="regression", group_size=8, model_path=Path("checkpoint"),
                    categorical_indices=[1], device="cpu",
                ))
                np.testing.assert_array_equal(self.multi.LatticeMT.return_value.fit.call_args.args[1], y)
                np.testing.assert_array_equal(model.predict(self.query), expected)
        self.single.LatticeRegressor.assert_not_called()

    def test_independent_regression_by_default_for_both_variants(self):
        y = np.array([[0.3, 1.5], [0.6, 2.5], [0.9, 3.5]])
        for name, family in (("Lattice", "lattice"), ("Lattice-tiny", "lattice_tiny")):
            with self.subTest(name=name):
                self.checkpoint.reset_mock()
                model = self.wrapper(name, "multiregression")
                first, second = Mock(), Mock()
                first.predict.return_value = np.array([2, 4])
                second.predict.return_value = np.array([3, 5])
                self.single.LatticeRegressor.side_effect = [first, second]

                model.fit_multioutput(self.X, y)

                self.assertEqual(self.checkpoint.call_args_list, [call(family, "reg.ckpt", None)] * 2)
                np.testing.assert_array_equal(first.fit.call_args.args[1], y[:, 0])
                np.testing.assert_array_equal(second.fit.call_args.args[1], y[:, 1])
                np.testing.assert_array_equal(model.predict(self.query), [[2, 3], [4, 5]])
        self.multi.LatticeMT.assert_not_called()

    def test_joint_classification_returns_one_probability_matrix_per_target(self):
        model = self.wrapper("Lattice-tiny", "classification", params={"use_lattice_mt": True})
        y = np.array([["a", 1], ["b", 2], ["a", 3]], dtype=object)
        backend = self.multi.LatticeMT.return_value
        backend.predict.return_value = np.array([["b", 1], ["a", 3]], dtype=object)
        distributions = [np.array([[0.3, 0.7], [0.8, 0.2]]),
                         np.array([[0.7, 0.1, 0.2], [0.1, 0.3, 0.6]])]
        backend.predict_multi_target.return_value = SimpleNamespace(
            target_matrices=[SimpleNamespace(values=values) for values in distributions]
        )

        model.fit(self.X, y)

        self.assertEqual(self.multi.LatticeMT.call_args.kwargs["target_types"], "classification")
        np.testing.assert_array_equal(backend.fit.call_args.args[1], y)
        np.testing.assert_array_equal(model.predict(self.query), backend.predict.return_value)
        for target, expected in zip(model.predict_proba(self.query), distributions, strict=True):
            np.testing.assert_array_equal(target, expected)
        self.assertEqual([classes.tolist() for classes in model.classes_], [["a", "b"], [1, 2, 3]])
        self.single.LatticeClassifier.assert_not_called()

    def test_independent_classification_preserves_heterogeneous_labels(self):
        model = self.wrapper("Lattice", "classification", params={"use_lattice_mt": False})
        y = np.array([["a", 1], ["b", 2], ["a", 3]], dtype=object)
        first, second = Mock(), Mock()
        first.classes_ = np.array(["a", "b"])
        second.classes_ = np.array([1, 2, 3])
        first.predict.return_value = np.array(["b", "a"])
        second.predict.return_value = np.array([1, 3])
        first.predict_proba.return_value = np.array([[0.3, 0.7], [0.8, 0.2]])
        second.predict_proba.return_value = np.array([[0.7, 0.1, 0.2], [0.1, 0.3, 0.6]])
        self.single.LatticeClassifier.side_effect = [first, second]

        model.fit_multioutput(self.X, y)

        self.assertEqual(self.checkpoint.call_args_list, [call("lattice", "cls.ckpt", None)] * 2)
        np.testing.assert_array_equal(first.fit.call_args.args[1], y[:, 0])
        np.testing.assert_array_equal(second.fit.call_args.args[1], y[:, 1])
        self.assertEqual(second.fit.call_args.args[1].dtype.kind, "i")
        np.testing.assert_array_equal(model.predict(self.query), np.array([["b", 1], ["a", 3]], dtype=object))
        for actual, member in zip(model.predict_proba(self.query), (first, second), strict=True):
            np.testing.assert_array_equal(actual, member.predict_proba.return_value)
        self.assertEqual([classes.tolist() for classes in model.classes_], [["a", "b"], [1, 2, 3]])
        self.multi.LatticeMT.assert_not_called()
        self.single.LatticeRegressor.assert_not_called()

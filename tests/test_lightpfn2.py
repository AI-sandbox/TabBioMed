import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from tabbiomed.models import TASKS, get_model_spec, str2model
from tabbiomed.models.lightpfn2 import WEIGHTS, main


class LightPFN2Tests(unittest.TestCase):
    def model(self, objective, cat_idx):
        cls = str2model("lightpfn2")
        args = SimpleNamespace(
            objective=objective,
            cat_idx=cat_idx,
            seed=17,
            num_classes=3,
            use_gpu=True,
            gpu_ids=[1],
            num_cpus=2,
        )
        return cls(cls.resolve_parameters(cls.get_default_params(), args), args)

    def test_registration_and_defaults(self):
        spec = get_model_spec("lightpfn2")
        self.assertEqual(spec.name, "LightPFN-2")
        self.assertEqual(spec.tasks, TASKS)
        self.assertTrue(spec.gpu)
        self.assertTrue(spec.requires_separate_env)
        self.assertFalse(spec.hpo_enabled)
        model = self.model("binary", [])
        self.assertEqual(
            model.params,
            {
                "n_estimators": 8,
                "max_context": "auto",
                "max_features": 500,
                "cache_context": True,
            },
        )
        self.assertFalse(model.uses_validation_during_fit())
        self.assertFalse(model.supports_native_multioutput())
        self.assertFalse(model.needs_cat_encoding())
        self.assertFalse(model.needs_missing_value_imputation())
        self.assertFalse(model.needs_scaling())

    def test_mixed_columns_and_absent_class(self):
        backend = Mock(__version__="2.0.1")
        classifier = backend.LightPFNClassifier.return_value
        classifier.classes_ = np.array([0, 2])
        classifier.predict_proba.return_value = np.array([[0.2, 0.8]])
        model = self.model("classification", [1])
        X = np.array([[0, "low"], [1, "high"], [np.inf, None]], dtype=object)
        query = np.array([[1.5, "unseen"]], dtype=object)
        with patch.dict("sys.modules", lightpfn=backend):
            model.fit(X, np.array([0, 2, 0]))
            np.testing.assert_array_equal(model.predict(query), [2])
        backend.LightPFNClassifier.assert_called_once_with(
            **WEIGHTS,
            **model.params,
            random_state=17,
            n_threads=2,
            device="cuda:1",
        )
        frame, labels = classifier.fit.call_args.args
        self.assertIsInstance(frame, pd.DataFrame)
        self.assertEqual(frame[0].dtype.kind, "f")
        self.assertEqual(frame[1].tolist(), ["low", "high", None])
        np.testing.assert_array_equal(labels, [0, 2, 0])
        np.testing.assert_array_equal(
            classifier.fit.call_args.kwargs["cat"], [False, True]
        )
        np.testing.assert_allclose(model.prediction_probabilities, [[0.2, 0, 0.8]])
        self.assertEqual(
            classifier.predict_proba.call_args.args[0].iloc[0].tolist(), [1.5, "unseen"]
        )

    def test_numeric_regression_preserves_full_width_and_declared_mask(self):
        backend = Mock(__version__="2.0.1")
        estimator = backend.LightPFNRegressor.return_value
        estimator.predict.return_value = np.array([7.5])
        model = self.model("regression", [])
        X = np.zeros((4, 550), dtype=np.float32)
        with patch.dict("sys.modules", lightpfn=backend):
            model.fit(X, np.arange(4).reshape(-1, 1))
            np.testing.assert_array_equal(model.predict(X[:1]), [7.5])
        features, targets = estimator.fit.call_args.args
        self.assertIs(features, X)
        self.assertEqual(targets.shape, (4,))
        np.testing.assert_array_equal(
            estimator.fit.call_args.kwargs["cat"], np.zeros(550, dtype=bool)
        )
        backend.LightPFNRegressor.assert_called_once_with(
            **WEIGHTS,
            **model.params,
            random_state=17,
            n_threads=2,
            device="cuda:1",
        )

    def test_preflight_rejects_a_noop_warmup(self):
        backend = Mock(__version__="2.0.1")
        backend.warmup.return_value = {"fits": 0, "skipped": "no Triton kernels"}
        with (
            patch.dict(
                "sys.modules", lightpfn=backend, triton=Mock(__version__="3.7.1")
            ),
            patch("torch.cuda.get_device_name", return_value="test GPU"),
            patch("builtins.print"),
            self.assertRaisesRegex(RuntimeError, "warm-up"),
        ):
            main(["warmup"])
        weights = {**WEIGHTS, "local_files_only": True}
        backend.warmup.assert_called_once_with(
            "cuda:0",
            classifier_kwargs=weights,
            regressor_kwargs=weights,
            n_estimators=8,
        )


if __name__ == "__main__":
    unittest.main()

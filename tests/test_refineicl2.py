import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from tabbiomed.models import TASKS, get_model_spec, str2model
from tabbiomed.models import _refineicl2_worker as worker
from tabbiomed.models.refineicl2 import CHECKPOINT_FAMILY, _save_array


class RefineICL2Tests(unittest.TestCase):
    def model(self, objective, **overrides):
        model_class = str2model("RefineICL-2")
        args = SimpleNamespace(
            objective=objective,
            use_gpu=True,
            gpu_ids=[0],
            num_classes=4,
            cat_idx=[1],
            num_cpus=2,
            seed=42,
        )
        params = {**model_class.get_default_params(), **overrides}
        return model_class(model_class.resolve_parameters(params, args), args)

    def test_registration_and_parameter_validation(self):
        spec = get_model_spec("refineicl2")
        self.assertEqual((spec.name, spec.tasks), ("RefineICL-2", TASKS))
        self.assertTrue(spec.requires_separate_env and spec.gpu)
        self.assertFalse(spec.hpo_enabled)
        model = self.model("regression")
        self.assertEqual(
            model.params,
            {"thinking": False, "cache_context": True, "custom_model_dir": None},
        )
        self.assertFalse(model.uses_validation_during_fit())
        self.assertFalse(model.needs_missing_value_imputation())
        self.assertFalse(model.needs_cat_encoding())
        self.assertFalse(model.needs_scaling())
        self.assertFalse(model.supports_native_multioutput())

        with self.assertRaisesRegex(ValueError, "thinking=False"):
            self.model("binary", thinking=True)
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            self.model("binary", unknown_option=1)

    def test_checkpoint_resolution_supports_cache_and_direct_task_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_dir = root / "weights/classification"
            task_dir.mkdir(parents=True)
            weights = task_dir / "model.safetensors"
            config = task_dir / "config.json"
            weights.write_bytes(b"w")
            config.write_bytes(b"{}")

            model = self.model("classification")
            with patch(
                "tabbiomed.models.refineicl2.resolve_checkpoint",
                side_effect=[weights, config],
            ) as resolve:
                self.assertEqual(model._resolve_model_dir(True), task_dir)
            self.assertEqual(
                [call.args for call in resolve.call_args_list],
                [
                    (CHECKPOINT_FAMILY, "weights/classification/model.safetensors", None),
                    (CHECKPOINT_FAMILY, "weights/classification/config.json", None),
                ],
            )

            direct = self.model("classification", custom_model_dir=str(task_dir))
            with patch("tabbiomed.models.refineicl2.resolve_checkpoint") as resolve:
                self.assertEqual(direct._resolve_model_dir(True), task_dir)
                resolve.assert_not_called()

    def test_worker_mixed_schema_unseen_categories_and_class_probabilities(self):
        backend = Mock()
        estimator = backend.RefineICLClassifier.return_value
        estimator.classes_ = np.array([0, 3])
        estimator.predict_proba.return_value = np.array([[0.25, 0.75]])
        inputs = [
            dict(
                method="fit",
                object_array=True,
                y_object=False,
                classifier=True,
                thinking=False,
                cache_context=True,
                model_dir="/tmp/weights/classification",
                categories=[1, 2],
                jobs=2,
                seed=42,
                device="cuda:0",
            ),
            dict(method="predict_proba", object_array=True),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            X_train = np.array([[1.5, "x", 10], [2.0, "y", 20]], dtype=object)
            X_test = np.array([[3.5, "unseen", 10]], dtype=object)
            self.assertTrue(_save_array(root / "train.npy", X_train))
            self.assertTrue(_save_array(root / "test.npy", X_test))
            self.assertFalse(_save_array(root / "y.npy", np.array([0, 3])))
            replies = io.StringIO()
            with (
                patch.dict("sys.modules", {"refineicl": backend}),
                patch.object(worker, "version", return_value=worker.EXPECTED_PACKAGE_VERSION),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.empty_cache") as empty_cache,
                patch("sys.stdin", map(json.dumps, inputs)),
            ):
                worker.serve(root, replies)

            backend.RefineICLClassifier.assert_called_once_with(
                thinking=False,
                device="cuda:0",
                random_state=42,
                model_dir="/tmp/weights/classification",
                cache_context=True,
            )
            train_df, labels = estimator.fit.call_args.args
            self.assertIsInstance(labels, np.memmap)
            np.testing.assert_array_equal(labels, [0, 3])
            self.assertTrue(pd.api.types.is_numeric_dtype(train_df["0"]))
            self.assertIsInstance(train_df["1"].dtype, pd.CategoricalDtype)
            self.assertIsInstance(train_df["2"].dtype, pd.CategoricalDtype)

            test_df = estimator.predict_proba.call_args.args[0]
            self.assertTrue(pd.api.types.is_numeric_dtype(test_df["0"]))
            self.assertTrue(pd.isna(test_df["1"].iloc[0]))
            self.assertEqual(test_df["2"].iloc[0], 10)
            self.assertEqual(empty_cache.call_count, 2)

            fitted, predicted = map(json.loads, replies.getvalue().splitlines())
            self.assertEqual(fitted, {"classes": [0, 3]})
            self.assertEqual(predicted, {})

            model = self.model("classification")
            model._root, model.classes_ = root, fitted["classes"]
            with patch.object(model, "_call"):
                np.testing.assert_array_equal(model.predict(X_test), [3])
            np.testing.assert_array_equal(
                model.prediction_probabilities, [[0.25, 0.0, 0.0, 0.75]]
            )

    def test_worker_regression_and_nonfinite_rejection(self):
        backend = Mock()
        estimator = backend.RefineICLRegressor.return_value
        estimator.predict.side_effect = [
            np.array([1.25, 2.5]),
            np.array([1.0, np.nan]),
        ]
        inputs = [
            dict(
                method="fit",
                object_array=False,
                y_object=False,
                classifier=False,
                thinking=False,
                cache_context=True,
                model_dir="/tmp/weights/regression",
                categories=[1],
                jobs=2,
                seed=7,
                device="cpu",
            ),
            dict(method="predict", object_array=False),
            dict(method="predict", object_array=False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            X = np.array([[1.0, 0], [2.0, 1]], dtype=np.float64)
            _save_array(root / "train.npy", X)
            _save_array(root / "test.npy", X)
            _save_array(root / "y.npy", np.array([1.0, 2.0], dtype=np.float64))
            replies = io.StringIO()
            with (
                patch.dict("sys.modules", {"refineicl": backend}),
                patch.object(worker, "version", return_value=worker.EXPECTED_PACKAGE_VERSION),
                patch("torch.cuda.is_available", return_value=False),
                patch("sys.stdin", map(json.dumps, inputs)),
            ):
                worker.serve(root, replies)

            backend.RefineICLRegressor.assert_called_once_with(
                thinking=False,
                device="cpu",
                random_state=7,
                model_dir="/tmp/weights/regression",
                cache_context=True,
            )
            train_df = estimator.fit.call_args.args[0]
            self.assertIsInstance(train_df["1"].dtype, pd.CategoricalDtype)
            fitted, ok_reply, bad_reply = map(json.loads, replies.getvalue().splitlines())
            self.assertEqual(fitted, {})
            self.assertEqual(ok_reply, {})
            self.assertIn("Non-finite", bad_reply["error"])
            np.testing.assert_allclose(
                np.load(root / "result.npy", allow_pickle=False), [1.25, 2.5]
            )

    def test_independent_regression_targets(self):
        model = self.model("multiregression")
        X = np.arange(6, dtype=float).reshape(3, 2)
        y = np.arange(9, dtype=float).reshape(3, 3)
        with patch.object(type(model), "fit", autospec=True) as fit:
            model.fit_multioutput(X, y)
        self.assertEqual(len(model._output_models_), 3)
        for index, call in enumerate(fit.call_args_list):
            fitted, features, target = call.args
            self.assertIs(fitted, model._output_models_[index])
            self.assertEqual(fitted.args.objective, "regression")
            self.assertIs(features, X)
            np.testing.assert_array_equal(target, y[:, index])
            fitted.predict = Mock(return_value=target)
        np.testing.assert_array_equal(model.predict(X), y)


if __name__ == "__main__":
    unittest.main()

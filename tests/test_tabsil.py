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
from tabbiomed.models import _tabsil_worker as worker
from tabbiomed.models.tabsil import _save_array


class TabSilTests(unittest.TestCase):
    def model(self, objective):
        model_class = str2model("TabSil-1.5")
        args = SimpleNamespace(
            objective=objective, use_gpu=True, gpu_ids=[0], num_classes=4,
            cat_idx=[1], num_cpus=2,
        )
        return model_class(model_class.resolve_parameters({}, args), args)

    def test_registration(self):
        spec = get_model_spec("tabsil")
        self.assertEqual((spec.name, spec.tasks), ("TabSil-1.5", TASKS))
        self.assertTrue(spec.requires_separate_env and spec.gpu)
        self.assertFalse(spec.hpo_enabled)
        model = self.model("regression")
        self.assertFalse(model.uses_validation_during_fit())
        self.assertFalse(model.needs_missing_value_imputation())
        self.assertFalse(model.needs_cat_encoding())
        self.assertFalse(model.needs_scaling())

    def test_worker_mixed_schema_and_class_probabilities(self):
        backend = Mock()
        estimator = backend.TabSilClassifier.return_value
        estimator.classes_ = np.array([0, 3])
        estimator.predict_proba.return_value = np.array([[0.25, 0.75]])
        commit = "dc1cdfafecbb6e0483309c3e7cf05f4b39777778"
        inputs = [
            dict(method="fit", object_array=True, y_object=False, classifier=True,
                 categories=[1], jobs=2, device="cuda:0"),
            dict(method="predict_proba", object_array=True),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            X = np.array([[1.5, "x"], [2, "y"]], dtype=object)
            self.assertTrue(_save_array(root / "train.npy", X))
            self.assertTrue(_save_array(root / "test.npy", X[:1]))
            self.assertFalse(_save_array(root / "y.npy", np.array([0, 3])))
            replies = io.StringIO()
            with patch.dict("sys.modules", {"tabsil": backend}), patch.object(
                worker, "version", side_effect=["0.2.5", "1.7.2"]
            ), patch("huggingface_hub.snapshot_download", return_value=root / commit) as hub, patch(
                "torch.cuda.empty_cache"
            ) as empty_cache, patch("sys.stdin", map(json.dumps, inputs)):
                worker.serve(root, replies)
            hub.assert_called_once_with(
                "aiden-jeon/tabsil-1-5", revision="v1.5",
                allow_patterns=["config.json", "model.safetensors"],
            )
            backend.TabSilClassifier.assert_called_once_with(
                model=root / commit, device="cuda:0", n_jobs=2, categorical_features_indices=[1],
            )
            train, labels = estimator.fit.call_args.args
            self.assertIsInstance(labels, np.memmap)
            np.testing.assert_array_equal(labels, [0, 3])
            self.assertTrue(pd.api.types.is_numeric_dtype(train[0]))
            self.assertEqual(train[1].tolist(), ["x", "y"])
            self.assertTrue(pd.api.types.is_numeric_dtype(estimator.predict_proba.call_args.args[0][0]))
            self.assertEqual(empty_cache.call_count, 2)
            fitted, predicted = map(json.loads, replies.getvalue().splitlines())
            self.assertEqual(predicted, {})
            model = self.model("classification")
            model._root, model.classes_ = root, fitted["classes"]
            with patch.object(model, "_call"):
                np.testing.assert_array_equal(model.predict(X[:1]), [3])
            np.testing.assert_array_equal(model.prediction_probabilities, [[0.25, 0, 0, 0.75]])

    def test_independent_regression_targets(self):
        model = self.model("multiregression")
        X, y = np.arange(6).reshape(3, 2), np.arange(9).reshape(3, 3)
        with patch.object(type(model), "fit", autospec=True) as fit:
            model.fit_multioutput(X, y)
        self.assertEqual(len(model._output_models_), 3)
        for i, call in enumerate(fit.call_args_list):
            fitted, features, target = call.args
            self.assertIs(fitted, model._output_models_[i])
            self.assertEqual(fitted.args.objective, "regression")
            self.assertIs(features, X)
            np.testing.assert_array_equal(target, y[:, i])
            fitted.predict = Mock(return_value=target)
        np.testing.assert_array_equal(model.predict(X), y)

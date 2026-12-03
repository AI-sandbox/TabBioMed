import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tabbiomed.data import dataset_names
from tabbiomed.models import get_model_spec, str2model
from tabbiomed.results.sources import registered_name
from tabbiomed.slurm import prepare
from tabbiomed.trainer.utils.eval_utils import evaluate_split


class TabPFN4Workflow(unittest.TestCase):
    def test_name_and_eligible_cpu_jobs(self):
        names = {"tabpfn4": "TabPFN-4", "tabpfn4-thinking": "TabPFN-4-Thinking"}
        for alias, name in names.items():
            spec = get_model_spec(alias)
            self.assertEqual(spec.name, name)
            self.assertEqual(registered_name(name), name)
            self.assertFalse(spec.hpo_enabled)
            self.assertTrue(spec.requires_separate_env)
        with self.assertRaises(ValueError):
            registered_name("../TabPFN-4")
        with tempfile.TemporaryDirectory() as tmp:
            scripts = prepare(tmp, models=list(names))
            self.assertEqual([p.name for p in scripts], ["cpu.sbatch"])
            tasks = json.loads((Path(tmp) / "manifest.json").read_text())["tasks"]
            self.assertCountEqual(
                [(t["model"], t["dataset"]) for t in tasks],
                [(name, dataset) for name in names.values() for dataset in dataset_names()],
            )

    def test_thinking_effort_and_timings_per_target(self):
        cls = str2model("tabpfn4-thinking")
        args = SimpleNamespace(
            objective="multiregression", cat_idx=None, use_gpu=False, num_cpus=1, seed=42
        )
        model = cls(cls.resolve_parameters(cls.get_default_params(), args), args)
        X = np.arange(12).reshape(6, 2)
        targets = [Mock(), Mock()]
        client = Mock()
        client.TabPFNRegressor.side_effect = targets
        timings = [{"fit": {"fit_s": 1.0}}, {"fit": {"fit_s": 2.0}}]
        for target, timing in zip(targets, timings, strict=True):
            target.get_timings.return_value = timing
            target._last_meta = {"package_version": "service-build"}
        with patch.dict("sys.modules", tabpfn_client=client):
            model.fit_multioutput(X, X)
        self.assertEqual(client.TabPFNRegressor.call_count, 2)
        for call in client.TabPFNRegressor.call_args_list:
            self.assertEqual(call.kwargs["model_path"], "v4_default")
            self.assertIs(call.kwargs["thinking_mode"], True)
            self.assertEqual(call.kwargs["thinking_effort"], "medium")
        self.assertEqual(model.get_test_result_metadata()["hosted_timings_by_output"], timings)

    def test_one_probability_request_per_scored_split(self):
        cls = str2model("tabpfn4")
        X = np.array([[1, "a"], [np.nan, "b"], [3, "a"]], dtype=object)
        for task, classes in (("binary", [0, 1]), ("classification", [0, 2])):
            client = Mock()
            with self.subTest(task=task), patch.dict("sys.modules", tabpfn_client=client):
                cats = [1] if task == "binary" else []
                args = SimpleNamespace(
                    objective=task, cat_idx=np.array(cats, dtype=int), num_cpus=1,
                    num_classes=classes[-1] + 1, seed=42,
                )
                model = cls(cls.resolve_parameters(cls.get_default_params(), args), args)
                y = np.array([0, classes[-1], classes[-1]])
                model.fit(X, y)
                client.TabPFNClassifier.assert_called_once_with(
                    model_path="v4_default", n_estimators=4, thinking_mode=False,
                    ignore_pretraining_limits=True, random_state=42,
                    categorical_features_indices=cats or None,
                )
                model.model.fit.assert_called_once_with(X, y)
                model.model.classes_ = classes
                model.model._last_meta = {"package_version": "service-build-a"}
                model.model.predict_proba.return_value = [
                    [0.7, 0.3], [0.2, 0.8], [0.4, 0.6]
                ]
                test_y = np.arange(3) if task == "classification" else y
                result = evaluate_split(model, X, test_y, objective=task, compute_proba=True)
                np.testing.assert_array_equal(result.y_pred, [0, classes[-1], classes[-1]])
                if task == "classification":
                    np.testing.assert_array_equal(result.y_proba[:, 1], np.zeros(len(X)))
                model.model.predict_proba.assert_called_once_with(X)
                model.model.predict.assert_not_called()
                self.assertEqual(
                    model.get_test_result_metadata(),
                    {"hosted_package_versions": ["service-build-a"]},
                )

    def test_one_regressor_per_target(self):
        cls = str2model("tabpfn4")
        X = np.arange(12).reshape(6, 2)
        y = np.column_stack([np.arange(6), np.arange(6) + 10])
        client = Mock()
        targets = [Mock(), Mock()]
        client.TabPFNRegressor.side_effect = targets
        args = SimpleNamespace(
            objective="multiregression", cat_idx=None, use_gpu=False, num_cpus=1, seed=42
        )
        with patch.dict("sys.modules", tabpfn_client=client):
            model = cls(cls.resolve_parameters(cls.get_default_params(), args), args)
            model.fit_multioutput(X, y)
            for constructor_call in client.TabPFNRegressor.call_args_list:
                self.assertIsNone(constructor_call.kwargs["categorical_features_indices"])
                self.assertTrue(constructor_call.kwargs["ignore_pretraining_limits"])
            for i, target in enumerate(targets):
                train_X, train_y = target.fit.call_args.args
                np.testing.assert_array_equal(train_X, X)
                np.testing.assert_array_equal(train_y, y[:, i])
                target.predict.return_value = y[:2, i]
            np.testing.assert_array_equal(model.predict(X[:2]), y[:2])
            for target in targets:
                target.predict.assert_called_once()
            targets[0]._last_meta = {"package_version": "service-build-a"}
            targets[1]._last_meta = {"package_version": "service-build-b"}
            self.assertEqual(
                model.get_test_result_metadata()["hosted_package_versions"],
                ["service-build-a", "service-build-b"],
            )
            targets[0]._last_meta = {}
            self.assertEqual(
                model.get_test_result_metadata()["hosted_package_versions"],
                [None, "service-build-b"],
            )

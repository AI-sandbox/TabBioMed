import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tabbiomed.data import dataset_names
from tabbiomed.models import get_model_spec, get_search_space, str2model
from tabbiomed.models import tabpfn3
from tabbiomed.slurm import prepare


class FakeClassifier:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.training_data = X
        return self

    def predict_proba(self, X):
        self.calls.append(len(X))
        return np.tile([0.25, 0.75], (len(X), 1))


class FakeRegressor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def fit(self, X, y):
        self.mean = np.mean(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.mean)


class TabPFN3Workflow(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            objective="classification",
            cat_idx=[1],
            use_gpu=False,
            gpu_ids=[],
            seed=42,
            num_cpus=1,
            num_classes=3,
        )
        native = SimpleNamespace(
            TabPFNClassifier=FakeClassifier, TabPFNRegressor=FakeRegressor
        )
        self.enterContext(patch.dict(sys.modules, tabpfn=native))
        self.checkpoint = self.enterContext(
            patch.object(
                tabpfn3,
                "resolve_checkpoint",
                side_effect=lambda _, name, directory: Path(name),
            )
        )

    def make_model(self, **kwargs):
        cls = str2model("tabpfn3")
        params = cls.resolve_parameters(
            {**cls.get_default_params(), **kwargs}, self.args
        )
        return cls(params, self.args)

    def test_registered_for_whole_benchmark_without_hpo(self):
        spec = get_model_spec("tabpfn3")
        self.assertFalse(spec.hpo_enabled)
        self.assertEqual(get_search_space(spec.name), {})
        self.assertTrue(spec.requires_separate_env)
        with tempfile.TemporaryDirectory() as directory:
            prepare(directory, models=[spec.name], gpu_type="A5500", throttle=24)
            manifest = json.loads((Path(directory) / "manifest.json").read_text())
        self.assertCountEqual(
            [(t["model"], t["dataset"], t["gpu"]) for t in manifest["tasks"]],
            [(spec.name, dataset, True) for dataset in dataset_names()],
        )

    def test_checkpoint_native_defaults_and_class_alignment_across_batches(self):
        model = self.make_model(inference_batch_size=2)
        X = np.array([[np.nan, 0.0], [1.0, 1.0]] * 4)
        model.fit(X, np.tile([0, 2], 4))
        self.checkpoint.assert_called_once_with(
            "tabpfn_3", "tabpfn-v3-classifier-v3_default.ckpt", None
        )
        self.assertEqual(
            model.model.kwargs,
            {
                "model_path": Path("tabpfn-v3-classifier-v3_default.ckpt"),
                "random_state": 0,
                "ignore_pretraining_limits": True,
                "categorical_features_indices": [1],
                "device": "cpu",
            },
        )
        np.testing.assert_equal(model.model.training_data.to_numpy(), X)
        np.testing.assert_equal(model.predict(X[:5]), np.full(5, 2))
        np.testing.assert_allclose(
            model.prediction_probabilities, np.tile([0.25, 0.0, 0.75], (5, 1))
        )
        self.assertEqual(model.model.calls, [2, 2, 1])

    def test_multiregression_uses_v3_regressor_for_each_target(self):
        self.args.objective = "multiregression"
        model = self.make_model(inference_batch_size=2)
        model.fit_multioutput(np.ones((8, 2)), np.tile([1.0, 3.0], (8, 1)))
        self.assertEqual(len(self.checkpoint.call_args_list), 2)
        for call in self.checkpoint.call_args_list:
            self.assertEqual(
                call.args, ("tabpfn_3", "tabpfn-v3-regressor-v3_default.ckpt", None)
            )
        np.testing.assert_allclose(
            model.predict(np.ones((5, 2))), np.tile([1.0, 3.0], (5, 1))
        )

    def test_requested_gpu_must_be_available(self):
        self.args.use_gpu = True
        with patch.object(tabpfn3.torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                self.make_model().fit(np.ones((2, 2)), [0, 1])
        self.checkpoint.assert_not_called()

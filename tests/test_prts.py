import json
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

import tabbiomed.models as models
from tabbiomed.models.model_definitions import prts as module
from tabbiomed.models.model_definitions.prts import DEFAULT_MAX_CELLS, PRTS


def make_args(**overrides):
    settings = dict(
        objective="classification",
        dataset="GLIOMA",
        num_classes=3,
        num_features=4,
        num_outputs=1,
        num_cpus=2,
        use_gpu=False,
        gpu_ids=[],
        cat_idx=[],
        seed=42,
        epochs=1,
        early_stopping_rounds=10,
        logging_period=10,
        data_parallel=False,
        batch_size=32,
        val_batch_size=32,
    )
    return SimpleNamespace(**{**settings, **overrides})


class FakeTask:
    def __init__(
        self,
        task_id,
        semantic,
        genes,
        X_support,
        X_query,
        y_support,
        support_ids,
        query_ids,
        classes=None,
    ):
        self.task_id = task_id
        self.semantic = semantic
        self.genes = np.asarray(genes, dtype=np.int64)
        self.X_support = np.asarray(X_support, dtype=np.float32)
        self.X_query = np.asarray(X_query, dtype=np.float32)
        self.y_support = np.asarray(y_support)
        self.support_ids = np.asarray(support_ids)
        self.query_ids = np.asarray(query_ids)
        self.classes = None if classes is None else tuple(classes)
        self.n_classes = 0 if self.classes is None else len(self.classes)


def fake_detect_scale(values):
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    return "linear" if finite.size and np.quantile(finite, 0.999) > 100 else "log2"


def fake_to_ln(values, scale, sample_axis=1):
    arr = np.asarray(values, dtype=np.float64)
    if scale == "linear":
        return np.log1p(np.clip(arr, 0, None))
    if scale == "log2":
        return arr * np.log(2.0)
    if scale == "ln":
        return arr
    raise ValueError(scale)


class FakeQuantileDistribution:
    def __init__(self, q, loc, scale):
        self.q = q
        self.loc = loc
        self.scale = scale

    def mean(self):
        return self.loc.double() + self.scale.double() * self.q.double().mean(dim=-1)


def fake_prts_modules(predict_fn):
    root = ModuleType("prts")
    core = ModuleType("prts.core")
    core_model = ModuleType("prts.core.model")
    core_task = ModuleType("prts.core.task")
    network = ModuleType("prts.network")
    network_dist = ModuleType("prts.network.distributions")

    load_mock = Mock(return_value=SimpleNamespace(name="loaded_prts_model"))
    presets = {
        "thinking": SimpleNamespace(name="thinking", seeds=4, class_perm=True),
        "off": SimpleNamespace(name="off", seeds=4, class_perm=False),
    }

    root.load = load_mock
    core_model.PRESETS = presets
    core_model.predict = Mock(side_effect=predict_fn)
    core_task.Task = FakeTask
    core_task.detect_scale = Mock(side_effect=fake_detect_scale)
    core_task.to_ln = Mock(side_effect=fake_to_ln)
    network_dist.QuantileDistribution = FakeQuantileDistribution

    modules_map = {
        "prts": root,
        "prts.core": core,
        "prts.core.model": core_model,
        "prts.core.task": core_task,
        "prts.network": network,
        "prts.network.distributions": network_dist,
    }
    return modules_map, load_mock, core_model.predict, core_task.detect_scale, presets


class PRTSValidationTests(unittest.TestCase):
    def test_registration_defaults_and_configs(self):
        spec = models.get_model_spec("PRTS")
        self.assertIn("PRTS", models.BENCHMARK_MODELS)
        self.assertEqual(models.model_name_map("prts"), "PRTS")
        self.assertFalse(spec.hpo_enabled)
        self.assertTrue(spec.gpu)
        self.assertFalse(spec.requires_separate_env)
        self.assertEqual(spec.tasks, models.TASKS)
        self.assertEqual(models.get_search_space("PRTS"), {})

        cls = models.str2model("PRTS")
        self.assertIs(cls, PRTS)
        self.assertFalse(cls.needs_missing_value_imputation())
        self.assertTrue(cls.needs_cat_encoding())
        self.assertFalse(cls.needs_scaling())
        self.assertFalse(cls.supports_native_multioutput())
        self.assertFalse(cls.uses_validation_during_fit())
        self.assertEqual(
            cls.get_default_params(),
            {
                "preset": "thinking",
                "scale": "auto",
                "reg_point": "mean",
                "bf16": True,
                "max_cells": DEFAULT_MAX_CELLS,
            },
        )

        params = cls.resolve_parameters({}, make_args())
        self.assertIsNone(params["custom_model_dir"])
        self.assertEqual(params["preset"], "thinking")
        self.assertEqual(params["reg_point"], "mean")

        config_root = Path(__file__).resolve().parents[1] / "tabbiomed" / "configs"
        checkpoints = json.loads((config_root / "model_checkpoints.json").read_text())
        self.assertEqual(checkpoints["prts"]["repo_id"], "HanZiwww/PRTS")
        self.assertEqual(
            checkpoints["prts"]["revision"],
            "bea4d1a9ff0044dfc2616348dfdeeb58defa2659",
        )
        self.assertEqual(
            checkpoints["prts"]["sha256"]["prts.pt"],
            "a189221c588e2404efe97e91e3cd5d0aa08b47de9633823fa17df20d02bfaa4c",
        )

        families = json.loads(
            (config_root / "analysis" / "model_families.json").read_text()
        )
        self.assertEqual(families["model_family"]["PRTS"], "Foundation models")
        self.assertEqual(families["model_domains"]["PRTS"], ["trans"])

        colors = json.loads(
            (config_root / "analysis" / "pareto_colors.json").read_text()
        )
        self.assertIn("PRTS", colors)

    def test_parameter_validation(self):
        args = make_args()
        for bad in (
            {"preset": "invalid"},
            {"scale": "zscore"},
            {"reg_point": "mode"},
            {"bf16": 1},
            {"max_cells": 0},
            {"max_cells": True},
            {"unknown_key": 123},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    PRTS.resolve_parameters(bad, args)

    def test_classification_slicing_alignment_and_thinking_preset(self):
        captured = {}

        def fake_predict(loaded_model, task, preset, max_cells):
            captured["task"] = task
            captured["preset"] = preset
            captured["max_cells"] = max_cells
            probs = np.zeros((len(task.X_query), 64), dtype=np.float64)
            probs[:, 0] = 0.2
            probs[:, 1] = 0.8
            return SimpleNamespace(probs=probs)

        mods, load_mock, _, _, presets = fake_prts_modules(fake_predict)
        args = make_args(objective="classification", num_classes=3, dataset="GLIOMA", seed=7)
        resolve = Mock(return_value=Path("/cache/prts/prts.pt"))

        with patch.dict(sys.modules, mods), patch.object(module, "resolve_checkpoint", resolve):
            params = PRTS.resolve_parameters({}, args)
            model = PRTS(params, args)
            support = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
            query = np.array([[2.0, 3.0], [4.0, 5.0]])
            model.fit(support, np.array([0, 2, 0, 2]))
            proba = model.predict_proba(query)
            preds = model.predict(query)

        resolve.assert_called_once_with("prts", "prts.pt", None)
        load_mock.assert_called_once_with(Path("/cache/prts/prts.pt"), device="cpu", bf16=True)
        self.assertEqual(captured["preset"], presets["thinking"])
        self.assertEqual(captured["max_cells"], DEFAULT_MAX_CELLS)
        self.assertEqual(captured["task"].task_id, "GLIOMA:7")
        self.assertEqual(captured["task"].semantic, "binary")
        self.assertEqual(captured["task"].classes, (0, 1))
        np.testing.assert_allclose(proba, np.tile([0.2, 0.0, 0.8], (2, 1)))
        np.testing.assert_array_equal(preds, [2, 2])

    def test_single_class_and_class_limit(self):
        mods, _, predict_mock, _, _ = fake_prts_modules(lambda *a, **k: None)
        resolve = Mock(return_value=Path("/cache/prts/prts.pt"))
        args = make_args(objective="classification", num_classes=3)

        with patch.dict(sys.modules, mods), patch.object(module, "resolve_checkpoint", resolve):
            model = PRTS(PRTS.resolve_parameters({}, args), args)
            model.fit(np.ones((4, 2)), np.array([2, 2, 2, 2]))
            proba = model.predict_proba(np.ones((3, 2)))
            np.testing.assert_allclose(proba, np.tile([0.0, 0.0, 1.0], (3, 1)))
            predict_mock.assert_not_called()

            too_many = PRTS(
                PRTS.resolve_parameters({}, make_args(num_classes=65)),
                make_args(num_classes=65),
            )
            with self.assertRaisesRegex(ValueError, "at most 64 classes"):
                too_many.fit(np.ones((65, 2)), np.arange(65))

    def test_regression_mean_and_median(self):
        def fake_predict(loaded_model, task, preset, max_cells):
            n = len(task.X_query)
            q = np.tile(np.array([0.0, 0.0, 3.0], dtype=np.float64), (n, 1))
            dist = SimpleNamespace(
                q=q,
                loc=np.full(n, 10.0, dtype=np.float64),
                scale=np.full(n, 2.0, dtype=np.float64),
            )
            return SimpleNamespace(dist=dist, score=np.full(n, 10.0, dtype=np.float64))

        mods, _, _, _, _ = fake_prts_modules(fake_predict)
        resolve = Mock(return_value=Path("/cache/prts/prts.pt"))
        args = make_args(objective="regression", num_classes=1)

        with patch.dict(sys.modules, mods), patch.object(module, "resolve_checkpoint", resolve):
            support = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
            query = np.array([[1.5, 2.5], [2.5, 3.5]])

            mean_model = PRTS(PRTS.resolve_parameters({}, args), args)
            mean_model.fit(support, np.array([8.0, 10.0, 12.0]))
            # loc=10, scale=2, mean(q)=1.0 -> 12.0
            np.testing.assert_allclose(mean_model.predict(query), [12.0, 12.0])

            median_model = PRTS(
                PRTS.resolve_parameters({"reg_point": "median"}, args), args
            )
            median_model.fit(support, np.array([8.0, 10.0, 12.0]))
            np.testing.assert_allclose(median_model.predict(query), [10.0, 10.0])

    def test_support_only_scale_detection_and_nonfinite_sanitization(self):
        captured = {}

        def fake_predict(loaded_model, task, preset, max_cells):
            captured["X_support"] = task.X_support
            captured["X_query"] = task.X_query
            probs = np.zeros((len(task.X_query), 64), dtype=np.float64)
            probs[:, :2] = [0.4, 0.6]
            return SimpleNamespace(probs=probs)

        mods, _, _, detect_mock, _ = fake_prts_modules(fake_predict)
        resolve = Mock(return_value=Path("/cache/prts/prts.pt"))
        args = make_args(objective="binary", num_classes=2)

        with patch.dict(sys.modules, mods), patch.object(module, "resolve_checkpoint", resolve):
            # Support is log2-range (<=100); query has huge values (>100) that must NOT flip scale.
            model = PRTS(PRTS.resolve_parameters({}, args), args)
            support = np.array([[1.0, np.inf], [2.0, 5.0]])
            query = np.array([[500.0, -np.inf]])
            model.fit(support, np.array([0, 1]))
            model.predict_proba(query)

            self.assertEqual(detect_mock.call_count, 1)
            self.assertEqual(model._resolved_scale, "log2")
            expected_s = (np.array([[1.0, np.nan], [2.0, 5.0]]) * np.log(2.0)).astype(
                np.float32
            )
            expected_q = (np.array([[500.0, np.nan]]) * np.log(2.0)).astype(np.float32)
            np.testing.assert_allclose(captured["X_support"], expected_s, equal_nan=True)
            np.testing.assert_allclose(captured["X_query"], expected_q, equal_nan=True)

            # Linear support (>100) triggers log1p for both support and query.
            linear_model = PRTS(PRTS.resolve_parameters({}, args), args)
            support_lin = np.array([[1.0, 300.0], [np.nan, 5.0]])
            query_lin = np.array([[10.0, 20.0]])
            linear_model.fit(support_lin, np.array([0, 1]))
            linear_model.predict_proba(query_lin)
            self.assertEqual(linear_model._resolved_scale, "linear")
            np.testing.assert_allclose(
                captured["X_support"],
                np.log1p(support_lin).astype(np.float32),
                equal_nan=True,
            )
            np.testing.assert_allclose(
                captured["X_query"],
                np.log1p(query_lin).astype(np.float32),
                equal_nan=True,
            )


if __name__ == "__main__":
    unittest.main()

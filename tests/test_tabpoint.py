from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import pandas as pd
import torch

from tabbiomed.models import TASKS, get_model_spec, str2model
from tabbiomed.models.model_definitions import tabpoint as tabpoint_wrapper


class TabPOINTTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.checkpoint_dir = Path(self.tempdir.name)
        (self.checkpoint_dir / "model.safetensors").write_bytes(b"weights")
        (self.checkpoint_dir / "config.json").write_text("{}")

        self.backend = SimpleNamespace(
            TabPOINTClassifier=Mock(),
            TabPOINTRegressor=Mock(),
            load_weights=Mock(),
            set_speed_options=Mock(),
            warm_up=Mock(),
            speed_status=Mock(
                return_value={
                    "compile": "on",
                    "flash_attention": "off",
                    "fused_kernels": "on",
                }
            ),
            __version__="0.3.0",
        )
        self.enterContext(patch.dict("sys.modules", {"tabpoint": self.backend}))
        self.resolve = self.enterContext(
            patch.object(
                tabpoint_wrapper,
                "resolve_checkpoint",
                return_value=self.checkpoint_dir / "model.safetensors",
            )
        )
        self.X = np.array([[1.5, "a"], [np.nan, "b"], [2.5, "a"]], dtype=object)
        self.query = np.array([[4.5, "unseen"], [1.0, None]], dtype=object)

    def wrapper(self, objective, *, params=None, gpu=False, cat_idx=(1,), num_cpus=1):
        cls = str2model("TabPOINT")
        args = SimpleNamespace(
            objective=objective,
            num_classes=3 if objective == "classification" else (2 if objective == "binary" else None),
            num_outputs=2 if objective == "multiregression" else 1,
            num_cpus=num_cpus,
            cat_idx=list(cat_idx) if cat_idx is not None else None,
            seed=42,
            use_gpu=gpu,
            gpu_ids=[2] if gpu else [],
        )
        return cls(cls.resolve_parameters(params or {}, args), args)

    def test_registration_defaults_and_validation(self):
        spec = get_model_spec("TabPOINT")
        self.assertEqual(spec.tasks, TASKS)
        self.assertTrue(spec.gpu)
        self.assertTrue(spec.requires_separate_env)
        self.assertFalse(spec.hpo_enabled)
        self.assertIsNone(spec.search_space)

        cls = str2model("tabpoint")
        self.assertEqual(
            cls.get_default_params(),
            {
                "mode": "default",
                "large_tables": "full",
                "column_subsets_below_rows": 0,
            },
        )
        self.assertFalse(cls.uses_validation_during_fit())
        self.assertFalse(cls.needs_scaling())
        self.assertFalse(cls.needs_cat_encoding())
        self.assertFalse(cls.needs_missing_value_imputation())
        self.assertFalse(cls.supports_native_multioutput())

        for bad_params, pattern in (
            ({"mode": "invalid"}, "mode"),
            ({"large_tables": "auto"}, "large_tables"),
            ({"column_subsets_below_rows": -1}, "column_subsets_below_rows"),
            ({"batch_rows": 0}, "batch_rows"),
            ({"unknown_key": 1}, "unrecognized"),
        ):
            with self.subTest(bad_params=bad_params):
                with self.assertRaisesRegex(ValueError, pattern):
                    self.wrapper("binary", params=bad_params)

    def test_classifier_preserves_dtypes_aligns_probabilities_and_sets_gpu_options(self):
        model = self.wrapper("classification", gpu=True, cat_idx=[1], num_cpus=4)
        estimator = self.backend.TabPOINTClassifier.return_value
        estimator.classes_ = np.array([2, 0])
        estimator.predict_proba.return_value = np.array([[0.7, 0.3], [0.2, 0.8]])
        y = np.array([0, 2, 2])

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
        ):
            self.assertEqual(model.fit(self.X, y), ([], []))

        self.resolve.assert_called_once_with("tabpoint", "model.safetensors", None)
        self.backend.set_speed_options.assert_called_once_with(
            compile=True, flash_attention_from=0
        )
        self.backend.TabPOINTClassifier.assert_called_once_with(
            mode="default",
            checkpoint=str(self.checkpoint_dir),
            device="cuda:2",
            batch_rows=16_000,
            column_subsets_below_rows=0,
            large_tables="full",
        )
        self.backend.load_weights.assert_called_once_with(
            str(self.checkpoint_dir), "cuda:2"
        )

        features, labels = estimator.fit.call_args.args
        self.assertIsInstance(features, pd.DataFrame)
        self.assertEqual(features[0].dtype.kind, "f")
        self.assertTrue(np.isnan(features[0].iloc[1]))
        self.assertIsInstance(features[1].dtype, pd.CategoricalDtype)
        self.assertEqual(features[1].tolist(), ["a", "b", "a"])
        np.testing.assert_array_equal(labels, y)

        proba = model.predict_proba(self.query)
        np.testing.assert_allclose(proba, [[0.3, 0.0, 0.7], [0.8, 0.0, 0.2]])
        np.testing.assert_array_equal(model.predict(self.query), [2, 0])

        query_df = estimator.predict_proba.call_args.args[0]
        self.assertIsInstance(query_df, pd.DataFrame)
        self.assertEqual(query_df[0].dtype.kind, "f")
        self.assertIsInstance(query_df[1].dtype, pd.CategoricalDtype)
        self.assertEqual(query_df[1].iloc[0], "unseen")
        self.assertTrue(pd.isna(query_df[1].iloc[1]))

    def test_hopper_enables_flash_attention_when_installed(self):
        model = self.wrapper("binary", gpu=True, cat_idx=[])
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            patch("importlib.util.find_spec", return_value=object()),
        ):
            model.fit(np.ones((4, 2)), np.array([0, 1, 0, 1]))
        self.backend.set_speed_options.assert_called_once_with(
            compile=True, flash_attention_from=2048
        )

    def test_binary_threshold_and_integer_categoricals(self):
        model = self.wrapper(
            "binary", params={"threshold": 0.7}, gpu=False, cat_idx=[0, 1]
        )
        estimator = self.backend.TabPOINTClassifier.return_value
        estimator.classes_ = np.array([0, 1])
        estimator.predict_proba.return_value = np.array([[0.35, 0.65], [0.2, 0.8]])
        X_int = np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int32)

        model.fit(X_int, np.array([0, 1, 0]))
        self.backend.set_speed_options.assert_not_called()

        features = estimator.fit.call_args.args[0]
        self.assertIsInstance(features, pd.DataFrame)
        self.assertIsInstance(features[0].dtype, pd.CategoricalDtype)
        self.assertIsInstance(features[1].dtype, pd.CategoricalDtype)
        np.testing.assert_array_equal(model.predict(X_int[:2]), [0, 1])

    def test_pure_numeric_array_without_categoricals_passes_through(self):
        model = self.wrapper("regression", gpu=False, cat_idx=[])
        estimator = self.backend.TabPOINTRegressor.return_value
        estimator.predict.return_value = np.array([[1.2], [3.4]])
        X_num = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]], dtype=np.float64)

        model.fit(X_num, np.array([[0.5], [1.5], [2.5]]))
        self.assertIs(estimator.fit.call_args.args[0], X_num)
        self.assertEqual(estimator.fit.call_args.args[1].shape, (3,))
        np.testing.assert_allclose(model.predict(X_num[:2]), [1.2, 3.4])

    def test_multioutput_regression_fits_independent_regressors(self):
        model = self.wrapper("multiregression", gpu=False, cat_idx=[1], num_cpus=1)
        first, second = Mock(), Mock()
        first.predict.return_value = np.array([2.0, 4.0])
        second.predict.return_value = np.array([3.0, 5.0])
        self.backend.TabPOINTRegressor.side_effect = [first, second]
        y = np.array([[0.3, 1.5], [0.6, 2.5], [0.9, 3.5]])

        model.fit_multioutput(self.X, y)

        self.assertEqual(
            self.resolve.call_args_list,
            [call("tabpoint", "model.safetensors", None)] * 2,
        )
        np.testing.assert_array_equal(first.fit.call_args.args[1], y[:, 0])
        np.testing.assert_array_equal(second.fit.call_args.args[1], y[:, 1])
        np.testing.assert_allclose(model.predict(self.query), [[2.0, 3.0], [4.0, 5.0]])

    def test_checkpoint_dir_handles_missing_config_in_cache_and_custom_dir(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "model.safetensors"
            weights.write_bytes(b"weights")
            with patch.object(
                tabpoint_wrapper, "resolve_checkpoint", return_value=weights
            ):
                with self.assertRaises(FileNotFoundError):
                    tabpoint_wrapper._resolve_checkpoint_dir(folder)

                def fake_download(repo_id, filename, *, revision, local_dir):
                    self.assertEqual(repo_id, tabpoint_wrapper.HF_REPO)
                    self.assertEqual(filename, "config.json")
                    self.assertEqual(revision, tabpoint_wrapper.HF_REVISION)
                    (Path(local_dir) / filename).write_text("{}")

                with patch("huggingface_hub.hf_hub_download", side_effect=fake_download) as dl:
                    resolved = tabpoint_wrapper._resolve_checkpoint_dir(None)
                    self.assertEqual(resolved, folder)
                    self.assertTrue((Path(folder) / "config.json").is_file())
                    dl.assert_called_once()
                    # Second call reuses cached config.json without downloading again.
                    self.assertEqual(tabpoint_wrapper._resolve_checkpoint_dir(None), folder)
                    dl.assert_called_once()

    def test_clone_preserves_resolved_parameters(self):
        model = self.wrapper("regression", params={"large_tables": "rule"})
        cloned = model.clone()
        self.assertIs(type(cloned), type(model))
        self.assertIsNot(cloned, model)
        self.assertEqual(cloned.input_parameters, model.input_parameters)
        self.assertEqual(cloned.params["large_tables"], "rule")
        self.assertIsNone(cloned.model)


if __name__ == "__main__":
    unittest.main()

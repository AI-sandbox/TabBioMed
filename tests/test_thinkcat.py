from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import tabbiomed.models as models
from tabbiomed.models.model_definitions.thinkcat import HUB_REPO, HUB_REVISION


class ThinkcatSmallTests(unittest.TestCase):
    def test_registration_and_metadata(self):
        self.assertEqual(models.model_name_map("thinkcat"), "Thinkcat-Small")
        self.assertEqual(models.model_name_map("thinkcat-fast"), "Thinkcat-Small-Fast")
        for name in ("Thinkcat-Small", "Thinkcat-Small-Fast"):
            spec = models.get_model_spec(name)
            self.assertEqual(spec.tasks, models.TASKS)
            self.assertTrue(spec.gpu)
            self.assertTrue(spec.requires_separate_env)
            self.assertFalse(spec.hpo_enabled)
            self.assertIn(name, models.NO_HPO_MODELS)

    def test_uses_published_defaults_and_original_feature_arrays(self):
        backend = Mock()
        backend.ThinkcatClassifier.return_value.classes_ = np.array([0, 2])
        backend.ThinkcatClassifier.return_value.predict_proba.return_value = [[0.2, 0.8]]
        args = SimpleNamespace(
            objective="classification",
            num_classes=3,
            cat_idx=[1],
            seed=42,
            use_gpu=True,
            gpu_ids=[0],
        )
        train = np.array([[0.5, 11], [1.0, 35]])
        test = np.array([[0.6, 35]])
        with patch.dict("sys.modules", {"thinkcat": backend}):
            cls = models.str2model("thinkcat")
            model = cls(cls.resolve_parameters(cls.get_default_params(), args), args)
            backend.ThinkcatClassifier.assert_called_with(
                size="small",
                mode="default",
                max_context=200_000,
                use_kv_cache=True,
                repo_id=HUB_REPO,
                revision=HUB_REVISION,
                device="cuda:0",
                random_state=42,
                categorical_indices=[1],
            )
            model.fit(train, np.array([0, 2]))
            np.testing.assert_allclose(model.predict_proba(test), [[0.2, 0.0, 0.8]])
            self.assertIs(model.model.fit.call_args.args[0], train)
            self.assertIs(model.model.predict_proba.call_args.args[0], test)

    def test_preserves_empty_cat_idx_and_fast_mode(self):
        backend = Mock()
        args = SimpleNamespace(
            objective="regression",
            num_classes=1,
            cat_idx=[],
            seed=7,
            use_gpu=False,
            gpu_ids=[],
        )
        with patch.dict("sys.modules", {"thinkcat": backend}):
            cls = models.str2model("Thinkcat-Small-Fast")
            cls(cls.resolve_parameters(cls.get_default_params(), args), args)
            backend.ThinkcatRegressor.assert_called_with(
                size="small",
                mode="fast",
                max_context=200_000,
                use_kv_cache=True,
                repo_id=HUB_REPO,
                revision=HUB_REVISION,
                device="cpu",
                random_state=7,
                categorical_indices=[],
            )
            args_none = SimpleNamespace(
                objective="binary",
                num_classes=2,
                cat_idx=None,
                seed=7,
                use_gpu=False,
                gpu_ids=[],
            )
            cls_def = models.str2model("Thinkcat-Small")
            cls_def(cls_def.resolve_parameters(cls_def.get_default_params(), args_none), args_none)
            backend.ThinkcatClassifier.assert_called_with(
                size="small",
                mode="default",
                max_context=200_000,
                use_kv_cache=True,
                repo_id=HUB_REPO,
                revision=HUB_REVISION,
                device="cpu",
                random_state=7,
                categorical_indices=[],
            )


if __name__ == "__main__":
    unittest.main()

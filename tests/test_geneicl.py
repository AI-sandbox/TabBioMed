from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import tabbiomed.models as models
from tabbiomed.models.model_definitions.geneicl import GeneICL
from tabbiomed.utils import update_n_trials


class GeneICLValidation(unittest.TestCase):
    def test_registration(self):
        spec = models.get_model_spec("GeneICL")
        self.assertIn("GeneICL", models.BENCHMARK_MODELS)
        self.assertTrue(spec.hpo_enabled)
        self.assertTrue(spec.gpu)
        self.assertFalse(spec.requires_separate_env)
        self.assertEqual(spec.tasks, models.TASKS)
        self.assertTrue(callable(spec.recommended_configs))
        with self.assertRaises(ValueError):
            models.get_model_spec("GeneICL-Fast")

    def test_grid_excludes_default_and_uses_only_distinct_applicable_candidates(self):
        for dataset, count, limits, readouts in (
            ("pima_diabetes", 2, {None}, {"native"}),
            ("ALLAML", 5, {None, 5000}, {"native"}),
            ("GLIOMA", 8, {None}, {"native", "ovr", "ovo"}),
            ("TOX_171", 17, {None, 5000}, {"native", "ovr", "ovo"}),
        ):
            with self.subTest(dataset=dataset):
                trials = models.get_recommended_model_configs("GeneICL", dataset)
                triples = {
                    (p["pca_whiten"], p["gene_limit"], p["class_readout"])
                    for p in trials
                }
                expected = {
                    (whiten, limit, readout)
                    for whiten in (0.25, 0.5, 0.75)
                    for limit in limits
                    for readout in readouts
                }
                expected.remove((0.5, None, "native"))
                self.assertEqual(len(trials), count)
                self.assertEqual(triples, expected)
                config = update_n_trials(
                    {"n_trials": 100, "trajectory_n_trials": 200}, "GeneICL", dataset
                )
                self.assertEqual(config["n_trials"], count)
                self.assertEqual(config["trajectory_n_trials"], count)

    def test_prediction_uses_only_the_configured_views_and_readout(self):
        args = SimpleNamespace(objective="classification", num_classes=3, use_gpu=False)
        runner = SimpleNamespace(_prep=np.asarray, _decode=Mock(return_value=[[0.1, 0.8, 0.1]]))
        backend = Mock(return_value=runner)
        with (
            patch.dict("sys.modules", {"geneicl": SimpleNamespace(Runner=backend)}),
            patch(
                "tabbiomed.models.model_definitions.geneicl.resolve_checkpoint",
                return_value="classification.pt",
            ),
        ):
            params = GeneICL.resolve_parameters(
                {"pca_whiten": 0.75, "gene_limit": 5000, "class_readout": "ovo"}, args
            )
            model = GeneICL(params, args)
            support = np.arange(6).reshape(3, 2)
            query = np.array([[6, 7]])
            model.fit(support, [2, 0, 1], query, [1])
            np.testing.assert_array_equal(model.predict(query), [1])
        backend.assert_called_once_with("classification.pt", device="cpu", inference="fast")
        readout, views, x, y, x_query, class_count = runner._decode.call_args.args
        self.assertEqual(readout, "ovo")
        self.assertEqual(views, ((0.75, 5000, None), (0.75, 5000, 1.0)))
        self.assertEqual(class_count, 3)
        np.testing.assert_array_equal(x, support)
        np.testing.assert_array_equal(y, [2, 0, 1])
        np.testing.assert_array_equal(x_query, query)
        self.assertFalse(model.uses_validation_during_fit())

    def test_raw_intensities_are_log1p_transformed_by_the_support_decision(self):
        args = SimpleNamespace(objective="classification", num_classes=2, use_gpu=False)
        runner = SimpleNamespace(_prep=np.asarray, _decode=Mock(return_value=[[0.3, 0.7]]))
        with (
            patch.dict(
                "sys.modules", {"geneicl": SimpleNamespace(Runner=Mock(return_value=runner))}
            ),
            patch(
                "tabbiomed.models.model_definitions.geneicl.resolve_checkpoint",
                return_value="classification.pt",
            ),
        ):
            params = GeneICL.resolve_parameters({}, args)
            for support, query, logged in (
                ([[1.0, 300.0], [np.nan, 5.0]], [[4000.0, 0.0]], True),
                ([[1.0, 13.0], [2.0, 5.0]], [[400.0, 0.0]], False),
                ([[-1.0, 300.0], [2.0, 5.0]], [[4000.0, 0.0]], False),
            ):
                with self.subTest(support=support):
                    model = GeneICL(params, args)
                    model.fit(np.array(support), [0, 1])
                    model.predict_proba(np.array(query))
                    _, _, x, _, x_query, _ = runner._decode.call_args.args
                    transform = np.log1p if logged else np.asarray
                    np.testing.assert_allclose(x, transform(np.array(support, np.float32)))
                    np.testing.assert_allclose(x_query, transform(np.array(query, np.float32)))

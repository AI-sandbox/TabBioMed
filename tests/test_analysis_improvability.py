import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tabbiomed.analysis.figures import improvability as figures
from tabbiomed.analysis.improvability import (
    add_costs,
    compute_improvability,
    dataset_improvability,
    fold_errors,
)
from tabbiomed.analysis.results import read_result


class Improvability(unittest.TestCase):
    def test_metric_direction_and_zero_error_ties(self):
        np.testing.assert_allclose(fold_errors([0.8, 1], "roc_auc"), [0.2, 0])
        for metric in ("log_loss", "mse"):
            np.testing.assert_equal(fold_errors([1.5, 0], metric), [1.5, 0])
        np.testing.assert_equal(
            dataset_improvability([[0, 1], [0, 2], [1, 4]]), [0, 25, 87.5]
        )
        for value, metric in [
            (np.nan, "mse"),
            (-1, "log_loss"),
            (1.1, "roc_auc"),
            (1, "unknown"),
        ]:
            with self.assertRaises(ValueError):
                fold_errors([value], metric)

    def test_tabarena_scores_and_bootstrap_quantiles(self):
        # Reference values from TabArena's bencheval.BenchmarkEvaluator with
        # seed_column="fold", metric_error as below, and metrics=["improvability"].
        datasets = [f"d{i}" for i in range(9)]
        competitors = [(f"m{m}", "default") for m in range(3)]
        errors = {
            (model, dataset, variant): [
                1 + (i + 3 * j + 4 * m) % 7 for j in range(1 + 2 * (i % 3))
            ]
            for i, dataset in enumerate(datasets)
            for m, (model, variant) in enumerate(competitors)
        }
        table = compute_improvability(errors, reversed(datasets), competitors)
        np.testing.assert_allclose(
            table[["improvability_pct", "improvability_lo_95", "improvability_hi_95"]],
            [
                [42.492063492063494, 27.44920634920635, 55.84880952380953],
                [44.07231040564374, 30.47993827160494, 57.526014109347436],
                [48.74955908289242, 35.21049382716049, 62.0205467372134],
            ],
            atol=1e-12,
            rtol=0,
        )

    def test_pool_and_missing_results(self):
        errors = {("A", "d", "default"): [2], ("B", "d", "default"): [1]}
        pool = [("A", "default"), ("B", "default")]
        both = compute_improvability(errors, ["d"], pool)
        self.assertEqual(both.improvability_pct.tolist(), [50, 0])
        self.assertTrue(both.improvability_lo_95.isna().all())
        self.assertTrue(both.improvability_hi_95.isna().all())
        alone = compute_improvability(errors, ["d"], pool[:1])
        self.assertEqual(alone.improvability_pct.item(), 0)
        errors["B", "d", "default"] = None
        with self.assertRaisesRegex(ValueError, "RandomForest Default"):
            compute_improvability(errors, ["d"], pool)

    def test_total_pairs_costs_before_median_and_frontier_minimizes_both_axes(self):
        table = pd.DataFrame(
            dict(competitor=list("abc"), improvability_pct=[30, 20, 10])
        )
        timings = pd.DataFrame(
            dict(
                competitor=list("aaabc"),
                train_per_1k=[1, 2, 80, 2, 4],
                inference_per_1k=[100, 2, 1, 1, np.nan],
            )
        )
        timed = add_costs(table, timings)
        self.assertEqual(timed.median_total_per_1k.iloc[0], 81)
        self.assertEqual(timed.is_pareto_train.tolist(), [False, True, True])
        self.assertEqual(timed.is_pareto_total.tolist(), [False, True, False])
        self.assertEqual(timed.n_total_timed.tolist(), [3, 1, 0])


def write_pair(root, model, dataset, defaults, tuned):
    def score(value):
        return (
            dict(fixed_split_test_evaluated=True, test_metrics={"mse": value})
            if value is not None
            else {}
        )

    def clock(value, seconds):
        return dict(
            evaluation_status="success" if value is not None else "failed",
            training_cost_seconds=seconds,
            test_prediction_seconds=0.5,
        )

    pairs = [
        dict(fold_id=i, default=score(d), best=score(t))
        for i, (d, t) in enumerate(zip(defaults, tuned, strict=True))
    ]
    report = dict(
        artifact_type="evaluation_summary",
        schema_version=1,
        model=model,
        dataset=dataset,
        primary_metric="mse",
        hpo_enabled=True,
    )
    if len(pairs) == 1:
        report.update(pairs[0])
    else:
        report["cv_fold_metrics"] = pairs
    path = root / model / dataset
    path.mkdir(parents=True)
    payload = json.dumps(report).encode()
    (path / "report.json").write_bytes(payload)
    units = [
        dict(
            fold_id=i,
            outer_training_pool_samples=1000,
            split_samples={"test": 500},
            default=clock(d, 10 if model == "RandomForest" else 2 + 2 * i),
            tuned=clock(t, 100),
        )
        for i, (d, t) in enumerate(zip(defaults, tuned, strict=True))
    ]
    timing = dict(
        artifact_type="evaluation_timing_summary",
        schema_version=1,
        model=model,
        dataset=dataset,
        scope="main",
        dataset_split_sha256="123",
        report_sha256=hashlib.sha256(payload).hexdigest(),
        units=units,
    )
    (path / "timing.json").write_text(json.dumps(timing))


class ImprovabilityWorkflow(unittest.TestCase):
    def test_eligibility_depends_on_the_whole_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            models = ["RandomForest", "GeneICL", "FirePFN", "TabPFN-4"]
            path.write_text(json.dumps({"models": dict.fromkeys(models, {})}))
            config = figures.load_benchmark_models_config(plan_path=path)
        catalog = {
            "cv": {"metadata": {"label": "transcriptomics"}},
            "fixed": {"metadata": {"label": "genomics"}},
        }
        with patch.object(figures, "catalog", return_value=catalog):
            datasets = {"cv": {"task": "binary"}}
            self.assertCountEqual(
                figures.eligible_models(datasets, config, False), models
            )
            datasets["fixed"] = {"task": "regression"}
            self.assertCountEqual(
                figures.eligible_models(datasets, config, False),
                ["RandomForest", "TabPFN-4"],
            )
            self.assertEqual(
                figures.eligible_models(datasets, config, True), ["RandomForest"]
            )

    def test_selected_fallback_imputation_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_pair(root, "A", "cv", [1, 2], [None, 1])
            write_pair(root, "A", "fixed", [None], [None])
            write_pair(root, "RandomForest", "cv", [5, 5], [2, 1])
            write_pair(root, "RandomForest", "fixed", [4], [1])
            models = ["A", "RandomForest"]
            plan = dict(
                datasets={
                    d: dict(n_folds=n, task="regression", splits_sha256="123")
                    for d, n in [("cv", 2), ("fixed", 0)]
                },
                models={m: dict(hpo_enabled=True) for m in models},
            )
            # Paper consumers still receive only their original summary fields.
            self.assertNotIn(
                "split_results",
                read_result("A", "cv", plan["datasets"]["cv"], root=root),
            )
            paired = figures.rankings(plan, models, root, "paired", 0, 0)
            self.assertNotIn("A::tuned", set(paired.competitor))
            self.assertTrue(paired.improvability_lo_95.isna().all())

            output = root / "analysis"
            with (
                patch.object(figures, "ensure_results", return_value=root) as download,
                patch.object(figures, "load_benchmark", return_value=plan),
                patch.object(figures, "eligible_models", return_value=models),
                patch(
                    "sys.argv",
                    ["improvability", "--output", str(output), "--view", "selected"],
                ),
            ):
                figures.main()
            download.assert_called_once_with(reports_only=True)
            result = pd.read_csv(output / "improvability.csv").set_index("model")
            self.assertEqual(result.index.tolist(), ["RandomForest", "A"])
            # Tuned is incomplete on CV, so A uses Default on both folds.
            # On the fixed split both variants failed, so RF Default supplies error and time.
            self.assertEqual(result.improvability_pct.tolist(), [12.5, 50])
            self.assertEqual(result.n_imputed.tolist(), [0, 1])
            self.assertEqual(result.loc["A", "improvability_lo_95"], 25)
            self.assertEqual(result.loc["A", "improvability_hi_95"], 75)
            self.assertEqual(result.loc["A", "median_train_per_1k"], 6.5)
            for stem in (
                "improvability",
                "improvability_vs_train",
                "improvability_vs_inference",
                "improvability_vs_total",
            ):
                for extension in ("png", "pdf"):
                    self.assertGreater(
                        (output / f"{stem}.{extension}").stat().st_size, 0
                    )

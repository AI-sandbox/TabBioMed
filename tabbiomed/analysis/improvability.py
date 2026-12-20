"""TabArena Improvability for complete or RandomForest-imputed outer splits."""

import numpy as np
import pandas as pd

from .pareto_math import pareto_mask_min_x_max_y


def fold_errors(scores, metric):
    """Convert the primary test scores for one dataset to nonnegative errors."""
    values = np.asarray(scores, dtype=float)
    if metric == "roc_auc":
        if (values < 0).any():
            raise ValueError("ROC AUC must be in [0, 1]")
        values = 1 - values
    elif metric not in ("log_loss", "mse"):
        raise ValueError(f"Unsupported primary metric: {metric}")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid {metric} errors: {values}")
    return values


def report_errors(report):
    """Use read_result(..., include_splits=True) and its whole-dataset selection."""
    model, dataset = report["model"], report["dataset"]
    errors = {}
    for variant in ("default", "tuned"):
        # An incomplete CV run has no metric, even if some folds succeeded.
        errors[model, dataset, variant] = (
            None
            if report[f"{variant}_metric"] is None
            else fold_errors(report["split_results"][variant], report["primary_metric"])
        )
    choice = report["selected_variant"]
    errors[model, dataset, "selected"] = (
        None if choice == "failed" else errors[model, dataset, choice]
    )
    return errors


def dataset_improvability(errors):
    """Return one percentage per competitor from a competitors by folds matrix."""
    errors = np.asarray(errors, dtype=float)
    if (
        errors.ndim != 2
        or not errors.size
        or not np.isfinite(errors).all()
        or (errors < 0).any()
    ):
        raise ValueError("Expected a nonempty matrix of finite nonnegative fold errors")
    best = errors.min(axis=0)
    # Zero-error competitors are tied for best and have no room to improve.
    ratio = np.divide(best, errors, out=np.ones_like(errors), where=errors != 0)
    return 100 * (1 - ratio).mean(axis=1)


def compute_improvability(errors, datasets, competitors, *, bootstrap=100, seed=0):
    """Score a fixed pool of (model, variant) pairs in the supplied order.

    errors maps (model, dataset, variant) to a vector of outer errors or None
    for a failed evaluation. Missing keys do not count as benchmark failures.
    Each dataset has equal weight regardless of its number of folds.
    """
    if bootstrap < 0:
        raise ValueError("bootstrap must be nonnegative")
    datasets = sorted(datasets)
    competitors = list(competitors)
    if not datasets or not competitors:
        raise ValueError("Improvability requires datasets and competitors")
    if len(set(datasets)) != len(datasets) or len(set(competitors)) != len(competitors):
        raise ValueError("Duplicate dataset or competitor")
    imputed = np.zeros(len(competitors), dtype=int)
    by_dataset = []
    for dataset in datasets:
        rows = []
        for i, (model, variant) in enumerate(competitors):
            values = errors[model, dataset, variant]
            if values is None:
                values = errors.get(("RandomForest", dataset, "default"))
                if values is None:
                    raise ValueError(
                        f"Missing RandomForest Default scores for {dataset}"
                    )
                imputed[i] += 1
            rows.append(values)
        by_dataset.append(dataset_improvability(np.stack(rows)))

    values = np.stack(by_dataset)
    n = len(datasets)
    low = high = np.nan
    if n > 1 and bootstrap:
        # Use the same sorted tasks and shared bootstrap draws as bencheval.
        draws = np.random.default_rng(seed).choice(n, size=(bootstrap, n))
        low, high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0)
    table = pd.DataFrame(competitors, columns=["model", "variant"])
    table["improvability_pct"] = values.mean(axis=0)
    table["improvability_lo_95"] = low
    table["improvability_hi_95"] = high
    table["n_datasets"] = n
    table["n_imputed"] = imputed
    return table


def add_costs(rankings, timings):
    """Attach per-1,000-row medians and the lower-cost, lower-error frontiers."""
    timings = timings.copy()
    # Combine the two clocks on each task before taking the median.
    timings["total_per_1k"] = timings.train_per_1k + timings.inference_per_1k
    grouped = timings.groupby("competitor")
    table = rankings.copy()
    for clock in ("train", "inference", "total"):
        costs = grouped[f"{clock}_per_1k"]
        median = table.competitor.map(costs.median())
        table[f"median_{clock}_per_1k"] = median
        table[f"n_{clock}_timed"] = table.competitor.map(costs.count())
        valid = median.gt(0) & np.isfinite(median)
        flag = f"is_pareto_{clock}"
        table[flag] = False
        table.loc[valid, flag] = pareto_mask_min_x_max_y(
            median[valid].to_numpy(), -table.loc[valid, "improvability_pct"].to_numpy()
        )
    return table

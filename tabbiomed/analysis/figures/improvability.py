"""Rank configurations by Improvability and plot the three time frontiers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

from tabbiomed.analysis.common import BIOMEDICAL_DOMAINS, load_benchmark_models_config
from tabbiomed.analysis.datasets import load_benchmark
from tabbiomed.analysis.downloads import ensure_results
from tabbiomed.analysis.figures.pareto import collect_timings
from tabbiomed.analysis.improvability import (
    add_costs,
    compute_improvability,
    report_errors,
)
from tabbiomed.analysis.paths import CONFIG, OUTPUT, PLAN
from tabbiomed.analysis.results import read_result
from tabbiomed.data import catalog
from tabbiomed.models import model_specs

CLOCKS = {
    "train": ("Training", "training rows"),
    "inference": ("Inference", "test rows"),
    "total": ("Total", "training rows and 1,000 test rows"),
}
COLORS = {"default": "#ec9239", "tuned": "#4783ba", "selected": "#288271"}
INK = "#193d36"


def eligible_models(datasets, config, local_only):
    classification = all(
        d["task"] in ("binary", "classification") for d in datasets.values()
    )
    roster = (
        config.expected_models_binary_classification
        if classification
        else config.expected_models_regression
    )
    excluded = {m.name for m in model_specs(execution="api")} if local_only else set()
    metadata = catalog()
    domains = {
        BIOMEDICAL_DOMAINS[metadata[d]["metadata"]["label"].lower()][0]
        for d in datasets
    }
    return [
        m
        for m in roster
        if m not in excluded
        and (m not in config.model_domains or domains.issubset(config.model_domains[m]))
    ]


def rankings(plan, models, root, view, bootstrap, seed):
    datasets = plan["datasets"]

    def read(job):
        model, dataset = job
        report = read_result(
            model, dataset, datasets[dataset], root=root, include_splits=True
        )
        if report["hpo_enabled"] != plan["models"][model]["hpo_enabled"]:
            raise ValueError(f"HPO policy differs from plan: {report['report_path']}")
        return report

    jobs = [(model, dataset) for model in models for dataset in datasets]
    with ThreadPoolExecutor(max_workers=8) as pool:
        reports = list(pool.map(read, jobs))

    errors = {}
    inputs = []
    for report in reports:
        errors.update(report_errors(report))
        model, dataset = report["model"], report["dataset"]
        variants = ["default", "tuned"] if report["hpo_enabled"] else ["default"]
        if view == "selected":
            variants = ["selected"]
        for variant in variants:
            # collect_timings reads the actual variant and substitutes RF Default
            # for an imputed result. A failed selection has no variant of its own.
            source = report["selected_variant"] if variant == "selected" else variant
            inputs.append(
                dict(
                    model=model,
                    dataset=dataset,
                    variant="default" if source == "failed" else source,
                    competitor=model if view == "selected" else f"{model}::{variant}",
                    metric_value=report[
                        "metric_value" if view == "selected" else f"{variant}_metric"
                    ],
                    imputed=errors[model, dataset, variant] is None,
                )
            )

    frame = pd.DataFrame(inputs)
    observed = frame.loc[~frame.imputed].drop_duplicates("competitor")
    competitors = [
        (row.model, "selected" if view == "selected" else row.variant)
        for row in observed.itertuples()
    ]
    table = compute_improvability(
        errors, datasets, competitors, bootstrap=bootstrap, seed=seed
    )
    table.insert(0, "competitor", observed.competitor.to_numpy())
    timings, _ = collect_timings(
        frame[frame.competitor.isin(table.competitor)], reports, plan, root=root
    )
    table = add_costs(table, timings)
    table = table.sort_values(["improvability_pct", "competitor"], ignore_index=True)
    table.insert(0, "rank", table.improvability_pct.rank(method="min").astype(int))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT / "improvability",
        help="Destination for the ranked CSV and PNG and PDF figures",
    )
    parser.add_argument(
        "--view",
        choices=("paired", "selected"),
        default="paired",
        help="Compare Default and Tuned separately or use each dataset's selected configuration",
    )
    parser.add_argument(
        "--local-only", action="store_true", help="Exclude API models before scoring"
    )
    parser.add_argument(
        "--classification",
        action="store_true",
        help="Use binary and multiclass datasets only",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=100,
        help="Dataset resamples for 95%% intervals, 0 to omit",
    )
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed")
    args = parser.parse_args()
    if args.bootstrap < 0 or args.seed < 0:
        parser.error("bootstrap and seed must be nonnegative")

    # Discover the released models only after installing the compact reports.
    root = ensure_results(reports_only=True)
    path = PLAN if os.environ.get("TBM_ANALYSIS_PLAN") else CONFIG / "living.json"
    plan = load_benchmark(path)
    config = load_benchmark_models_config(plan_path=path)
    if args.classification:
        plan["datasets"] = {
            d: info
            for d, info in plan["datasets"].items()
            if info["task"] in ("binary", "classification")
        }
    models = eligible_models(plan["datasets"], config, args.local_only)
    if not models or not plan["datasets"]:
        parser.error("No eligible models or datasets for this comparison")
    table = rankings(plan, models, root, args.view, args.bootstrap, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "improvability.csv", index=False)
    print(
        f"{len(plan['datasets'])} datasets, {table.model.nunique()} models, "
        f"{len(table)} configurations in {args.output}",
        flush=True,
    )
    render(table, args.output)


def _header(fig, table, title):
    fig.suptitle(
        title,
        x=0.035,
        y=1 - 0.18 / fig.get_figheight(),
        ha="left",
        color=INK,
        fontsize=18,
        weight="bold",
    )
    n, m = table.n_datasets.iloc[0], table.model.nunique()
    fig.text(
        0.035,
        1 - 0.65 / fig.get_figheight(),
        f"{n} dataset{'s' if n != 1 else ''}   ·   {m} model{'s' if m != 1 else ''}   ·   Lower is better",
        fontsize=11,
        color="#45635f",
    )


def plot_bars(table):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    groups = list(table.groupby("model", sort=False))
    height = max(4, 1.6 + 0.39 * len(groups))
    fig, ax = plt.subplots(figsize=(11, height))
    fig.subplots_adjust(
        left=0.23, right=0.90, top=1 - 1.28 / height, bottom=0.30 / height
    )
    _header(fig, table, "Improvability by model")
    handles = [
        Patch(color=color, label=variant.title())
        for variant, color in COLORS.items()
        if variant in set(table.variant)
    ]
    if table.n_imputed.any():
        handles.append(
            Patch(
                facecolor="white",
                hatch="///",
                edgecolor="#52635f",
                label="RandomForest fallback",
            )
        )
    if table.improvability_lo_95.notna().any():
        handles.append(
            Line2D([], [], color=INK, lw=1, marker="|", label="95% bootstrap CI")
        )
    fig.legend(
        handles=handles,
        ncol=len(handles),
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.985, 1 - 0.34 / height),
        handlelength=1.6,
        columnspacing=1.3,
    )
    for i, (_, rows) in enumerate(groups):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f4f7f6", zorder=-2)
        for row in rows.itertuples():
            paired = len(rows) == 2
            offset = (-0.20 if row.variant == "tuned" else 0.20) if paired else 0
            y = i + offset
            ax.barh(
                y,
                row.improvability_pct,
                height=0.33 if paired else 0.55,
                color=COLORS[row.variant],
                edgecolor="#455f61",
                linewidth=0,
                hatch="///" if row.n_imputed else None,
            )
            if np.isfinite(row.improvability_lo_95):
                ax.plot(
                    [row.improvability_lo_95, row.improvability_hi_95],
                    [y, y],
                    marker="|",
                    markersize=5,
                    lw=1,
                    color=INK,
                )
            ax.text(
                1.09,
                y,
                f"{row.improvability_pct:.2f}%",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=9,
                color=INK,
            )
    ax.set_yticks(range(len(groups)), [m for m, _ in groups])
    ax.set_ylim(len(groups) - 0.5, -0.5)
    upper = table[["improvability_pct", "improvability_hi_95"]].max().max()
    ax.set_xlim(0, max(1, min(100, np.ceil(upper * 1.02))))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1 if upper < 10 else 0))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="x", color="#dee7e5", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    return fig


def plot_frontier(table, clock):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from tabbiomed.analysis.pareto_style import (
        annotate_placed,
        measure_text,
        place_labels,
    )

    name, units = CLOCKS[clock]
    cost, flag = f"median_{clock}_per_1k", f"is_pareto_{clock}"
    data = table[table[cost].gt(0)].sort_values(cost, ignore_index=True)
    fig, ax = plt.subplots(figsize=(11, 6.6))
    fig.subplots_adjust(left=0.10, bottom=0.13, right=0.965, top=0.85)
    _header(fig, table, f"Improvability vs. {name.lower()} time")
    ax.set_xlabel(f"Median seconds per 1,000 {units}  ·  log scale", labelpad=10)
    ax.set_ylabel("Improvability", labelpad=8)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.spines[["top", "right"]].set_visible(False)
    if data.empty:
        ax.text(0.5, 0.5, "No positive timing measurements", ha="center", va="center")
        return fig
    ax.set_xscale("log")
    low, high = data.improvability_pct.min(), data.improvability_pct.max()
    pad = max(1, (high - low) * 0.14)
    ax.set_ylim(min(100, high + pad), max(0, low - pad))
    ax.margins(x=0.08)
    ax.grid(color="#dee7e5", lw=0.7)
    ax.set_axisbelow(True)
    front = data[data[flag]]
    for variant, points in data.groupby("variant"):
        marker = "^" if variant == "tuned" else "o"
        ax.scatter(
            points[cost],
            points.improvability_pct,
            label=variant.title(),
            c=COLORS[variant],
            marker=marker,
            s=np.where(points[flag], 85, 48),
            edgecolors=np.where(points[flag], INK, "white"),
            linewidths=0.9,
            zorder=3,
            clip_on=False,
        )
    (line,) = ax.step(
        front[cost],
        front.improvability_pct,
        where="post",
        color=INK,
        lw=1.3,
        ls="--",
        label="Pareto frontier",
    )
    fig.legend(loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.985, 0.95))
    # Reuse the paper's label placement in display coordinates, where the best
    # configuration is at the upper left after inverting the percentage axis.
    fig.canvas.draw()
    xy = data[[cost, "improvability_pct"]].to_numpy()
    display = ax.transData.transform(xy)
    radii = np.where(data[flag], 5.5, 4) * fig.dpi / 72
    labels = [(i, row.model) for i, row in front.iterrows()]
    items = place_labels(
        ax,
        display,
        radii,
        labels,
        [measure_text(ax, label, 10, badge=False) for _, label in labels],
        front_xy_disp=display[front.index],
        front_poly_disp=ax.transData.transform(line.get_path().vertices),
        obstacles=[],
        radii_pt=(3, 7, 12, 18, 26, 36, 48, 64, 82, 105),
        leader_min_pt=12,
        sweeps=20,
        restarts=1,
    )
    annotate_placed(
        ax,
        items,
        xy,
        colors=[INK] * len(data),
        fontsize=10,
        badge=False,
        marker_radii_px=radii,
    )
    return fig


def render(table, output):
    import matplotlib.pyplot as plt

    def save(fig, stem):
        for ext in ("png", "pdf"):
            fig.savefig(output / f"{stem}.{ext}", dpi=160)
        plt.close(fig)

    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#adbfbb",
            "hatch.linewidth": 0.55,
            "pdf.fonttype": 42,
        }
    ):
        save(plot_bars(table), "improvability")
        for clock in CLOCKS:
            save(plot_frontier(table, clock), f"improvability_vs_{clock}")


if __name__ == "__main__":
    main()

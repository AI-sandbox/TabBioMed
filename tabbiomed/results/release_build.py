"""Build a results table, model archives and their release manifest."""

import json
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from tabbiomed.analysis.common import BIOMEDICAL_DOMAINS
from tabbiomed.analysis.paths import CONFIG, read_plan
from tabbiomed.analysis.results import read_result, valid_split_identity
from tabbiomed.data.catalog import dataset_info
from tabbiomed.data.storage import outer_fold_count

from .release import (
    DATA_SOURCE,
    archive_path,
    file_record,
    report_paths,
    verify_release,
)
from .selection import test_available
from .sources import safe_name


def summary_row(root, model, dataset, split_aliases, published_reports=None):
    entry = dataset_info(dataset)
    metadata = entry["metadata"]
    info = dict(
        splits_sha256=entry["splits_sha256"],
        recorded_split_sha256=split_aliases.get(dataset, {}).get(
            "recorded_split_sha256"
        ),
        task=metadata["task"],
        n_folds=outer_fold_count(metadata),
    )
    row = read_result(model, dataset, info, root=root)
    report = Path(row.pop("report_path"))
    result = json.loads(report.read_text())
    status = result["status"]
    report_units = result.get("cv_fold_metrics") if info["n_folds"] else [result]
    variants = ("default", "best") if row["hpo_enabled"] else ("default",)
    if (
        status not in ("complete", "incomplete", "failed")
        or len(report_units or []) != row["n_outer_splits"]
    ):
        raise ValueError(f"Settle the evaluation before publishing: {report}")
    published = (published_reports or {}).get(report.relative_to(root).as_posix())
    for unit in report_units:
        for variant in variants:
            block = unit.get(variant) or {}
            failure = (block.get("failure") or {}).get("reason")
            if not test_available(block, row["primary_metric"]) and (
                not failure or failure == "not_available"
            ):
                if published != row["report_sha256"]:
                    raise ValueError(
                        f"Missing result or documented failure: {report} ({variant})"
                    )
                row["preserved_unavailable"] = True
    timing = json.loads(report.with_name("timing.json").read_text())
    if (
        timing.get("artifact_type") != "evaluation_timing_summary"
        or timing.get("schema_version") != 1
        or timing.get("model") != model
        or timing.get("dataset") != dataset
        or timing.get("scope") != "main"
        or timing.get("report_sha256") != row["report_sha256"]
        or not valid_split_identity(timing, info)
    ):
        raise ValueError(f"Timing does not match its evaluation: {report}")
    units = timing["units"]
    folds = [u.get("fold_id") for u in units]
    if info["n_folds"] and sorted(folds) != list(range(info["n_folds"])):
        raise ValueError(f"Timing does not cover the benchmark folds: {report}")
    if not info["n_folds"] and len(units) != 1:
        raise ValueError(f"Expected one fixed-split timing record: {report}")
    domain_slug, domain = BIOMEDICAL_DOMAINS[metadata["label"].casefold().strip()]
    row.update(
        status=status,
        domain=domain,
        domain_slug=domain_slug,
        preserved_unavailable=row.get("preserved_unavailable", False),
    )
    for variant in ("default", "tuned"):
        block = [u.get(variant, {}) for u in units]
        for label, field, counts in (
            (
                "train",
                "training_cost_seconds",
                [u["outer_training_pool_samples"] for u in units],
            ),
            (
                "infer",
                "test_prediction_seconds",
                [u["split_samples"]["test"] for u in units],
            ),
        ):
            values = [
                u.get(field) if u.get("evaluation_status") == "success" else None
                for u in block
            ]
            row[f"{variant}_{label}_per_1k"] = (
                mean(value * 1000 / count for value, count in zip(values, counts))
                if row[f"{variant}_metric"] is not None
                and all(
                    value is not None and math.isfinite(value) and value >= 0
                    for value in values
                )
                and all(count > 0 for count in counts)
                else None
            )
    return row


def build_reports_archive(directory, models):
    path = directory / "reports.zip"
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=6) as reports:
        for model, record in models.items():
            with ZipFile(
                directory / archive_path(record["archive"]["path"])
            ) as archive:
                for report in report_paths(model, record):
                    name = report.as_posix()
                    reports.writestr(name, archive.read(name))
    return file_record(path, directory)


def build_release(results, coverage, output, plan=None, published_reports=None):
    root = Path(results).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError(
            "Write portable artifacts outside the consolidated results directory"
        )
    if output.exists():
        raise FileExistsError(f"Release destination already exists: {output}")
    roster = json.loads(Path(coverage).read_text())
    if not roster:
        raise ValueError("Specify the eligible datasets for each released model")
    split_aliases = read_plan(plan or CONFIG / "benchmark.json")["datasets"]
    published = (
        json.loads(Path(published_reports).read_text()) if published_reports else None
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        stage.mkdir()
        models = {}
        rows = []
        for model, datasets in sorted(roster.items()):
            safe_name(model)
            if not datasets or len(set(datasets)) != len(datasets):
                raise ValueError(f"Invalid release roster for {model}")
            path = stage / f"{model}.zip"
            count = 0
            with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=6) as archive:
                for dataset in sorted(datasets):
                    safe_name(dataset)
                    directory = root / model / dataset
                    rows.append(
                        summary_row(root, model, dataset, split_aliases, published)
                    )
                    for source in sorted(directory.rglob("*")):
                        if source.is_symlink() or not source.resolve().is_relative_to(
                            root
                        ):
                            raise ValueError(f"Unexpected result path: {source}")
                        if source.is_file():
                            archive.write(source, source.relative_to(root).as_posix())
                            count += 1
            models[model] = dict(
                datasets=sorted(datasets),
                file_count=count,
                archive=file_record(path, stage),
            )
        table = stage / "results.parquet"
        pd.DataFrame(rows).to_parquet(table, index=False)
        data_revision = json.loads(DATA_SOURCE.read_text())["revision"]
        manifest = stage / "manifest.json"
        release = dict(
            schema_version=1,
            data_revision=data_revision,
            models=models,
            table=file_record(table, stage),
            reports=build_reports_archive(stage, models),
        )
        manifest.write_text(json.dumps(release, indent=2) + "\n")
        verify_release(manifest)
        stage.rename(output)
    return output / "manifest.json"

import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from tabbiomed.analysis import downloads, paths
from tabbiomed.results.__main__ import main as results_cli
from tabbiomed.results.release import DATA_SOURCE, file_record, verify_release
from tabbiomed.results.release_build import build_reports_archive, summary_row


class ResultsRelease(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        work = Path(temporary.name)
        self.target = work / "out"
        self.cache = work / "cache"
        self.public = work / "remote"
        artifacts = self.public / "downloads"
        artifacts.mkdir(parents=True)
        self.manifest = artifacts / "manifest.json"
        models = {}
        for model in ("FirePFN", "RandomForest"):
            path = artifacts / f"{model}.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr(f"{model}/task/report.json", "report")
                archive.writestr(f"{model}/task/timing.json", "time")
                archive.writestr(f"{model}/task/predictions_default.pt", "predictions")
            models[model] = dict(
                datasets=["task"], file_count=3, archive=file_record(path, artifacts)
            )
        table = artifacts / "results.parquet"
        pd.DataFrame(dict(model=list(models), dataset=["task"] * 2)).to_parquet(table)
        self.release = dict(
            schema_version=1,
            data_revision=json.loads(DATA_SOURCE.read_text())["revision"],
            models=models,
            table=file_record(table, artifacts),
        )
        self.manifest.write_text(json.dumps(self.release))
        self.source = dict(
            repo_id="TabBioMed/results",
            revision="f" * 40,
            manifest="downloads/manifest.json",
        )

    def fetch(self, *, filename, local_dir, **kwargs):
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        return shutil.copyfile(self.public / filename, target)

    def download(self, **options):
        with (
            patch.object(downloads, "DATA_CACHE", self.cache),
            patch.object(downloads, "hf_hub_download", side_effect=self.fetch) as fetch,
        ):
            downloads.download_results(self.target, source=self.source, **options)
            return [call.kwargs["filename"] for call in fetch.call_args_list]

    def test_verifies_published_coverage_and_hashes(self):
        self.assertEqual(verify_release(self.manifest), self.release)
        (self.public / "downloads/FirePFN.zip").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_release(self.manifest)

    def test_downloads_only_selected_model_and_repairs_a_missing_file(self):
        self.assertEqual(
            self.download(models=["FirePFN"]),
            ["downloads/manifest.json", "downloads/FirePFN.zip"],
        )
        self.assertFalse((self.target / "RandomForest").exists())
        report = self.target / "FirePFN/task/report.json"
        report.unlink()
        self.assertEqual(self.download(models=["FirePFN"]), [])
        self.assertEqual(report.read_text(), "report")
        report.write_text("local change")
        with self.assertRaisesRegex(ValueError, "Existing result differs"):
            self.download(models=["FirePFN"])
        self.assertEqual(report.read_text(), "local change")

    def test_table_download_fetches_no_zip(self):
        self.assertEqual(
            self.download(table_only=True),
            ["downloads/manifest.json", "downloads/results.parquet"],
        )
        self.assertTrue((self.target / "results.parquet").is_file())

    def test_cli_uses_the_configured_release_for_table_and_models(self):
        (self.public / "results_source.json").write_text(json.dumps(self.source))
        with (
            patch.object(downloads, "CONFIG", self.public),
            patch.object(downloads, "DATA_CACHE", self.cache),
            patch.object(paths, "ROOT", self.target),
            patch.dict("os.environ", {"TBM_RESULTS": ""}),
            patch.object(downloads, "hf_hub_download", side_effect=self.fetch) as fetch,
            patch("sys.stdout"),
        ):
            command = ["download"]
            self.assertEqual(results_cli([*command, "--table"]), 0)
            self.assertEqual(results_cli([*command, "--models", "FirePFN"]), 0)
        self.assertEqual(
            [call.kwargs["filename"] for call in fetch.call_args_list],
            [
                "downloads/manifest.json",
                "downloads/results.parquet",
                "downloads/FirePFN.zip",
            ],
        )
        for call in fetch.call_args_list:
            self.assertEqual(call.kwargs["repo_id"], self.source["repo_id"])
            self.assertEqual(call.kwargs["revision"], self.source["revision"])
        output = self.target / "data/results" / self.source["revision"]
        self.assertTrue((output / "results.parquet").is_file())
        self.assertTrue((output / "FirePFN/task/report.json").is_file())

    def test_cli_accepts_release_overrides(self):
        (self.public / "results_source.json").write_text(json.dumps(self.source))
        with (
            patch.object(downloads, "CONFIG", self.public),
            patch.object(
                downloads, "download_results", return_value=self.target
            ) as download,
            patch("sys.stdout"),
            patch("sys.stderr"),
        ):
            command = ["download", "--output", str(self.target), "--table"]
            self.assertEqual(results_cli([*command, "--revision", "a" * 40]), 0)
            self.assertEqual(
                download.call_args.kwargs["source"],
                {**self.source, "revision": "a" * 40},
            )
            with self.assertRaises(SystemExit) as error:
                results_cli([*command, "--repo", "example/results"])
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(
                results_cli(
                    [
                        *command,
                        "--repo",
                        "example/results",
                        "--revision",
                        "b" * 40,
                        "--manifest",
                        "other/manifest.json",
                    ]
                ),
                0,
            )
            self.assertEqual(
                download.call_args.kwargs["source"],
                dict(
                    repo_id="example/results",
                    revision="b" * 40,
                    manifest="other/manifest.json",
                ),
            )

    def add_reports_archive(self):
        self.release["reports"] = build_reports_archive(
            self.manifest.parent, self.release["models"]
        )
        self.manifest.write_text(json.dumps(self.release))

    def test_reports_only_download_upgrades_one_model_in_place(self):
        self.add_reports_archive()
        self.assertEqual(
            self.download(reports_only=True),
            ["downloads/manifest.json", "downloads/reports.zip"],
        )
        self.assertFalse(list(self.target.rglob("*.pt")))
        report = self.target / "FirePFN/task/report.json"
        self.assertEqual(report.read_text(), "report")
        report.unlink()
        self.assertEqual(self.download(reports_only=True), [])
        self.assertEqual(report.read_text(), "report")
        self.assertEqual(self.download(models=["FirePFN"]), ["downloads/FirePFN.zip"])
        self.assertEqual(
            list(self.target.rglob("*.pt")),
            [self.target / "FirePFN/task/predictions_default.pt"],
        )

    def test_reports_only_reuses_full_download_or_older_manifest(self):
        self.assertCountEqual(
            self.download(reports_only=True),
            [
                "downloads/manifest.json",
                "downloads/FirePFN.zip",
                "downloads/RandomForest.zip",
            ],
        )
        self.add_reports_archive()
        # Simulate updating the artifact inventory while preserving the same tested installation.
        cached = next(self.cache.glob("results/*/downloads/manifest.json"))
        shutil.copyfile(self.manifest, cached)
        self.assertEqual(self.download(reports_only=True), [])

    def test_release_verification_rejects_disagreeing_reports(self):
        self.add_reports_archive()
        path = self.manifest.parent / "reports.zip"
        with ZipFile(path) as archive:
            contents = {name: archive.read(name) for name in archive.namelist()}
        contents["FirePFN/task/report.json"] = b"changed"
        with ZipFile(path, "w") as archive:
            for name, data in contents.items():
                archive.writestr(name, data)
        self.release["reports"] = file_record(path, path.parent)
        self.manifest.write_text(json.dumps(self.release))
        with self.assertRaisesRegex(ValueError, "model ZIP differ"):
            verify_release(self.manifest)

    def test_manifest_release_uses_a_revision_specific_default_directory(self):
        config = self.public / "results_source.json"
        config.write_text(json.dumps(self.source))
        with (
            patch.object(paths, "ROOT", self.target),
            patch.object(paths, "CONFIG", self.public),
            patch.dict("os.environ", {"TBM_RESULTS": ""}),
        ):
            self.assertEqual(
                paths._results_location(),
                self.target / "data/results" / self.source["revision"],
            )
        with patch.dict("os.environ", {"TBM_RESULTS": str(self.target)}):
            self.assertEqual(paths._results_location(), self.target)

    def test_rejects_unsafe_zip_member_before_extracting(self):
        path = self.public / "downloads/FirePFN.zip"
        with ZipFile(path, "a") as archive:
            archive.writestr("../escape", "escape")
        self.release["models"]["FirePFN"]["archive"] = file_record(path, path.parent)
        self.manifest.write_text(json.dumps(self.release))
        with self.assertRaisesRegex(ValueError, "Invalid release path"):
            self.download(models=["FirePFN"])
        self.assertFalse((self.target / "FirePFN").exists())

    def test_unavailable_variants_require_a_matching_published_report(self):
        root = self.target
        folder = root / "RandomForest/dna"
        folder.mkdir(parents=True)
        report = folder / "report.json"
        report.write_text(
            json.dumps(
                dict(
                    artifact_type="evaluation_summary",
                    schema_version=1,
                    model="RandomForest",
                    dataset="dna",
                    primary_metric="log_loss",
                    hpo_enabled=True,
                    status="incomplete",
                    default=dict(
                        fixed_split_test_evaluated=True, test_metrics={"log_loss": 0.4}
                    ),
                    best=dict(failure=dict(reason="not_available")),
                )
            )
        )
        digest = hashlib.sha256(report.read_bytes()).hexdigest()
        alias = {"dna": {"recorded_split_sha256": "published-split"}}
        (folder / "timing.json").write_text(
            json.dumps(
                dict(
                    artifact_type="evaluation_timing_summary",
                    schema_version=1,
                    model="RandomForest",
                    dataset="dna",
                    scope="main",
                    report_sha256=digest,
                    dataset_split_sha256="published-split",
                    units=[
                        dict(
                            outer_training_pool_samples=100,
                            split_samples={"test": 20},
                            default=dict(
                                evaluation_status="success",
                                training_cost_seconds=0.5,
                                test_prediction_seconds=0.1,
                            ),
                        )
                    ],
                )
            )
        )
        with self.assertRaisesRegex(ValueError, "Missing result or documented failure"):
            summary_row(
                root,
                "RandomForest",
                "dna",
                alias,
                {"RandomForest/dna/report.json": "different"},
            )
        published = {"RandomForest/dna/report.json": digest}
        row = summary_row(root, "RandomForest", "dna", alias, published)
        self.assertTrue(row["preserved_unavailable"])
        self.assertEqual(row["selected_variant"], "default")
        self.assertIsNone(row["tuned_metric"])

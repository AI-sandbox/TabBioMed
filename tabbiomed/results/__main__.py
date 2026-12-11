"""Command-line interface for benchmark result consolidation."""

import argparse
import importlib
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate, consolidate, build and download benchmark results."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "consolidate", help="Prepare reports, predictions, labels and timings."
    )
    command.add_argument(
        "--manifest", required=True, help="Versioned JSON with explicit report paths."
    )
    command.add_argument(
        "--output", required=True, help="Public result collection directory."
    )
    command.add_argument(
        "--log-dir",
        help="Optionally save consolidation logs in this directory.",
    )
    command.add_argument(
        "--execute",
        action="store_true",
        help="Install validated evaluations. Omit to preflight.",
    )
    command.add_argument("--model-module")
    manifest = commands.add_parser(
        "manifest", help="Collect unambiguous settled raw runs"
    )
    manifest.add_argument("--raw", required=True)
    manifest.add_argument("--output", required=True)
    manifest.add_argument("--model-module")
    build = commands.add_parser(
        "build-release", help="Build validated ZIPs and a Parquet table."
    )
    build.add_argument(
        "--results", required=True, help="Consolidated results directory."
    )
    build.add_argument(
        "--coverage",
        required=True,
        help="JSON mapping model IDs to eligible dataset IDs.",
    )
    build.add_argument(
        "--output", required=True, help="New directory for the release artifacts."
    )
    build.add_argument(
        "--plan",
        type=Path,
        help="Benchmark plan containing any legacy split identities.",
    )
    build.add_argument(
        "--published-reports",
        type=Path,
        help="Previously published report paths and SHA-256 hashes for legacy unavailable variants.",
    )
    verify = commands.add_parser(
        "verify-release", help="Check a staged release before publication."
    )
    verify.add_argument("--manifest", type=Path, required=True)
    download = commands.add_parser(
        "download", help="Download selected results from a pinned release."
    )
    download.add_argument(
        "--output",
        help="Destination. Defaults to the release's local results directory.",
    )
    download.add_argument(
        "--revision",
        help="Hugging Face results commit SHA. Defaults to the pinned release.",
    )
    download.add_argument(
        "--repo",
        help="Hugging Face dataset repository. Defaults to the pinned repository.",
    )
    download.add_argument(
        "--manifest", help="Manifest path within the results repository."
    )
    download.add_argument("--anonymous", action="store_true")
    selection = download.add_mutually_exclusive_group()
    selection.add_argument("--models", nargs="+")
    selection.add_argument("--table", action="store_true")
    args = parser.parse_args(argv)
    if getattr(args, "model_module", None):
        importlib.import_module(args.model_module)
    if args.command == "manifest":
        from .manifest import create_manifest

        print(create_manifest(args.raw, args.output))
        return 0
    if args.command in ("build-release", "verify-release", "download"):
        try:
            if args.command == "build-release":
                from .release_build import build_release

                print(
                    build_release(
                        args.results,
                        args.coverage,
                        args.output,
                        args.plan,
                        args.published_reports,
                    )
                )
            elif args.command == "verify-release":
                from .release import verify_release

                release = verify_release(args.manifest)
                print(f"Verified release for {len(release['models'])} models")
            else:
                from tabbiomed.analysis.downloads import CONFIG, download_results

                source = json.loads((CONFIG / "results_source.json").read_text())
                if (
                    args.repo is not None
                    and args.repo != source["repo_id"]
                    and args.revision is None
                ):
                    download.error("--revision is required with a different --repo")
                source.setdefault("manifest", "downloads/manifest.json")
                overrides = dict(
                    repo_id=args.repo, revision=args.revision, manifest=args.manifest
                )
                source.update(
                    {
                        key: value
                        for key, value in overrides.items()
                        if value is not None
                    }
                )

                print(
                    download_results(
                        args.output,
                        source=source,
                        models=args.models,
                        table_only=args.table,
                        token=False if args.anonymous else None,
                    )
                )
        except (ValueError, OSError, KeyError, TypeError) as error:
            parser.exit(2, f"Results release failed: {error}\n")
        return 0
    from .consolidation import consolidate

    try:
        receipt = consolidate(
            args.manifest, args.output, args.log_dir, execute=args.execute
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"Consolidation failed: {error}\n")
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "evaluations": len(receipt["evaluations"]),
                "output": receipt["output"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

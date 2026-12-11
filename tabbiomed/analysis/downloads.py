from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_download
from tqdm.contrib.concurrent import thread_map

from .paths import CONFIG, DATA_CACHE, RESULTS
from tabbiomed.data.hub import hub_request
from tabbiomed.results.release import (
    REPORT_FILES,
    archive_path,
    install_model,
    install_reports,
    installed_files,
    read_release,
    verify_artifact,
)


def ensure_results(root=None, *, reports_only=False, models=None):
    env_results = os.environ.get("TBM_RESULTS")
    if root is None:
        target = Path(env_results).expanduser().resolve() if env_results else RESULTS
    else:
        target = Path(root).expanduser().resolve()
    if env_results or target != RESULTS:
        if not target.is_dir():
            raise FileNotFoundError(f"Local results directory does not exist: {target}")
        return target
    source = json.loads((CONFIG / "results_source.json").read_text())
    return download_results(
        target,
        source=source,
        reports_only=reports_only,
        models=models if source.get("manifest") else None,
        allow_unpublished_models=True,
    )


def download_results(
    root=None,
    *,
    source=None,
    models=None,
    table_only=False,
    reports_only=False,
    allow_unpublished_models=False,
    token=None,
):
    if root is None:
        env_results = os.environ.get("TBM_RESULTS")
        root = Path(env_results).expanduser().resolve() if env_results else RESULTS
    else:
        root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if source is None:
        source = json.loads((CONFIG / "results_source.json").read_text())
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    cache = DATA_CACHE / "results"
    cache.mkdir(parents=True, exist_ok=True)
    if source.get("manifest"):
        destination_key = hashlib.sha256(str(root).encode()).hexdigest()
        with FileLock(str(cache / f"{destination_key}.lock")):
            return download_release(
                root,
                cache / key,
                source,
                models=models,
                table_only=table_only,
                reports_only=reports_only,
                allow_unpublished_models=allow_unpublished_models,
                token=token,
            )
    if models or table_only:
        raise ValueError("Model and table selection require a results manifest")
    inventory = cache / f"{key}.json"
    with FileLock(str(inventory) + ".lock"):
        if not inventory.is_file():
            files = hub_request(HfApi().list_repo_files, **source, repo_type="dataset")
            for name in files:
                path = Path(name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid remote result path: {name}")
            temporary = inventory.with_suffix(".tmp")
            temporary.write_text(json.dumps(files) + "\n")
            os.replace(temporary, inventory)
        files = json.loads(inventory.read_text())
    destination_key = hashlib.sha256(str(root).encode()).hexdigest()
    with FileLock(str(cache / f"{destination_key}.lock")):
        missing = [name for name in files if not (root / name).is_file()]
        if missing:
            print(
                f"Downloading {len(missing)} missing result files to {root}", flush=True
            )

            def download(name):
                hub_request(
                    hf_hub_download,
                    **source,
                    repo_type="dataset",
                    local_dir=root,
                    filename=name,
                )
                if not (root / name).is_file():
                    raise FileNotFoundError(f"Result download incomplete: {name}")

            thread_map(download, missing, max_workers=2, desc="Results", unit="file")
    return root


def download_release(
    root,
    cache,
    source,
    *,
    models,
    table_only,
    reports_only,
    allow_unpublished_models,
    token,
):
    if not re.fullmatch(r"[0-9a-f]{40}", source["revision"]):
        raise ValueError("Use a pinned commit SHA to download a results release")
    manifest_path = archive_path(source["manifest"])
    cache.mkdir(parents=True, exist_ok=True)
    options = dict(
        repo_id=source["repo_id"],
        revision=source["revision"],
        repo_type="dataset",
        local_dir=cache,
        token=token,
    )

    with FileLock(str(cache / ".lock")):
        manifest = cache / manifest_path
        if not manifest.is_file():
            hub_request(hf_hub_download, filename=manifest_path.as_posix(), **options)
        release = read_release(manifest)

        def fetch(record):
            path = archive_path(record["path"])
            relative = manifest_path.parent / path
            try:
                return verify_artifact(manifest.parent, record)
            except (FileNotFoundError, ValueError):
                hub_request(
                    hf_hub_download,
                    filename=relative.as_posix(),
                    force_download=(cache / relative).exists(),
                    **options,
                )
                return verify_artifact(manifest.parent, record)

        if table_only:
            artifact = fetch(release["table"])
            target = root / artifact.name
            if target.is_symlink():
                raise ValueError(f"Existing results table is a symlink: {target}")
            if not target.exists():
                with TemporaryDirectory(dir=root) as staging:
                    temporary = Path(staging) / target.name
                    copyfile(artifact, temporary)
                    temporary.rename(target)
            verify_artifact(root, {**release["table"], "path": target.name})
            return target

        selected = release["models"] if models is None else models
        unknown = set(selected) - release["models"].keys()
        if unknown and not allow_unpublished_models:
            raise ValueError(
                f"Models are absent from this release: {', '.join(sorted(unknown))}"
            )

        root_hash = hashlib.sha256(str(root).encode()).hexdigest()
        installed = cache / "installed" / root_hash
        installed.mkdir(parents=True, exist_ok=True)

        def receipt_path(bundle):
            key = hashlib.sha256(bundle["sha256"].encode()).hexdigest()
            return installed / f"{key}.json"

        def is_installed(bundle, count):
            receipt = receipt_path(bundle)
            if receipt.is_file():
                try:
                    previous = json.loads(receipt.read_text())
                    if (
                        len(previous) == count
                        and installed_files(root, previous) == previous
                    ):
                        return True
                except (ValueError, OSError, TypeError):
                    pass
            return False

        def record_install(bundle, paths):
            receipt = receipt_path(bundle)
            files = installed_files(root, (path.as_posix() for path in paths))
            temporary = receipt.with_suffix(".tmp")
            temporary.write_text(json.dumps(files, separators=(",", ":")))
            temporary.replace(receipt)

        if reports_only and "reports" in release:
            bundle = release["reports"]
            roster = release["models"]
            count = len(REPORT_FILES) * sum(
                len(record["datasets"]) for record in roster.values()
            )
            if not is_installed(bundle, count) and not all(
                is_installed(record["archive"], record["file_count"])
                for record in roster.values()
            ):
                paths = install_reports(fetch(bundle), root, roster)
                record_install(bundle, paths)
            return root

        def install(model):
            record = release["models"][model]
            bundle = record["archive"]
            if not is_installed(bundle, record["file_count"]):
                paths = install_model(fetch(bundle), root, model, record)
                record_install(bundle, paths)

        selected = dict.fromkeys(model for model in selected if model not in unknown)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(install, selected))
    return root

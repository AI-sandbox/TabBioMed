"""Verify and install the portable artifacts in a pinned results release."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
from tempfile import TemporaryDirectory
from zipfile import ZipFile

DATA_SOURCE = Path(__file__).resolve().parents[1] / "configs/data_source.json"
REPORT_FILES = ("report.json", "timing.json")


def archive_path(name):
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or ":" in name
        or path.as_posix() != name
    ):
        raise ValueError(f"Invalid release path: {name}")
    return path


def file_record(path, root):
    with path.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(
        path=path.relative_to(root).as_posix(), size=path.stat().st_size, sha256=sha256
    )


def read_release(path):
    release = json.loads(Path(path).read_text())
    if release["schema_version"] != 1:
        raise ValueError("Unsupported results release schema")
    revision = json.loads(DATA_SOURCE.read_text())["revision"]
    if release["data_revision"] != revision:
        raise ValueError(
            f"Results release does not match the pinned dataset revision {revision}"
        )
    if not release["models"]:
        raise ValueError("Results release has no models")
    return release


def verify_artifact(root, record):
    path = root / archive_path(record["path"])
    if file_record(path, root) != record:
        raise ValueError(f"Result artifact size or checksum differs: {path}")
    return path


def archive_members(archive, model, record):
    names = set()
    datasets = set(record["datasets"])
    reports = set()
    timings = set()
    for member in archive.infolist():
        path = archive_path(member.filename)
        if (
            len(path.parts) < 3
            or path.parts[0] != model
            or path.parts[1] not in datasets
            or member.is_dir()
            or stat.S_ISLNK(member.external_attr >> 16)
            or path in names
        ):
            raise ValueError(f"Unexpected archive member: {member.filename}")
        names.add(path)
        if path.parts[2:] == ("report.json",):
            reports.add(path.parts[1])
        if path.parts[2:] == ("timing.json",):
            timings.add(path.parts[1])
    if reports != datasets or timings != datasets or len(names) != record["file_count"]:
        raise ValueError(f"Archive coverage differs for {model}")
    return sorted(names)


def report_paths(model, record):
    return [
        archive_path(f"{model}/{dataset}/{filename}")
        for dataset in record["datasets"]
        for filename in REPORT_FILES
    ]


def validate_reports(archive, models):
    expected = {
        p for model, record in models.items() for p in report_paths(model, record)
    }
    actual = set()
    for member in archive.infolist():
        path = archive_path(member.filename)
        if (
            path not in expected
            or path in actual
            or member.is_dir()
            or stat.S_ISLNK(member.external_attr >> 16)
        ):
            raise ValueError(f"Unexpected reports archive member: {member.filename}")
        actual.add(path)
    if actual != expected:
        raise ValueError("Reports archive coverage differs from the release roster")


def verify_release(manifest):
    from pyarrow.parquet import read_table

    manifest = Path(manifest)
    root = manifest.parent
    release = read_release(manifest)
    expected = {
        (model, dataset)
        for model, record in release["models"].items()
        for dataset in record["datasets"]
    }
    table = read_table(
        verify_artifact(root, release["table"]), columns=["model", "dataset"]
    )
    actual = list(zip(table["model"].to_pylist(), table["dataset"].to_pylist()))
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Results table coverage differs from the release roster")
    for model, record in release["models"].items():
        with ZipFile(verify_artifact(root, record["archive"])) as archive:
            archive_members(archive, model, record)
    if "reports" in release:
        with ZipFile(verify_artifact(root, release["reports"])) as reports:
            validate_reports(reports, release["models"])
            for model, record in release["models"].items():
                with ZipFile(root / archive_path(record["archive"]["path"])) as archive:
                    for path in report_paths(model, record):
                        name = path.as_posix()
                        if reports.read(name) != archive.read(name):
                            raise ValueError(
                                f"Reports archive and model ZIP differ: {name}"
                            )
    return release


def installed_files(root, names):
    files = {}
    for name in names:
        path = root / archive_path(name)
        attributes = path.lstat()
        if not stat.S_ISREG(attributes.st_mode):
            raise ValueError(f"Expected an installed result file: {path}")
        files[name] = [
            attributes.st_size,
            attributes.st_mtime_ns,
            attributes.st_ctime_ns,
        ]
    return files


def install_model(pathname, root, model, record):
    with ZipFile(pathname) as archive:
        return _install_members(
            archive, root, model, archive_members(archive, model, record)
        )


def install_reports(pathname, root, models):
    paths = []
    with ZipFile(pathname) as archive:
        validate_reports(archive, models)
        for model, record in models.items():
            paths.extend(
                _install_members(archive, root, model, report_paths(model, record))
            )
    return paths


def _install_members(archive, root, model, paths):
    destination = root / model
    if destination.is_symlink():
        raise ValueError(f"Existing result path is a symlink: {destination}")
    exists = destination.exists()
    missing = []
    if exists:
        for path in paths:
            dest = root / path
            if any(
                p.is_symlink() for p in [dest, *dest.parents] if p.is_relative_to(root)
            ):
                raise ValueError(f"Existing result path contains a symlink: {dest}")
            if dest.exists():
                with (
                    dest.open("rb") as local,
                    archive.open(path.as_posix()) as archived,
                ):
                    if (
                        hashlib.file_digest(local, "sha256").digest()
                        != hashlib.file_digest(archived, "sha256").digest()
                    ):
                        raise ValueError(
                            f"Existing result differs from release: {dest}"
                        )
            else:
                missing.append(path)
        if not missing:
            return paths
    else:
        missing = paths
    # Check existing files before writing anything. Unpack missing files in a staging directory.
    with TemporaryDirectory(dir=root) as staging:
        staged = Path(staging)
        archive.extractall(staged, members=[path.as_posix() for path in missing])
        if not exists:
            (staged / model).rename(destination)
            return paths
        for path in missing:
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            (staged / path).rename(dest)
    return paths

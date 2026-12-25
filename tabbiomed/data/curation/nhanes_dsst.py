"""Build NHANES 2011-2014 DSST regression from the predictors in Table S1.

Cobo-Arróniz et al. (2026), doi 10.64898/2026.12.09.26370043.
Use the raw number of correct matches and hold out the later survey cycle.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..catalog import dataset_info
from .paths import CONFIG_DIR

NAME = "NHANES_DSST"
SOURCE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
REGISTRY = json.loads((CONFIG_DIR / "nhanes_dsst.json").read_text())
MODULES = REGISTRY["predictors"]


def read_module(raw, year, suffix, module, columns):
    name = f"{module}_{suffix}.xpt"
    path = raw / name
    if path.exists():
        payload = path.read_bytes()
    else:
        url = f"{SOURCE}/{year}/DataFiles/{name}"
        with urllib.request.urlopen(url, timeout=90) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != REGISTRY["source_sha256"][name]:
        raise ValueError(f"NHANES source checksum mismatch for {name}")
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    table = pd.read_sas(io.BytesIO(payload), format="xport")
    if table["SEQN"].isna().any():
        raise ValueError(f"Missing respondent number in {name}")
    return table.set_index("SEQN", verify_integrity=True)[list(columns)]


def read_cycle(raw, year, suffix):
    demo = read_module(raw, year, suffix, "DEMO", MODULES["DEMO"])
    scores = read_module(raw, year, suffix, "CFQ", ["CFDDS"])
    frame = demo.loc[demo.RIDAGEYR >= 60].join(scores, validate="one_to_one")
    frame = frame.dropna(subset=["CFDDS"])
    for module, columns in MODULES.items():
        if module != "DEMO":
            values = read_module(raw, year, suffix, module, columns)
            frame = frame.join(values, how="left", validate="one_to_one")
    return frame


def build_table(raw):
    earlier = read_cycle(raw, 2011, "G")
    later = read_cycle(raw, 2013, "H")
    if (len(earlier), len(later)) != (1422, 1592):
        raise ValueError("Unexpected NHANES DSST cohort counts")
    frame = pd.concat([earlier, later], verify_integrity=True)
    # Some XPORT readers decode exact zeros as tiny positive values.
    frame = frame.mask(frame.abs() < 1e-60, 0)
    score = frame.pop("CFDDS")
    if not (score.between(0, 133) & score.eq(score.round())).all():
        raise ValueError("Invalid DSST score")
    frame.loc[frame.DMDEDUC2.isin([7, 9]), "DMDEDUC2"] = np.nan
    race = frame.pop("RIDRETH1")
    if not race.isin([1, 2, 3, 4, 5]).all():
        raise ValueError("Invalid NHANES race and ethnicity code")
    # Non-Hispanic White (3) is the reference category in Table S1.
    for position, code in enumerate((1, 2, 4, 5), start=2):
        frame.insert(position, f"RIDRETH1_{code}", race.eq(code).astype(int))
    train, val = train_test_split(
        np.arange(len(earlier)), test_size=0.2, random_state=42
    )
    splits = {
        "train": sorted(train.tolist()),
        "val": sorted(val.tolist()),
        "test": list(range(len(earlier), len(frame))),
    }
    return frame, score, splits


def ingest(raw, output):
    metadata = dataset_info(NAME)["metadata"]
    frame, score, splits = build_table(raw)
    directory = output / NAME
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "X.npy", frame.to_numpy(dtype=np.float64))
    np.save(directory / "y.npy", score.to_numpy(dtype=np.float64))
    np.save(directory / "split_indices.npy", splits)
    (directory / "feature_names.json").write_text(
        json.dumps(list(frame), indent=2) + "\n"
    )
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/NHANES"))
    parser.add_argument("--output", type=Path, default=Path("data/unified_format"))
    args = parser.parse_args()
    print(ingest(args.input, args.output))


if __name__ == "__main__":
    main()

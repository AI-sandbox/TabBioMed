"""Curate RNA-seq tasks from GEO. Raw inputs are downloaded from NCBI. Check that every input matches its SHA-256."""

from pathlib import Path
import argparse
import gzip
import hashlib
import json
import math
import tarfile
import urllib.request
import numpy as np
import pandas as pd
from tabbiomed.data.prepare import _generate_nested_cv_folds_split_indices

ANNOTATION = "annot/Human.GRCh38.p13.annot.tsv.gz"  # 19,416 protein-coding genes

MIN_LIBRARY = 100_000

# No library of the current tasks fails this filter. The lowest kept library is Crohn
# GSM2458892 (r 0.723).
MIN_MEDIAN_CORRELATION = 0.5


# Each rule returns (target, outer-fold stratum), or None outside the task.


# Strata S 44, I 17, R 10. One library per patient.
def lc50(record):
    um = float(record["characteristics"]["prednisolone lc50"])
    stratum = "S" if um < 0.1 else "R" if um >= 64 else "I"
    return math.log10(um), stratum


# Treat follow up days as time to graft loss or censoring. Exclude 98 recipients
# censored before five years. The 3 later losses are negative at five years.
# Strata (label|set) Discovery 35/6, V1 38/12, V2 37/9 (0/1).
def graft_loss(record):
    c = record["characteristics"]
    loss = {"1": True, "0": False}[c["death censored graft loss"]]
    days = float(c["follow up days"])
    horizon_days = 5 * 365.25
    if not loss and days < horizon_days:
        return None
    label = int(loss and days <= horizon_days)
    return label, f"{label}|{c['set']}"


TB_COHORTS = {
    "GSE107991": "London",
    "GSE107992": "SouthAfrica",
    "GSE107994": "Leicester",
}


# Drops 62 controls (12 from London, 50 from Leicester) and 23 LTBI progressors, which
# hold all Leicester follow-up visits, so every kept GSM is a baseline sample, one per
# patient. Strata (label|cohort) London 21/21, SouthAfrica 31/16, Leicester 49/53 (0/1).
def tb_active(record):
    c = record["characteristics"]
    if c["group"] in ("Control", "LTBI_Progressor"):
        return None
    label = {"Active_TB": 1, "LTBI": 0}[c["group"]]
    return label, f"{label}|{TB_COHORTS[record['series']]}"


# Crohn's disease patients only (drops 35 non-IBD controls), all free of complications
# (Montreal B1) for at least 90 days after diagnosis. 1 = stricturing or penetrating
# disease (B2/B3) within 3 years, 0 = still B1 after 3 years ("-"). Outer folds are
# stratified on the label only (183/27).
def crohn_complication(record):
    c = record["characteristics"]
    if c["diagnosis"] != "Crohn's disease":
        return None
    label = {"yes": 1, "-": 0}[c["progression to complication"]]
    return label, label


# Match the moderate-to-severe PROTECT cohort (Haberman et al., Fig. 4).
# Drops 20 controls, 53 5-ASA patients and one mild oral-steroid patient.
# Strata (label|route) CS-Oral 32/48, CS-IV 45/27 (0/1).
def uc_remission(record):
    c = record["characteristics"]
    if (
        c["diagnosis"] == "Control"
        or c["initial treatment"] == "5ASA"
        or int(c["pucai"]) < 35
    ):
        return None
    label = {"Yes": 1, "No": 0}[c["week 4 remission"]]
    return label, f"{label}|{c['initial treatment']}"


TASKS = {
    "b_all_prednisolone_lc50": dict(
        rule=lc50,
        task="regression",
        series=["GSE115525"],
        description="log10 ex vivo prednisolone LC50 (uM) of diagnostic B-lineage ALL samples (St. Jude Total XVI). Values outside the tested range keep the submitter's placeholders (0.0075 and 1006 uM). Outer folds are stratified on sensitive (<0.1), intermediate and resistant (>=64 uM).",
    ),
    "kidney_transplant_graft_loss": dict(
        rule=graft_loss,
        task="binary",
        series=["GSE112927"],
        values="GSE112927_RAW.tar",
        description="Death-censored kidney allograft loss within 5 years of transplantation from pretransplant whole-blood RNA-seq (GoCAR). Recipients censored before 5 years are excluded. Graft losses after 5 years count as negatives. Features are the submitters' log2 values, normalized and batch-corrected across all samples, because NCBI has no counts for this series. Outer folds are stratified on label and sample set.",
    ),
    "tb_active_vs_latent": dict(
        rule=tb_active,
        task="binary",
        series=["GSE107991", "GSE107992", "GSE107994"],
        source="GEO_GSE107995",
        description="Active tuberculosis versus latent TB infection from whole-blood RNA-seq of the London, South Africa and Leicester cohorts (Leicester baseline visits only). Outer folds are stratified on label and cohort.",
    ),
    "pediatric_crohn_complication": dict(
        rule=crohn_complication,
        task="binary",
        series=["GSE93624"],
        description="Progression to stricturing or penetrating disease (Montreal B2/B3) within 3 years of diagnosis in pediatric Crohn's disease, from ileal biopsy RNA-seq at diagnosis (RISK). All patients were complication-free (B1) for at least 90 days after diagnosis. Outer folds are stratified on the label.",
    ),
    "pediatric_uc_steroid_remission": dict(
        rule=uc_remission,
        task="binary",
        series=["GSE109142"],
        description="Week-4 remission of newly diagnosed moderate-to-severe pediatric ulcerative colitis (baseline PUCAI >= 35) treated with oral or intravenous corticosteroids, from pretreatment rectal biopsy RNA-seq (PROTECT). Outer folds are stratified on label and treatment route.",
    ),
}


FTP = "https://ftp.ncbi.nlm.nih.gov/geo"
# SHA-256 of every raw input, as served by NCBI on 2026-12-08 (GSE112927 and GSE93624
# on 2026-12-09).
SHA256 = {
    "Human.GRCh38.p13.annot.tsv.gz": "a0b6ff49b0851334c709edbd52ae9c80ae998d66d9a30185de364ffb4a59efea",
    "GSE115525_series_matrix.txt.gz": "aaf54abfd61c8b8169ad0106a026d9188663c040203f2d73feaed770341229db",
    "GSE115525_raw_counts_GRCh38.p13_NCBI.tsv.gz": "81410f4f36ef7960e9fc0e97688f7520aa450b25538871de7607339e42ec4820",
    "GSE112927_series_matrix.txt.gz": "4b3762fc3478cfd2c92eb80f42f867a2dfdd4139e56229dda3e76e3b151c41d8",
    "GSE112927_RAW.tar": "2ca2500cd97d7d1028bcb369734f6a447215c9789c1ff3138f313cf0d5792217",
    "GSE107991_series_matrix.txt.gz": "a1a5379b1d8472a8bb80e00795470d19094993df36eaa1b607883b8272bd2105",
    "GSE107991_raw_counts_GRCh38.p13_NCBI.tsv.gz": "ea6e75ac0ef088bbc2aea4cffe9e5e86d9e1a4c180f4702612796012e2e79aea",
    "GSE107992_series_matrix.txt.gz": "2239896224c96cc8f1c40ede63d97e12d95d69d10cc320ae57047e438fc6dc03",
    "GSE107992_raw_counts_GRCh38.p13_NCBI.tsv.gz": "a8e54e14507dc27d759f2e2a74166817b741d10a92b900c51aaced131525a8d2",
    "GSE107994_series_matrix.txt.gz": "4f89a0d64a10599096b4065be927d17c81f423f391b178af725fecf51da544cb",
    "GSE107994_raw_counts_GRCh38.p13_NCBI.tsv.gz": "783203b217cc7dc55739542184dea725c771287060c1b980cd1907c0e698455d",
    "GSE93624_series_matrix.txt.gz": "3538096cb0b741b028c3b5f4cb2f9e874ece18203557ab5db3af859af4be94c4",
    "GSE93624_raw_counts_GRCh38.p13_NCBI.tsv.gz": "b76448b74985b2d07e4a979f24779643b56741bbcdc703f88ded0b3be769604f",
    "GSE109142_series_matrix.txt.gz": "f4a54de3c90095a3ae59e91190fc2f1efe7cab337aac5e096504d40fba24702a",
    "GSE109142_raw_counts_GRCh38.p13_NCBI.tsv.gz": "5c45b213bdee248f203229fc5aa0db5d7d41bad5c60a8b78fd22f57693d671d8",
}


def source(raw_root, relative):
    """Path of a raw input whose SHA-256 matches. A missing input is downloaded from
    the NCBI FTP site and saved only if it matches."""
    path = Path(raw_root) / relative
    folder, name = relative.split("/")
    if path.exists():
        origin, data = path, path.read_bytes()
    else:
        # NCBI shelves series by accession with the last three digits as "nnn".
        shelf = "annot" if folder == "annot" else folder[:-3] + "nnn"
        if name.endswith("_series_matrix.txt.gz"):
            origin = f"{FTP}/series/{shelf}/{folder}/matrix/{name}"
        elif folder == "annot" or name.endswith("_NCBI.tsv.gz"):
            origin = f"{FTP}/rnaseq_counts/{shelf}/{name}"
        else:  # a submitter's supplementary file
            origin = f"{FTP}/series/{shelf}/{folder}/suppl/{name}"
        with urllib.request.urlopen(origin, timeout=300) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError(f"{origin} does not match its pinned SHA-256")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(name + ".part")
        partial.write_bytes(data)
        partial.replace(path)  # an interrupted write leaves only the .part file
    return path


def read_series_matrix(path):
    lines = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            name, *cells = line.rstrip("\r\n").split("\t")
            if name.startswith(("!Sample_", "!Series_geo_accession")):
                lines.setdefault(name, []).append([c.strip('"') for c in cells])
    series = lines["!Series_geo_accession"][0][0]
    records = {}
    for i, gsm in enumerate(lines["!Sample_geo_accession"][0]):
        # Empty characteristic cells: 16 in GSE109142 (UC) and 124 in GSE112927.
        cells = [c[i] for c in lines["!Sample_characteristics_ch1"] if c[i]]
        characteristics = dict(cell.split(": ", 1) for cell in cells)
        fields = {
            k.removeprefix("!Sample_"): v[0][i]
            for k, v in lines.items()
            if k.startswith("!Sample_")
        }
        records[gsm] = dict(
            gsm=gsm, series=series, characteristics=characteristics, fields=fields
        )
    return records


def submitter_values(path):
    """Values of a GEO RAW.tar with one gzipped (gene symbol, value) file per GSM, as
    genes x GSMs. All files list the same genes in the same order."""
    with tarfile.open(path) as tar:
        columns = {
            member.name.split("_")[0]: pd.read_csv(
                tar.extractfile(member), sep="\t", index_col=0, compression="gzip"
            ).iloc[:, 0]
            for member in tar.getmembers()
        }
    return pd.concat(columns, axis=1)


def kept_rows(counts):
    """Rows whose library has at least MIN_LIBRARY counts and a median correlation
    of at least MIN_MEDIAN_CORRELATION with the other such libraries."""
    library = counts.sum(axis=1)
    keep = library >= MIN_LIBRARY
    cpm = counts[keep] / library[keep, None] * 1e6
    # Genes with CPM >= 1 in at least half of the libraries, so shared zeros of
    # unexpressed genes do not inflate the correlations.
    expressed = 2 * np.count_nonzero(cpm >= 1, axis=0) >= keep.sum()
    correlation = np.corrcoef(np.log2(cpm[:, expressed] + 1))
    np.fill_diagonal(correlation, np.nan)
    keep[keep] = np.nanmedian(correlation, axis=1) >= MIN_MEDIAN_CORRELATION
    return np.flatnonzero(keep)


def curate(name, raw_root, output_root):
    spec, raw_root = TASKS[name], Path(raw_root)
    annotation = pd.read_csv(
        source(raw_root, ANNOTATION), sep="\t", usecols=["GeneID", "GeneType"]
    )
    genes = annotation.GeneID[annotation.GeneType == "protein-coding"]
    rows, blocks = [], []
    for accession in spec["series"]:
        matrix = f"{accession}/{accession}_series_matrix.txt.gz"
        records = read_series_matrix(source(raw_root, matrix))
        if "values" in spec:  # NCBI has no counts for GSE112927
            frame = submitter_values(source(raw_root, f"{accession}/{spec['values']}"))
        else:
            counts = f"{accession}/{accession}_raw_counts_GRCh38.p13_NCBI.tsv.gz"
            frame = pd.read_csv(source(raw_root, counts), sep="\t", index_col="GeneID")
        selected = [(gsm, spec["rule"](records[gsm])) for gsm in sorted(records)]
        # Drops GSMs the rule keeps but that have no counts: 2 in GSE115525 (LC50).
        selected = [(gsm, out) for gsm, out in selected if out and gsm in frame]
        gsms = [gsm for gsm, _ in selected]
        if "values" in spec:
            blocks.append(frame[gsms].to_numpy().T)
        else:  # astype raises on blank count cells instead of misreading them
            blocks.append(frame.loc[genes, gsms].astype(np.int64).to_numpy().T)
        rows += [out for _, out in selected]
    data = np.concatenate(blocks)
    if "values" in spec:  # already log2 and normalized, so no count-based QC
        keep, X = np.arange(len(data)), data
    else:
        keep = kept_rows(data)
        counts = data[keep]
        X = np.log2(counts / counts.sum(axis=1, keepdims=True) * 1e6 + 1)
    targets, strata = zip(*[rows[i] for i in keep])
    # Drops constant (all-zero) genes: 56 LC50, 16 TB, 242 Crohn and 126 UC.
    X = np.ascontiguousarray(X[:, ~np.all(X == X[:1], axis=0)])
    regression = spec["task"] == "regression"
    y = np.asarray(targets, dtype=np.float64 if regression else np.int64)
    # Stratum strings become class codes, so the repo's classification splitter
    # stratifies the outer folds on them (also for the LC50 regression).
    codes = np.unique(np.asarray(strata, dtype=str), return_inverse=True)[1]
    splits = _generate_nested_cv_folds_split_indices(
        n_samples=len(y), y=codes, task="classification"
    )
    metadata = dict(
        name=name,
        task=spec["task"],
        num_samples=len(y),
        num_features=X.shape[1],
        cat_idx=[],
        label="transcriptomics",
        source=spec.get("source", f"GEO_{spec['series'][0]}"),
        description=spec["description"],
        split_strategy="cv",
    )
    if not regression:
        metadata["num_classes"] = len(np.unique(y))
    target = Path(output_root) / name
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "X.npy", X)
    np.save(target / "y.npy", y)
    np.save(target / "split_indices.npy", splits, allow_pickle=True)
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"{name}: {X.shape[0]} samples, {X.shape[1]} features")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/GEO"))
    parser.add_argument("--output", type=Path, default=Path("data/unified_format"))
    args = parser.parse_args()
    for name in TASKS:
        curate(name, args.input, args.output)


if __name__ == "__main__":
    main()

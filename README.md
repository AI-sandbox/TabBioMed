<p align="center">
  <a href="https://huggingface.co/spaces/TabBioMed/leaderboard">
    <img src="docs/assets/logo_banner.png" width="830" alt="TabBioMed live leaderboard">
  </a>
</p>

<h1 align="center">TabBioMed: A Large-Scale Benchmark for<br>Biomedical Tabular Learning</h1>

<p align="center">A living benchmark for biomedical tabular learning.</p>

<p align="center"><strong>Published at NeurIPS 2026 Evaluations and Datasets Track</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.23779">📄 Read the paper on arXiv</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/spaces/TabBioMed/leaderboard">🏆 Live leaderboard</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/TabBioMed/TabBioMed">🤗 Datasets</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/TabBioMed/results">📊 Results</a>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/TabBioMed/leaderboard">
    <img src="docs/assets/biomedical-domain-scope.png" width="896"
         alt="Drug Discovery (13 tasks, 35 models). Clinical and Healthcare (22 tasks, 40 models). Genomics (14 tasks, 35 models). Metabolomics (10 tasks, 35 models). Proteomics (11 tasks, 35 models). Systems Biology (5 tasks, 40 models). Single-Cell (10 tasks, 35 models). Transcriptomics (14 tasks, 36 models).">
  </a>
</p>

TabBioMed compares tabular models across eight biomedical domains. It covers classification and regression, from clinical tables to high-dimensional omics data.

## Installation

To run evaluations, install the training dependencies from the repository root. For published results and rankings, use the [analysis installation](#analysis-and-plots).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[train]"
```

For a first evaluation, follow the [CPU quick check](#quick-check) to run LinearModel on Pima Diabetes.

Model-specific extras include the training dependencies. For example, `uv pip install -e ".[trees,neural]"` installs the boosted-tree and neural model extras.

| Group | Models |
|---|---|
| `train` | LinearModel, LassoModel, RidgeModel, ElasticNet, KNN, SVM, DecisionTree, RandomForest, MLP |
| `trees` | XGBoost, LightGBM, CatBoost |
| `neural` | RealMLP, TabM |
| `pfns` | TabPFNv2.5, RealTabPFNv2.5 |
| `tabomics` | TabOmicsv2.5x1, TabOmicsv2.5x8 |
| `tabpfn3` | TabPFN-3, in a separate environment |
| `tabpfn35` | TabPFN-3.5, in a separate environment |
| `tabpfn4` | TabPFN-4 and TabPFN-4-Thinking (**Hosted API** via Prior Labs, authenticated with `TABPFN_TOKEN`) |
| `tabicl`, `tabdpt`, `hyperfast`, `iltm` | TabICLv2, TabDPT, HyperFast, iLTM (one extra per model) |
| `kumo` | Kumo-Tabular-Small, Kumo-Tabular-Medium, and Kumo-Tabular (Large), in a separate GPU environment |
| `limix` | LimiX-2-1016 (Python 3.12 or newer, separate environment) |
| `seldon` | Seldon and Seldon-Mini, in a separate GPU environment |
| `firepfn` | FirePFN classification, in a separate Python 3.12 GPU environment |
| `lightpfn2` | LightPFN-2, in a separate GPU environment |
| `tabsil` | [TabSil-1.5](docs/models.md#tabsil-15), with a separate GPU worker environment |
| `thinkcat` | [Thinkcat-Small](docs/models.md#thinkcat-small) and Thinkcat-Small-Fast, in a separate GPU environment |
| `kernels` | NeoLsSVM |
| `causilo` | Causilo-1.5 and Causilo-1.5-Light, in a separate PyTorch 2.13 environment |
| `xrfm` | xRFM, requiring Linux and CUDA |
| `geneicl` | GeneICL |

TabPFN-Wide uses a different TabPFN version. Install it in its own environment.

```bash
uv venv --python 3.12 .venv-wide
uv pip install --python .venv-wide/bin/python -e ".[tabpfn-wide]"
```

## Data

Official benchmark evaluations use a pinned revision of the [TabBioMed dataset release](https://huggingface.co/datasets/TabBioMed/TabBioMed). Use `download` to fetch datasets and `verify` to check an existing copy against the release.

```text
tabbiomed data download [DATASET ...] [--data-root PATH]
tabbiomed data verify [DATASET ...] [--data-root PATH]
```

Omit the dataset names to download or verify the full benchmark. Run `tabbiomed data list` to see the names accepted by the CLI.

Datasets go in `data/processed` by default. If you set `--data-root PATH`, use the same path for downloading, verifying and running evaluations. The download and conversion cache lives in `~/.cache/tabbiomed` by default. Set `TBM_DATA_CACHE` to store it elsewhere.

The dataset guide also documents how the released tables were built from the original sources. See [reference curation](docs/datasets.md#reference-curation).

## Evaluation

Each run evaluates one model on a dataset's fixed split or all five stored outer folds. Default-only models skip hyperparameter tuning. For Tuned results, the runner uses validation scores to compare the default configuration with up to 100 sampled or recommended configurations. The [evaluation guide](docs/evaluation.md#validation-and-refitting) explains refits, failed trials and the 25, 50, 100 and 200 trial comparisons.

Hosted API models use the same evaluation splits and metrics. Their fit and
prediction times include requests to the hosted service. Use local models for
comparisons of compute on the benchmark machine. Run `tabbiomed models list`
to see each model's execution mode, or add `--execution api` or `--execution local`.

### Quick check

To check that TabBioMed is working, try a CPU baseline on Pima Diabetes. The first command downloads the dataset, and the second evaluates `LinearModel`.

```bash
tabbiomed data download pima_diabetes
tabbiomed run --dataset pima_diabetes --model LinearModel --output results/raw
```

Look for the metrics in `report.json`, along with the test predictions and a run manifest, in the new `run_<timestamp>/` directory under `results/raw/LinearModel/pima_diabetes/`.

### Slurm

Slurm gives each model and dataset pair 24 hours for the full evaluation, including all outer folds and final fits. TabBioMed enforces a separate time budget for hyperparameter optimization (HPO) in both local and Slurm runs. This budget includes validation of the default configuration and is capped at 6 hours for a fixed split or 2 hours per outer fold for cross-validation.

Use a partition available on your cluster. `jobs prepare` writes the job files, `jobs submit` previews the submission, and `--execute` submits the jobs.

```bash
tabbiomed jobs prepare --directory jobs/pima --datasets pima_diabetes --models LinearModel --partition long
tabbiomed jobs submit --directory jobs/pima
tabbiomed jobs submit --directory jobs/pima --execute
```

For models that require a separate environment, pass the model name with `--models` and that environment's Python executable with `--python` when preparing jobs. See the [Slurm guide](docs/evaluation.md#slurm) for GPU partitions and array settings.

Use `jobs prepare --execution local` to exclude API models from a plan, including
from an explicit `--models` list. Use `--execution api` to prepare a hosted-only
plan in an environment with the selected model dependencies.

## Consolidate your runs

To use your own runs as input for analysis, make a manifest, preview the consolidation and write the exports.

```bash
tabbiomed results manifest --raw results/raw --output results/runs.json
tabbiomed results consolidate --manifest results/runs.json --output results/consolidated
tabbiomed results consolidate --manifest results/runs.json --output results/consolidated --execute
```

The export includes metrics, timings, test predictions and labels, and HPO histories for tunable models. See the [consolidation guide](docs/evaluation.md#consolidation) for the file layout and how to select a run when you have multiple runs for the same pair.

## Analysis and plots

Browse the [public results table](https://huggingface.co/datasets/TabBioMed/results) or load it in Python with `pandas` and `pyarrow`.

```python
import pandas as pd

results = pd.read_parquet(
    "https://huggingface.co/datasets/TabBioMed/results/resolve/main/downloads/results.parquet"
)
print(results.head())
```

Use a fresh environment to download results and reproduce Elo and Improvability rankings without installing PyTorch. Run these commands from the repository root.

```bash
uv venv --python 3.12 .venv-analysis
source .venv-analysis/bin/activate
uv pip install -e ".[analysis]"
tabbiomed results download --table
tabbiomed analyze elo --output outputs/elo
tabbiomed analyze improvability
```

The table download is optional. Both ranking commands fetch compact reports from the pinned release. Improvability measures the percentage of error a configuration could remove by matching the best result on each outer split. Lower is better. The command writes a CSV, separate Default and Tuned bars, and Pareto plots for training, inference and total time. Add `--view selected` for one entry per model or `--local-only` to exclude API models before scoring.

Use `tabbiomed analyze pca --output outputs/pca` to generate the PCA comparison figures. Full paper reproduction reads saved PyTorch predictions.

```bash
uv pip install -e ".[analysis,train]"
tabbiomed analyze reproduce --profile paper --output outputs/paper
```

These commands download the pinned reference results to `data/results/<results revision>/` by default. To fetch just the results table or selected models, use `tabbiomed results download`. To analyze your own exports, pass `--results results/consolidated` or set `TBM_RESULTS`. See the [analysis guide](docs/analysis.md) for download options, plots and comparisons.

## Add a model

To benchmark your own model, implement and register it in an importable Python module. Pass `--model-module` when running evaluations, preparing jobs or consolidating results. The [model guide](docs/models.md) covers the interface, search spaces, supported tasks and GPU settings.

## Development

Install the analysis and training dependencies, then run the tests from the repository root.

```bash
uv pip install -e ".[analysis,train]"
python -m unittest discover -s tests -v
```

The suite uses small CPU models to test the local workflow, including model registration, evaluation and consolidation.

See [Contributing](CONTRIBUTING.md) to report a bug or suggest a change.

## Citation and license

If you use TabBioMed, please cite:

```bibtex
@inproceedings{tabbiomed2026,
  title     = {TabBioMed: A Large-Scale Benchmark for Biomedical Tabular Learning},
  author    = {Mateo-Bernad{\'o}, Pau and Polapragada, Saivenkata Nagavyjayanthi and Bonet, David and Arbiol Rakuljic, Pol and Mogas Pladevall, Laia and Comajoan Cara, Mar{\c{c}}al and Gonzalez-Ferrer, Jesus and Abante, Jordi and Mas Montserrat, Daniel and Haussler, David and Ioannidis, Alexander G.},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Evaluations and Datasets Track},
  year      = {2026}
}
```

If you use individual datasets, cite the original authors and follow the source licenses. The TabBioMed code uses the [Apache-2.0 license](LICENSE). Model checkpoints come with their own licenses.

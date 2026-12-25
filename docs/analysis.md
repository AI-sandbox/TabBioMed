# Analysis and reproduction

The optional analysis module computes leaderboards, statistical comparisons and the figures and tables used in the paper. It consumes consolidated `report.json`, `timing.json`, test predictions and labels, and `hpo/` trajectories. Install it in a fresh environment to work with published reports and rankings without PyTorch.

```bash
uv venv --python 3.12 .venv-analysis
source .venv-analysis/bin/activate
uv pip install -e ".[analysis]"
tabbiomed analyze --help
```

## Commands

```bash
tabbiomed analyze elo --results results/consolidated --output outputs/elo
tabbiomed analyze improvability
tabbiomed analyze cd --results results/consolidated --output outputs/cd
tabbiomed analyze pca --results results/consolidated --output outputs/pca
```

Calibration, binary metrics, and full paper reproduction read saved PyTorch predictions. Install both extras for these commands.

```bash
uv pip install -e ".[analysis,train]"
tabbiomed analyze reproduce --profile paper --results results/consolidated --output outputs/paper
```

Each command accepts `--help`. Individual entry points remain available, for example `python -m tabbiomed.analysis.figures.elo` and `python -m tabbiomed.analysis.tables.model_summary`. The reproduction command runs the generators in dependency order. Paths are resolved from the working directory, and installed commands work outside the source checkout.

## Inputs

By default, results download from the pinned `TabBioMed/results` Hugging Face release. The current release publishes a Parquet summary and one ZIP per model. TabBioMed verifies and unpacks the ZIPs into `data/results/<results revision>/`. The release manifest records the dataset revision, source results revision, coverage, and artifact checksums. Completed files are reused and rate-limited downloads resume. An explicit `--results` path or `TBM_RESULTS` selects a local consolidated collection. Its default plan adds registered models that have a results directory in that collection to the published model roster.

Elo, Improvability, Pareto, and other analyses of Main scores and timings use the compact
reports ZIP when the pinned release provides one. Analyses such as calibration
and HPO history fetch the model ZIPs they need into the same results directory,
where they can reuse the extracted reports.

`--plan` sets the dataset and model scope, and `--model-families` sets model families
and task eligibility across analysis commands. Default-only status comes from the
recorded HPO policy.

Dataset metadata, values and identities use the benchmark's shared data loader and pinned `TabBioMed/TabBioMed` release. Analyses such as metafeature extraction request the dataset values they need. Use `TBM_PROCESSED` for an existing processed NumPy directory or `TBM_PARQUET` for a downloaded Parquet snapshot. Set at most one of these variables. Scientific identity checks apply to either source. HF authentication uses `hf auth login` or `HF_TOKEN` when needed.

Outputs default to `outputs/`, configurable through `--output` or `TBM_OUTPUT`. `TBM_DATA_CACHE` controls the download and dataset-conversion cache. Matplotlib panels that specify Times New Roman require that font to reproduce the paper typography.

### Downloading selected results

For downloads alone, the base install (`uv pip install -e .`) is sufficient.
Fetch the Parquet results table for tabular analysis or unpack only the models
you need.

```bash
tabbiomed results download --table
tabbiomed results download --models FirePFN RandomForest
```

The command uses TabBioMed's pinned release and saves the output under
`data/results/<results revision>/` by default. Pass `--revision COMMIT_SHA` to
select another bundled release, or `--output PATH` to choose a directory.
The command verifies each artifact and caches it for repeat use. Model ZIPs
unpack to `<Model>/<Dataset>/` under the output directory. Any analysis that
recomputes rankings needs results for the full model roster in its analysis plan.

## Improvability

Run `tabbiomed analyze improvability` to reproduce the leaderboard's Default and Tuned comparison. The pinned release covers 100 datasets, 35 eligible models and 54 configurations. The command discovers registered models in the downloaded reports or local results. A model must support the task types and domains in the comparison. For example, GeneICL enters the Transcriptomics comparison when the plan contains only Transcriptomics datasets. The paper reproduction profile keeps its original roster and figures.

The command writes a ranked CSV and four figures in PNG and PDF under the Improvability output directory. Use `--output` to keep different comparisons in separate directories. The CSV includes both interval bounds, counts of imputed and timed datasets, median costs and a Pareto flag for each clock. The bar plot orders models by their better configuration. Hatching marks entries that needed RandomForest fallback on at least one dataset.

| Option | Effect |
| --- | --- |
| `--view paired` | Compare Default and Tuned in the same pool, with one entry for default-only models. This is the default. |
| `--view selected` | Use the recorded Tuned outcome when complete, otherwise Default, for each model and dataset. |
| `--local-only` | Remove API models before finding each split's best error. |
| `--classification` | Restrict the comparison to binary and multiclass tasks and include eligible classification-only models. |
| `--bootstrap` and `--seed` | Set the dataset resample count and random seed. Use `--bootstrap 0` to omit intervals. |

The calculation follows TabArena. Convert each outer-test score to error using 1 minus ROC AUC for binary classification, log loss for multiclass classification and MSE for single-output or multi-output regression. For each split, let `best` be the minimum error across the comparison pool. A competitor with error `e` receives `100 × (1 − best / e)` percent. A zero-error competitor receives 0%, including ties. Average the percentages within each dataset, then average the dataset means with equal weight. A fixed split counts as one fold. Lower is better.

If a configuration fails on any fold, substitute RandomForest Default scores and times for that entire dataset after applying the chosen view's selection policy. A configuration needs at least one observed dataset to enter the comparison. Missing reports are errors. The 95% intervals use the 2.5th and 97.5th percentiles of 100 bootstrap samples of the sorted datasets, with seed 0 and the same draws for every configuration. Single-dataset comparisons omit the interval.

Training and inference times are in seconds per 1,000 training and test rows, respectively. The analysis averages complete fold timings within each dataset and takes the median over datasets with measurements. Total time adds the two rates on each dataset before taking the median. The Pareto plots use a log time axis and place lower Improvability at the top, so faster and better configurations appear toward the upper left. Only positive median times appear on the log axis.

## Comparisons

The live plan covers 100 datasets. The paper profile retains the original 94 datasets and the 21-model all-task and 23-model classification comparisons. Its model scope, comparison groups, styles, table templates and entry-point mapping are packaged with the analysis module. Dataset identities come from the benchmark catalog.

Missing-result policies and Default fallback remain explicit in each analysis. The main Elo figure averages outer-CV metrics before comparisons and imputes missing entries with RF Default. Splitwise Elo and complete-case comparisons are available separately. Main analyses use Main evaluations. PCA compares `pca_500/` with Main, independently using Default when Tuned is unavailable. A100 substitution is limited to the dedicated A100 analysis. HPO analyses read the consolidated selections at 25, 50, 100 and 200 attempts.

Calculations live in `tabbiomed.analysis`, figure renderers in `analysis.figures`, table renderers in `analysis.tables`, and analyses producing related outputs in `analysis.studies`. These functions can also be used directly with new model results. Training metric computation remains in `tabbiomed.evaluator`.

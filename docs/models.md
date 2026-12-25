# Models

Models implement `BaseModel(params, args)` and return NumPy predictions through
`predict` and classification probabilities through `predict_proba`. Define
`get_default_params`, `needs_missing_value_imputation`, `needs_cat_encoding`, `needs_scaling`
and `supports_native_multioutput`. Override `uses_validation_during_fit` when
training uses validation for early stopping. All preprocessing is fitted on the
training partition by the benchmark or the model itself.

`get_base_params(args)` defines base wrapper settings shared by Default and HPO.
`get_default_params()` supplies the Default configuration's overrides, and
`required_parameters` declares required input keys. The runner resolves and records
the complete configuration before construction. Constructors use `params["name"]`
and reject missing or unrecognized keys. Declare additional optional keys in
`optional_parameters`. Wrappers forwarding native backend options can extend
`get_supported_parameters(args)`. For direct use, call
`Model(Model.resolve_parameters(parameters, args), args)`.

Register a model in an importable module:

```python
from tabbiomed.models import register_model
from my_models.example import ExampleModel

register_model(
    "ExampleModel",
    ExampleModel,
    search_space={"regularization": {"type": "float", "low": 0.001, "high": 1.0, "log": True}},
    tasks=("binary", "classification", "regression"),
    gpu=False,
)
```

Pass that module with `--model-module my_models.registration` when running or
preparing jobs. The same module must be importable on compute nodes. Set
`hpo_enabled=False` and omit `search_space` for a Default-only model. Set `gpu=True` for GPU job resources. Model names
and aliases are unique. The benchmark records the parameters and predictions
using the same output schema for built-in and registered models.
For a finite dataset-specific search, a `recommended_configs(dataset)` callback
can supply an ordered list of configurations to evaluate once each.

Set `requires_separate_env=True` when a model needs its own Python environment.
Select it explicitly with `--models` and pass that environment's interpreter
with `--python` when preparing Slurm jobs.

Set `execution="api"` when the wrapper sends fitting or prediction inputs to a
hosted service. Models that run on the benchmark machine use the default
`execution="local"`, including models that download checkpoints. Use
`tabbiomed models list --model-module my_models.registration` to inspect your
model alongside the built-ins, or `model_specs(execution="api")` from
`tabbiomed.models` to select hosted models in Python.

TabPFN and RealTabPFN download their explicitly selected v2.5 checkpoints from
`Prior-Labs/tabpfn_2_5`. TabPFN-Wide downloads its v0.3.0 author release and the
explicit v2 base checkpoint. Source revisions and weight identities are pinned in
`tabbiomed/configs/model_checkpoints.json`. Set `TABBIOMED_CHECKPOINTS` to choose a checkpoint
cache. Supply `custom_model_dir` to use an existing local checkpoint directory.
HyperFast uses its author-distributed checkpoint through the same cache. TabDPT,
TabICLv2 and iLTM use their libraries' checkpoint loaders.
Checkpoint access and licenses remain governed by the respective authors.

TabPFN-Wide requires a separate environment because its TabPFN dependency differs
from the TabPFNv2.5 and RealTabPFNv2.5 wrappers. Use its optional installation group
in that environment, then select its Python executable when preparing Slurm jobs.

### TabOmics v2.5

Install with `uv pip install -e ".[tabomics]"`. `TabOmicsv2.5x1` and
`TabOmicsv2.5x8` run frozen classification without HPO, with one and eight
ensemble members. The final fit uses the combined training and validation rows.
Above ten classes they use `tabpfn-extensions` error-correcting output codes,
which require `SCIPY_ARRAY_API=1` before Python starts. The checkpoint comes from
`lbotecur/tabomics-v2.5` at revision `5b80160242101a612158820852125b2fb95940ea`.

### Causilo 1.5

`Causilo-1.5` uses the default package configuration and `Causilo-1.5-Light` requests one estimator.
Both run without HPO, fit on the full official training and validation pool,
and score the held-out test rows. The Causilo runtime uses one estimator per
code row for classification with more than ten classes. Both entries pass the
stored feature arrays directly, including numeric category codes and missing
values. Multi-target regression fits one regressor per target.

Install the public Causilo 1.5.1 release in its own environment with
`uv pip install -e ".[causilo]"`. Its loader pins both checkpoints on Hugging Face
to revision `4ca2275bae85014a19422e8c18fcf8f24c5c14e1`. The classifier hash
matches the Nums AI evaluation. Their published regression file has a different
checksum from the file identified in their evaluation records.

The opt-in [`pca500` profile](pca.md) extends the three PCA models' registered search spaces with fixed external PCA settings. Main evaluations keep external PCA disabled.

### TabPFN-3

Install `uv pip install -e '.[tabpfn3]'` in a separate environment.
Select `--model TabPFN-3` for a run, or select `--models TabPFN-3` and the
environment's `--python` when preparing Slurm jobs.

The Default configuration runs with `tabpfn==8.4.0`, the pinned v3 classifier
and regressor checkpoints, model seed 0, and the native ensemble and
preprocessing defaults. It passes categorical feature indices to TabPFN,
disables the optional pretraining size checks, and predicts in batches of at
most 150,000 rows.

### TabPFN-3.5

Install `uv pip install -e '.[tabpfn35]'` in a separate environment.
Select `--model TabPFN-3.5` for a run, or `--models TabPFN-3.5` with that
environment's `--python` when preparing Slurm jobs. TabPFN-3.5 runs without HPO.
It uses the pinned v3.5 checkpoint, the library's ensemble and preprocessing
defaults, and the benchmark seed. The final fit uses the combined training and
validation rows. Multi-output regression fits one regressor per target.

### TabPFN-4 and TabPFN-4-Thinking (Hosted API)

Install `uv pip install -e '.[tabpfn4]'` and export your Prior Labs API key as
`TABPFN_TOKEN` in the shell that starts the run or submits the Slurm job.
Select `--model tabpfn4` for Default or `--model tabpfn4-thinking` for Thinking.
Use the same names with `--models` when preparing Slurm jobs. Reports and result
directories use `TabPFN-4` and `TabPFN-4-Thinking`, respectively.

The runner sends training features, training targets and test features to Prior
Labs. Fit and prediction times include the service requests and reflect hosted
wall-clock performance. Use local model timings to compare compute on the
benchmark machine. The runner uses the benchmark seed and the hosted
`v4_default` model with four estimators. Thinking enables extra compute during
fitting at the default `medium` effort and records the service's fit and prediction
timings for each target. The runner passes declared categorical column indices
and lets the service infer them when the list is empty. The wrapper allows
inputs beyond the model's pretraining range, subject to the API's hard limits.
Classification uses one set of probabilities for both labels and metrics.
Multi-output regression uses one regressor per target. Each scored split records
`hosted_package_versions` in its default result. Entries follow target order and
come from each estimator's last prediction response. A null entry means the API
omitted the version.
Select these models by name or with `--execution api`. Slurm schedules CPU jobs
for the client on every dataset.
Each fit uses the full feature set. If the client or service rejects a fit,
the raw evaluation report records the error. When the client rejects the number
of training columns, the consolidated report records `feature_limit_exceeded`
and preserves the submitted column count and the client's reported maximum.

### Kumo-Tabular

Run `uv pip install -e ".[kumo]"` in a dedicated environment to install NVIDIA's
`structured-data-models==0.3.0` from PyPI. Select `Kumo-Tabular-Small`,
`Kumo-Tabular-Medium`, or `Kumo-Tabular` (Large, also accepted as
`Kumo-Tabular-Large`). The three entries follow TabArena's Default settings with
8, 8, and 16 ensemble members, respectively. Each member uses up to 200,000
labeled rows from the combined training and validation partitions. Each run
scores the official test partition. TabBioMed supplies its categorical column
indices and Kumo fits the preprocessing recipe on the labeled context.

The classifier and regressor checkpoints for each size come from
`nvidia/Kumo-Tabular` at the v1.0.1 release commit `3c3e10bbdb590ace29e7026847f92db3c603096d`.
Set `HF_HOME` to share downloads between jobs. GPU inference uses float16
autocast and caches the fitted context in host memory. Regression reports the
mean of the predicted quantiles and fits a separate model for each target.

### GeneICL

Install GeneICL v1.1.0 with `uv pip install -e ".[geneicl]"`. Default is the
upstream Fast configuration: all genes, PCA whitening exponent `0.5`, and the joint
class readout (one-vs-rest above ten classes), averaging the plain and
gene-weighted input views. HPO evaluates each remaining combination of whitening
exponent (`0.25`, `0.5`, `0.75`), gene set (all genes, or the 5,000 highest-variance
genes when the dataset has more), and the class readouts eligible for its number
of classes, once each. It selects one configuration on validation rather than
blending configurations as upstream Normal mode does. The final fit uses the
combined training and validation rows as support. Classification and regression
use the frozen seed-0 checkpoints `C20RFbal_s0.pt` and `R20RFs20Yv_s0.pt` from
`BoevaLab/GeneICL` at commit `5b5558f5ba74b5fdcbb0be4a7b15e83f4714520f`.

### LimiX-2-1016

Install `uv pip install -e '.[limix]'` in a separate Python 3.12 environment.
This installs `ldm-limix==2.0.0`. The 94-dataset benchmark used upstream
revision `a917fa052eb637db98318b65712def280055ec34`.

LimiX runs the 32-member no-retrieval ensemble with the pinned
`stable-ai/LimiX-2-1016` checkpoint and no HPO. Above 10 training classes,
it uses output coding from `tabpfn-extensions`. When the training context
exceeds 10 million cells, it selects up to 500 features by F-score and
samples up to 30,000 rows within that budget.

### Seldon

Install `uv pip install -e '.[seldon]'` in a separate environment and select
`Seldon` or `Seldon-Mini`. Both use the task-specific defaults in
`neuralk-oss==0.4.0`. Accept the terms for `Neuralk-AI/seldon` and
`Neuralk-AI/seldon-mini` before downloading their weights. Seldon uses eight
ensemble members for classification and four for regression. Seldon-Mini uses
four for both. Each runs without HPO.

### LightPFN-2

LightPFN-2 runs the eight-member ensemble from `lightpfn==2.0.1` with the
benchmark seed, cached context, and the package's automatic context-row budget.
It receives all features and uses its native training-only screen of up to 500
features. TabBioMed supplies the categorical column mask. LightPFN handles
missing and infinite values and learns string categories during fit. It uses
its native classifier for binary and multiclass tasks, including its class
hierarchies above ten classes. Regression uses the predictive mean, with a
separate fitted regressor per target. Each Default fit uses the official
training and validation rows and scores the held-out test partition.

In a dedicated Python 3.12 environment, install the CUDA build of PyTorch
for the target nodes before installing the model extra. The RTX A5500 setup uses
PyTorch 2.13.0 with CUDA 12.9 and Triton 3.7.1.

```bash
uv pip install --torch-backend cu129 'torch==2.13.0+cu129'
uv pip install -e '.[lightpfn2]'
python -m tabbiomed.models.lightpfn2 prefetch
```

Prefetch downloads the classifier and regressor from `ueuegio/LightPFN` at
revision `9bada8372358f06ff6db9a4e283f59c6928929ba`. Set `HF_HOME` to a
shared location before prefetching. On a GPU node, run the synthetic warm-up
once per GPU architecture and Triton cache. Retain its JSON output with the
run logs for the setup time and versions. Use the same `HF_HOME` and
`TRITON_CACHE_DIR` for the warm-up and benchmark jobs.

```bash
export HF_HUB_OFFLINE=1
python -m tabbiomed.models.lightpfn2 warmup
tabbiomed run --model LightPFN-2 --dataset audiology --gpu
```

For Slurm, select `--models LightPFN-2` and pass the dedicated environment's
interpreter with `--python`. The runner measures fit and prediction after setup.

### FirePFN

FirePFN 0.0.4 runs binary and multiclass classification with the released
two-member BF16 ensemble and no HPO. The classifier receives all columns and
uses its native training-only feature screen (up to 200 features), context
sampling (up to 100,000 rows), and class tree above ten classes. Its DataFrame
encoder uses TabBioMed's categorical column declarations and fits on the
combined training and validation rows.

Install the extra in a dedicated Python 3.12 environment on Linux. Prefetch the
classifier checkpoint from `LUHAI/FirePFN` at revision
`30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6` before running offline.

```bash
uv pip install -e '.[firepfn]'
python -m tabbiomed.models.firepfn prefetch
```

On an RTX A5500, use PyTorch 2.9.1 with CUDA 12.8 and Triton 3.5.1.
Run the package's synthetic kernel warm-up on the benchmark GPU before timing. Use the same `HF_HOME`, `FIREPFN_KERNEL_CACHE` and `TRITON_CACHE_DIR`
for warm-up and evaluation.

```bash
export HF_HUB_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m tabbiomed.models.firepfn warmup
tabbiomed run --model FirePFN --dataset audiology --gpu
```

### TabSil 1.5

`TabSil-1.5` uses the eight-member Default ensemble from `tabsil==0.2.6`
with estimator seed 0 and no HPO. The final fit uses the combined training
and validation rows. The worker passes the declared categorical indices and
CPU allocation to TabSil. Multi-output regression fits one regressor per
target on the selected GPU. Classification probabilities follow the
benchmark's class order.

The classifier and regressor share the checkpoint from `aiden-jeon/tabsil-1-5`
at tag `v1.5` (commit `dc1cdfafecbb6e0483309c3e7cf05f4b39777778`).
It was pretrained exclusively on synthetic tables from a structural causal
model prior. The code and weights use the Apache 2.0 license.
[Release](https://github.com/Aiden-Jeon/tabsil/tree/v0.2.6) ·
[Model card](https://huggingface.co/aiden-jeon/tabsil-1-5/blob/v1.5/README.md)

Install the harness extra in the benchmark environment. Install TabSil and a
CUDA-enabled PyTorch in a separate Python 3.12 environment. This preserves
scikit-learn 1.6.1 for benchmark preprocessing and scoring, and uses 1.7.2
for the estimator. In the activated benchmark environment, run

```bash
uv pip install -e '.[tabsil]'
uv venv --python 3.12 .venv-tabsil
export TABBIOMED_TABSIL_PYTHON="$PWD/.venv-tabsil/bin/python"
uv pip install --python "$TABBIOMED_TABSIL_PYTHON" --torch-backend cu130 \
    'torch==2.11.0' 'tabsil==0.2.6' 'scikit-learn==1.7.2' \
    'numpy==2.3.3' 'pandas==2.3.3' 'scipy==1.16.0' 'huggingface-hub==0.36.0'
```

Run with one visible GPU. The 92-dataset evaluation used TabSil 0.2.6
on an H100 80 GB with ten CPU threads. Set `HF_HOME` to a shared cache and
prefetch the weights before timing. The fit timer includes worker startup
and input transfer. The prediction timer includes input and output transfer.

```bash
.venv-tabsil/bin/hf download aiden-jeon/tabsil-1-5 config.json model.safetensors --revision v1.5
tabbiomed run --model TabSil-1.5 --dataset pima_diabetes --gpu
```

### RefineICL-2

`RefineICL-2` runs the frozen native model (`thinking=False`) from
`refineicl==2.0.0rc3` (commit `4794be330fa7b2c8b76c6100ffdc87688f8af3f2`) with
its default eight-member ensemble, cached context (`cache_context=True`), and
the benchmark seed, without HPO. The final fit uses the combined training and
validation rows and scores the held-out test split. Classification uses the
package's native error-correcting output codes above ten classes. Regression
averages the 999 predicted quantiles and fits one independent regressor per
target for multi-output tasks. The Thinking system (`thinking=True`) is
currently paused while its unified upstream interface is finalized.

TabBioMed passes missing values directly and converts columns listed in
`cat_idx` into training-fitted `pandas.Categorical` columns (treating unseen
query categories as missing) while restoring numeric dtypes for non-categorical
columns.

The classification and regression checkpoints come from
`inclusionAI/LingSante-Pulse-RefineICL-2` at revision
`f91ddf9cb99fe7d91e38b8eee359952ea00b6342` and are verified against the SHA-256
digests in `tabbiomed/configs/model_checkpoints.json`. Set
`TABBIOMED_CHECKPOINTS` to share downloads across runs, or supply
`custom_model_dir` to use a local copy. The RefineICL-2 runtime and weights are
distributed under the MIT + NO CLAUDE License (`MITNC-1.0`); the TabBioMed
wrapper is licensed under Apache-2.0.
[Model card](https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2)

Because `refineicl==2.0.0rc3` requires newer versions of `numpy`, `scipy`,
`scikit-learn`, `pyarrow`, `huggingface-hub`, and `torch` than the benchmark
harness, install it in a separate Python 3.12 worker environment and point
`TABBIOMED_REFINEICL_PYTHON` to that interpreter:

```bash
uv pip install -e '.[refineicl2]'
uv venv --python 3.12 .venv-refineicl2
export TABBIOMED_REFINEICL_PYTHON="$PWD/.venv-refineicl2/bin/python"
export GIT_LFS_SKIP_SMUDGE=1
uv pip install --python "$TABBIOMED_REFINEICL_PYTHON" --torch-backend cu129 \
    'torch>=2.10,<2.13' 'huggingface-hub==1.14.0' 'numpy==2.4.4' \
    'pandas==2.3.3' 'pyarrow==23.0.1' 'safetensors==0.7.0' \
    'scikit-learn==1.8.0' 'scipy==1.17.1' 'threadpoolctl==3.6.0' \
    'typing-extensions==4.15.0' \
    'refineicl @ git+https://huggingface.co/inclusionAI/LingSante-Pulse-RefineICL-2@4794be330fa7b2c8b76c6100ffdc87688f8af3f2'
tabbiomed run --model RefineICL-2 --dataset pima_diabetes --gpu
```

The fit timer includes worker startup and input transfer; the prediction timer
includes input and output transfer.

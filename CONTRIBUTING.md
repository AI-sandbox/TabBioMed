# Contributing to TabBioMed

Open a [GitHub issue](https://github.com/AI-sandbox/TabBioMed/issues) to report a bug or suggest a change.

## Report a bug

Include the TabBioMed version or commit, the command you ran, and what you expected to happen. Share the error message or relevant log excerpt and the smallest set of steps that reproduces the problem. If it affects an evaluation, include the model and dataset names.

## Suggest a change

Describe what you were trying to do, where you got stuck, and what you’d like to change. A short example helps us understand the request.

## Suggest a dataset

Open a GitHub issue with a link to the original dataset and include its license. Briefly describe the biological context and prediction task, and indicate which of TabBioMed’s biomedical domains (or new domain) the dataset fits. Mention any existing splits to preserve or groups that should stay together.

If you’re preparing curation code, see [Adding datasets](docs/datasets.md#adding-datasets) for what to include.
Use the [dataset release checklist](#adding-a-dataset) before publishing the dataset to the benchmark.

## Suggest a model

Open a GitHub issue with a link to the model’s paper or implementation. Include the model version, the prediction tasks it supports, and any hardware requirements.

If you’re adding an implementation, see the [model guide](docs/models.md) for how to register the model and run it with `--model-module`. Include the command you used to test it on a benchmark dataset.
Use the [model release checklist](#adding-a-model) before publishing its results.

## Publishing benchmark changes

A code or curation PR can merge before benchmarking finishes. Record the intended benchmark scope and the outstanding work in that PR or a linked issue, and use the relevant checklist when publishing.

### Adding a model

- [ ] Record the stable model ID, package and checkpoint versions, supported tasks, defaults and HPO policy, hardware and timing protocol, and known pretraining overlap.
- [ ] Run on the pinned dataset revision and verify coverage. Count completed, failed, and pending runs against the eligible tasks. Record unsupported tasks separately and resolve pending runs before publishing the model's rankings.
- [ ] Consolidate and publish the model's reports, timings, test predictions and labels, and any HPO histories. Keep the published dataset revision unchanged.
- [ ] Add the model profile and paper or implementation reference to the leaderboard. Refit Elo and recompute Improvability in both model pools for every eligible scope, regenerate the timing data, and check that the leaderboard shows the expected coverage. A new best result on a split can change other models' Improvability.

### Adding a dataset

- [ ] Record the stable dataset ID, source revision and license, target and metric, task type and domain, split protocol and hashes, missingness, shared observation groups, and known pretraining overlap.
- [ ] Pin a new dataset revision and retain the previous revision for reproduction. Reuse prior evaluations on the datasets whose inputs, splits, and evaluation protocol still match.
- [ ] Run the new dataset for every eligible model. Keep it out of the default rankings until each eligible model has a completed evaluation or a documented benchmark failure. Record unsupported tasks separately.
- [ ] Consolidate and publish the new results. Rebuild Elo, Improvability and timings in both model pools, and verify that the dataset appears in the atlas and the correct task, domain, and missingness filters.

### Before publishing either change

- [ ] Verify the datasets with `tabbiomed data verify`. Preview the consolidation with `tabbiomed results consolidate --manifest MANIFEST --output RESULTS`, then review the outcomes before running it with `--execute`.
- [ ] Verify that the dataset revision, expected model and dataset coverage, and results pin agree with the release inputs. Preserve the earlier pinned release.
- [ ] Once the results table and per-model ZIPs are available, regenerate the table and affected ZIPs from the same consolidated results. Publish a machine-generated manifest with the dataset revision, expected model and dataset coverage, and each artifact's path, byte size, and SHA-256 checksum alongside the artifacts in `TabBioMed/results`. Have the publisher verify coverage and checksums before advancing the results pin.
- [ ] Test a fresh download from the pinned results revision and verify that the published leaderboard uses the same release. If default domain counts changed, refresh the TabBioMed README domain cards and alt text.

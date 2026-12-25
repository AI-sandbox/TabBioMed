"""Lazy model registration and benchmark search spaces."""

from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import re


TASKS = ("binary", "classification", "regression", "multiregression")
MODEL_EXECUTIONS = ("local", "api")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    implementation: object
    search_space: object
    tasks: tuple[str, ...]
    hpo_enabled: bool
    gpu: bool
    requires_separate_env: bool = False
    recommended_configs: object = None
    execution: str = "local"


_registry = {}
_aliases = {}
all_models = []
NO_HPO_MODELS = set()


def _key(name):
    return str(name).lower().replace("-", "").replace("_", "").replace(".", "")


def register_model(
    name,
    model_class,
    *,
    search_space=None,
    aliases=(),
    tasks=TASKS,
    hpo_enabled=True,
    gpu=False,
    requires_separate_env=False,
    recommended_configs=None,
    execution="local",
):
    """Register a BaseModel subclass or a ``module:Class`` import path."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", name):
        raise ValueError("Model names must be safe directory names")
    names = {name, *aliases}
    if name in _registry or any(_key(alias) in _aliases for alias in names):
        raise ValueError(f"Model or alias is already registered: {name}")
    if not tasks or not set(tasks) <= set(TASKS):
        raise ValueError(f"Unsupported model tasks: {tasks}")
    if execution not in MODEL_EXECUTIONS:
        raise ValueError(f"Unsupported model execution: {execution!r}")
    if hpo_enabled and search_space is None:
        raise ValueError("Tunable models require a search space")
    if recommended_configs is not None and (
        not hpo_enabled or not callable(recommended_configs)
    ):
        raise ValueError(
            "Recommended configurations require an HPO-enabled model and a callable"
        )
    if not isinstance(model_class, (type, str)):
        raise TypeError("Expected a model class or module:Class import path")
    if isinstance(model_class, str) and ":" not in model_class:
        raise ValueError("Model import paths must use module:Class")
    _registry[name] = ModelSpec(
        name, model_class, deepcopy(search_space), tuple(tasks), hpo_enabled,
        gpu=bool(gpu), requires_separate_env=bool(requires_separate_env),
        recommended_configs=recommended_configs, execution=execution,
    )
    _aliases.update({_key(alias): name for alias in names})
    all_models.append(name)
    if not hpo_enabled:
        NO_HPO_MODELS.add(name)


def model_name_map(name):
    try:
        return _aliases[_key(name)]
    except KeyError:
        raise ValueError(
            f"Unknown model {name!r}. Available models: {', '.join(all_models)}"
        ) from None


def get_model_spec(name):
    return _registry[model_name_map(name)]


def model_specs(names=None, *, execution=None):
    """List registered model specs, optionally filtered by execution mode."""
    if execution is not None and execution not in MODEL_EXECUTIONS:
        raise ValueError(f"Unsupported model execution: {execution!r}")
    specs = map(get_model_spec, all_models if names is None else names)
    return tuple(
        spec for spec in specs if execution is None or spec.execution == execution
    )


def str2model(name):
    implementation = get_model_spec(name).implementation
    if isinstance(implementation, str):
        module, attribute = implementation.split(":", 1)
        implementation = getattr(import_module(module), attribute)
    from .base_model import BaseModel

    if not issubclass(implementation, BaseModel):
        raise TypeError(f"{name} must inherit BaseModel")
    return implementation


def get_search_space(name):
    space = get_model_spec(name).search_space
    if space is None:
        return {}
    if isinstance(space, (str, Path)):
        import yaml

        space = yaml.safe_load(Path(space).read_text())
    if not isinstance(space, dict):
        raise TypeError(f"Expected a parameter mapping for {name}")
    return deepcopy(space)


def get_recommended_model_configs(name, dataset=None):
    spec = get_model_spec(name)
    if spec.recommended_configs is not None and dataset is not None:
        return deepcopy(spec.recommended_configs(dataset))
    if spec.name != "iLTM":
        return None
    from iltm.hyperparameter_search_space import get_hyperparameter_configs

    configurations = get_hyperparameter_configs()
    if len(configurations) != 25:
        raise ValueError(
            f"Expected 25 iLTM configurations, found {len(configurations)}"
        )
    return deepcopy(configurations)


_BUILTINS = [
    ("LinearModel", "linear", "LinearModel", "linearmodel", ("lm",)),
    ("LassoModel", "lasso", "LassoModel", "lassomodel", ("lasso",)),
    ("RidgeModel", "ridge", "RidgeModel", "ridgemodel", ("ridge",)),
    ("ElasticNet", "elasticnet", "ElasticNet", "elasticnet", ("elastic",)),
    ("KNN", "knn", "KNN", "knn", ()),
    ("DecisionTree", "decision_tree", "DecisionTree", "decisiontree", ("dt",)),
    ("RandomForest", "random_forest", "RandomForest", "randomforest", ("rf",)),
    ("XGBoost", "xgboost", "XGBoost", "xgboost", ("xgb",)),
    ("CatBoost", "catboost", "CatBoost", "catboost", ()),
    ("LightGBM", "lightgbm", "LightGBM", "lightgbm", ("lgbm",)),
    ("MLP", "mlp", "MLP", "mlp", ()),
    ("SVM", "svm", "SVM", "svm", ("supportvector",)),
    ("NeoLsSVM", "neo_ls_svm", "NeoLsSVM", "neolssvm", ()),
    ("xRFM", "xrfm", "xRFM", "xrfm", ()),
    ("RealMLP", "realmlp", "RealMLP", "realmlp", ()),
    ("TabPFNv2.5", "tabpfn_v2_5", "TabPFN", "tabpfnv2.5", ("tabpfn", "tabpfn25")),
    ("TabPFN-Wide", "tabpfn_wide", "TabPFNWide", "tabpfnwide", ()),
    (
        "RealTabPFNv2.5",
        "realtabpfn",
        "RealTabPFN",
        "realtabpfnv2.5",
        ("realtabpfn", "realtabpfn25"),
    ),
    ("TabICLv2", "tabicl", "TabICL", "tabiclv2", ("tabicl",)),
    ("TabDPT", "tabdpt", "TabDPT", "tabdpt", ()),
    ("TabM", "tabm", "TabM", "tabm", ()),
    ("HyperFast", "hyperfast", "HyperFast", "hyperfast", ()),
    ("iLTM", "iltm", "iLTM", None, ()),
    ("Causilo-1.5", "causilo", "Causilo", None, ("causilo",)),
    ("Causilo-1.5-Light", "causilo", "CausiloLight", None, ("causilo-light",)),
]
_CONFIG = Path(__file__).resolve().parents[1] / "configs/model_search_space"
for _name, _module, _class, _config, _names in _BUILTINS:
    register_model(
        _name,
        f"tabbiomed.models.model_definitions.{_module}:{_class}",
        search_space=_CONFIG / f"{_config}.yaml" if _config is not None else {},
        aliases=_names,
        requires_separate_env=_name in {"TabPFN-Wide", "Causilo-1.5", "Causilo-1.5-Light"},
        tasks=TASKS[:2] if _name in ("HyperFast", "TabPFN-Wide") else TASKS,
        hpo_enabled=_name not in (
            "LinearModel", "NeoLsSVM", "Causilo-1.5", "Causilo-1.5-Light"
        ),
        gpu=_name
        not in {
            "DecisionTree",
            "RandomForest",
            "LinearModel",
            "LassoModel",
            "RidgeModel",
            "ElasticNet",
            "KNN",
            "SVM",
            "NeoLsSVM",
        },
    )
for _name, _class in (
    ("TabOmicsv2.5x1", "TabOmicsV25X1"),
    ("TabOmicsv2.5x8", "TabOmicsV25X8"),
):
    register_model(
        _name, f"tabbiomed.models.model_definitions.tabomics:{_class}",
        tasks=TASKS[:2], gpu=True, hpo_enabled=False,
    )

register_model(
    "FirePFN",
    "tabbiomed.models.firepfn:FirePFN",
    tasks=TASKS[:2],
    hpo_enabled=False,
    gpu=True,
    requires_separate_env=True,
)

register_model(
    "TabSil-1.5",
    "tabbiomed.models.tabsil:TabSil",
    aliases=("tabsil",),
    hpo_enabled=False,
    gpu=True,
    requires_separate_env=True,
)

for _name, _class, _names in (
    ("Thinkcat-Small", "ThinkcatSmall", ("thinkcat", "thinkcat-small")),
    ("Thinkcat-Small-Fast", "ThinkcatSmallFast", ("thinkcat-fast", "thinkcat-small-fast")),
):
    register_model(
        _name,
        f"tabbiomed.models.model_definitions.thinkcat:{_class}",
        aliases=_names,
        hpo_enabled=False,
        gpu=True,
        requires_separate_env=True,
    )

register_model(
    "LightPFN-2",
    "tabbiomed.models.lightpfn2:LightPFN2",
    hpo_enabled=False,
    gpu=True,
    requires_separate_env=True,
)

register_model(
    "TabPFN-3",
    "tabbiomed.models.tabpfn3:TabPFN3",
    aliases=("tabpfn3",),
    hpo_enabled=False,
    gpu=True,
    requires_separate_env=True,
)
register_model(
    "TabPFN-3.5",
    "tabbiomed.models.tabpfn35:TabPFN35",
    aliases=("tabpfn35",),
    hpo_enabled=False,
    gpu=True,
    requires_separate_env=True,
)
register_model(
    "TabPFN-4",
    "tabbiomed.models.tabpfn4:TabPFN4",
    aliases=("tabpfn4",),
    hpo_enabled=False,
    gpu=False,
    requires_separate_env=True,
    execution="api",
)
register_model(
    "TabPFN-4-Thinking",
    "tabbiomed.models.tabpfn4:TabPFN4Thinking",
    aliases=("tabpfn4-thinking",),
    hpo_enabled=False,
    gpu=False,
    requires_separate_env=True,
    execution="api",
)

for _name, _class, _names in (
    ("Kumo-Tabular", "KumoTabular", ("Kumo-Tabular-Large",)),
    ("Kumo-Tabular-Medium", "KumoTabularMedium", ()),
    ("Kumo-Tabular-Small", "KumoTabularSmall", ()),
):
    register_model(
        _name, f"tabbiomed.models.model_definitions.kumo_tabular:{_class}",
        aliases=_names, gpu=True, hpo_enabled=False, requires_separate_env=True,
    )


def _geneicl_validation_configs(dataset):
    from tabbiomed.models.model_definitions.geneicl import validation_configs

    return validation_configs(dataset)


register_model(
    "GeneICL",
    "tabbiomed.models.model_definitions.geneicl:GeneICL",
    search_space=_CONFIG / "geneicl.yaml",
    recommended_configs=_geneicl_validation_configs,
    gpu=True,
    hpo_enabled=True,
)

register_model(
    "LimiX-2-1016",
    "tabbiomed.models.model_definitions.limix:LimiX2",
    aliases=("limix",),
    hpo_enabled=False,
    gpu=True,
    requires_separate_env=True,
)

for _name, _class in (("Seldon", "Seldon"), ("Seldon-Mini", "SeldonMini")):
    register_model(
        _name, f"tabbiomed.models.model_definitions.seldon:{_class}",
        gpu=True, hpo_enabled=False, requires_separate_env=True,
    )

BENCHMARK_MODELS = tuple(all_models)

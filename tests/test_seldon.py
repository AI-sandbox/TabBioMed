from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from tabbiomed.models import get_model_spec, str2model


@pytest.mark.parametrize("name", ["Seldon", "Seldon-Mini"])
@pytest.mark.parametrize("task", ["binary", "classification", "regression"])
def test_seldon_default(name, task):
    cls = str2model(name)
    spec = get_model_spec(name)
    assert spec.gpu and spec.requires_separate_env and not spec.hpo_enabled
    backend = Mock()
    regression = task == "regression"
    loader = (backend.SeldonRegressor if regression else backend.SeldonClassifier).from_pretrained
    est = loader.return_value
    num_classes = 3 if task == "classification" else 2
    args = SimpleNamespace(objective=task, num_classes=num_classes, cat_idx=[1],
                           seed=37, use_gpu=True, gpu_ids=[0])
    model = cls(cls.resolve_parameters(cls.get_default_params(), args), args)
    X = np.array([[float("nan"), "a"], [1.5, "b"]], dtype=object)
    labels = np.array([0, num_classes - 1])
    with patch.dict("sys.modules", {"neuralk_oss": backend}):
        model.fit(X, labels[:, None])
        train, y = est.fit.call_args.args
        assert train["x0"].dtype.kind == "f"
        assert isinstance(train["x1"].dtype, pd.CategoricalDtype)
        np.testing.assert_array_equal(y, labels)
        if regression:
            est.predict.return_value = np.array([2.0])
            np.testing.assert_array_equal(model.predict(X[1:]), [2.0])
        else:
            est.classes_ = labels
            est.predict_proba.return_value = np.array([[0.3, 0.7]])
            np.testing.assert_array_equal(model.predict(X[1:]), [num_classes - 1])
            if num_classes == 3:
                np.testing.assert_array_equal(model.prediction_probabilities, [[0.3, 0.0, 0.7]])
    loader.assert_called_once_with(name.lower(), revision=cls.revision, device="cuda:0", random_state=37)


def test_seldon_multioutput_uses_independent_regressors():
    args = SimpleNamespace(objective="multiregression", num_outputs=2, num_cpus=1, cat_idx=[],
                           seed=29, use_gpu=False, gpu_ids=[])
    cls = str2model("Seldon")
    model = cls(cls.resolve_parameters({}, args), args)
    X = np.ones((3, 2))
    y = np.arange(6).reshape(3, 2)
    backend = Mock()
    estimators = [Mock(), Mock()]
    for i, est in enumerate(estimators):
        est.predict.return_value = y[:, i]
    backend.SeldonRegressor.from_pretrained.side_effect = estimators
    with patch.dict("sys.modules", {"neuralk_oss": backend}):
        model.fit_multioutput(X, y)
        np.testing.assert_array_equal(model.predict(X), y)
    for i, est in enumerate(estimators):
        np.testing.assert_array_equal(est.fit.call_args.args[1], y[:, i])

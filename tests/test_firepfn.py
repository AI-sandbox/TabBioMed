import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from tabbiomed.models import get_model_spec, str2model


class FirePFNTests(unittest.TestCase):
    def test_registration_and_mixed_schema(self):
        spec = get_model_spec("firepfn")
        self.assertEqual(spec.tasks, ("binary", "classification"))
        self.assertTrue(spec.requires_separate_env and spec.gpu)
        self.assertFalse(spec.hpo_enabled)
        args = SimpleNamespace(
            objective="classification", use_gpu=True, gpu_ids=[1], seed=17,
            cat_idx=[1], num_classes=4,
        )
        cls = str2model("FirePFN")
        model = cls(cls.resolve_parameters(cls.get_default_params(), args), args)
        features = np.array([[np.inf, 17], [1.25, 23], [2, None]], dtype=object)
        labels = np.array([0, 2, 3])
        backend, encoding = Mock(), Mock()
        wrapper = encoding.make_dataframe_classifier.return_value.fit.return_value
        # Simulate a context sample that drops the middle of three training labels.
        ordinal = wrapper.estimator_
        ordinal.label_encoder_ = LabelEncoder().fit(labels)
        ordinal.estimator_.classes_ = np.array([0, 2])
        wrapper.predict_proba.return_value = np.array([[0.25, 0.75]])
        with patch.dict("sys.modules", {"firepfn": backend, "firepfn.encoding": encoding}), patch(
            "tabbiomed.models.firepfn.checkpoint", return_value="pinned.ckpt"
        ):
            model.fit(features, labels)
            np.testing.assert_array_equal(model.predict(np.array([[0.5, 99]])), [3])
        backend.FirePFNClassifier.assert_called_once_with(
            model_path="pinned.ckpt", device="cuda:1", random_state=17, **model.params,
        )
        frame, passed_labels = encoding.make_dataframe_classifier.return_value.fit.call_args.args
        np.testing.assert_array_equal(passed_labels, labels)
        self.assertTrue(np.isnan(frame.iloc[0, 0]))
        self.assertEqual(frame.iloc[1, 0], 1.25)
        self.assertIsInstance(frame[1].dtype, pd.CategoricalDtype)
        self.assertIsInstance(wrapper.predict_proba.call_args.args[0][1].dtype, pd.CategoricalDtype)
        np.testing.assert_allclose(model.prediction_probabilities, [[0.25, 0, 0, 0.75]])

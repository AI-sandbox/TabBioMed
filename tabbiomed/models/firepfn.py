"""FirePFN classification with the released DataFrame encoder and checkpoint."""

import argparse
import json

import numpy as np
import pandas as pd

from .base_model import BaseModel


def checkpoint():
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        "LUHAI/FirePFN",
        filename="fire-pfn.ckpt",
        revision="30bb0e95b0b1eb19ba7b746b0951c6f0933be7b6",
    )


class FirePFN(BaseModel):
    @classmethod
    def get_default_params(cls):
        return {
            "n_estimators": 2,
            "max_features": 200,
            "feature_selection": "f_classif_sub",
            "max_context_rows": 100_000,
            "precision": "bf16",
            "many_class_strategy": "tree",
        }

    @classmethod
    def needs_missing_value_imputation(cls):
        return False

    @classmethod
    def needs_cat_encoding(cls):
        return False

    @classmethod
    def needs_scaling(cls):
        return False

    @classmethod
    def supports_native_multioutput(cls):
        return False

    def _features(self, X):
        frame = pd.DataFrame(X, copy=False)
        categorical = set(self.args.cat_idx if self.args.cat_idx is not None else ())
        if X.dtype.kind in "OUS":
            # A mixed NumPy array loses column dtypes. Restore the schema before
            # the released encoder decides which columns need ordinal encoding.
            frame = pd.DataFrame(
                {
                    i: frame[i].astype("category")
                    if i in categorical else pd.to_numeric(frame[i])
                    for i in frame.columns
                }
            )
        elif categorical:
            frame = frame.astype({i: "category" for i in categorical}, copy=False)
        return frame.replace([np.inf, -np.inf], np.nan)

    def fit(self, X, y, X_val=None, y_val=None):
        from firepfn import FirePFNClassifier
        from firepfn.encoding import make_dataframe_classifier

        if not self.args.use_gpu:
            raise ValueError("FirePFN requires a CUDA GPU")
        classifier = FirePFNClassifier(
            model_path=checkpoint(),
            device=f"cuda:{(self.args.gpu_ids or [0])[0]}",
            random_state=self.args.seed,
            **self.params,
        )
        self.model = make_dataframe_classifier(classifier).fit(
            self._features(X), np.asarray(y).reshape(-1)
        )
        return [], []

    def predict_proba(self, X):
        probabilities = self.model.predict_proba(self._features(X))
        # The released encoder exposes the full training vocabulary, but the
        # context sampler can omit a rare class. Recover the actual column order.
        ordinal = self.model.estimator_
        labels = ordinal.label_encoder_.inverse_transform(ordinal.estimator_.classes_)
        return self._align_class_probabilities(probabilities, labels)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prefetch", "warmup"))
    args = parser.parse_args(argv)
    path = checkpoint()
    if args.action == "prefetch":
        print(path)
        return
    from firepfn import warmup

    report = warmup(model_path=path, device="cuda:0", **FirePFN.get_default_params())
    print(json.dumps(report))


if __name__ == "__main__":
    main()

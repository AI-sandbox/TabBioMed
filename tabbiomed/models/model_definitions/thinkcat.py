"""Thinkcat-Small zero-shot in-context inference on the labeled training context."""

from ..base_model import BaseModel

HUB_REPO = "Thinkcat-Labs/Thinkcat"
HUB_REVISION = "4c3453c7486e9428a4e7a8ab4f9db71c59a2a890"


class ThinkcatSmall(BaseModel):
    mode = "default"

    @classmethod
    def get_default_params(cls):
        return {
            "size": "small",
            "mode": cls.mode,
            "max_context": 200_000,
            "use_kv_cache": True,
            "repo_id": HUB_REPO,
            "revision": HUB_REVISION,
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

    def __init__(self, params, args):
        super().__init__(params, args)
        from thinkcat import ThinkcatClassifier, ThinkcatRegressor

        estimator = (
            ThinkcatClassifier
            if args.objective in ("classification", "binary")
            else ThinkcatRegressor
        )
        device = "cpu"
        if args.use_gpu:
            device = f"cuda:{args.gpu_ids[0]}" if args.gpu_ids else "cuda"
        cat_idx = [] if getattr(args, "cat_idx", None) is None else list(args.cat_idx)
        self.model = estimator(
            **self.params,
            device=device,
            random_state=args.seed,
            categorical_indices=cat_idx,
        )


class ThinkcatSmallFast(ThinkcatSmall):
    mode = "fast"

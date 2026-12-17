"""Scoped official RoboCasa loader with verified local model and VAE assets."""

import hashlib
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from atm_refresh.paths import VAE

VAE_SHA256 = "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"


def verify_vae() -> None:
    """Verify the local tokenizer before creating the policy."""
    h = hashlib.sha256()
    with VAE.open("rb") as f:
        while chunk := f.read(1048576):
            h.update(chunk)
    if h.hexdigest() != VAE_SHA256:
        raise ValueError("local VAE checksum does not match the verified official asset")


@contextmanager
def local_model_loader(policy_file: Path | str) -> Iterator[list]:
    """Audit official model loading and restore hooks on all exits."""
    from cosmos_offline import (
        audit_network_state_load,
        defer_unused_config_paths,
        validate_offline_model_config,
        validate_offline_model_node,
        verify_policy_parameter_coverage,
    )
    from cosmos_policy._src.imaginaire.utils import checkpoint_db
    from cosmos_policy._src.predict2.utils import model_loader
    from cosmos_policy.experiments.robot import cosmos_utils

    policy_file = Path(policy_file).resolve()
    if not policy_file.is_file() or policy_file.name != "Cosmos-Policy-RoboCasa-Predict2-2B.pt":
        raise ValueError("expected actual local RoboCasa policy checkpoint")
    verify_vae()
    records = []
    original_loader = cosmos_utils.load_model_from_checkpoint
    instantiate = model_loader.instantiate

    def checked_instantiate(node, *a, **kw):
        validate_offline_model_node(node, vae_checkpoint=VAE)
        model = instantiate(node, *a, **kw)
        original_load = model.load_state_dict

        def audited_load(module_self, checkpoint_state, *la, **lk):
            evidence = verify_policy_parameter_coverage(module_self, checkpoint_state)
            load_records = []
            with audit_network_state_load(module_self.net, load_records):
                result = original_load(checkpoint_state, *la, **lk)
            if not load_records:
                raise RuntimeError("official model loader did not load network weights")
            evidence["actual_network_load_results"] = load_records
            records.append(evidence)
            return result

        model.load_state_dict = types.MethodType(audited_load, model)
        return model

    def local_loader(*a, **kw):
        kw.update(instantiate_ema=False, load_ema_to_reg=False, skip_load_model=False)
        kw["experiment_opts"] = list(kw.get("experiment_opts") or []) + [
            "model.config.tokenizer.vae_pth=" + str(VAE)
        ]
        with defer_unused_config_paths(checkpoint_db):
            result = original_loader(*a, **kw)
        validate_offline_model_config(result[1], policy_checkpoint=policy_file, vae_checkpoint=VAE)
        if not records:
            raise RuntimeError("no audited RoboCasa network weight load")
        return result

    model_loader.instantiate = checked_instantiate
    cosmos_utils.load_model_from_checkpoint = local_loader
    try:
        yield records
    finally:
        model_loader.instantiate = instantiate
        cosmos_utils.load_model_from_checkpoint = original_loader


def forbid_uncached_text() -> None:
    """Require the local embedding cache inside this dedicated worker."""
    from cosmos_policy.experiments.robot import cosmos_utils

    def strict_lookup(label):
        value = cosmos_utils.t5_text_embeddings_cache.get(label)
        if value is None:
            raise ValueError("offline text embedding missing for instruction: " + repr(label))
        return value

    cosmos_utils.get_t5_embedding_from_cache = strict_lookup

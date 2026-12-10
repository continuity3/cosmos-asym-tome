"""Narrow, reversible offline adapters for the inspected Cosmos Policy source.

No downloads, authentication, model import or GPU calls occur in this module.
The two unused training-initializer paths are deferred only at the exact known
configuration module's top level. Actual policy/VAE loads use normal resolvers.
"""
from contextlib import contextmanager
import inspect
import importlib.machinery
import io
from pathlib import Path
import pickle
import sys
import types


CONFIG_MODULE="cosmos_policy.config.experiment.cosmos_policy_experiment_configs"
POLICY_FILENAME="Cosmos-Policy-LIBERO-Predict2-2B.pt"
UNUSED_CONFIG_URIS=frozenset({
    "hf://nvidia/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt",
    "hf://nvidia/Cosmos-Policy-ALOHA-Predict2-2B/Cosmos-Policy-ALOHA-Predict2-2B.pt",
})


def select_local_libero_source(root):
    """Select the verified source namespace before pip's asset-free package wins.

    The official source checkout has no outer libero/__init__.py, while the
    wheel has a regular outer package. Merely prepending the checkout to
    sys.path therefore does not select the checkout under Python's namespace
    package resolution rules. Do not replace an already imported other copy.
    """
    root=Path(root).resolve();outer=root/"libero";inner=outer/"libero"
    if not (inner/"__init__.py").is_file():
        raise ValueError("Local LIBERO source package is missing: "+str(inner))
    existing=sys.modules.get("libero")
    if existing is not None:
        paths=[str(Path(path).resolve()) for path in getattr(existing,"__path__",[])]
        if paths!=[str(outer)]:
            raise ValueError("Another LIBERO package was already imported; refusing mixed source/assets")
    else:
        if any(name.startswith("libero.") for name in sys.modules):
            raise ValueError("LIBERO submodules already loaded without the selected source namespace")
        namespace=types.ModuleType("libero")
        namespace.__package__="libero";namespace.__path__=[str(outer)]
        namespace.__spec__=importlib.machinery.ModuleSpec("libero",loader=None,is_package=True)
        namespace.__spec__.submodule_search_locations=[str(outer)]
        sys.modules["libero"]=namespace
    return {"libero_source_root":str(root),"libero_outer_namespace":str(outer),
            "libero_inner_package":str(inner),"installed_asset_free_package_bypassed":True}


@contextmanager
def numpy_initial_states_compat():
    """Permit only NumPy array reconstruction for trusted LIBERO initial states.

    PyTorch 2.6 changed torch.load's default to weights_only=True. Keep that
    protection and scope its small NumPy allowlist to the official initial-state
    reader; do not replace torch.load or enable arbitrary pickle loading.
    """
    import numpy as np
    import torch
    try:multiarray=importlib.import_module("numpy._core.multiarray")
    except ModuleNotFoundError:multiarray=importlib.import_module("numpy.core.multiarray")
    # Official older files name numpy.core; NumPy 2 moved the same function
    # to numpy._core. Torch safe_globals supports an explicit legacy alias.
    reconstruct=multiarray._reconstruct
    allowed=[reconstruct,(reconstruct,"numpy.core.multiarray._reconstruct"),np.ndarray,np.dtype,
             type(np.dtype("float64")),type(np.dtype("float32"))]
    with torch.serialization.safe_globals(allowed):yield


def resolve_policy_file(path):
    path=Path(path).resolve()
    if path.is_dir():
        path=path/POLICY_FILENAME
    if not path.is_file() or path.suffix!=".pt":
        raise ValueError("Require the actual local Cosmos Policy .pt file; directory is not a DCP checkpoint")
    return path


@contextmanager
def defer_unused_config_paths(checkpoint_db, on_deferred=None):
    """Use during a single-process official load_model_from_checkpoint call.

    This does not replace any checkpoint bytes. The official loader overrides
    config.checkpoint.load_path with the explicitly supplied local policy path
    before model instantiation. Call validate_offline_model_config before
    instantiating the model, e.g. in a wrapper around model_loader.instantiate.
    """
    original=checkpoint_db.get_checkpoint_path
    def guarded(uri):
        caller=inspect.currentframe().f_back
        try:
            is_config_top_level=(caller.f_globals.get("__name__")==CONFIG_MODULE
                                 and caller.f_code.co_name=="<module>")
            if is_config_top_level and uri in UNUSED_CONFIG_URIS:
                if on_deferred is not None:on_deferred(uri)
                return uri
            return original(uri)
        finally:
            del caller
    checkpoint_db.get_checkpoint_path=guarded
    try:
        yield
    finally:
        checkpoint_db.get_checkpoint_path=original
        module=sys.modules.get(CONFIG_MODULE)
        if module is not None and getattr(module,"get_checkpoint_path",None) is guarded:
            module.get_checkpoint_path=original


def validate_offline_model_config(config, *, policy_checkpoint, vae_checkpoint):
    """Fail before instantiate: selected checkpoint/tokenizer must be exact local files."""
    policy=resolve_policy_file(policy_checkpoint)
    vae=Path(vae_checkpoint).resolve()
    if not vae.is_file():raise ValueError("Verified local VAE is missing")
    if str(config.checkpoint.load_path)!=str(policy):
        raise ValueError("Selected config checkpoint must be the explicit local policy .pt")
    result=validate_offline_model_node(config.model,vae_checkpoint=vae)
    return {"policy_checkpoint":str(policy),**result}


def validate_offline_model_node(model_node, *, vae_checkpoint):
    """Can wrap model_loader.instantiate(node), before VAE/net construction."""
    vae=Path(vae_checkpoint).resolve()
    if not vae.is_file():raise ValueError("Verified local VAE is missing")
    model_config=model_node.config
    if str(model_config.tokenizer.vae_pth)!=str(vae):
        raise ValueError("Selected tokenizer must use the explicit local authorized VAE")
    if bool(model_config.tokenizer.load_mean_std):
        raise ValueError("Offline LIBERO pilot does not support extra tokenizer mean/std downloads")
    if bool(model_config.ema.enabled):
        raise ValueError("LIBERO policy inference must not instantiate an unused EMA copy")
    text_config=getattr(model_config,"text_encoder_config",None)
    if text_config is not None and bool(text_config.compute_online):
        raise ValueError("Offline pilot requires precomputed task embeddings; online text encoder is forbidden")
    return {"vae_checkpoint":str(vae),"ema_enabled":False,
            "online_text_encoder":False,"tokenizer_load_mean_std":False}


def load_task_embeddings(path, task_labels):
    """Read trusted verified official T5 pickle onto CPU and require exact task keys.

    This never constructs T5. Even CUDA-tagged Torch storage is remapped to CPU.
    Caller must supply the already verified official local embedding file.
    """
    import torch
    class CPUUnpickler(pickle.Unpickler):
        def find_class(self,module,name):
            if module=="torch.storage" and name=="_load_from_bytes":
                return lambda payload:torch.load(io.BytesIO(payload),map_location="cpu",weights_only=True)
            return super().find_class(module,name)
    with Path(path).open("rb") as stream:
        cache=CPUUnpickler(stream).load()
    if not isinstance(cache,dict) or not cache or not all(isinstance(key,str) for key in cache):
        raise ValueError("Official precomputed embeddings must be a nonempty instruction-keyed dictionary")
    labels=list(dict.fromkeys(task_labels))
    if not labels or any(not isinstance(label,str) or not label for label in labels):
        raise ValueError("Specify every selected task's exact language instruction")
    missing=[label for label in labels if label not in cache]
    if missing:raise ValueError("Offline precomputed text embedding is missing selected instructions: "+repr(missing))
    for label in labels:
        embedding=cache[label]
        if (not isinstance(embedding,torch.Tensor) or tuple(embedding.shape)!=(1,512,1024)
                or embedding.device.type!="cpu" or not embedding.is_floating_point()
                or not bool(torch.isfinite(embedding).all())):
            raise ValueError("Invalid precomputed LIBERO T5 embedding for "+repr(label))
    return cache,{"cache_entries":len(cache),"selected_task_labels":labels,"selected_embedding_shapes":{label:list(cache[label].shape) for label in labels},
                  "selected_embedding_dtypes":{label:str(cache[label].dtype) for label in labels},
                  "source":str(Path(path).resolve()),"loaded_on":"cpu","online_fallback_disabled":True}


def verify_policy_parameter_coverage(model, checkpoint_state):
    """Require every real diffusion-net parameter before upstream non-strict load.

    Upstream intentionally tolerates extra TransformerEngine metadata, but also
    warns instead of failing on missing/incorrect weights. A real functional
    smoke must not silently run randomly initialized unmatched parameters.
    """
    parameters=dict(model.net.named_parameters())
    if not parameters:raise ValueError("No diffusion-net parameters to verify")
    # Torch CheckpointWrapper deliberately strips its transparent wrapper name
    # from state_dict keys via hooks, while named_parameters retains it. Use
    # the actual serialization keys and parameter identity, rather than a
    # brittle string replacement or relaxing coverage on missing parameters.
    parameter_ids={id(value) for value in parameters.values()}
    expected={name:value for name,value in model.net.state_dict(keep_vars=True).items()
              if id(value) in parameter_ids}
    covered_ids={id(value) for value in expected.values()}
    if covered_ids!=parameter_ids:
        raise ValueError("Cannot map every real diffusion-net parameter to its actual state_dict key")
    missing=[];wrong=[];total=0
    for name,parameter in expected.items():
        key="net."+name
        if key not in checkpoint_state:missing.append(key);continue
        value=checkpoint_state[key]
        if not hasattr(value,"shape") or tuple(value.shape)!=tuple(parameter.shape):wrong.append(key);continue
        total+=parameter.numel()
    if missing or wrong:
        raise ValueError("Policy checkpoint does not cover actual network parameters: missing="+repr(missing[:12])+", wrong_shape="+repr(wrong[:12]))
    return {"required_parameter_tensors":len(expected),"matched_parameter_tensors":len(expected),
            "matched_parameter_elements":total,"missing_parameter_tensors":0,"wrong_shape_parameter_tensors":0,
            "checkpoint_prefix":"net.","scope":"all actual diffusion-net parameters by state_dict serialization key and parameter identity; upstream may ignore extra non-parameter FP8 metadata"}


@contextmanager
def audit_network_state_load(net, records):
    """Observe actual Torch load results even when the upstream model returns None."""
    original=net.load_state_dict
    def audited(module_self,*args,**kwargs):
        result=original(*args,**kwargs)
        missing=list(result.missing_keys);unexpected=list(result.unexpected_keys)
        records.append({"missing_keys":missing,"unexpected_keys":unexpected})
        meaningful=[key for key in missing+unexpected if "_extra_state" not in key]
        if meaningful:
            raise ValueError("Actual policy network load reported non-metadata incompatible keys: "+repr(meaningful[:12]))
        return result
    net.load_state_dict=types.MethodType(audited,net)
    try:yield
    finally:net.load_state_dict=original

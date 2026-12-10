#!/usr/bin/env python3
"""Source-preserving official Cosmos Policy preflight and LIBERO smoke diagnostics.

All checkpoint inputs must already be local. No model downloads/installation occur.
The released LIBERO layout has two current camera views, NOT T=1/4/8 temporal history.
"""
import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import types

LAYOUT = ["blank","current_proprio","current_wrist","current_primary","action","future_proprio","future_wrist","future_primary","value"]
CONSTRAINTS = {
    "requested_T_sweep":{"values":[1,4,8],"supported":False,"reason":"Official LIBERO checkpoint/evaluator fixes state_t=9 and conditional_frames=4 with semantic modality slots, not chronological visual history."},
    "layout":LAYOUT,
    "conditional_frames":4,
    "current_visual_indices":[2,3],"future_visual_indices":[6,7],"action_indices":[4],
    "temporal_redundancy_scope":"same-camera current features across independent real control observations; no native historical token sequence",
    "attention_scope":"action query submatrix of joint self-attention; cross_attn is text conditioning",
    "speedup_gate":"Oracle >=25% clean end-to-end gain NOT evaluated; Phase 2 cannot start",
    "official_repo":"https://github.com/NVlabs/cosmos-policy",
    "official_checkpoint":"https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
}


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str));tmp.replace(path)


class Log:
    def __init__(self,out):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
    def emit(self,kind,**data):
        row={"timestamp":time.time(),"kind":kind,"model":"cosmos_policy",**data}
        with (self.out/"cosmos_events.jsonl").open("a") as f:f.write(json.dumps(row,ensure_ascii=False,default=str)+"\n")
        write_json(self.out/"cosmos_runtime.json",row)
        print(json.dumps(row,ensure_ascii=False,default=str),flush=True)


def preflight(args):
    force_real_offline_environment()
    os.environ["LIBERO_CONFIG_PATH"] = args.libero_config
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    sys.path[:0]=[args.repo,args.libero_root]
    from cosmos_offline import select_local_libero_source
    source_selection=select_local_libero_source(args.libero_root)
    modules=["torch","torchvision","numpy","libero.libero","robosuite","mujoco","draccus","hydra","omegaconf","einops","peft","transformer_engine","megatron.core","wandb","h5py","cv2","diffusers","transformers","natten"]
    packages={}
    for name in modules:
        try:packages[name]=importlib.util.find_spec(name) is not None
        except (ImportError,ValueError,ModuleNotFoundError):packages[name]=False
    root=Path(args.repo)
    from cosmos_offline import resolve_policy_file
    try:
        checkpoint=resolve_policy_file(args.checkpoint)
        weights=[checkpoint]
        checkpoint_error=None
    except ValueError as exc:
        checkpoint=Path(args.checkpoint)
        weights=[]
        checkpoint_error=str(exc)
    required_files={"repository_eval":root/"cosmos_policy/experiments/robot/libero/run_libero_eval.py",
                    "repository_config":root/"cosmos_policy/config/config.py",
                    "dataset_statistics":Path(args.stats),"precomputed_text_embeddings":Path(args.text_embeddings)}
    checks={k:{"path":str(v),"exists":v.is_file()} for k,v in required_files.items()}
    vae_check={"path":args.vae_checkpoint,"ready":False}
    try:
        from prepare_cosmos_vae import verify, DIGEST, REVISION
        report=json.loads(Path(args.vae_verification).read_text())
        if (not report.get("ready") or report.get("revision") != REVISION or
                report.get("digest") != DIGEST or Path(report["local_path"]).resolve() != Path(args.vae_checkpoint).resolve()):
            raise ValueError("Authorized VAE verification report does not match selected local file")
        verify(args.vae_checkpoint)
        vae_check.update(ready=True,revision=REVISION,sha256=DIGEST)
    except (OSError,ValueError,KeyError) as exc:
        vae_check["error"]=str(exc)
    text_cache_check={"ready":False}
    if packages.get("torch") and packages.get("libero.libero") and Path(args.text_embeddings).is_file():
        try:
            from cosmos_offline import load_task_embeddings
            from libero.libero import benchmark
            suite=benchmark.get_benchmark_dict()[args.suite]()
            if not args.tasks or len(set(args.tasks))!=len(args.tasks) or any(task<0 or task>=suite.get_num_tasks() for task in args.tasks):
                raise ValueError("Select unique valid actual LIBERO task indices")
            _,details=load_task_embeddings(args.text_embeddings,[suite.get_task(task).language for task in args.tasks])
            text_cache_check.update(ready=True,**details)
        except Exception as exc:
            text_cache_check["error"]=type(exc).__name__+": "+str(exc)
    info={"python":sys.executable,"python_version":sys.version,"packages":packages,
          "checks":checks,"checkpoint":str(checkpoint),"weight_files":len(weights),
          "weight_bytes":sum(p.stat().st_size for p in weights),"checkpoint_error":checkpoint_error,
          "authorized_vae":vae_check,"precomputed_task_embeddings":text_cache_check,"constraints":CONSTRAINTS,
          "official_setup":"Linux x86_64 CUDA GPU; Docker plus NVIDIA Container Toolkit; uv sync --extra cu128 --group libero --python 3.10",
          "official_base_libero_vram_gb":6.8,"downloads_attempted":False,"libero_source_selection":source_selection}
    if packages["torch"]:
        import torch
        info.update(torch_version=torch.__version__,cuda_version=torch.version.cuda,cuda_available=torch.cuda.is_available())
    try:info["revision"]=subprocess.check_output(["git","-C",args.repo,"rev-parse","HEAD"],text=True).strip()
    except Exception as exc:info["revision_error"]=str(exc)
    info["ready"]=info.get("cuda_available",False) and sys.version_info>=(3,10) and all(packages[k] for k in modules if k!="natten") and all(v["exists"] for v in checks.values()) and bool(weights) and vae_check["ready"] and text_cache_check["ready"]
    info["readiness_note"]="Preflight checks local policy .pt, authorized SHA256-verified VAE, source, data and dependency presence. Actual model construction and bounded simulation remain separate checks. No T sweep supported."
    write_json(Path(args.out)/"cosmos_preflight.json",info)
    Log(args.out).emit("preflight_ready" if info["ready"] else "prerequisites_missing",**info)
    return info


class Profile:
    def __init__(self,model,args,log):
        import torch
        self.torch=torch;self.model=model;self.args=args;self.log=log
        self.net=model.net;self.query=0;self.net_index=-1;self.episode=-1;self.task=None
        self.durations={};self.counts={};self.previous={};self.shape=None
        self.handles=[];self.capture_dir=Path(args.out)/"cosmos_captures";self.capture_dir.mkdir(exist_ok=True)
        self._install()
        log.emit("model_loaded",state_t=model.config.state_t,conditional_frames=model.config.min_num_conditional_frames,
                 backend=getattr(self.net,"atten_backend",None),blocks=len(self.net.blocks),constraints=CONSTRAINTS)
    def sync(self):self.torch.cuda.synchronize()
    def tag(self):return {"query":self.query,"episode":self.episode,"task":self.task,"denoise_index":self.net_index}
    def _install(self):
        def net_pre(mod,inputs):self.net_index+=1
        self.handles.append(self.net.register_forward_pre_hook(net_pre))
        for index,block in enumerate(self.net.blocks,start=1):
            for category in ["self_attn","cross_attn","mlp"]:
                module=getattr(block,category);stack=[]
                def before(mod,inp,stack=stack):self.sync();stack.append(time.perf_counter())
                def after(mod,inp,res,stack=stack,category=category):
                    self.sync();elapsed=(time.perf_counter()-stack.pop())*1000
                    self.durations[category]=self.durations.get(category,0)+elapsed
                    self.counts[category]=self.counts.get(category,0)+1
                self.handles.extend([module.register_forward_pre_hook(before),module.register_forward_hook(after)])
            if index in self.args.layers:
                def block_pre(mod,inp):
                    if inp and hasattr(inp[0],"shape") and len(inp[0].shape)==5:self.shape=list(inp[0].shape)
                self.handles.append(block.register_forward_pre_hook(block_pre))
                self.handles.append(block.register_forward_hook(lambda mod,inp,res,index=index:self.features(index,res)))
                attention=block.self_attn
                original=attention.compute_qkv
                def qkv(module_self,*a,_original=original,_layer=index,**kw):
                    q,k,v=_original(*a,**kw)
                    if self.net_index==0:self.attention(_layer,q,k)
                    return q,k,v
                attention.compute_qkv=types.MethodType(qkv,attention)
        tokenizer=getattr(self.model,"tokenizer",None)
        if tokenizer is not None:
            for name in ["encode","decode"]:
                if not hasattr(tokenizer,name):continue
                original=getattr(tokenizer,name)
                def timed(module_self,*a,_original=original,_name=name,**kw):
                    self.sync();start=time.perf_counter();result=_original(*a,**kw);self.sync()
                    self.durations["vae_"+_name]=self.durations.get("vae_"+_name,0)+(time.perf_counter()-start)*1000
                    self.counts["vae_"+_name]=self.counts.get("vae_"+_name,0)+1
                    return result
                setattr(tokenizer,name,types.MethodType(timed,tokenizer))
    def features(self,layer,features):
        if self.net_index!=0 or not hasattr(features,"ndim") or features.ndim!=5:return
        torch=self.torch
        batch,frames,height,width,dim=features.shape
        if frames!=9:
            self.log.emit("unsupported_layout",observed_shape=list(features.shape),**self.tag());return
        current=features[0,[2,3]].detach().float()
        normalized=torch.nn.functional.normalize(current,dim=-1)
        old=self.previous.get(layer)
        if old is not None and old.shape==normalized.shape:
            cos=(old*normalized).sum(-1)
            self.log.emit("observed_feature_redundancy",layer=layer,threshold=.95,
                high_similarity_fraction=(cos>.95).float().mean().item(),histogram=torch.histc(cos,bins=40,min=-1,max=1).long().cpu().tolist(),
                scope="same camera/spatial position across real control queries; model has no native chronological token history",
                feature_type="first denoising pass block output; current wrist and primary slots kept separate",**self.tag())
        self.previous[layer]=normalized.clone()
        token_counts={name:height*width for name in LAYOUT}
        self.log.emit("token_layout",layer=layer,shape=list(features.shape),tokens_total=frames*height*width,
                      tokens_by_role=token_counts,conditional_tokens=4*height*width,action_tokens=height*width,
                      future_visual_tokens=2*height*width,**self.tag())
        if self.args.save_captures:
            torch.save({"features":current.cpu(),"camera_indices":[2,3],"metadata":self.tag()},self.capture_dir/f"current_e{self.episode}_q{self.query}_l{layer}.pt")
    def attention(self,layer,q,k):
        if self.shape is None:return
        torch=self.torch
        batch,frames,height,width,dim=self.shape
        per=height*width
        if frames!=9 or q.shape[1]!=9*per:return
        # Full-key denominator; only afterward select the action-to-visual submatrix.
        action=q[0,4*per:5*per].float().permute(1,0,2)
        keys=k[0].float().permute(1,2,0)
        scores=(action@keys/math.sqrt(q.shape[-1])).softmax(-1).mean((0,1))
        positions=torch.cat([torch.arange(t*per,(t+1)*per,device=q.device) for t in [2,3,6,7]])
        vis=scores[positions];fraction=vis.sum();normalized=vis/fraction.clamp_min(1e-12)
        mass=normalized.topk(max(1,math.ceil(vis.numel()*.15))).values.sum().item()
        self.log.emit("action_attention",layer=layer,top_fraction=.15,top15_visual_normalized_mass=mass,
                      attention_mass_on_all_visual_keys=fraction.item(),visual_indices=[2,3,6,7],
                      source="joint self-attention, normalized/RoPE QK, all-key softmax denominator",**self.tag())
        if self.args.save_captures:
            torch.save({"attention":normalized.cpu().reshape(4,height,width),"visual_indices":[2,3,6,7],"metadata":self.tag()},self.capture_dir/f"attention_e{self.episode}_q{self.query}_l{layer}.pt")
    def call(self,original,*a,**kw):
        self.query+=1;self.net_index=-1;self.durations={};self.counts={}
        self.sync();start=time.perf_counter()
        try:result=original(*a,**kw)
        except BaseException as exc:self.log.emit("query_failed",error=repr(exc),**self.tag());raise
        self.sync()
        self.log.emit("inference",wall_ms=(time.perf_counter()-start)*1000,module_ms=self.durations,module_calls=self.counts,
                      denoiser_calls=self.net_index+1,timing_scope="instrumented diagnostics; not clean latency benchmark",
                      peak_vram_gb=self.torch.cuda.max_memory_allocated()/1e9,**self.tag())
        return result


class FunctionalSmokeComplete(BaseException):
    """Bypasses the official evaluator's catch-all Exception handler."""


class DiagnosticProfile:
    """Bounded real Key/noise/attention capture, without latency measurements."""
    def __init__(self,model,args,log):
        import torch
        import cosmos_diagnostics as semantics
        self.torch=torch;self.semantics=semantics;self.model=model;self.net=model.net
        self.args=args;self.log=log;self.query=0;self.net_index=-1;self.branch_index=-1
        self.context=None;self.net_context=None;self.shapes={};self.raw={};self.pending=[];self.attention_contracts={}
        self.trace={"model":"cosmos_policy","diagnostic_pilot":True,"formal_kpi":False,
                    "clean_benchmark_requirement_met":False,"timings_collected":False,
                    "feature_scope":"actual projected Keys before RMSNorm/RoPE and actual attention QK after normalization/RoPE",
                    "generated_future_pixel_gt_available":False,"fmr_available":False,
                    "queries":[],"net_calls":[],"captures":[],"observations":[]}
        self.out=Path(args.out);self.capture_dir=self.out/"cosmos_captures";self.capture_dir.mkdir(exist_ok=True)
        self.handles=[];self.methods=[];self.closed=False
        try:self._install()
        except BaseException:
            self.close();raise
        self.log.emit("model_loaded",diagnostic_pilot=True,diagnostic_hooks_installed=True,
                      clean_benchmark=False,formal_kpi=False)

    def _flush_trace(self):write_json(self.out/"cosmos_diagnostic_trace.json",self.trace)

    def _patch(self,obj,name,method):
        original=getattr(obj,name);self.methods.append((obj,name,original))
        setattr(obj,name,types.MethodType(method,obj));return original

    def _install(self):
        original_denoise=self.model.denoise
        def denoise(module_self,*a,**kw):
            sigma=kw.get("sigma",a[1] if len(a)>1 else None)
            condition=kw.get("condition",a[2] if len(a)>2 else None)
            if sigma is None or condition is None:raise ValueError("Actual denoise sigma/condition unavailable")
            old=self.context;self.branch_index+=1
            self.context={"sigma":sigma.detach().clone(),
                          "condition_mask":condition.condition_video_input_mask_B_C_T_H_W.detach().clone(),
                          "use_video_condition":bool(condition.use_video_condition),"branch_id":self.branch_index}
            try:return original_denoise(*a,**kw)
            finally:self.context=old
        self._patch(self.model,"denoise",denoise)
        def net_pre(module,inputs,kwargs):
            if self.context is None:raise RuntimeError("Net forward lacks actual denoise branch context")
            timesteps=kwargs.get("timesteps_B_T",inputs[1] if len(inputs)>1 else None)
            if timesteps is None:raise ValueError("Actual net timesteps_B_T unavailable")
            self.net_index+=1
            self.net_context={**self.context,"timesteps_B_T":timesteps.detach().clone(),"net_index":self.net_index}
            self.shapes.clear();self.raw.clear()
        self.handles.append(self.net.register_forward_pre_hook(net_pre,with_kwargs=True))
        for layer in self.args.layers:
            if not 1<=layer<=len(self.net.blocks):raise ValueError("Selected diagnostic layer outside actual network")
            block=self.net.blocks[layer-1];attention=block.self_attn
            def block_pre(module,inputs,kwargs,_layer=layer):
                x=kwargs.get("x_B_T_H_W_D",inputs[0] if inputs else None)
                if x is None:raise ValueError("Actual block input unavailable")
                self.shapes[_layer]=self.semantics.validate_layout(x.shape)
            self.handles.append(block.register_forward_pre_hook(block_pre,with_kwargs=True))
            def raw_key(module,inputs,output,_layer=layer,_attention=attention):
                shape=self.shapes[_layer]
                values=self.semantics.extract_pre_norm_visual_keys(output,shape,
                    num_heads=int(_attention.n_heads),head_dim=int(_attention.head_dim))
                self.raw[_layer]={key:value.detach().cpu() for key,value in values.items()}
            self.handles.append(attention.k_proj.register_forward_hook(raw_key))
            def operator_pre(module,inputs,kwargs,_layer=layer,_attention=attention):
                from cosmos_attention_contract import observed_attention_contract
                self.attention_contracts[_layer]=observed_attention_contract(_attention,inputs,kwargs)
                if len(inputs)<3:raise ValueError("Actual attention operator Q/K/V arguments unavailable")
                self._capture(_layer,inputs[0],inputs[1])
            self.handles.append(attention.attn_op.register_forward_pre_hook(operator_pre,with_kwargs=True))

    def _capture(self,layer,q,k):
        context=self.net_context;shape=self.shapes[layer]
        metadata=self.semantics.capture_metadata(query_id=self.query,net_index=self.net_index,
            block_shape=shape,timesteps_B_T=context["timesteps_B_T"],sigma=context["sigma"],
            condition_mask=context["condition_mask"],use_video_condition=context["use_video_condition"],
            source_frame_id=self.source_frame_id)
        metadata.update(layer=layer,branch_id=context["branch_id"],source_dtype=str(k.dtype),
                        raw_key_kind="k_proj_before_RMSNorm_RoPE",attention_key_kind="compute_qkv_after_RMSNorm_RoPE",
                        actual_attention_contract=self.attention_contracts[layer],
                        attention_recomputation_supported=self.attention_contracts[layer]["dense_no_mask_supported"])
        if not any(row["query_id"]==self.query and row["net_index"]==self.net_index for row in self.trace["net_calls"]):
            self.trace["net_calls"].append({**metadata,"layer":None})
        if not metadata["fixed_libero_condition_mask_verified"]:
            raise ValueError("Observed condition mask does not match actual LIBERO four-slot conditioning")
        if not metadata["use_video_condition"]:
            return # Trace unconditional branches distinctly; never mix their features with conditioned inputs.
        visual=self.semantics.extract_visual_keys(k,shape)
        supported=metadata["attention_recomputation_supported"]
        attention=self.semantics.action_to_visual_attention(q,k,metadata,include_future=True) if supported else {}
        current=self.semantics.action_to_visual_attention(q,k,metadata,include_future=False) if supported else {}
        if not supported:metadata["attention_unsupported_reason"]=self.attention_contracts[layer].get("unsupported_reason","Observed operator is outside the verified dense contract; raw Keys/QK only")
        per=shape[2]*shape[3]
        payload={"metadata":metadata,
                 "current_raw_key":self.raw[layer]["current"],"future_raw_key":self.raw[layer]["future"],
                 "current_rope_key":visual["current"].cpu(),"future_rope_key":visual["future"].cpu(),
                 "action_q_norm_rope":q[:,4*per:5*per].detach().cpu(),"all_k_norm_rope":k.detach().cpu(),
                 "raw_denoise_sigma":context["sigma"].cpu(),
                 "condition_mask":context["condition_mask"].cpu(),"net_c_noise_B_T":context["timesteps_B_T"].cpu()}
        for prefix,values in (("",attention),("current_only_",current)):
            for key,value in values.items():payload[prefix+key]=value.detach().cpu() if hasattr(value,"detach") else value
        self.pending.append(payload)

    def call(self,original,*a,source_frame_id,sim_time=None,**kw):
        self.query+=1;self.net_index=-1;self.branch_index=-1;self.pending=[]
        self.source_frame_id=source_frame_id
        cfg=a[0] if a else kw["cfg"];observation=a[3] if len(a)>3 else kw["observation"]
        preproc=self.semantics.preprocessing_metadata(flip_images=bool(cfg.flip_images),
            use_jpeg_compression=bool(cfg.use_jpeg_compression),trained_with_image_aug=bool(cfg.trained_with_image_aug),
            vae_spatial_stride=int(self.model.tokenizer.spatial_compression_factor),
            dit_patch_size=int(self.net.patch_spatial),
            policy_image_shapes=[observation[name].shape for name in ("wrist_image","primary_image")])
        row={"query_id":self.query,"source_frame_id":source_frame_id,"sim_time":sim_time,
             "real_net_calls":0,"semantic_indices_validated":False,"preprocessing":preproc}
        self.trace["queries"].append(row)
        try:
            result=original(*a,**kw)
            action_shape=validate_policy_actions(result)
            data_batch=result.get("data_batch")
            if not isinstance(data_batch,dict):raise ValueError("Actual get_action returned no data_batch for slot validation")
            for payload in self.pending:
                self.semantics.validate_layout(payload["metadata"]["block_shape"],data_batch)
            if not self.pending:raise ValueError("No conditioned real Key/attention captures collected")
            slot_indices={name:self.semantics.numpy_value(data_batch[name]).reshape(-1).tolist()
                          for name in self.semantics.INDEX_FIELDS}
            row.update(real_net_calls=self.net_index+1,semantic_indices_validated=True,
                       semantic_indices=slot_indices,actual_action_shape=action_shape)
            for payload in self.pending:
                metadata=payload["metadata"];metadata.update(semantic_indices_validated=True,semantic_indices=slot_indices,
                                                           preprocessing=preproc)
                name="query_%02d_net_%03d_layer_%02d.pt"%(self.query,metadata["net_index"],metadata["layer"])
                path=self.capture_dir/name
                self.torch.save(payload,path)
                self.trace["captures"].append({"path":path.relative_to(self.out).as_posix(),
                    "query_id":self.query,"net_index":metadata["net_index"],"layer":metadata["layer"],"validated":True})
            self.log.emit("diagnostic_query_completed",query_id=self.query,source_frame_id=source_frame_id,
                          real_net_calls=self.net_index+1,captures=len(self.pending),semantic_indices_validated=True,
                          formal_kpi=False,clean_benchmark=False)
            return result
        except BaseException as exc:
            row.update(real_net_calls=self.net_index+1,error=repr(exc));raise
        finally:
            self.pending=[];self.context=None;self.net_context=None;self._flush_trace()

    def close(self):
        if self.closed:return
        for handle in self.handles:handle.remove()
        for obj,name,method in reversed(self.methods):setattr(obj,name,method)
        self.closed=True;self._flush_trace()


class BoundedFunctionalState:
    def __init__(self, max_policy_calls, max_control_steps, enabled=True):
        if type(max_policy_calls) is not int or type(max_control_steps) is not int or max_policy_calls < 1 or max_control_steps < 1:
            raise ValueError("Functional limits must be positive")
        self.enabled=bool(enabled)
        self.max_policy_calls=max_policy_calls
        self.max_control_steps=max_control_steps
        self.policy_calls=0
        self.control_steps=0
        self.actions_active=False

    def before_policy(self):
        if self.enabled and self.policy_calls >= self.max_policy_calls:
            raise FunctionalSmokeComplete("policy_call_limit")

    def policy_returned(self):
        self.policy_calls+=1
        self.actions_active=True

    def begin_episode(self):
        self.actions_active=False

    def action_executed(self):
        # Official initial settling actions happen before the first model call.
        if self.actions_active:
            self.control_steps+=1
            if self.enabled and self.control_steps >= self.max_control_steps:
                raise FunctionalSmokeComplete("control_step_limit")


def force_real_offline_environment():
    # Upstream COSMOS_SMOKE=1 deliberately skips loading weights. Our functional
    # validation is real inference and must not activate that unrelated shortcut.
    os.environ.update(COSMOS_SMOKE="0",COSMOS_INTERNAL="0",COSMOS_EXPERIMENTAL_CHECKPOINTS="0",
                      HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1")


def validate_policy_actions(result):
    import numpy as np
    if not isinstance(result,dict) or "actions" not in result:
        raise ValueError("Official Cosmos get_action must return a dictionary with actions")
    actions=np.asarray(result["actions"])
    if actions.ndim!=2 or actions.shape[1]!=7 or not 1<=actions.shape[0]<=16 or not np.isfinite(actions).all():
        raise ValueError("Require finite actual Cosmos LIBERO actions [1..16,7]")
    return list(actions.shape)


def smoke(args):
    force_real_offline_environment()
    pilot=bool(getattr(args,"diagnostic_pilot",False))
    if args.functional_smoke and pilot:raise ValueError("Functional smoke and diagnostic pilot are mutually exclusive")
    if (args.functional_smoke or pilot) and (len(args.tasks)!=1 or args.trials!=1):
        raise ValueError("Bounded validation requires one task and one initial state")
    if args.functional_smoke and (args.max_policy_calls!=1 or not 1<=args.max_control_steps<=16):
        raise ValueError("Bounded functional smoke requires exactly one policy call and 1..16 actions")
    if pilot and (args.max_policy_calls!=2 or not 17<=args.max_control_steps<=32 or not args.save_captures):
        raise ValueError("Diagnostic pilot requires exactly two policy calls, 17..32 actions, and --save-captures")
    info=preflight(args)
    if not info["ready"]:return 2
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    os.environ["DETERMINISTIC"]="True"
    os.environ["LIBERO_CONFIG_PATH"]=args.libero_config
    sys.path[:0]=[args.repo,args.libero_root]
    os.chdir(args.repo)
    from cosmos_offline import (resolve_policy_file,defer_unused_config_paths,
                                validate_offline_model_node,validate_offline_model_config,verify_policy_parameter_coverage,
                                audit_network_state_load,numpy_initial_states_compat)
    from cosmos_policy.experiments.robot.libero import run_libero_eval as official
    from cosmos_policy.experiments.robot import cosmos_utils
    from cosmos_policy._src.predict2.utils import model_loader
    from cosmos_policy._src.imaginaire.utils import checkpoint_db
    log=Log(args.out)
    state={"profile":None,"episodes":0,"completed":0,"task":None,"envs":[],"last_obs":None,"sim_time":None}
    bounds=BoundedFunctionalState(args.max_policy_calls,args.max_control_steps,enabled=args.functional_smoke or pilot)
    checkpoint=resolve_policy_file(args.checkpoint)
    original_loader=cosmos_utils.load_model_from_checkpoint
    original_instantiate=model_loader.instantiate
    from cosmos_offline import load_task_embeddings
    from libero.libero import benchmark
    task_suite=benchmark.get_benchmark_dict()[args.suite]()
    embeddings,embedding_info=load_task_embeddings(args.text_embeddings,[task_suite.get_task(task).language for task in args.tasks])
    original_cache=cosmos_utils.t5_text_embeddings_cache
    original_cached_lookup=cosmos_utils.get_t5_embedding_from_cache
    def cached_text_only(label):
        if label not in embeddings:
            raise RuntimeError("Offline task embedding unavailable; refusing to construct T5-11B: "+repr(label))
        return embeddings[label]
    log.emit("precomputed_task_embeddings_validated",**embedding_info)

    def checked_instantiate(node,*a,**kw):
        checked=validate_offline_model_node(node,vae_checkpoint=args.vae_checkpoint)
        log.emit("offline_model_node_validated",**checked)
        model=original_instantiate(node,*a,**kw)
        original_load=model.load_state_dict
        def audited_load(module_self,checkpoint_state,*load_args,**load_kwargs):
            evidence=verify_policy_parameter_coverage(module_self,checkpoint_state)
            load_records=[]
            with audit_network_state_load(module_self.net,load_records):
                result=original_load(checkpoint_state,*load_args,**load_kwargs)
            if not load_records:raise RuntimeError("Official policy loader did not actually call network.load_state_dict")
            evidence["actual_network_load_results"]=load_records
            state["policy_weight_load"]=evidence
            log.emit("policy_checkpoint_loaded",policy_checkpoint=str(checkpoint),**evidence)
            return result
        model.load_state_dict=types.MethodType(audited_load,model)
        return model

    def local_loader(*a,**kw):
        kw["instantiate_ema"]=False
        kw["load_ema_to_reg"]=False
        kw["skip_load_model"]=False
        kw["experiment_opts"]=list(kw.get("experiment_opts") or [])+["model.config.tokenizer.vae_pth="+args.vae_checkpoint]
        with defer_unused_config_paths(checkpoint_db,lambda uri: log.emit("deferred_unused_config_path",uri=uri)):
            result=original_loader(*a,**kw)
        checked=validate_offline_model_config(result[1],policy_checkpoint=checkpoint,vae_checkpoint=args.vae_checkpoint)
        log.emit("offline_model_configuration_validated",**checked)
        return result

    base_get_model=official.get_model
    def get_model(cfg):
        result=base_get_model(cfg)
        if not state.get("policy_weight_load"):
            raise RuntimeError("Official model constructor did not load verified policy weights; refusing random/skip-load inference")
        if pilot:
            state["profile"]=DiagnosticProfile(result[0],args,log)
        elif not args.functional_smoke:
            state["profile"]=Profile(result[0],args,log)
        else:
            log.emit("model_loaded",functional_smoke=True,diagnostic_hooks_installed=False,
                     clean_benchmark=False,policy_checkpoint=str(checkpoint),vae_checkpoint=args.vae_checkpoint)
        return result
    official.get_model=get_model
    base_action=official.get_action
    def save_diagnostic_frame(frame_id,query_id=None):
        if not pilot or state["last_obs"] is None:return
        import numpy as np
        import imageio.v2 as imageio
        profile=state["profile"];obs=state["last_obs"]
        images=[np.asarray(obs[key])[::-1] if cfg.flip_images else np.asarray(obs[key])
                for key in ("robot0_eye_in_hand_image","agentview_image")]
        rgb=np.ascontiguousarray(np.concatenate(images,axis=1));digest=hashlib.sha256(rgb.tobytes()).hexdigest()
        existing=next((row for row in profile.trace["observations"] if row["actual_control_step"]==frame_id),None)
        if existing is not None:
            if existing["rgb_sha256"]!=digest:raise ValueError("Two observations disagree at the same actual control frame")
            if query_id is not None and query_id not in existing["source_query_ids"]:existing["source_query_ids"].append(query_id)
        else:
            path=Path(args.out)/("cosmos_frame_%06d.png"%frame_id);imageio.imwrite(path,rgb)
            profile.trace["observations"].append({"path":path.name,"actual_control_step":frame_id,
                "sim_time":state["sim_time"],"settling_steps_excluded":10,"rgb_sha256":digest,
                "source_query_ids":[] if query_id is None else [query_id],"camera_order":["wrist","primary"],
                "scope":"actual observed simulator frame; realized endpoint reference, never generated-future pixel GT"})
        profile._flush_trace()
    def get_action(*a,**kw):
        bounds.before_policy()
        if pilot:save_diagnostic_frame(bounds.control_steps,bounds.policy_calls+1)
        try:
            if args.functional_smoke:result=base_action(*a,**kw)
            elif pilot:result=state["profile"].call(base_action,*a,source_frame_id=bounds.control_steps,sim_time=state["sim_time"],**kw)
            else:result=state["profile"].call(base_action,*a,**kw)
        except Exception as exc:
            log.emit("policy_failed",error=repr(exc));raise
        action_shape=validate_policy_actions(result)
        bounds.policy_returned()
        log.emit("policy_actions_received",real_policy_calls=bounds.policy_calls,
                 action_shape=action_shape,
                 formal_kpi=False)
        return result
    official.get_action=get_action
    base_env=official.get_libero_env
    def get_env(*a,**kw):
        env,description=base_env(*a,**kw)
        state["envs"].append(env)
        original_step=env.step
        def step(action):
            result=original_step(action)
            state["last_obs"]=result[0]
            state["sim_time"]=float(env.sim.data.time) if hasattr(env,"sim") else None
            try:
                bounds.action_executed()
            finally:
                if bounds.actions_active and bounds.control_steps%4==0:
                    log.emit("control_progress",actual_control_steps=bounds.control_steps,
                             real_policy_calls=bounds.policy_calls,formal_kpi=False)
                if pilot and bounds.actions_active and bounds.control_steps in (16,32):save_diagnostic_frame(bounds.control_steps)
            return result
        env.step=step
        return env,description
    official.get_libero_env=get_env
    base_task=official.run_task
    def run_task(*a,**kw):
        task_id=a[2] if len(a)>2 else kw["task_id"]
        if task_id not in args.tasks:
            return (a[8] if len(a)>8 else kw.get("total_episodes",0),a[9] if len(a)>9 else kw.get("total_successes",0))
        state["task"]=task_id
        if state["profile"] is not None:state["profile"].task=task_id
        return base_task(*a,**kw)
    official.run_task=run_task
    base_episode=official.run_episode
    def run_episode(*a,**kw):
        bounds.begin_episode()
        if state["profile"] is not None and not pilot:
            state["profile"].episode=state["episodes"];state["profile"].previous.clear()
        state["episodes"]+=1
        log.emit("trajectory_started",episode=state["episodes"]-1,task=state["task"])
        result=base_episode(*a,**kw)
        state["completed"]+=1
        log.emit("trajectory_completed",episode=state["episodes"]-1,task=state["task"],
                 completed=state["completed"],functional_smoke=args.functional_smoke)
        return result
    official.run_episode=run_episode
    base_initial_states=official.load_initial_states
    def load_initial_states(*a,**kw):
        with numpy_initial_states_compat():return base_initial_states(*a,**kw)
    official.load_initial_states=load_initial_states
    cfg=official.PolicyEvalConfig(config="cosmos_predict2_2b_480p_libero__inference_only",ckpt_path=str(checkpoint),
        # Upstream converts this repo-relative .py path to an import module;
        # an absolute filesystem path becomes an invalid leading-dot module.
        config_file="cosmos_policy/config/config.py",dataset_stats_path=args.stats,
        t5_text_embeddings_path=args.text_embeddings,task_suite_name=args.suite,num_trials_per_task=args.trials,
        seed=args.seed,deterministic=True,randomize_seed=False,available_gpus="0",use_parallel_inference=False,
        local_log_dir=str(Path(args.out)/"official_logs"),run_id_note="bounded-diagnostic-pilot" if pilot else ("bounded-functional-smoke" if args.functional_smoke else "phase1-real-hooks"),
        use_wandb=False,chunk_size=16,num_open_loop_steps=16,num_denoising_steps_action=5,
        ar_future_prediction=False,ar_value_prediction=False)
    try:
        cosmos_utils.load_model_from_checkpoint=local_loader
        model_loader.instantiate=checked_instantiate
        cosmos_utils.t5_text_embeddings_cache=embeddings
        cosmos_utils.get_t5_embedding_from_cache=cached_text_only
        try:
            result=inspect.unwrap(official.eval_libero)(cfg)
            stopped="official_evaluator_returned"
        except FunctionalSmokeComplete as exc:
            result=None;stopped=str(exc)
        if (args.functional_smoke or pilot) and (bounds.policy_calls<1 or bounds.control_steps<1):
            raise RuntimeError("Functional smoke produced no real policy call/actions; inspect official logs")
        if args.functional_smoke and state["last_obs"] is not None:
            import numpy as np
            import imageio.v2 as imageio
            obs=state["last_obs"]
            imageio.imwrite(Path(args.out)/"cosmos_smoke_observation.png",np.concatenate([
                np.asarray(obs[key])[::-1] for key in ("agentview_image","robot0_eye_in_hand_image")],axis=1))
        pilot_complete=pilot and bounds.policy_calls==2 and bounds.control_steps==args.max_control_steps
        if pilot:
            profile=state["profile"]
            profile.trace.update(real_policy_calls=bounds.policy_calls,actual_control_steps=bounds.control_steps,
                                 settling_steps_excluded=10,
                                 endpoint_references=[profile.semantics.endpoint_reference(source_frame_id=row["source_frame_id"],
                                     executed_frame_ids=range(row["source_frame_id"]+1,min(row["source_frame_id"]+16,bounds.control_steps)+1))
                                     for row in profile.trace["queries"]])
            profile._flush_trace()
        summary={"status":("bounded_diagnostic_pilot_completed" if pilot_complete else "bounded_diagnostic_pilot_incomplete") if pilot else ("bounded_functional_smoke_completed" if args.functional_smoke else "smoke_completed"),
                 "success_rate":None if args.functional_smoke or pilot else float(result),"episodes":state["completed"],
                 "episodes_started":state["episodes"],"suite":args.suite,"tasks":args.tasks,"seed":args.seed,
                 "actual_control_steps":bounds.control_steps,"real_policy_calls":bounds.policy_calls,
                 "full_rollout_completed":False if args.functional_smoke or pilot else True,"stop_reason":stopped,
                 "constraints":CONSTRAINTS,"functional_smoke":args.functional_smoke,"diagnostic_pilot":pilot,"formal_kpi":False,
                 "policy_weight_load":state.get("policy_weight_load"),"precomputed_task_embeddings":embedding_info,
                 "clean_benchmark_requirement_met":False,"oracle_speedup_measured":False,"phase2_gate":"not_passed"}
        if pilot:
            summary.update(validated_capture_count=len(state["profile"].trace["captures"]),
                           diagnostic_trace="cosmos_diagnostic_trace.json",generated_future_pixel_gt_available=False,
                           fmr_available=False,timings_collected=False)
        write_json(Path(args.out)/("cosmos_pilot_summary.json" if pilot else "cosmos_smoke_summary.json"),summary)
        log.emit(("pilot_completed" if pilot_complete else "pilot_incomplete") if pilot else "smoke_completed",**summary)
        return 0 if not pilot or pilot_complete else 3
    finally:
        cosmos_utils.load_model_from_checkpoint=original_loader
        model_loader.instantiate=original_instantiate
        cosmos_utils.t5_text_embeddings_cache=original_cache
        cosmos_utils.get_t5_embedding_from_cache=original_cached_lookup
        official.get_model=base_get_model;official.get_action=base_action
        official.get_libero_env=base_env;official.run_task=base_task;official.run_episode=base_episode
        official.load_initial_states=base_initial_states
        if pilot and state["profile"] is not None:state["profile"].close()
        for env in state["envs"]:
            try:env.close()
            except Exception:pass


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["preflight","smoke"])
    p.add_argument("--repo",default=str(Path(__file__).resolve().parents[1] / "upstream/cosmos-policy"))
    p.add_argument("--libero-root",default=str(Path(__file__).resolve().parents[1] / "upstream/LIBERO"))
    p.add_argument("--libero-config",default=str(Path(__file__).resolve().parents[1] / "configs/libero"))
    p.add_argument("--checkpoint",default=str(Path(__file__).resolve().parents[1] / "checkpoints/cosmos-policy-libero/Cosmos-Policy-LIBERO-Predict2-2B.pt"))
    p.add_argument("--stats",default=str(Path(__file__).resolve().parents[1] / "checkpoints/cosmos-policy-libero/libero_dataset_statistics.json"))
    p.add_argument("--text-embeddings",default=str(Path(__file__).resolve().parents[1] / "checkpoints/cosmos-policy-libero/libero_t5_embeddings.pkl"))
    p.add_argument("--vae-checkpoint",default=str(Path(__file__).resolve().parents[1] / "checkpoints/cosmos-predict2/tokenizer/tokenizer.pth"))
    p.add_argument("--vae-verification",default=str(Path(__file__).resolve().parents[1] / "monitor/artifacts/cosmos-vae-verification.json"))
    bounded=p.add_mutually_exclusive_group()
    bounded.add_argument("--functional-smoke",action="store_true",help="Bounded actual inference and simulator actions without diagnostic hooks or timing KPI")
    bounded.add_argument("--diagnostic-pilot",action="store_true",help="Exactly two real model queries and 17..32 actions with private actual Key/noise/attention captures")
    p.add_argument("--max-policy-calls",type=int)
    p.add_argument("--max-control-steps",type=int)
    p.add_argument("--out",required=True)
    p.add_argument("--suite",choices=["libero_spatial","libero_object","libero_goal","libero_10"],default="libero_spatial")
    p.add_argument("--tasks",type=int,nargs="+",default=[0])
    p.add_argument("--trials",type=int,default=1)
    p.add_argument("--seed",type=int,default=195)
    p.add_argument("--layers",type=int,nargs="+",default=[4,12,20])
    p.add_argument("--save-captures",action="store_true")
    args=p.parse_args()
    if args.max_policy_calls is None:args.max_policy_calls=2 if args.diagnostic_pilot else 1
    if args.max_control_steps is None:args.max_control_steps=32 if args.diagnostic_pilot else 12
    for name in ["repo","libero_root","libero_config","checkpoint","stats","text_embeddings","vae_checkpoint","vae_verification","out"]:
        setattr(args,name,str(Path(getattr(args,name)).resolve()))
    if args.mode=="preflight":return 0 if preflight(args)["ready"] else 2
    return smoke(args)

if __name__=="__main__":sys.exit(main())

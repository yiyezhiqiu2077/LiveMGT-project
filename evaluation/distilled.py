"""Run Student, EMA, or Teacher with the shared evaluation runner."""
import argparse
import gc,json,sys,time
from pathlib import Path
import torch

from evaluation.config import check_prefix_profile
from livemgt.distillation.inference import OneStepEditor,load_role,load_components,resolve_halo_profile
from livemgt.distillation.origin import sha256,weight_files


def protocol_config(args,benchmark=None):
    config=_ORIGINAL_GENERATION_CONFIG(args,benchmark)
    if args.dimo_backend in ('student','ema'):
        checkpoint=Path(args.checkpoint)
        identity_file=checkpoint/('COMPLETE' if (checkpoint/'COMPLETE').is_file() else 'export.json')
        cache_enabled=args.num_inference_steps>1
        config.update(model_protocol=('region_dimo_independent_categorical_one_step' if not cache_enabled
                                      else 'region_dimo_maskgit_cosine_context_cache'),
            dimo_model=args.dimo_backend,r_init=args.dimo_r_init,noise_emb_perturb=0.0,
            guidance_scale=1.0,num_inference_steps=args.num_inference_steps,
            disable_reference_kv_cache=not cache_enabled,
            disable_condition_kv_cache=not cache_enabled,
            cache_protocol='first_forward_approximate_context_snapshot' if cache_enabled else 'disabled',
            checkpoint_manifest_sha256=sha256(identity_file))
        identity=json.loads(identity_file.read_text())
        profile_path=checkpoint/'config.json' if (checkpoint/'export.json').is_file() else checkpoint.parent/'teacher/config.json'
        profile=json.loads(profile_path.read_text())
        config.update(resolve_halo_profile(profile,args.sparse_target_halo))
        config.update(cache_conditioning=profile.get('cache_conditioning'),
                      condition_cache_threshold=profile.get('condition_cache_threshold'),
                      reference_kv_cache_threshold=None)
        config['training_recipe']=identity.get('config')
        config['source_metadata']=identity.get('metadata',identity.get('source_metadata'))
    else:
        config.update(model_protocol='teacher_iterative_benchmark',dimo_model='teacher')
        folder=Path(args.checkpoint) if args.checkpoint else Path(args.model_path)/'editmgt'
        if (folder/'transformer/config.json').is_file():folder=folder/'transformer'
        if (folder/'config.json').is_file():
            config['teacher_checksums']={p.name:sha256(p) for p in [folder/'config.json',*weight_files(folder)]}
            config['teacher_source_profile']=json.loads((folder/'config.json').read_text())
    return config


class StudentRunner:
    def __init__(self,args):
        self.args,self.warmed_up=args,False
        model,origin=load_role(args.checkpoint,args.dimo_backend)
        check_prefix_profile(model.config, args)
        precision='bf16' if args.bf16 else 'no'
        device=torch.device(args.device)
        components=load_components(args.model_path,device,precision)
        self.editor=OneStepEditor(model,*components,device=device,precision=precision,
            resolution=args.resolution,halo=args.sparse_target_halo,r_init=args.dimo_r_init,
            lora_part_enable=origin['config'].get('lora_part_enable',True),
            num_inference_steps=args.num_inference_steps,context_cache=args.num_inference_steps>1)
        self.metadata=dict(backend=args.dimo_backend,model_origin=origin,torch_version=str(torch.__version__),
            device=str(device),device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
            precision=precision,warmup_generations_per_process=args.warmup,
            model_protocol=('region_dimo_independent_categorical_one_step' if args.num_inference_steps==1
                            else 'region_dimo_maskgit_cosine_context_cache'),cfg=1,
            steps=args.num_inference_steps,
            cache='condition_context_first_step' if args.num_inference_steps>1 else 'disabled',
            cache_conditioning=model.config.cache_conditioning,condition_cache_threshold=model.config.condition_cache_threshold,
            **self.editor.halo_profile,
            benchmark_time_scope='synchronized pipeline including image-to-tensor, encoders, source VQ, Student forwards and VQ decode; excludes native image resize and mask preparation')

    def generate(self,source,mask,instruction,seed):
        device=self.editor.device
        def forward():return self.editor.edit(source,mask,instruction,seed=seed,
                         preserve_unmasked_pixels=self.args.preserve_unmasked_pixels)
        if not self.warmed_up:
            for _ in range(self.args.warmup):forward()
            self.warmed_up=True
        if device.type=='cuda':
            torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        start=time.perf_counter()
        image,info=forward()
        if device.type=='cuda':torch.cuda.synchronize(device)
        elapsed=time.perf_counter()-start-info['outside_pipeline_seconds']
        info.update(inference_seconds=elapsed,execution=self.metadata,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None)
        return image,info

    def close(self):
        del self.editor
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()


from evaluation.runner import generation_config as _ORIGINAL_GENERATION_CONFIG


def parse_args(argv=None):
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--benchmark',choices=['magicbrush','inter_edit','pie_bench'],required=True)
    p.add_argument('--backend',choices=['student','ema','teacher'],default='student')
    p.add_argument('--r-init',type=float,default=1.0)
    p.add_argument('--sparse-target-halo',type=int,default=None)
    own,remaining=p.parse_known_args(argv)
    if own.sparse_target_halo is not None:
        if own.sparse_target_halo<0:p.error('--sparse-target-halo must be nonnegative')
        remaining.extend(['--sparse-target-halo',str(own.sparse_target_halo)])
    if own.benchmark=='inter_edit':from evaluation import inter_edit as entry
    elif own.benchmark=='pie_bench':from evaluation import pie_bench as entry
    else:from evaluation import magicbrush as entry
    args=entry.parse_args(argv=remaining)
    args.dimo_backend,args.dimo_r_init=own.backend,own.r_init
    if own.backend!='teacher':
        # Upstream defaults to zero; DiMO must distinguish omission from CLI 0.
        args.sparse_target_halo=own.sparse_target_halo
        if (args.guidance_scale!=1 or args.num_inference_steps not in (1,2,4) or args.negative_prompt!=''
                or args.reference_strength!=1 or args.mask_mode!='provided' or args.vanilla
                or (args.num_inference_steps==1 and args.cache_first_step)
                or (args.num_inference_steps>1 and (not args.cache_first_step or args.disable_reference_kv_cache
                    or args.disable_condition_kv_cache or own.r_init!=1))):
            p.error('Student/EMA require CFG=1, provided mask, reference strength 1; one step disables caches, 2/4 steps require --cache-first-step with caches enabled and r_init=1')
        if args.num_inference_steps==1:
            args.disable_reference_kv_cache=True
            args.disable_condition_kv_cache=True
    args.generation_config_factory = protocol_config
    if own.backend != "teacher":
        args.runner_factory = StudentRunner
    return args,entry


def main():
    args,entry=parse_args(sys.argv[1:])
    return entry.main(args)


if __name__=='__main__':raise SystemExit(main())

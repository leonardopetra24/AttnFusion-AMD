#!/usr/bin/env python3
"""New isolated primary replay. Historical artifacts remain read-only. GPU required."""
import argparse
import json
import sys
from pathlib import Path
import platform
import subprocess
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'tools'))
from prepare_dataset import preflight, sha


def isolated_root(root, dataset, kind, binding, create):
    root=Path(root).resolve(); dataset=Path(dataset).resolve()
    if any(root==x or x in root.parents or root in x.parents for x in (ROOT,dataset)):
        raise ValueError('Output root must be outside the repository and dataset, and disjoint from both.')
    marker=root/'C3_NEW_REPLAY.json'
    payload={'kind':kind,'status':'NEW_REPLAY_NOT_HISTORICAL','binding':binding}
    if marker.is_file():
        if json.loads(marker.read_text())!=payload: raise ValueError('Replay provenance mismatch; choose a new root.')
    elif create and not root.exists():
        root.mkdir(parents=True); marker.write_text(json.dumps(payload,indent=2)+'\n')
    else: raise ValueError('Use a new root or an existing C3 replay root with matching provenance.')
    return root


def runtime_binding(dataset):
    import torch,torchvision,numpy,pandas,PIL
    info=preflight(dataset)
    return {'dataset':str(dataset),'train_validation_sha256':{k:v for k,v in info['staged_sha256'].items() if k.startswith(('train/','validation/'))},'python':platform.python_version(),'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'numpy':numpy.__version__,'pandas':pandas.__version__,'Pillow':PIL.__version__}


def strict_complete(runner, safe, cfg, digest):
    for model in cfg.model_names:
        for seed in cfg.training_seeds:
            folder=runner.run_dir(Path(cfg.run_root),model,seed)
            if not safe.validated_complete(folder/'best_model.pt',folder/'complete.json',digest,model,seed):
                raise RuntimeError(f'Final test remains locked: {model}, seed {seed} not verified.')


def test_input_binding(dataset):
    info=preflight(dataset,('test',))
    return {k:v for k,v in info['staged_sha256'].items() if k.startswith('test/')}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['train','evaluate']); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--run-root',type=Path,required=True); p.add_argument('--unlock-final-test',action='store_true'); a=p.parse_args()
    if (a.mode=='evaluate')!=a.unlock_final_test: p.error('Use --unlock-final-test only with evaluate; training never evaluates.')
    import amd23_scenario_b_runner as runner
    import amd23_scenario_b_safe_io as safe
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required; no training was started.')
    subprocess.run([sys.executable,str(ROOT/'code/verify_checksums.py')],check=True)
    dataset=a.dataset.resolve(); binding=runtime_binding(dataset); binding['launcher_sha256']=sha(__file__)
    root=isolated_root(a.run_root,dataset,'primary',binding,a.mode=='train')
    cfg=runner.TrainConfig(split_root=str(dataset),run_root=str(root),cache_images_locally=False,max_new_runs_per_session=15)
    if a.mode=='train':
        if (root/'FINAL_HELD_OUT_TEST').exists(): raise RuntimeError('Training prohibited after final evaluation starts.')
        # Original safe I/O uses /content/amd23_verified_checkpoint_stage; run on Colab or an equivalent writable path.
        safe.run_unattended(runner,cfg,mirror_best=True,compact_resume_after_complete=True)
        _,manifest_sha=runner.verify_manifest(cfg); _,digest=runner.init_experiment(cfg,manifest_sha); strict_complete(runner,safe,cfg,digest)
    else:
        _,manifest_sha=runner.verify_manifest(cfg); _,digest=runner.init_experiment(cfg,manifest_sha)
        strict_complete(runner,safe,cfg,digest) # BEFORE checking test files
        test_hashes=test_input_binding(dataset)
        test_marker=root/'C3_TEST_INPUTS.json'
        if test_marker.exists():
            if json.loads(test_marker.read_text())!=test_hashes: raise RuntimeError('Test input bytes differ from first evaluation attempt.')
        else:
            if (root/'FINAL_HELD_OUT_TEST').exists(): raise RuntimeError('Existing final output lacks C3 test input provenance.')
            runner.atomic_json(test_marker,test_hashes)
        runner.final_test_evaluation(cfg,explicitly_unlock=True)

if __name__=='__main__': main()

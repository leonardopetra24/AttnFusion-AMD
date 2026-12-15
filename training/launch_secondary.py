#!/usr/bin/env python3
"""Execute a NEW secondary replay using verified archived cells, with explicit adaptations."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from secondary_source import cells, EXPECTED
from launch_training import ROOT, runtime_binding, isolated_root, strict_complete, test_input_binding
from prepare_dataset import preflight, sha, load_master


def replace_once(s, old, new):
    if s.count(old)!=1: raise ValueError(f'Unexpected archived source: {old[:80]}')
    return s.replace(old,new,1)


def adapted_sources(dataset,primary,secondary,primary_digest,mode):
    s=cells()
    for old,new in [('/content/drive/MyDrive/AMD23_SCENARIO_B_OUTPUT_ID11215',str(dataset)),('/content/drive/MyDrive/AMD23_SCENARIO_B_TRAINING_ID11215',str(primary)),('/content/drive/MyDrive/AMD23_SCENARIO_B_SECONDARY_SEED42_ID11215',str(secondary))]:
        s[2]=replace_once(s[2],repr(old),repr(new))
    s[2]=replace_once(s[2],'UNLOCK_FINAL_TEST = True','UNLOCK_FINAL_TEST = False')
    # Source identity distinguishes adapted execution from archived code; lock includes this wrapper and path configuration.
    source_id=hashlib.sha256((EXPECTED+sha(__file__)).encode()).hexdigest()
    s[8]=replace_once(s[8],'2f4fb68815ed1e64994502a1a4e64ee3588e315c7f44f82aec92d198eb8b6b65',source_id)
    s[8]=replace_once(s[8],'Primary original experiment digest remains untouched:', 'Historical reference digest (not the new primary replay):')
    s[9]=replace_once(s[9],"Path('/content/amd23_secondary_stage')",f"Path(tempfile.gettempdir()) / {'amd23_c3_secondary_'+hashlib.sha256(str(secondary).encode()).hexdigest()[:16]!r}")
    s[14]=replace_once(s[14],"'original_primary_experiment_digest': '428dc3f6162ecd575d4ddd3419da6de3fe2b4acc48c314e9d884f3c9bc72ba01'",f"'new_primary_experiment_digest': {primary_digest!r}")
    # New predictions may legitimately differ; never require the historical 97.66% for a new run.
    old="        if round(accuracy_score(base.y_true_std, base.y_pred_std)*100, 2) != 97.66:\n            raise RuntimeError('The original AttnFusion seed-42 test accuracy differs from the audited 97.66%; stop.')"
    s[16]=replace_once(s[16],old,"        print('New primary replay accuracy:', accuracy_score(base.y_true_std, base.y_pred_std))")
    s[16]=replace_once(s[16],"print('Original primary prediction CSV fields:'", "print('New primary prediction CSV fields:'")
    return s


def check_test_ids(frame):
    _,rows=load_master()
    expected={r['sample_id']:(r['class'],int(r['class_index']),Path(r['split_relative_path']).name) for r in rows if r['split']=='test'}
    got={str(r.sample_id):(r.class_name,int(r.label),r.filename) for r in frame.itertuples(index=False)}
    if len(frame)!=299 or got!=expected: raise RuntimeError('Test sample-ID/class/filename mapping is not exact; abort before inference.')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['train','evaluate']); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--primary-root',type=Path,required=True); p.add_argument('--run-root',type=Path,required=True); p.add_argument('--unlock-final-test',action='store_true'); a=p.parse_args()
    if (a.mode=='evaluate')!=a.unlock_final_test: p.error('Use --unlock-final-test only with evaluate.')
    import torch
    import amd23_scenario_b_runner as runner
    import amd23_scenario_b_safe_io as safe
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0): raise RuntimeError('Original secondary protocol requires a Tesla T4 GPU.')
    subprocess.run([sys.executable,str(ROOT/'code/verify_checksums.py')],check=True)
    dataset=a.dataset.resolve(); primary=a.primary_root.resolve(); secondary=a.run_root.resolve()
    if secondary==primary or secondary in primary.parents or primary in secondary.parents: raise ValueError('Use disjoint primary and secondary roots.')
    binding=runtime_binding(dataset); primary_binding=dict(binding,launcher_sha256=sha(ROOT/'training/launch_training.py'))
    isolated_root(primary,dataset,'primary',primary_binding,False)
    lock=json.loads((primary/'experiment_lock.json').read_text()); digest=lock['experiment_digest']
    cfg=runner.TrainConfig(split_root=str(dataset),run_root=str(primary),cache_images_locally=False,max_new_runs_per_session=15)
    _,manifest_sha=runner.verify_manifest(cfg); _,expected=runner.init_experiment(cfg,manifest_sha)
    if expected!=digest: raise RuntimeError('Primary lock mismatch')
    binding.update(primary_root=str(primary),primary_digest=digest,launcher_sha256=sha(__file__),notebook_sha256=EXPECTED)
    isolated_root(secondary,dataset,'secondary',binding,a.mode=='train')
    if a.mode=='train' and (secondary/'FINAL_HELD_OUT_TEST').exists(): raise RuntimeError('Training prohibited after final evaluation starts.')
    source=adapted_sources(dataset,primary,secondary,digest,a.mode)
    ns={'__name__':'__main__','display':print}
    def run(i): exec(compile(source[i],f'adapted-secondary-cell-{i}','exec'),ns)
    for i in (2,3,4,6,7,8,9,10): run(i)
    if a.mode=='train': run(11); return
    if any(ns['verify_completed'](slug,verbose=False) is None for slug in ns['MODEL_SEQUENCE']): raise RuntimeError('Secondary final test locked: 6/6 validated checkpoints required.')
    strict_complete(runner,safe,cfg,digest)
    # New primary final predictions must already exist and match this lock; no pairing to archived predictions.
    marker=json.loads((primary/'FINAL_HELD_OUT_TEST/FINAL_TEST_COMPLETE.json').read_text())
    if marker['experiment_digest']!=digest or marker['manifest_sha256']!=manifest_sha: raise RuntimeError('New primary final output identity mismatch')
    if json.loads((primary/'C3_TEST_INPUTS.json').read_text())!=test_input_binding(dataset): raise RuntimeError('Primary and secondary test image bytes differ.')
    ns['UNLOCK_FINAL_TEST']=True
    run(13); check_test_ids(ns['TEST_DF']); run(14); run(16)
    if not (secondary/'FINAL_HELD_OUT_TEST/secondary_paired_vs_attnfusion_seed42.csv').is_file(): raise RuntimeError('Paired comparison did not complete.')

if __name__=='__main__': main()

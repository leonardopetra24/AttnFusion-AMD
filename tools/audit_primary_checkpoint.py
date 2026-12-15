#!/usr/bin/env python3
"""Read-only check of a supplied primary best checkpoint + completion + history."""
import argparse
import csv
import json
import math
from pathlib import Path
from prepare_dataset import sha
HISTORICAL_DIGEST='428dc3f6162ecd575d4ddd3419da6de3fe2b4acc48c314e9d884f3c9bc72ba01'


def audit(folder, model, seed, digest):
    import torch
    folder=Path(folder); best=folder/'best_model.pt'; complete=folder/'complete.json'; history=folder/'training_history.csv'
    meta=json.loads(complete.read_text()); ckpt=torch.load(best,map_location='cpu',weights_only=True)
    if meta.get('completed') is not True or meta.get('model')!=model or int(meta['seed'])!=seed or meta['experiment_digest']!=digest: raise ValueError('Completion identity mismatch')
    if ckpt['model_name']!=model or int(ckpt['training_seed'])!=seed or ckpt['experiment_digest']!=digest or not ckpt.get('model_state'): raise ValueError('Checkpoint identity/state mismatch')
    with history.open(newline='') as f: rows=list(csv.DictReader(f))
    if [int(r['epoch']) for r in rows]!=list(range(1,int(meta['epochs_completed'])+1)) or not rows: raise ValueError('Incomplete/nonsequential epoch history')
    epoch=None; loss=float('inf'); since=0
    for r in rows:
        v=float(r['validation_loss']); e=int(r['epoch'])
        if not math.isfinite(v): raise ValueError('Nonfinite validation loss')
        if since>=5 or e>50: raise ValueError('Training exceeded protocol stopping rule')
        improved=v<loss-1e-12
        if 'is_new_best' in r and r['is_new_best'].lower() not in ({'true','1'} if improved else {'false','0'}): raise ValueError('History best flag disagrees with selection rule')
        if improved: epoch,loss,since=e,v,0
        else: since+=1
    if len(rows)<50 and since<5: raise ValueError('Completion recorded before max epochs or early stopping')
    if not (epoch==int(meta['best_epoch'])==int(ckpt['epoch'])) or not all(math.isclose(loss,float(x),abs_tol=1e-6,rel_tol=0) for x in (meta['best_validation_loss'],ckpt['validation_loss'])): raise ValueError('Best epoch/loss mismatch among checkpoint, completion and history')
    return {'status':'PASS_INTERNAL_CHECKPOINT_SELECTION_CONSISTENCY','model':model,'seed':seed,'experiment_digest':digest,'best_epoch':epoch,'best_validation_loss':loss,'sha256':{p.name:sha(p) for p in (best,complete,history)},'limits':'Does not establish historical file identity, pixel equivalence, or regenerate predictions.'}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--folder',required=True,type=Path); p.add_argument('--model',default='AttnFusion-AMD'); p.add_argument('--seed',default=42,type=int); p.add_argument('--digest',default=HISTORICAL_DIGEST); a=p.parse_args(); print(json.dumps(audit(a.folder,a.model,a.seed,a.digest),indent=2))

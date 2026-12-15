#!/usr/bin/env python3
"""CPU smoke test of the archived 11 architectures (not trained inference)."""
import gc
import sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'training'))
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import amd23_scenario_b_runner as runner
from secondary_source import cells


def main():
    torch.set_num_threads(2); torch.manual_seed(42)
    print(f'torch={torch.__version__}; torchvision={torchvision.__version__}; CPU; random weights; synthetic zero input')
    ns=dict(torch=torch,nn=nn,F=F,models=models,CFG=SimpleNamespace(image_size=224))
    src=cells()
    for i in (6,7): exec(compile(src[i],f'original-secondary-cell-{i}','exec'),ns)
    tests=[(name,lambda name=name:runner.build_model(name,pretrained=False),n) for name,n in zip(runner.MODELS,[4012672,27823204,31834336,32113060,36030690])]
    tests += [(name,lambda name=name:ns['build_model'](name,use_pretrained=False),n) for name,n in zip(['resnet50','vgg16','vit_b16','efficientnet_b6','efficientnet_b7','matched_cnn_lstm'],[23516228,134276932,85801732,40744924,63797204,16550052])]
    for name,build,expected in tests:
        model=build().eval(); n=sum(p.numel() for p in model.parameters() if p.requires_grad)
        with torch.inference_mode(): out=model(torch.zeros(1,3,224,224))
        if n!=expected or tuple(out.shape)!=(1,4) or not torch.isfinite(out).all(): raise RuntimeError(f'{name}: unexpected parameter count/output')
        print(f'PASS {name}: {n:,}; shape={tuple(out.shape)}',flush=True); del model,out; gc.collect()
    print('PASS: 11/11 architecture smoke tests; no trained checkpoints or dataset used.')

if __name__=='__main__': main()

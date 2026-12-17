#!/usr/bin/env python3
"""Recompute Scenario B primary statistical results from frozen per-image predictions.

No image loading, model training, checkpoint selection, or tuning occurs here.
The hierarchical paired bootstrap deliberately follows the archived 2026-11-10
AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb statistical kernel,
including RNG stream order (comparator -> metric -> iteration -> seed -> class).
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            confusion_matrix, average_precision_score)
from scipy.stats import binomtest

LABELS = ('AMD', 'Cataract', 'DR', 'Normal')
SEEDS = (42, 123, 2026)
MODELS = ('EfficientNet-B0', 'ConvNeXt-Tiny', 'Static feature fusion',
          'Independent CBAM', 'AttnFusion-AMD')
METRICS = ('accuracy','macro_f1','macro_precision','macro_recall','macro_specificity','macro_auprc')
REQUIRED_PRED = ('sample_id','split_relative_path','true_class_index','true_class',
    'predicted_class_index','predicted_class','model','seed',
    'prob_AMD','prob_Cataract','prob_DR','prob_Normal')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def original_holm(pvals):
    raw=np.asarray(pvals,dtype=float)
    n=raw.size
    ix=np.argsort(raw)
    sorted_adj=np.maximum.accumulate(raw[ix]*(n-np.arange(n)))
    out=np.empty(n,dtype=float)
    out[ix]=np.clip(sorted_adj,0,1)
    return out.tolist()


def metrics(y_true, y_pred, probs):
    acc=float(accuracy_score(y_true,y_pred))
    f1=float(f1_score(y_true,y_pred,labels=[0,1,2,3],average='macro',zero_division=0))
    prec=float(precision_score(y_true,y_pred,labels=[0,1,2,3],average='macro',zero_division=0))
    rec=float(recall_score(y_true,y_pred,labels=[0,1,2,3],average='macro',zero_division=0))
    cm=confusion_matrix(y_true,y_pred,labels=[0,1,2,3])
    sps=[]
    for i in range(4):
        tp=int(cm[i,i]); fn=int(cm[i,:].sum()-tp)
        fp=int(cm[:,i].sum()-tp); tn=int(cm.sum()-tp-fn-fp)
        sps.append(tn/(tn+fp) if tn+fp > 0 else np.nan)
    try:
        aps=[average_precision_score((y_true==i).astype(int),probs[:,i]) for i in range(4)]
        auprc=float(np.mean(aps))
    except ValueError:
        auprc=float('nan')
    return {'accuracy':acc,'macro_f1':f1,'macro_precision':prec,'macro_recall':rec,
            'macro_specificity':float(np.mean(sps)),'macro_auprc':auprc,'n_test':int(len(y_true))}


def load_aligned_predictions(data: Path):
    df=pd.read_csv(data/'test_predictions_all_models.csv')
    assert set(REQUIRED_PRED).issubset(df.columns), f'Missing prediction columns: {set(REQUIRED_PRED)-set(df.columns)}'
    assert len(df)==299*15, f'Expected 4485 rows, got {len(df)}'
    assert set(df['model'])==set(MODELS) and set(df['seed'])==set(SEEDS)
    assert not df.duplicated(['model','seed','sample_id']).any(), 'Duplicate prediction keys'
    baseline=df[(df.model==MODELS[0])&(df.seed==SEEDS[0])]
    ids=baseline.sample_id.tolist()
    assert len(ids)==299 and len(set(ids))==299
    truth=baseline.true_class_index.to_numpy(dtype=int)
    paths=baseline.split_relative_path.tolist()
    assert dict(zip(*np.unique(truth,return_counts=True)))=={0:74,1:75,2:75,3:75}
    pred={}; prob={}; infos=[]
    for name in MODELS:
        for seed in SEEDS:
            block=df[(df.model==name)&(df.seed==seed)].set_index('sample_id').loc[ids].reset_index()
            assert len(block)==299 and set(block.sample_id)==set(ids)
            assert block.true_class_index.to_numpy(dtype=int).tolist()==truth.tolist(), 'Ground-truth mismatch'
            assert block.split_relative_path.tolist()==paths, 'Image path mismatch'
            assert block.true_class.tolist()==[LABELS[int(y)] for y in truth], 'Ground-truth class name mismatch'
            y=block.predicted_class_index.to_numpy(dtype=int)
            p=block[['prob_AMD','prob_Cataract','prob_DR','prob_Normal']].to_numpy(dtype=float)
            assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
            assert np.max(np.abs(p.sum(axis=1)-1))<1e-5
            assert np.array_equal(y,p.argmax(axis=1)), 'Predicted index mismatches probabilities'
            assert block.predicted_class.tolist()==[LABELS[int(x)] for x in y]
            pred[(name,seed)]=y; prob[(name,seed)]=p
            infos.append({'model':name,'seed':seed,'n':len(block),'n_correct':int((y==truth).sum()),
                          'max_softmax_sum_error':float(np.max(np.abs(p.sum(axis=1)-1)))})
    return df,truth,pred,prob,infos


def _fast_macro_f1(y_true, y_pred):
    """4-class macro F1 using 4x4 counts, equal to sklearn labels=[0,1,2,3]."""
    cm=np.bincount(4*y_true+y_pred,minlength=16).reshape(4,4)
    tp=np.diag(cm).astype(float)
    den=cm.sum(axis=0)+cm.sum(axis=1)
    return float(np.mean(np.divide(2*tp,den,out=np.zeros_like(tp),where=den!=0)))


def primary_bootstrap(predictions,labels,iterations=2000,seed=11215):
    rng=np.random.default_rng(seed)
    result=[]
    cls_idx=[np.flatnonzero(labels==i) for i in range(4)]
    if any(len(ii)==0 for ii in cls_idx):
        raise ValueError('Bootstrap requires each of the four classes to be present.')
    seeds=SEEDS
    for name in MODELS:
        if name=='AttnFusion-AMD': continue
        for metric in ('accuracy','macro_f1'):
            values=[]
            for s in seeds:
                prop=predictions[('AttnFusion-AMD',s)]
                comp=predictions[(name,s)]
                values.append(metrics(labels,prop,np.eye(4)[prop])[metric]-
                              metrics(labels,comp,np.eye(4)[comp])[metric])
            point=float(np.mean(values))
            samples=np.empty(iterations,dtype=float)
            for it in range(iterations):
                sampled_seeds=rng.integers(0,3,size=3)
                deltas=[]
                for seed_index in sampled_seeds:
                    ss=seeds[seed_index]
                    index=np.concatenate([rng.choice(ii,size=len(ii),replace=True) for ii in cls_idx])
                    target=labels[index]
                    p=predictions[('AttnFusion-AMD',ss)][index]
                    q=predictions[(name,ss)][index]
                    if metric=='accuracy':
                        deltas.append(float(np.mean(target==p)-np.mean(target==q)))
                    else:
                        deltas.append(float(_fast_macro_f1(target,p)
                                            -_fast_macro_f1(target,q)))
                samples[it]=np.mean(deltas)
            ci_low,ci_high=np.percentile(samples,[2.5,97.5])
            p_low=(int(np.count_nonzero(samples<=0))+1)/(iterations+1)
            p_high=(int(np.count_nonzero(samples>=0))+1)/(iterations+1)
            p_raw=min(1.0,2.0*min(p_low,p_high))
            result.append({'comparator':name,'metric':metric,'delta_pp':point*100,
                           'ci_low_pp':ci_low*100,'ci_high_pp':ci_high*100,
                           'bootstrap_two_sided_p_raw':p_raw,'seed_count':3,'bootstrap_iterations':iterations})
    for metric in ('accuracy','macro_f1'):
        positions=[i for i,row in enumerate(result) if row['metric']==metric]
        adj=original_holm([result[i]['bootstrap_two_sided_p_raw'] for i in positions])
        for i,p in zip(positions,adj):result[i]['bootstrap_holm_p']=p
    return pd.DataFrame(result)


def primary_mcnemar(predictions,labels):
    rows=[]
    for comp in MODELS:
        if comp=='AttnFusion-AMD':continue
        for seed in SEEDS:
            a=predictions[('AttnFusion-AMD',seed)]==labels
            b=predictions[(comp,seed)]==labels
            b01=int(np.logical_and(a,~b).sum())
            b10=int(np.logical_and(~a,b).sum())
            discordant=b01+b10
            p=float(binomtest(b01,discordant,0.5).pvalue) if discordant else 1.0
            rows.append({'comparator':comp,'seed':seed,
                         'attnfusion_correct_comp_wrong':b01,'attnfusion_wrong_comp_correct':b10,
                         'raw_p':p,'accuracy_delta_pp':float((a.mean()-b.mean())*100),
                         'discordant_pairs':discordant})
    d=pd.DataFrame(rows)
    d['holm_adjusted_p_12_tests']=original_holm(d['raw_p'].tolist())
    return d


def close_check(a:pd.DataFrame,b:pd.DataFrame,keys,label,atol=1e-10):
    assert len(a)==len(b),f'{label}: row count mismatch'
    aa=a.set_index(keys).sort_index();bb=b.set_index(keys).sort_index()
    assert aa.index.equals(bb.index),f'{label}: key mismatch'
    for col in bb.columns:
        if col not in aa.columns: raise AssertionError(f'{label}: missing column {col}')
        if pd.api.types.is_numeric_dtype(bb[col]):
            lv=aa[col].to_numpy(dtype=float);rv=bb[col].to_numpy(dtype=float)
            if not np.allclose(lv,rv,rtol=0,atol=atol,equal_nan=True):
                i=np.argmax(np.abs(lv-rv));raise AssertionError(f'{label} col {col}, row {i}: {lv[i]} != {rv[i]}')
        elif not aa[col].equals(bb[col]):
            raise AssertionError(f'{label}: value mismatch in {col}')
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'data'/'primary_original')
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'reproduction_outputs'/'primary')
    p.add_argument('--skip-bootstrap',action='store_true',help='Faster diagnostic mode; does NOT qualify as complete verification.')
    args=p.parse_args();d=args.data;o=args.output;o.mkdir(parents=True,exist_ok=True)
    df,labels,pred,probs,infos=load_aligned_predictions(d)
    metrics_rows=[]
    for model in MODELS:
        for seed in SEEDS:
            row=metrics(labels,pred[(model,seed)],probs[(model,seed)])
            row.update({'model':model,'seed':seed})
            metrics_rows.append(row)
            cm=confusion_matrix(labels,pred[(model,seed)],labels=[0,1,2,3])
            slug=model.lower().replace('-','_').replace(' ','_')
            orig_cm=pd.read_csv(d/f'confusion_{slug}_seed_{seed}.csv').set_index('true_class')
            assert orig_cm.index.tolist()==list(LABELS),f'{model}/{seed}: confusion label mismatch'
            assert orig_cm.columns.tolist()==list(LABELS)
            assert np.array_equal(cm,orig_cm.to_numpy()),f'{model}/{seed}: confusion mismatch'
    metrics_df=pd.DataFrame(metrics_rows)
    metrics_df.to_csv(o/'per_seed_metrics_recomputed.csv',index=False,float_format='%.17g')
    orig_metrics=pd.read_csv(d/'per_seed_test_metrics.csv')
    orig_metrics_noepoch=orig_metrics.drop(columns=['checkpoint_epoch'])
    close_check(metrics_df,orig_metrics_noepoch,['model','seed'],'per-seed metrics',1e-12)
    summary=[]
    for model in MODELS:
        sub=metrics_df[metrics_df['model']==model]
        row={'model':model,'seeds':3,'n_test':299}
        for name in METRICS:
            row[f'{name}_mean_pct']=sub[name].mean()*100
            row[f'{name}_sd_pct']=sub[name].std(ddof=1)*100
        summary.append(row)
    summary_df=pd.DataFrame(summary)
    summary_df.to_csv(o/'three_seed_summary_recomputed.csv',index=False,float_format='%.17g')
    orig_summary=pd.read_csv(d/'three_seed_test_summary.csv')
    close_check(summary_df,orig_summary,['model'],'three-seed summary',1e-11)
    mc=primary_mcnemar(pred,labels)
    mc.to_csv(o/'exact_mcnemar_recomputed.csv',index=False,float_format='%.17g')
    close_check(mc,pd.read_csv(d/'exact_mcnemar_12_tests_holm.csv'),['comparator','seed'],'McNemar',1e-12)
    bootstrap_status='skipped'
    if not args.skip_bootstrap:
        bt=primary_bootstrap(pred,labels)
        bt.to_csv(o/'hierarchical_paired_bootstrap_recomputed.csv',index=False,float_format='%.17g')
        close_check(bt,pd.read_csv(d/'hierarchical_paired_bootstrap.csv'),['comparator','metric'],'bootstrap',1e-10)
        bootstrap_status='verified'
    origin=json.loads((d/'FINAL_TEST_COMPLETE.json').read_text())
    assert origin['test_size']==299 and origin['models_evaluated']==15
    info={'status':'PASS' if bootstrap_status=='verified' else 'PARTIAL',
          'scope':'recomputation of reported evaluation statistics from the archived sample-level primary predictions',
          'n_unique_test_images':len(labels), 'model_seed_runs':15,'model_image_decisions':len(df),
          'class_counts':{LABELS[i]:int(np.count_nonzero(labels==i)) for i in range(4)},
          'metrics_15_runs':'PASS', 'confusion_matrices_15':'PASS',
          'summary_5_models':'PASS','exact_mcnemar_12':'PASS','bootstrap_8':bootstrap_status,
          'experiment_digest_as_declared':origin['experiment_digest'],
          'prediction_csv_sha256':digest(d/'test_predictions_all_models.csv'),
          'evaluation_date_as_declared':origin['completed_at_utc'],
          'scope_notes':['Primary evaluation contains three training seeds.','The held-out partition is image-level; patient/eye-level independence is not established by the available identifiers.','This script recomputes evaluation statistics from archived sample-level predictions; it does not regenerate neural-network weights.']}
    (o/'verification_summary.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(info,indent=2))
    return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print('VERIFICATION FAILED:',repr(exc),file=sys.stderr)
        raise

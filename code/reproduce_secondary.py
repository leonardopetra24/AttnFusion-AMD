#!/usr/bin/env python3
"""Recompute all six exploratory seed-42 comparisons from 1,794 sample predictions.

Does not train models, load fundus images, inspect weights, or claim external
validation. Recomputes 6 confusion matrices, accuracy/macro-F1/macro-AUPRC,
paired b/c, two-sided exact McNemar, Holm correction, and 2,000-bootstrap CIs.
Random stream/order follows the original historical secondary notebook.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score
from reproduce_primary import LABELS, metrics, original_holm, _fast_macro_f1

SEQ=('resnet50','vgg16','vit_b16','efficientnet_b6','efficientnet_b7','matched_cnn_lstm')
PROBCOLS=['prob_amd','prob_cataract','prob_dr','prob_normal']


def numeric_equal(got,expected,key,atol=1e-9):
    if not np.isclose(float(got),float(expected),rtol=0,atol=atol):
        raise AssertionError(f'{key}: {got} != {expected}')


def main():
    root=Path(__file__).resolve().parents[1]
    data=root/'data'/'secondary_original'
    p1=root/'data'/'primary_original'/'test_predictions_all_models.csv'
    secondary=pd.read_csv(data/'secondary_predictions_1794.csv',dtype={'sample_id':str})
    primary=pd.read_csv(p1,dtype={'sample_id':str})
    primary=primary[(primary.model=='AttnFusion-AMD')&(primary.seed==42)].copy()
    assert len(primary)==299 and primary.sample_id.is_unique
    primary=primary.set_index('sample_id')
    assert len(secondary)==299*6 and set(secondary.model)==set(SEQ)
    assert secondary.seed.unique().tolist()==[42]
    expected_counts={0:74,1:75,2:75,3:75}
    assert secondary.groupby('model').size().to_dict()=={name:299 for name in SEQ}
    assert not secondary.duplicated(['model','seed','sample_id']).any()
    marker=json.loads((data/'FINAL_TEST_COMPLETE.json').read_text())
    assert marker['n_models']==6 and marker['n_images']==299 and marker['n_predictions']==1794
    report_metrics=pd.read_csv(data/'secondary_single_seed_test_metrics.csv')
    report_pairs=pd.read_csv(data/'secondary_paired_vs_attnfusion_seed42.csv')
    assert set(report_metrics.model)==set(SEQ) and set(report_pairs.comparator)==set(SEQ)
    rng=np.random.default_rng(11215)
    output_metrics=[]; output_pairs=[]; max_p_error=0.0
    primary_correct=primary.predicted_class_index.to_numpy(dtype=int)
    assert int((primary.predicted_class_index==primary.true_class_index).sum())==292
    for slug in SEQ:
        # Preserve original CSV row order; it sets the paired-bootstrap RNG indices.
        frame=secondary[secondary.model==slug].copy()
        assert len(frame)==299 and frame.sample_id.is_unique
        assert set(frame.sample_id)==set(primary.index)
        anchor=primary.loc[frame.sample_id]
        assert frame.y_true.tolist()==anchor.true_class_index.to_list(),f'{slug}: ground truth mismatch'
        assert frame.true_class.tolist()==[LABELS[y] for y in frame.y_true],f'{slug}: class names'
        assert frame.pred_class.tolist()==[LABELS[y] for y in frame.y_pred],f'{slug}: predictions'
        expected_keys=[p.split('/',1)[1].lower() for p in anchor.split_relative_path]
        assert frame.sample_key.tolist()==expected_keys,f'{slug}: source path mismatch'
        yt=frame.y_true.to_numpy(dtype=int);pc=frame.y_pred.to_numpy(dtype=int)
        pa=anchor.predicted_class_index.to_numpy(dtype=int)
        assert dict(zip(*np.unique(yt,return_counts=True)))==expected_counts
        probs=frame[PROBCOLS].to_numpy(dtype=float)
        assert np.all(np.isfinite(probs)) and (probs>=0).all() and (probs<=1).all()
        err=float(np.max(np.abs(probs.sum(1)-1)))
        max_p_error=max(max_p_error,err)
        assert err < 1e-5 and np.array_equal(probs.argmax(1),pc),f'{slug}: probability mismatch'
        met=metrics(yt,pc,probs)
        reported=report_metrics[report_metrics.model==slug].iloc[0]
        for key in ('accuracy','macro_f1','macro_precision','macro_recall','macro_specificity','macro_auprc'):
            numeric_equal(met[key],reported[key],f'{slug}: {key}',1e-8)
        assert int(reported.n_test)==299
        cm=confusion_matrix(yt,pc,labels=list(range(4)))
        orig_cm=pd.read_csv(data/f'confusion_{slug}_seed_42.csv',index_col=0)
        assert orig_cm.index.tolist()==list(LABELS) and orig_cm.columns.tolist()==list(LABELS)
        assert np.array_equal(cm,orig_cm.to_numpy()),f'{slug}: confusion discrepancy'
        output_metrics.append({'model':slug,'seed':42,'n_test':299,'correct':int(np.trace(cm)),**{k:met[k] for k in met if k!='n_test'}})
        aok=(pa==yt);bok=(pc==yt)
        b=int(np.logical_and(aok,~bok).sum());c=int(np.logical_and(~aok,bok).sum())
        prob=1.0 if b+c==0 else float(binomtest(min(b,c),b+c,0.5).pvalue)
        class_indices=[np.where(yt==k)[0] for k in range(4)]
        acc_diff=[];f1_diff=[]
        for _ in range(2000):
            ii=np.concatenate([rng.choice(idxs,size=len(idxs),replace=True) for idxs in class_indices])
            acc_diff.append(100*((pa[ii]==yt[ii]).mean()-(pc[ii]==yt[ii]).mean()))
            f1_diff.append(100*(_fast_macro_f1(yt[ii],pa[ii])-_fast_macro_f1(yt[ii],pc[ii])))
        row={
            'comparator':slug,'n_paired':299,
            'b_attn_correct_comp_wrong':b,'c_attn_wrong_comp_correct':c,
            'raw_mcnemar_p':prob,
            'delta_accuracy_pp':100*((pa==yt).mean()-(pc==yt).mean()),
            'acc_delta_ci95_low_pp':float(np.quantile(acc_diff,.025)),
            'acc_delta_ci95_high_pp':float(np.quantile(acc_diff,.975)),
            'delta_macro_f1_pp':100*(f1_score(yt,pa,average='macro')-f1_score(yt,pc,average='macro')),
            'f1_delta_ci95_low_pp':float(np.quantile(f1_diff,.025)),
            'f1_delta_ci95_high_pp':float(np.quantile(f1_diff,.975)),
        }
        reported_pair=report_pairs[report_pairs.comparator==slug].iloc[0]
        for k,v in row.items():
            if k=='comparator': continue
            numeric_equal(v,reported_pair[k],f'{slug}: {k}',1e-9)
        output_pairs.append(row)
    adj=original_holm([row['raw_mcnemar_p'] for row in output_pairs])
    for row,p in zip(output_pairs,adj):
        row['holm_adjusted_mcnemar_p']=p
        reported_pair=report_pairs[report_pairs.comparator==row['comparator']].iloc[0]
        numeric_equal(p,reported_pair['holm_adjusted_mcnemar_p'],row['comparator']+' Holm',1e-12)
    out=root/'reproduction_outputs'/'secondary';out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(output_metrics).to_csv(out/'secondary_metrics_recomputed.csv',index=False,float_format='%.17g')
    pd.DataFrame(output_pairs).to_csv(out/'secondary_paired_tests_recomputed.csv',index=False,float_format='%.17g')
    status={'status':'PASS','scope':'recomputation of secondary single-seed metrics and statistics from archived sample-level predictions',
        'models':len(SEQ),'unique_images':299,'prediction_rows':len(secondary),'seed':42,
        'confusion_matrices_verified':6,'paired_comparisons_verified':6,
        'exact_mcnemar_holm':'PASS','paired_bootstrap_iterations':2000,
        'bootstrap_intervals_accuracy_and_macro_f1':'PASS',
        'class_distribution':{LABELS[k]:v for k,v in expected_counts.items()},
        'probability_sum_max_error':max_p_error,
        'scope_notes':['The six-model secondary comparison is post hoc, exploratory, and uses seed 42.','This script recomputes evaluation statistics from archived sample-level predictions; it does not regenerate neural-network weights.','The held-out partition is image-level; patient/eye-level independence is not established by the available identifiers.']}
    (out/'secondary_verification_summary.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(status,indent=2))

if __name__=='__main__':main()

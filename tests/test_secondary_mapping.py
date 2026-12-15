"""Test adapted sample-ID and pairing logic using metadata/prediction fixtures only."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import sys
import re
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'training'),str(ROOT/'tools')]
from launch_secondary import adapted_sources, check_test_ids
import pandas as pd
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score,f1_score

class TestSecondaryMapping(unittest.TestCase):
    def test_exact_mapping(self):
        dataset=ROOT/'data/derived_manifests'; src=adapted_sources(dataset,Path('/tmp/primary'),Path('/tmp/secondary'),'fixture','evaluate')
        m=pd.read_csv(dataset/'test_manifest.csv',dtype={'sample_id':str}); filenames=m.split_relative_path.map(lambda p:Path(p).name)
        frame=pd.DataFrame({'filename':filenames,'sample_key':m['class'].str.lower()+'/'+filenames.str.lower(),'class_name':m['class'],'label':m.class_index})
        ns={'UNLOCK_FINAL_TEST':True,'verify_completed':lambda *a,**k:True,'MODEL_SEQUENCE':['fixture']*6,'scan_split':lambda s:frame.copy(),'DATA_ROOT':dataset,'pd':pd,'Path':Path,'CLASS_NAMES':('AMD','Cataract','DR','Normal'),'canonical_class':lambda s:{'amd':'AMD','dr':'DR','cataract':'Cataract','normal':'Normal'}[s.lower()] if s.lower() in {'amd','dr','cataract','normal'} else _invalid(s),'SplitImageDataset':lambda *a:None,'EVAL_TRANSFORM':None,'DataLoader':lambda *a,**k:None,'CFG':SimpleNamespace(eval_batch_size=16,num_workers=0),'seed_worker':None}
        exec(compile(src[13],'fixture-secondary-cell-13','exec'),ns); check_test_ids(ns['TEST_DF'])
        bad=ns['TEST_DF'].copy(); bad.loc[0,'sample_id']='invalid'
        with self.assertRaises(RuntimeError): check_test_ids(bad)
    def test_pairing_not_conditioned_on_historical_accuracy(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); pri=base/'primary'; sec=base/'secondary'; (pri/'FINAL_HELD_OUT_TEST').mkdir(parents=True); (sec/'FINAL_HELD_OUT_TEST').mkdir(parents=True)
            p=pd.read_csv(ROOT/'data/primary_original/test_predictions_all_models.csv',dtype={'sample_id':str}); p=p[(p.model=='AttnFusion-AMD')&(p.seed==42)].copy(); i=p[p.true_class==p.predicted_class].index[0]; p.loc[i,'predicted_class']='Normal' if p.loc[i,'true_class']!='Normal' else 'AMD'; p.to_csv(pri/'FINAL_HELD_OUT_TEST/test_predictions_all_models.csv',index=False)
            # Altered prediction is a test fixture only; no experiment output is retained.
            q=pd.read_csv(ROOT/'data/secondary_original/secondary_predictions_1794.csv',dtype={'sample_id':str}); q.to_csv(sec/'FINAL_HELD_OUT_TEST/secondary_predictions_1794.csv',index=False); (sec/'FINAL_HELD_OUT_TEST/FINAL_TEST_COMPLETE.json').write_text('{}')
            src=adapted_sources(base/'dataset',pri,sec,'fixture','evaluate'); ns=dict(Path=Path,pd=pd,np=np,accuracy_score=accuracy_score,f1_score=f1_score,binomtest=binomtest,PRIMARY_ROOT=pri,SECONDARY_ROOT=sec,UNLOCK_FINAL_TEST=True,MODEL_SEQUENCE=q.model.unique().tolist(),CLASS_TO_INDEX={'AMD':0,'Cataract':1,'DR':2,'Normal':3},canonical_class=lambda s:s,CFG=SimpleNamespace(bootstrap_seed=11215,bootstrap_iterations=8),display=lambda x:None)
            exec(compile(src[16],'fixture-secondary-cell-16','exec'),ns)
            out=pd.read_csv(sec/'FINAL_HELD_OUT_TEST/secondary_paired_vs_attnfusion_seed42.csv'); self.assertEqual(len(out),6); self.assertTrue((out.n_paired==299).all())

def _invalid(s): raise ValueError(s)

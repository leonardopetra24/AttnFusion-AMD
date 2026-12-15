import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'training')]
from prepare_dataset import load_master,derive_into,stage,preflight,sha,SPLITS,relative,add_test
from launch_training import isolated_root
from launch_secondary import adapted_sources

class TestC3(unittest.TestCase):
    def test_derived_manifests(self):
        fields,rows=load_master()
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d); derive_into(dest,fields,rows)
            for s,n in zip(SPLITS,(1495,200,299)):
                p=dest/f'{s}_manifest.csv'
                with p.open(newline='') as f: got=list(csv.DictReader(f))
                self.assertEqual(got,[r for r in rows if r['split']==s]); self.assertEqual(len(got),n)
                self.assertEqual(sha(p),sha(ROOT/'data/derived_manifests'/p.name))
    def test_stage_and_tamper(self):
        _,rows=load_master()
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); source=base/'source'; dest=base/'staged'
            for r in rows:
                p=source/r['original_relative_path']; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(('synthetic fixture '+r['sample_id']).encode())
            stage(source,dest,SPLITS)
            self.assertEqual(len(preflight(dest,SPLITS)['staged_sha256']),1994)
            test=next(r for r in rows if r['split']=='test'); t=dest/'split_images'/test['split_relative_path']; t.unlink()
            preflight(dest) # training does not inspect held-out files
            with self.assertRaises(ValueError): preflight(dest,('test',))
            train=next(r for r in rows if r['split']=='train'); p=dest/'split_images'/train['split_relative_path']; p.write_bytes(b'changed')
            with self.assertRaises(ValueError): preflight(dest)
            p.write_bytes((source/train['original_relative_path']).read_bytes())
            extra=p.parent/'extra.jpg'; extra.write_bytes(b'extra')
            with self.assertRaises(ValueError): preflight(dest)
            extra.unlink(); preflight(dest)
            with self.assertRaises(ValueError): stage(source,dest,SPLITS)
            with self.assertRaises(ValueError): relative('../escape.jpg')
    def test_train_only_and_missing_source(self):
        _,rows=load_master()
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); source=base/'source'; source.mkdir(); dest=base/'stage'
            with self.assertRaises(FileNotFoundError): stage(source,dest,SPLITS[:2])
            self.assertFalse(dest.exists())
            for r in rows:
                if r['split']=='test': continue
                p=source/r['original_relative_path']; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b'fixture')
            stage(source,dest,SPLITS[:2]); self.assertFalse((dest/'split_images/test').exists()); preflight(dest)
            with self.assertRaises(FileNotFoundError): add_test(source,dest)
            for r in rows:
                if r['split']!='test': continue
                p=source/r['original_relative_path']; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b'heldout fixture')
            add_test(source,dest); preflight(dest,SPLITS)
            with self.assertRaises(ValueError): add_test(source,dest)
    def test_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); data=p/'dataset'; data.mkdir(); run=p/'run'
            with self.assertRaises(ValueError): isolated_root(data/'outputs',data,'primary',{},True)
            isolated_root(run,data,'primary',{'test':'binding'},True)
            isolated_root(run,data,'primary',{'test':'binding'},False)
            with self.assertRaises(ValueError): isolated_root(run,data,'primary',{'test':'changed'},True)
            hist=p/'historical'; hist.mkdir()
            with self.assertRaises(ValueError): isolated_root(hist,data,'primary',{},True)
    def test_secondary_source(self):
        s=adapted_sources(Path('/tmp/data'),Path('/tmp/primary'),Path('/tmp/secondary'),'testdigest','train')
        self.assertIn('UNLOCK_FINAL_TEST = False',s[2]); self.assertIn("'new_primary_experiment_digest': 'testdigest'",s[14]); self.assertNotIn('!= 97.66',s[16])
        for i in (2,3,4,6,7,8,9,10,11,13,14,16): compile(s[i],str(i),'exec')

if __name__=='__main__': unittest.main()

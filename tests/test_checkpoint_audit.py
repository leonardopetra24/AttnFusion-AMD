import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'tools'))
from audit_primary_checkpoint import audit,HISTORICAL_DIGEST
import torch

class TestCheckpointAudit(unittest.TestCase):
    def test_epoch_consistency(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); model='AttnFusion-AMD'; seed=42; digest=HISTORICAL_DIGEST
            rows=[{'epoch':i,'validation_loss':1 if i==1 else 2,'is_new_best':i==1} for i in range(1,7)]
            with (p/'training_history.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            m={'completed':True,'model':model,'seed':seed,'experiment_digest':digest,'epochs_completed':6,'best_epoch':1,'best_validation_loss':1}
            (p/'complete.json').write_text(json.dumps(m)); torch.save({'model_name':model,'training_seed':seed,'experiment_digest':digest,'epoch':1,'validation_loss':1,'model_state':{'dummy':torch.zeros(1)}},p/'best_model.pt')
            self.assertEqual(audit(p,model,seed,digest)['best_epoch'],1)
            m['best_epoch']=2; (p/'complete.json').write_text(json.dumps(m))
            with self.assertRaises(ValueError): audit(p,model,seed,digest)

if __name__=='__main__': unittest.main()

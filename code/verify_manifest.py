#!/usr/bin/env python3
"""Verify byte-exact split manifest, partitions and concordant primary/secondary test IDs."""
import hashlib, json
from pathlib import Path
import pandas as pd
from reproduce_primary import LABELS

EXPECTED_SHA='ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659'
COUNTS={'train':[370,375,375,375], 'validation':[50,50,50,50],'test':[74,75,75,75]}

def main():
    root=Path(__file__).resolve().parents[1]
    path=root/'data'/'manifest'/'split_manifest_v1.csv'
    actual_sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual_sha==EXPECTED_SHA,f'Manifest raw SHA mismatch: {actual_sha}'
    manifest=pd.read_csv(path,dtype={'sample_id':str,'split_id':str,'split_seed':str})
    assert len(manifest)==1994 and manifest.sample_id.is_unique and manifest.split_relative_path.is_unique
    assert manifest.split_seed.eq('11215').all()
    assert manifest.split_id.eq('attnfusion_holdout_11215_v1_seed11215').all()
    for split, expected in COUNTS.items():
        part=manifest[manifest.split==split]
        assert len(part)==sum(expected)
        assert part.groupby('class').size().reindex(LABELS).tolist()==expected
        assert (part['class_index']==part['class'].map({c:i for i,c in enumerate(LABELS)})).all()
    test=manifest[manifest.split=='test'].set_index('sample_id')
    primary=pd.read_csv(root/'data'/'primary_original'/'test_predictions_all_models.csv',dtype={'sample_id':str})
    secondary=pd.read_csv(root/'data'/'secondary_original'/'secondary_predictions_1794.csv',dtype={'sample_id':str})
    p0=primary[(primary.model=='AttnFusion-AMD')&(primary.seed==42)].set_index('sample_id')
    assert len(p0)==len(test)==299 and set(p0.index)==set(test.index)
    assert (p0.loc[test.index].split_relative_path.to_numpy()==test.split_relative_path.to_numpy()).all()
    assert (p0.loc[test.index].true_class_index.to_numpy()==test.class_index.to_numpy()).all()
    assert secondary.groupby(['model','seed']).size().eq(299).all()
    for model,frame in secondary.groupby('model'):
        assert set(frame.sample_id)==set(test.index)
        anchor=test.loc[frame.sample_id]
        assert (anchor.class_index.to_numpy()==frame.y_true.to_numpy()).all(),f'{model}: truth mismatch'
    result={'status':'PASS','master_manifest_rows':1994,'raw_sha256':actual_sha,
        'partition_sizes':{s:sum(v) for s,v in COUNTS.items()},
        'test_unique_images':299,'primary_prediction_rows':len(primary),
        'secondary_prediction_rows':len(secondary),
        'primary_and_secondary_image_and_label_identity':'PASS',
        'caveat':'Original manifest includes Google Drive absolute paths and image filenames; author must approve public release.'}
    out=root/'reproduction_outputs'/'manifest';out.mkdir(parents=True,exist_ok=True)
    (out/'manifest_verification_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Verify byte-exact split manifest, partitions and concordant primary/secondary test IDs."""
import hashlib, json
from pathlib import Path
import pandas as pd
from reproduce_primary import LABELS

EXPECTED_SHA='ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659'
COUNTS={'train':[370,375,375,375], 'validation':[50,50,50,50],'test':[74,75,75,75]}
PARTITION_MANIFEST_SHA256={
    'train_manifest.csv':'a5e5db492fb7c251b28e3e677187cc50d41d5f21ebb6364efac59e48a7ed3fc1',
    'validation_manifest.csv':'baef70345ea7d1cb27c14a37f93dd14cef60e12973392b937fc824a6b96123cf',
    'test_manifest.csv':'672177e0246f5f712ce765a89ec691671b986a9b1e133db345c3a571e931c0e9',
}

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
    # The three author-supplied partition manifests must be exact row subsets
    # of the byte-locked master manifest, not newly randomized replacements.
    partition_manifest_status={}
    for split,filename in [('train','train_manifest.csv'),('validation','validation_manifest.csv'),('test','test_manifest.csv')]:
        part_path=root/'data'/'manifest'/filename
        part_sha=hashlib.sha256(part_path.read_bytes()).hexdigest()
        assert part_sha==PARTITION_MANIFEST_SHA256[filename],f'{filename}: SHA-256 mismatch {part_sha}'
        supplied=pd.read_csv(part_path,dtype={'sample_id':str,'split_id':str,'split_seed':str})
        expected=manifest[manifest.split==split].reset_index(drop=True)
        assert supplied.equals(expected),f'{filename} is not an exact ordered subset of the canonical master manifest'
        assert len(supplied)==sum(COUNTS[split]),f'{filename}: wrong row count'
        partition_manifest_status[filename]={'rows':len(supplied),'sha256':part_sha,'exact_master_subset':'PASS'}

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
        'partition_manifests':partition_manifest_status,
        'path_provenance':'Historical Colab/Google Drive path fields are preserved in the canonical author-supplied manifest; portable reconstruction uses split_relative_path.'}
    out=root/'reproduction_outputs'/'manifest';out.mkdir(parents=True,exist_ok=True)
    (out/'manifest_verification_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()

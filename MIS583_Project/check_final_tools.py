"""Synthetic checks for data provenance, test filtering, summaries and error alignment."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from final_utils import LABELS, load_frame, metrics, sha256, write_json
from summarize_results import aggregate, collect
from analyze_errors import export_errors
from run_experiments import matches


def main():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);data=root/'data';data.mkdir()
        raw=pd.DataFrame({'id':['a','b','c','d'],'comment_text':['hello','bad','nice','rude']})
        for label in LABELS:
            raw[label]=[0,1,0,1]
        raw.to_csv(data/'train.csv',index=False)
        raw[['id','comment_text']].to_csv(data/'test.csv',index=False)
        test=raw[['id']+LABELS].iloc[[3,2,1,0]].copy()
        test.loc[test.id.eq('c'),'threat']=-1
        test.to_csv(data/'test_labels.csv',index=False)
        hashes={p.name:sha256(p) for p in data.glob('*.csv')}
        runs=[]
        for seed in [42,43]:
            run=root/f'seed{seed}';run.mkdir();adapter=run/'best_adapter';adapter.mkdir()
            cfg={'method':'baseline','label_order':LABELS,'seed':seed,'model':'google-bert/bert-base-uncased',
                 'resolved_model_revision':'a'*40,'epochs':3,'max_train':2,'max_length':256,'lr':1e-4,
                 'batch_size':4,'accumulation':8,'split_seed':42,'lambda_max':1.,'gamma':1.,'epsilon':.1,
                 'beta':.5,'no_confidence':False,'no_class':False}
            write_json(run/'config.json',cfg)
            write_json(adapter/'adapter_config.json',{'modules_to_save':['classifier']})
            (adapter/'adapter_model.safetensors').write_bytes(b'synthetic-placeholder-not-a-real-model')
            write_json(run/'thresholds.json',{k:.5 for k in LABELS})
            write_json(run/'data_summary.json',{'source_sha256':hashes,'train':{'n':2},'validation':{'n':2}})
            pd.DataFrame({'id':['c','d']}).to_csv(run/'train_ids.csv',index=False)
            pd.DataFrame({'id':['b','a']}).to_csv(run/'validation_ids.csv',index=False)
            frame=load_frame(data,run,'validation')
            assert frame.id.tolist()==['b','a'], 'Manifest order must be preserved.'
            tf=load_frame(data,run,'test')
            assert tf.id.tolist()==['a','b','d'], 'ID join or -1 filtering is wrong.'
            assert tf.toxic.tolist()==[0,1,1], 'Shuffled test-label IDs were not joined correctly.'
            y=frame[LABELS].to_numpy(dtype=np.float32)
            prob=np.tile([[.9],[.1]],(1,6))
            np.savez_compressed(run/'validation_predictions.npz',y=y,p=prob)
            m=metrics(y,prob)
            assert m['macro_f1']==1 and m['micro_f1']==1 and m['mean_roc_auc']==1
            write_json(run/'metrics.json',{'validation_05':m,'validation_tuned':m})
            runs.append(run)
            settings={**cfg,'name':'baseline','revision':'a'*40,'versions':None}
            assert matches(run,settings,hashes)
            assert not matches(run,{**settings,'seed':99},hashes)
            assert not matches(run,{**settings,'versions':{'torch':'different'}},hashes)
        frame,per,manifest=collect(runs,epochs=3,max_train=2,seeds=[42,43])
        summary=aggregate(frame,[42,43,44])
        assert set(summary.seed_n)=={2}
        assert set(summary.missing_expected_seeds)=={'44'}
        assert np.all(summary.macro_f1_std==0)
        try:
            collect([runs[0],runs[0]])
            raise AssertionError('Duplicate seeds must be rejected.')
        except ValueError as e:
            assert 'Duplicate seed' in str(e)
        f=load_frame(data,runs[0],'validation')
        y=f[LABELS].to_numpy(dtype=np.float32)
        wrong=np.tile([[.1],[.9]],(1,6))
        errors=export_errors(f,y,wrong,np.full(6,.5),1)
        assert len(errors)==12
        assert errors.loc[errors.error_type.eq('false_negative'),'id'].eq('b').all()
        try:
            export_errors(f,y[::-1],wrong,np.full(6,.5),1)
            raise AssertionError('Misaligned labels must fail.')
        except ValueError:
            pass
        # Check-only must inspect local files without importing Transformers or executing a model.
        subprocess.run([sys.executable,str(Path(__file__).with_name('evaluate.py')),
                        '--run',str(runs[0]),'--data',str(data),'--split','test','--check-only'],check=True)
        # Corrupted source version must never silently be used for evaluation.
        with (data/'train.csv').open('a') as out:
            out.write('\n')
        try:
            load_frame(data,runs[0],'validation')
            raise AssertionError('Changed source must fail.')
        except ValueError as e:
            assert 'differs' in str(e)
    print('PASS: ID alignment, -1 filtering, source hashes, metrics, duplicate seeds, mean/std, error examples, and evaluation preflight.')


if __name__=='__main__':
    main()

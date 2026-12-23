"""Export actual false-positive/false-negative comments, with checked ID/label alignment."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from final_utils import LABELS, load_frame, thresholds_for


def export_errors(frame,y,prob,thresholds,limit):
    if len(frame)!=len(y) or prob.shape!=y.shape or y.shape[1]!=6:
        raise ValueError('Prediction dimensions do not match the evaluation data.')
    if not np.array_equal(frame[LABELS].to_numpy(),y):
        raise ValueError('Prediction labels do not match ID-aligned CSV labels.')
    rows=[]
    for k,label in enumerate(LABELS):
        positive=prob[:,k]>=thresholds[k]
        cases={'false_positive':np.flatnonzero((y[:,k]==0)&positive),
               'false_negative':np.flatnonzero((y[:,k]==1)&~positive)}
        for kind,indices in cases.items():
            # Most confident errors first: high FP probability, low FN probability.
            order=np.argsort(prob[indices,k],kind='stable')
            if kind=='false_positive':
                order=order[::-1]
            for i in indices[order[:limit]]:
                rows.append({'id':frame.id.iloc[i],'label':label,'error_type':kind,
                             'true_value':int(y[i,k]),'probability':float(prob[i,k]),
                             'threshold':float(thresholds[k]),'comment_text':frame.comment_text.iloc[i]})
    return pd.DataFrame(rows,columns=['id','label','error_type','true_value','probability','threshold','comment_text'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--data',required=True)
    p.add_argument('--split',choices=['validation','test'],default='validation')
    p.add_argument('--threshold',choices=['frozen','0.5'],default='frozen')
    p.add_argument('--limit',type=int,default=5,help='Examples per label and error type.')
    a=p.parse_args()
    if a.limit<1:
        p.error('limit must be positive')
    run=Path(a.run)
    frame=load_frame(a.data,run,a.split)
    predpath=run/f'evaluation/{a.split}/predictions.npz'
    if not predpath.exists() and a.split=='validation':
        predpath=run/'validation_predictions.npz'
    if not predpath.exists():
        raise FileNotFoundError('Run evaluate.py for this split first.')
    with np.load(predpath,allow_pickle=False) as data:
        y,prob=data['y'],data['p']
        if 'ids' in data and not np.array_equal(data['ids'].astype(str),frame.id.to_numpy(dtype=str)):
            raise ValueError('Prediction IDs differ from evaluation data order.')
    thresholds=thresholds_for(run) if a.threshold=='frozen' else np.full(6,.5)
    result=export_errors(frame,y,prob,thresholds,a.limit)
    out=run/'analysis';out.mkdir(exist_ok=True)
    path=out/f'{a.split}_errors_{a.threshold}.csv'
    result.to_csv(path,index=False,encoding='utf-8-sig')
    print(f'{len(result)} examples exported: {path}')
    print('These are selected diagnostic examples, not a random estimate of error prevalence.')


if __name__=='__main__':
    main()

"""Separate cohorts/hyperparameters before averaging; reject duplicated seeds."""
import argparse
from pathlib import Path
import pandas as pd
from final_utils import (LABELS, cohort, discover_runs, experiment_key, method_name,
                         read_json, stable_key, write_json)


def collect(runs, epochs=None, max_train=None, seeds=None):
    rows, per_rows, manifest, seen = [], [], {}, {}
    for run in runs:
        run=Path(run)
        cfg=read_json(run/'config.json')
        if cfg.get('label_order')!=LABELS:
            raise ValueError(f'Unexpected labels: {run}')
        if epochs is not None and cfg['epochs']!=epochs:
            continue
        if max_train is not None and cfg['max_train']!=max_train:
            continue
        if seeds is not None and cfg['seed'] not in seeds:
            continue
        design=cohort(cfg,run)
        group=stable_key(design)
        variant=stable_key(experiment_key(cfg))
        key=(group,variant,cfg['seed'])
        if key in seen:
            raise ValueError(f'Duplicate seed for the same design/settings: {seen[key]} AND {run}. Select one, do not average duplicate reruns.')
        seen[key]=str(run)
        manifest[group]=design
        original=read_json(run/'metrics.json')
        cases={'validation_05':original['validation_05'],'validation_tuned':original['validation_tuned']}
        test=run/'evaluation/test/metrics.json'
        if test.exists():
            from final_utils import check_run,sha256
            _,weight=check_run(run)
            report=read_json(test)
            if (report['fingerprint']['weights']!=sha256(weight) or
                report['fingerprint']['thresholds']!=sha256(run/'thresholds.json') or
                report['fingerprint']['config']!=sha256(run/'config.json') or
                report['fingerprint']['data_summary']!=sha256(run/'data_summary.json')):
                raise ValueError(f'Stale test evaluation: {run}')
            cases['test_05']=report['fixed_05']
            cases['test_frozen_thresholds']=report['frozen_thresholds']
        for setting,m in cases.items():
            base={'cohort':group,'variant':variant,'method':method_name(cfg),'seed':cfg['seed'],
                  'setting':setting,'run':str(run),'gpu':cfg.get('gpu'),
                  'train_n':design['train_n'],'validation_n':design['validation_n'],
                  **{k:cfg[k] for k in ['lambda_max','gamma','epsilon','beta']}}
            rows.append({**base,**{k:m[k] for k in ['macro_f1','micro_f1','mean_roc_auc']},
                         'training_plus_epoch_validation_seconds':original.get('training_and_epoch_validation_seconds'),
                         'peak_allocated_gpu_mb':original.get('peak_allocated_gpu_mb')})
            for label in LABELS:
                per_rows.append({**base,'label':label,**m['per_label'][label]})
    return pd.DataFrame(rows),pd.DataFrame(per_rows),manifest


def aggregate(frame,expected):
    if frame.empty:
        raise ValueError('No matching completed runs.')
    output=[]
    for keys,sub in frame.groupby(['cohort','variant','method','setting'],sort=True):
        seeds=sorted(sub.seed.astype(int).tolist())
        row=dict(zip(['cohort','variant','method','setting'],keys))
        row.update(seed_n=len(seeds),seeds=','.join(map(str,seeds)),
                   missing_expected_seeds=','.join(map(str,sorted(set(expected)-set(seeds)))))
        for field in ['macro_f1','micro_f1','mean_roc_auc']:
            row[field+'_mean']=sub[field].mean()
            row[field+'_std']=sub[field].std(ddof=1) if len(sub)>1 else float('nan')
        output.append(row)
    return pd.DataFrame(output)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--roots',nargs='+',required=True,help='Directories to scan, or exact run directories.')
    p.add_argument('--out',required=True)
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--max-train',type=int,default=10000)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    a=p.parse_args()
    frame,per,manifest=collect(discover_runs(a.roots),a.epochs,a.max_train,a.seeds)
    summary=aggregate(frame,a.seeds)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'per_run.csv',index=False)
    per.to_csv(out/'per_label.csv',index=False)
    summary.to_csv(out/'mean_std.csv',index=False)
    write_json(out/'cohorts.json',manifest)
    print(summary.to_string(index=False))
    print('Blank std means only one seed. Different cohort/variant IDs are not pooled. See cohorts.json for settings/data identities.')


if __name__=='__main__':
    main()

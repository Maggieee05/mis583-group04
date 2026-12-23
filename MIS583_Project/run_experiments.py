"""Run only requested jobs; reuse compatible completed runs, never overwrite a failed run."""
import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')

from final_utils import METHODS, check_run, discover_runs, method_name, read_json, sha256, stable_key, write_json


def matches(run, settings, source_hashes):
    cfg = read_json(Path(run)/'config.json')
    if method_name(cfg) != settings['name']:
        return False
    for key in ['model','epochs','max_train','batch_size','accumulation','max_length','seed','split_seed',
                'lr','lambda_max','gamma','epsilon','beta','no_confidence','no_class']:
        if cfg.get(key) != settings[key]:
            return False
    if cfg.get('resolved_model_revision') != settings['revision']:
        return False
    if cfg.get('versions') != settings.get('versions'):
        return False
    saved = read_json(Path(run)/'data_summary.json')['source_sha256']
    if saved != source_hashes:
        return False
    if not (Path(run)/'validation_predictions.npz').is_file():
        return False
    check_run(run)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out-root', required=True)
    p.add_argument('--existing-root', nargs='*', default=[])
    p.add_argument('--methods', nargs='+', choices=METHODS, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--model', default='google-bert/bert-base-uncased')
    p.add_argument('--revision', required=True, help='Pinned commit from your original config.json.')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--max-train', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--max-length', type=int, default=256)
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--lambda-max', type=float, default=1.)
    p.add_argument('--gamma', type=float, default=1.)
    p.add_argument('--epsilon', type=float, default=.1)
    p.add_argument('--beta', type=float, default=.5)
    p.add_argument('--dry-run', action='store_true', help='Print plan and reusable runs without training.')
    p.add_argument('--registry', help='Append completed/reused runs to this explicit selection file.')
    a = p.parse_args()
    if a.revision in ['main','master']:
        p.error('Use the resolved model commit, not main/master.')
    if len(a.seeds) != len(set(a.seeds)) or len(a.methods) != len(set(a.methods)):
        p.error('Duplicate seeds or methods.')
    data, root = Path(a.data).resolve(), Path(a.out_root).resolve()
    for name in ['train.csv','test.csv','test_labels.csv']:
        if not (data/name).is_file():
            raise FileNotFoundError(data/name)
    source_hashes = {path.name:sha256(path) for path in data.glob('*.csv')}
    versions={name:importlib.metadata.version(name) for name in
              ['torch','transformers','peft','numpy','pandas','scikit-learn','iterative-stratification']}
    sources = [Path(x) for x in a.existing_root]
    if root.exists():
        sources.append(root)
    existing = discover_runs(sources) if sources else []
    jobs = []
    def register(job):
        if a.registry and not a.dry_run:
            registry=Path(a.registry)
            values=read_json(registry) if registry.exists() else []
            if not any(x['run']==job['run'] for x in values):
                values.append(job)
            write_json(registry,values)
    for name in a.methods:
        for seed in a.seeds:
            settings = {**vars(a), 'name':name, 'seed':seed,
                        'method':'label' if name in ['label_no_conf','label_no_class'] else name,
                        'no_confidence':name=='label_no_conf', 'no_class':name=='label_no_class',
                        'versions':versions}
            identity = {k:settings[k] for k in ['name','seed','model','revision','epochs','max_train',
                        'batch_size','accumulation','max_length','split_seed','lr','lambda_max','gamma','epsilon','beta']}
            identity['source_hashes'] = source_hashes
            identity['software_versions'] = versions
            dest = root/f'{name}_seed{seed}_{stable_key(identity)}'
            found = [run for run in existing if matches(run, settings, source_hashes)]
            if len(found)>1:
                raise ValueError(f'Multiple eligible runs for {name}, seed {seed}: {found}. Limit --existing-root to the chosen runs.')
            if found:
                jobs.append({'name':name,'seed':seed,'action':'reuse','run':str(found[0])})
                register(jobs[-1])
                print(f'REUSE {name}, seed {seed}: {found[0]}', flush=True)
                continue
            command = [sys.executable,'-u',str(Path(__file__).with_name('train.py')),
                       '--data',str(data),'--out',str(dest),'--method',settings['method']]
            for key in ['model','revision','epochs','max_train','batch_size','accumulation','max_length',
                        'split_seed','lr','lambda_max','gamma','epsilon','beta']:
                command += ['--'+key.replace('_','-'),str(settings[key])]
            command += ['--seed',str(seed)]
            if settings['no_confidence']:
                command.append('--no-confidence')
            if settings['no_class']:
                command.append('--no-class')
            print(f'{"PLAN" if a.dry_run else "TRAIN"} {name}, seed {seed}: {dest}', flush=True)
            job = {'name':name,'seed':seed,'action':'train','run':str(dest),'command':command}
            jobs.append(job)
            if a.dry_run:
                continue
            if dest.exists() and any(dest.iterdir()):
                raise ValueError(f'{dest} contains an incomplete run. Keep its logs and choose a different --out-root; automatic resume is not implemented.')
            root.mkdir(parents=True,exist_ok=True)
            # Keep logs outside the training directory (train.py requires an empty directory).
            logs=root/'_logs'
            logs.mkdir(exist_ok=True)
            with (logs/f'{dest.name}.log').open('w',encoding='utf-8') as log:
                proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                      encoding='utf-8',errors='replace',bufsize=1)
                try:
                    for line in proc.stdout:
                        print(line,end='',flush=True)
                        log.write(line); log.flush()
                    code=proc.wait()
                except BaseException:
                    proc.terminate(); proc.wait()
                    raise
            if code:
                raise subprocess.CalledProcessError(code,command)
            if not matches(dest,settings,source_hashes):
                raise ValueError('Completed run metadata differs from requested settings.')
            existing.append(dest)
            register(job)
            write_json(root/'last_batch.json',jobs)
    if not a.dry_run:
        root.mkdir(parents=True,exist_ok=True)
        write_json(root/'last_batch.json',jobs)
    print(json.dumps(jobs,indent=2),flush=True)


if __name__=='__main__':
    main()

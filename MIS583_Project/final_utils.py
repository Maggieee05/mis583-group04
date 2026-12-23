"""Data, metrics and provenance helpers; usable without loading BERT."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

LABELS = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
METHODS = ['baseline', 'two_pass', 'class_bce', 'rdrop', 'sample', 'label', 'label_no_conf', 'label_no_class']


def read_json(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def ids_hash(ids):
    return hashlib.sha256(json.dumps(list(map(str, ids)), separators=(',', ':')).encode()).hexdigest()


def method_name(config):
    if config['method'] == 'label':
        if config.get('no_confidence') and config.get('no_class'):
            return 'label_no_both'
        if config.get('no_confidence'):
            return 'label_no_conf'
        if config.get('no_class'):
            return 'label_no_class'
    return config['method']


def metrics(y, p, thresholds=0.5):
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 6:
        raise ValueError('Expected matching N x 6 labels/probabilities.')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid labels or probabilities.')
    pred = p >= thresholds
    per, aucs = {}, []
    for k, name in enumerate(LABELS):
        both = len(np.unique(y[:, k])) == 2
        auc = float(roc_auc_score(y[:, k], p[:, k])) if both else None
        if auc is not None:
            aucs.append(auc)
        per[name] = {
            'f1': float(f1_score(y[:, k], pred[:, k], zero_division=0)),
            'precision': float(precision_score(y[:, k], pred[:, k], zero_division=0)),
            'recall': float(recall_score(y[:, k], pred[:, k], zero_division=0)),
            'roc_auc': auc,
            'ap': float(average_precision_score(y[:, k], p[:, k])) if both else None,
            'positive_n': int(y[:, k].sum()), 'predicted_positive_n': int(pred[:, k].sum()),
        }
    return {
        'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
        'micro_f1': float(f1_score(y, pred, average='micro', zero_division=0)),
        'mean_roc_auc': float(np.mean(aucs)) if len(aucs) == 6 else None,
        'valid_auc_labels': len(aucs), 'per_label': per,
    }


def thresholds_for(run):
    values = read_json(Path(run) / 'thresholds.json')
    if set(values) != set(LABELS):
        raise ValueError('Threshold names do not match the six labels.')
    result = np.array([values[k] for k in LABELS], dtype=float)
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise ValueError('Invalid thresholds.')
    return result


def check_source(data, recorded, names):
    for name in names:
        path = Path(data) / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if name not in recorded:
            raise ValueError(f'No recorded source hash for {name}; establish provenance before evaluation.')
        if sha256(path) != recorded[name]:
            raise ValueError(f'{name} differs from the training run; do not mix dataset versions.')


def load_frame(data, run, split):
    data, run = Path(data), Path(run)
    summary = read_json(run / 'data_summary.json')
    if split == 'validation':
        check_source(data, summary['source_sha256'], ['train.csv'])
        raw = pd.read_csv(data / 'train.csv', dtype={'id': str})
        ids = pd.read_csv(run / 'validation_ids.csv', dtype=str)['id']
        if ids.duplicated().any() or raw.id.duplicated().any():
            raise ValueError('Duplicate IDs in validation manifest or source CSV.')
        frame = pd.DataFrame({'id': ids}).merge(raw, on='id', how='left', validate='one_to_one', indicator=True)
        if not frame['_merge'].eq('both').all():
            raise ValueError('Validation IDs are missing from train.csv.')
        frame = frame.drop(columns='_merge')
    elif split == 'test':
        check_source(data, summary['source_sha256'], ['test.csv', 'test_labels.csv'])
        texts = pd.read_csv(data / 'test.csv', dtype={'id': str})
        labels = pd.read_csv(data / 'test_labels.csv', dtype={'id': str})
        frame = texts.merge(labels, on='id', how='inner', validate='one_to_one')
        frame = frame[frame[LABELS].isin([0, 1]).all(axis=1)].copy()
    else:
        raise ValueError(split)
    if len(frame) == 0 or not frame[LABELS].isin([0, 1]).all().all():
        raise ValueError('No valid evaluation rows, or invalid annotations.')
    frame['comment_text'] = frame.comment_text.fillna('').astype(str).str.strip()
    return frame.reset_index(drop=True)


def check_run(run):
    run = Path(run)
    config = read_json(run / 'config.json')
    if config.get('label_order') != LABELS:
        raise ValueError('Run label order differs from this implementation.')
    adapter = run / 'best_adapter'
    adapter_cfg = read_json(adapter / 'adapter_config.json')
    weights = [p for p in [adapter / 'adapter_model.safetensors', adapter / 'adapter_model.bin'] if p.is_file()]
    if len(weights) != 1:
        raise ValueError('Expected exactly one adapter weight file.')
    if not any('classifier' in k for k in (adapter_cfg.get('modules_to_save') or [])):
        raise ValueError('Saved adapter must include the trained classifier head.')
    thresholds_for(run)
    return config, weights[0]


def discover_runs(roots):
    found = set()
    for root in map(Path, roots):
        if not root.is_dir():
            raise FileNotFoundError(root)
        for cfg in ([root / 'config.json'] if (root / 'config.json').exists() else root.rglob('config.json')):
            run = cfg.parent
            if (run / 'metrics.json').is_file() and (run / 'train_ids.csv').is_file():
                found.add(run.resolve())
    return sorted(found, key=str)


def cohort(config, run):
    """Fields that must agree for a matched comparison across methods/seeds."""
    run = Path(run)
    summary = read_json(run / 'data_summary.json')
    result = {k: config.get(k) for k in ['model', 'resolved_model_revision', 'epochs', 'max_length',
              'lr', 'batch_size', 'accumulation', 'split_seed']}
    for split in ['train', 'validation']:
        ids = pd.read_csv(run / f'{split}_ids.csv', dtype=str)['id']
        result[split + '_ids'] = ids_hash(ids)
        result[split + '_n'] = len(ids)
    result['source_hashes'] = summary['source_sha256']
    result['software_versions'] = config.get('versions')
    return result


def experiment_key(config):
    return {k: config.get(k) for k in ['method', 'lambda_max', 'gamma', 'epsilon', 'beta',
                                      'no_confidence', 'no_class']}


def stable_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16]

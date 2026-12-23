import os
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
"""BERT-LoRA Jigsaw baseline and weighted consistency experiments."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from losses import class_weights, consistency_coefficient, objective

LABELS = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(args, out):
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    root = Path(args.data)
    tr = pd.read_csv(root / 'train.csv', dtype={'id': str})
    if not set(['id', 'comment_text'] + LABELS) <= set(tr):
        raise ValueError('train.csv must contain id, comment_text and six labels.')
    if not tr[LABELS].isin([0, 1]).all().all():
        raise ValueError('Training labels must be 0 or 1.')
    counts = {'raw_train': len(tr)}
    tr['comment_text'] = tr.comment_text.fillna('').astype(str).str.strip()
    tr = tr[tr.comment_text.ne('')].copy()
    counts['blank_removed'] = counts['raw_train'] - len(tr)
    conflicts = tr.groupby('comment_text')[LABELS].nunique().max(axis=1)
    conflict_texts = set(conflicts[conflicts > 1].index)
    counts['conflicting_rows_removed'] = int(tr.comment_text.isin(conflict_texts).sum())
    tr = tr[~tr.comment_text.isin(conflict_texts)]
    before = len(tr)
    tr = tr.drop_duplicates('comment_text')
    counts['identical_duplicates_removed'] = before - len(tr)
    test = None
    if (root / 'test.csv').exists():
        raw_test = pd.read_csv(root / 'test.csv', dtype={'id': str})
        raw_test['comment_text'] = raw_test.comment_text.fillna('').astype(str).str.strip()
        before = len(tr)
        tr = tr[~tr.comment_text.isin(set(raw_test.comment_text))]
        counts['train_test_overlap_removed'] = before - len(tr)
        if args.evaluate_test:
            test_labels = pd.read_csv(root / 'test_labels.csv', dtype={'id': str})
            test = raw_test.merge(test_labels, on='id', validate='one_to_one')
            test = test[test[LABELS].isin([0, 1]).all(axis=1)].reset_index(drop=True)
            if len(test) == 0:
                raise ValueError('No fully labeled test rows found.')
    elif args.evaluate_test:
        raise ValueError('Test evaluation requires test.csv and test_labels.csv.')
    else:
        counts['train_test_overlap_removed'] = None
        print('NOTE: test.csv absent; official train/test text overlap was NOT checked.', flush=True)
    tr = tr.reset_index(drop=True)
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=args.split_seed)
    ti, vi = next(splitter.split(np.zeros(len(tr)), tr[LABELS].values))
    train, val = tr.iloc[ti].copy(), tr.iloc[vi].copy()
    if args.max_train and args.max_train < len(train):
        sampler = MultilabelStratifiedShuffleSplit(n_splits=1, train_size=args.max_train, test_size=None,
                                                  random_state=args.split_seed)
        selected, _ = next(sampler.split(np.zeros(len(train)), train[LABELS].values))
        train = train.iloc[selected].copy()
    for name, frame in [('train', train), ('validation', val)]:
        frame[['id']].to_csv(out / f'{name}_ids.csv', index=False)
        counts[name] = {'n': len(frame), 'positive': frame[LABELS].sum().astype(int).to_dict()}
    if test is not None:
        counts['test_n'] = len(test)
    counts['source_sha256'] = {p.name: sha256(p) for p in root.glob('*.csv')}
    save_json(out / 'data_summary.json', counts)
    return train.reset_index(drop=True), val.reset_index(drop=True), test


class TextData(Dataset):
    def __init__(self, frame, tokenizer, length):
        self.enc = tokenizer(frame.comment_text.tolist(), truncation=True, max_length=length)
        self.labels = frame[LABELS].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.enc.items()}, 'labels': self.labels[i]}


def evaluate_metrics(y, p, thresholds=0.5):
    pred = (p >= thresholds).astype(int)
    per_label, aucs = {}, []
    for k, label in enumerate(LABELS):
        valid = len(np.unique(y[:, k])) == 2
        auc = float(roc_auc_score(y[:, k], p[:, k])) if valid else None
        if auc is not None:
            aucs.append(auc)
        per_label[label] = {'f1': float(f1_score(y[:, k], pred[:, k], zero_division=0)),
                            'roc_auc': auc,
                            'ap': float(average_precision_score(y[:, k], p[:, k])) if valid else None}
    return {'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
            'micro_f1': float(f1_score(y, pred, average='micro', zero_division=0)),
            'mean_roc_auc': float(np.mean(aucs)) if len(aucs) == 6 else None,
            'valid_auc_labels': len(aucs), 'per_label': per_label}


def choose_thresholds(y, p):
    # Ties: closest to 0.5, then larger threshold.
    grid = sorted(np.round(np.arange(.05, .951, .01), 2), key=lambda t: (round(abs(t - .5), 8), -t))
    return np.array([max(grid, key=lambda t: f1_score(y[:, k], p[:, k] >= t, zero_division=0))
                     for k in range(6)])


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        ys.append(batch.pop('labels').numpy())
        inputs = {k: v.to(device) for k, v in batch.items()}
        ps.append(model(**inputs).logits.float().sigmoid().cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data')
    parser.add_argument('--out', required=True)
    parser.add_argument('--method', choices=['baseline', 'two_pass', 'class_bce', 'rdrop', 'sample', 'label'], default='baseline')
    parser.add_argument('--model', default='google-bert/bert-base-uncased')
    parser.add_argument('--revision', default='main', help='Use a pinned HF commit for the final experiments.')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--accumulation', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--max-train', type=int, default=0, help='0 = all training rows; validation remains unchanged.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lambda-max', type=float, default=1.)
    parser.add_argument('--gamma', type=float, default=1.)
    parser.add_argument('--epsilon', type=float, default=.1)
    parser.add_argument('--beta', type=float, default=.5)
    parser.add_argument('--no-confidence', action='store_true')
    parser.add_argument('--no-class', action='store_true')
    parser.add_argument('--evaluate-test', action='store_true', help='Only use after choosing settings on validation.')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation, args.max_length) < 1 or args.max_train < 0:
        parser.error('Counts must be positive (max-train may be zero).')
    if not 0 <= args.epsilon <= 1 or min(args.beta, args.gamma, args.lambda_max) < 0:
        parser.error('Invalid loss hyperparameters.')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Output directory must be empty; choose a new --out.')
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup
    from peft import LoraConfig, TaskType, get_peft_model
    from tqdm.auto import tqdm
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train, val, test = prepare(args, out)
    weights = class_weights(torch.tensor(train[LABELS].values), args.beta).to(device)
    if any(len(np.unique(val[k])) < 2 for k in LABELS):
        raise ValueError('Validation must have positive and negative examples for all six labels.')
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, num_labels=6, problem_type='multi_label_classification',
        id2label=dict(enumerate(LABELS)), label2id={v: i for i, v in enumerate(LABELS)})
    resolved_revision = getattr(base.config, '_commit_hash', None)
    model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
                                          lora_dropout=.1, target_modules=['query', 'value'],
                                          modules_to_save=['classifier'])).to(device)
    model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    versions = {m: importlib.metadata.version(m) for m in ['torch', 'transformers', 'peft', 'numpy', 'pandas', 'scikit-learn', 'iterative-stratification']}
    save_json(out / 'config.json', {**vars(args), 'label_order': LABELS, 'versions': versions,
              'resolved_model_revision': resolved_revision, 'device': str(device), 'python': platform.python_version(),
              'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None,
              'trainable_parameters': sum(p.numel() for p in trainable),
              'total_parameters': sum(p.numel() for p in model.parameters()),
              'class_weights': weights.cpu().tolist(), 'effective_batch_size': args.batch_size * args.accumulation})
    padder = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    def collate(rows):
        labels = torch.tensor(np.stack([r.pop('labels') for r in rows]))
        return {**padder(rows), 'labels': labels}
    def loader(frame, shuffle=False):
        return DataLoader(TextData(frame, tokenizer, args.max_length), batch_size=args.batch_size,
                          shuffle=shuffle, collate_fn=collate, num_workers=0)
    train_loader, val_loader = loader(train, True), loader(val)
    total_steps = args.epochs * math.ceil(len(train_loader) / args.accumulation)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    best_auc, step, history = -1., 0, []
    start = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        seen, epoch_n, sup_sum, con_sum, total_sum = 0, 0, 0., 0., 0.
        for i, batch in enumerate(tqdm(train_loader, desc=f'Epoch {epoch + 1}')):
            y = batch.pop('labels').to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            amp = torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext()
            with amp:
                z1 = model(**inputs).logits
                z2 = model(**inputs).logits if args.method not in ['baseline', 'class_bce'] else None
            sup, con = objective(z1, z2, y, weights, args.method, args.gamma, args.epsilon,
                                 args.no_confidence, args.no_class)
            coefficient = consistency_coefficient(step, total_steps, args.lambda_max)
            loss = sup + coefficient * con
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss.')
            n = len(y)
            effective_n = args.batch_size * args.accumulation
            scaler.scale(loss * n / effective_n).backward()
            seen += n
            epoch_n += n
            sup_sum += sup.item() * n
            con_sum += con.item() * n
            total_sum += loss.item() * n
            if (i + 1) % args.accumulation == 0 or i + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                # Normalize by actual group size, including a partial final batch/group.
                for p in trainable:
                    if p.grad is not None:
                        p.grad.mul_(effective_n / seen)
                torch.nn.utils.clip_grad_norm_(trainable, 1.)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
                    step += 1
                optimizer.zero_grad(set_to_none=True)
                seen = 0
        yv, pv = predict(model, val_loader, device)
        metrics = evaluate_metrics(yv, pv)
        row = {'epoch': epoch + 1, 'supervised_loss': sup_sum / epoch_n,
               'consistency_loss': con_sum / epoch_n, 'total_loss': total_sum / epoch_n,
               'val_macro_f1_05': metrics['macro_f1'], 'val_micro_f1_05': metrics['micro_f1'],
               'val_mean_roc_auc': metrics['mean_roc_auc'], 'elapsed_seconds': time.perf_counter() - start}
        history.append(row)
        pd.DataFrame(history).to_csv(out / 'history.csv', index=False)
        print(json.dumps(row), flush=True)
        if metrics['mean_roc_auc'] > best_auc:
            best_auc = metrics['mean_roc_auc']
            model.save_pretrained(out / 'best_adapter')
            tokenizer.save_pretrained(out / 'best_adapter')
            np.savez_compressed(out / 'validation_predictions.npz', y=yv, p=pv)
            save_json(out / 'best_epoch.json', {'epoch': epoch + 1, 'val_mean_roc_auc': best_auc})
    duration = time.perf_counter() - start
    best_pred = np.load(out / 'validation_predictions.npz')
    yv, pv = best_pred['y'], best_pred['p']
    thresholds = choose_thresholds(yv, pv)
    save_json(out / 'thresholds.json', dict(zip(LABELS, thresholds.tolist())))
    result = {'validation_05': evaluate_metrics(yv, pv),
              'validation_tuned': evaluate_metrics(yv, pv, thresholds),
              'note': 'Validation tuned F1 reuses threshold-selection data; it is not a held-out test score.',
              'training_and_epoch_validation_seconds': duration,
              'peak_allocated_gpu_mb': torch.cuda.max_memory_allocated() / 1024**2 if device.type == 'cuda' else None}
    if test is not None:
        # Reconstruct frozen backbone + selected adapter/head. Never use final-epoch weights by accident.
        from peft import PeftModel
        model.to('cpu')
        del model, optimizer, scheduler, trainable
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        base = AutoModelForSequenceClassification.from_pretrained(
            args.model, revision=resolved_revision or args.revision, num_labels=6,
            problem_type='multi_label_classification')
        model = PeftModel.from_pretrained(base, out / 'best_adapter').to(device)
        yt, pt = predict(model, loader(test), device)
        np.savez_compressed(out / 'test_predictions.npz', y=yt, p=pt, ids=test.id.values.astype(str))
        result['test_05'] = evaluate_metrics(yt, pt)
        result['test_tuned'] = evaluate_metrics(yt, pt, thresholds)
    save_json(out / 'metrics.json', result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].plot([r['epoch'] for r in history], [r['supervised_loss'] for r in history], label='Supervised')
    axes[0].plot([r['epoch'] for r in history], [r['total_loss'] for r in history], label='Total')
    axes[0].set(xlabel='Epoch', ylabel='Training loss')
    axes[0].legend()
    axes[1].plot([r['epoch'] for r in history], [r['val_mean_roc_auc'] for r in history])
    axes[1].set(xlabel='Epoch', ylabel='Validation mean ROC-AUC')
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=160)
    plt.close(fig)
    print(f'Done. Results: {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()

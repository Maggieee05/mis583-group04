"""Evaluate an EXISTING adapter + classifier; never retrains or retunes thresholds."""
import argparse
import importlib.metadata
import os
import time
from pathlib import Path
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')

import numpy as np
from final_utils import LABELS, check_run, load_frame, metrics, read_json, sha256, thresholds_for, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--check-only', action='store_true', help='Check local files/data without downloading or running BERT.')
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('batch-size must be positive')
    run = Path(a.run)
    cfg, weights = check_run(run)
    frame = load_frame(a.data, run, a.split)
    threshold = thresholds_for(run)
    fingerprint = {'weights': sha256(weights), 'adapter_config': sha256(run/'best_adapter/adapter_config.json'),
                   'config': sha256(run/'config.json'), 'thresholds': sha256(run/'thresholds.json'),
                   'data_summary': sha256(run/'data_summary.json'), 'split': a.split}
    if a.split == 'validation':
        fingerprint['ids'] = sha256(run/'validation_ids.csv')
    target = run / 'evaluation' / a.split
    if a.check_only:
        print(f'PASS: {a.split}, {len(frame)} rows, adapter/classifier and frozen thresholds found.')
        return
    if (target / 'metrics.json').exists():
        old = read_json(target/'metrics.json')
        if old.get('fingerprint') != fingerprint:
            raise ValueError('Existing evaluation belongs to different files; retain it and use a separate run folder.')
        print(f'Already evaluated: {target}. No training or evaluation repeated.')
        return
    revision = cfg.get('resolved_model_revision') or cfg.get('revision')
    if not revision or revision in ['main', 'master']:
        raise ValueError('The training run lacks a pinned base-model revision. Recover its original commit before evaluating.')
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from peft import PeftModel
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(run/'best_adapter')
    base = AutoModelForSequenceClassification.from_pretrained(
        cfg['model'], revision=revision, num_labels=6, problem_type='multi_label_classification',
        id2label=dict(enumerate(LABELS)), label2id={k:i for i,k in enumerate(LABELS)})
    model = PeftModel.from_pretrained(base, run/'best_adapter', is_trainable=False).to(device)
    model.eval()
    probs = []
    if device.type == 'cuda':
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for begin in range(0, len(frame), a.batch_size):
            texts = frame.comment_text.iloc[begin:begin+a.batch_size].tolist()
            batch = tokenizer(texts, padding=True, truncation=True, max_length=cfg['max_length'],
                              pad_to_multiple_of=8, return_tensors='pt')
            batch = {k:v.to(device) for k,v in batch.items()}
            probs.append(model(**batch).logits.float().sigmoid().cpu().numpy())
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    y = frame[LABELS].to_numpy(dtype=np.float32)
    prob = np.concatenate(probs)
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target/'predictions.npz', y=y, p=prob, ids=frame.id.to_numpy(dtype=str))
    report = {'fingerprint':fingerprint, 'split':a.split, 'n':len(frame), 'label_order':LABELS,
              'thresholds':dict(zip(LABELS,threshold.tolist())),
              'fixed_05':metrics(y,prob), 'frozen_thresholds':metrics(y,prob,threshold),
              'device':str(device), 'base_model_revision':revision, 'batch_size':a.batch_size,
              'versions':{k:importlib.metadata.version(k) for k in ['torch','transformers','peft']},
              'inference_seconds_including_tokenization_transfer':elapsed,
              'milliseconds_per_example_including_tokenization_transfer':elapsed/len(frame)*1000,
              'note':'Thresholds loaded unchanged from the training run. No optimizer or threshold search is used. Validation frozen-threshold F1 reuses threshold-selection data.'}
    write_json(target/'metrics.json', report)
    print(f'Done: {target}; N={len(frame)}')
    print(report['frozen_thresholds'])


if __name__ == '__main__':
    main()

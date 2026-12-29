"""Single-process inference for the frozen ACP-HybridXStack model."""
import hashlib
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import torch
from .features import extract
from .models import stack

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'checkpoints'


def predict(records, report=lambda stage: None):
    report('Checking local model files')
    config = json.loads((MODEL / 'model.json').read_text(encoding='utf-8'))
    for name, digest in config['sha256'].items():
        if hashlib.sha256((MODEL / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Model integrity check failed for ' + name)
    chosen = np.load(MODEL / 'meta/indices.npy', allow_pickle=False)
    if chosen.shape != (700,) or len(np.unique(chosen)) != 700 or chosen.min() < 0 or chosen.max() >= 3584:
        raise ValueError('Invalid feature selection')
    paths = extract.snapshots(ROOT, config['encoders'])
    device_name = os.environ.get('ACP_DEVICE', 'auto')
    if device_name == 'auto':
        device_name = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_name)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    sequences = list(dict.fromkeys(r['sequence'] for r in records))
    try:
        joint = extract.encode(sequences, paths, device, report)
        report('Computing descriptors and positional features')
        x = extract.assemble(sequences, joint, chosen)
        report('Computing blockwise Shapley values')
        scores, intercept = stack.predict(MODEL, x, chosen, device, report)
        lookup = dict(zip(sequences, scores, strict=True))
        cutoff = config['threshold']
        results = []
        for r in records:
            s = lookup[r['sequence']]
            results.append(dict(**r, **s, label='ACP' if s['p'] > cutoff else 'Non-ACP'))
        return dict(rows=results, cutoff=cutoff, intercept=intercept, device=str(device))
    finally:
        extract.release()


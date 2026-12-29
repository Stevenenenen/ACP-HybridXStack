"""Frozen logits and grouped Shapley attribution stack. No fitting or sampling."""
import json
import numpy as np
import torch
import xgboost as xgb
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .doc import load_model
from ..attribution import explain_grouped


class Trees:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as trees:
            self.roots = trees['offsets'][:-1].astype(np.int64)
            self.features = trees['feature']
            self.thresholds = trees['threshold']
            self.left, self.right, self.value = trees['children_left'], trees['children_right'], trees['value']

    def predict(self, x):
        # Every child index is relative to its own tree. Walk all trees together.
        nodes = np.broadcast_to(self.roots, (len(x), len(self.roots))).copy()
        rows = np.arange(len(x))[:, None]
        for _ in range(len(self.features)):
            features = self.features[nodes]
            active = features >= 0
            if not active.any():
                return self.value[nodes].sum(axis=1, dtype=np.float64)
            left = x[rows, np.maximum(features, 0)] <= self.thresholds[nodes]
            relative = np.where(left, self.left[nodes], self.right[nodes])
            nodes = np.where(active, self.roots + relative, nodes)
        raise ValueError('Invalid RABIT tree')


def predict(root, x, chosen, device, report):
    booster = xgb.Booster()
    booster.load_model(root / 'xgboost/xgb.ubj')
    booster.set_param({'device': 'cpu', 'nthread': 4})
    rabit = Trees(root / 'rabit/rabit.npz')
    doc = load_model(root / 'doc/doc.pt').to(device)
    meta = json.loads((root / 'meta/stack.json').read_text(encoding='utf-8-sig'))
    expected = [m + '_SHAP_' + f for m in ('XGBoost', 'RABIT', 'DoC')
                for f in ('ProstT5', 'DPLM2', 'CTDD', 'CKSAAGP', 'POS')]
    if meta['columns'] != expected:
        raise ValueError('Unexpected meta feature order')
    background = np.load(root / 'meta/background.npy', allow_pickle=False)
    groups = [np.flatnonzero(chosen < 1024), np.flatnonzero(chosen >= 1024),
              np.arange(700, 895), np.arange(895, 1170), np.arange(1170, 2270)]

    def margins(data):
        a = booster.inplace_predict(data, predict_type='margin')
        b = rabit.predict(data)
        c = doc(torch.as_tensor(data, dtype=torch.float32, device=device))[:, 0].cpu().numpy()
        return np.column_stack([a, b, c])

    with torch.inference_mode(), threadpool_limits(limits=4):
        values, baseline = explain_grouped(margins, x, background, groups, batch_rows=16)
    report('Combining block contributions')
    bases = expit(values.sum(axis=2) + baseline)
    standardized = (values.reshape(len(x), 15) - meta['mean']) / meta['scale']
    terms = standardized * meta['coefficient']
    net = terms.reshape(len(x), 3, 5).sum(axis=1)
    prob = expit(terms.sum(axis=1) + meta['intercept'])
    if not np.isfinite(prob).all() or not np.isfinite(terms).all():
        raise ValueError('Non-finite model result')
    return [dict(base=b.tolist(), net=n.tolist(), p=float(p)) for b, n, p in zip(bases, net, prob)], meta['intercept']


"""Local feature extraction using the same pooling and normalization as training."""
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.preprocessing import normalize

from . import pooling, pos, prostt5

GROUPS = json.loads(Path(__file__).with_name('groups.json').read_text(encoding='utf-8'))
PAIR = {aa: i for i, group in enumerate(GROUPS['cksaagp']) for aa in group}


def descriptors(seq):
    # Match the column order and count cutoffs of iFeatureOmegaCLI 1.0.2.
    result = []
    for prop in GROUPS['ctdd']:
        for group in prop:
            loc = [i for i, aa in enumerate(seq, 1) if aa in group]
            for q in range(5):
                index = max(1, len(loc) * q // 4) - 1
                result.append(100 * loc[index] / len(seq) if loc else 0.)
    codes = np.array([PAIR[aa] for aa in seq])
    for d in range(1, 12):
        counts = np.bincount(codes[:-d] * 5 + codes[d:], minlength=25)
        result.extend(counts / max(1, len(seq) - d))
    return result


class DPLM2:
    """AA-only path adapted from ByProt's DPLM-2 forward pass."""
    def __init__(self, path, vocabulary, device):
        from .esm import EsmForDPLM
        config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
        if config.get('dplm_type') != 'dplm_esm' or config.get('pad_token_id') != 1:
            raise ValueError('Unexpected DPLM-2 backbone or padding ID')
        vocab = (vocabulary / 'vocab.txt').read_text(encoding='utf-8').splitlines()
        self.tokenizer = SimpleNamespace(_token_to_id={s.strip(): i for i, s in enumerate(vocab)})
        net = EsmForDPLM.from_pretrained(str(path), local_files_only=True)
        if device.type == 'cuda':
            net.half()
        self.net = net.to(device).eval()

    def __call__(self, ids):
        # This checkpoint's dplm_esm forward recomputes its own pad mask.
        return self.net(input_ids=ids)


def snapshots(root, encoders):
    local = root / 'local.json'
    settings = json.loads(local.read_text(encoding='utf-8-sig')) if local.exists() else {}
    home = Path(os.getenv('HF_HOME', str(Path.home() / '.cache/huggingface')))
    cache = Path(os.getenv('ACP_HF_CACHE') or settings.get('hf_cache')
                 or os.getenv('HF_HUB_CACHE') or home / 'hub')
    paths = {}
    for key, data in encoders.items():
        path = cache / ('models--' + data['repo'].replace('/', '--')) / 'snapshots' / data['revision']
        required = ['vocab.txt'] if key == 'tokenizer' else ['config.json', 'pytorch_model.bin.index.json' if key == 'dplm2' else 'pytorch_model.bin']
        if not all((path / name).is_file() for name in required):
            raise FileNotFoundError('Missing local snapshot for ' + data['repo'] + '. Check ACP_HF_CACHE.')
        paths[key] = path
    return paths


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode(seqs, paths, device, report):
    report('Loading ProstT5')
    model, tokenizer = prostt5.load_model(paths['prostt5'], device)
    report('Extracting ProstT5 features')
    first = normalize(prostt5.extract_features(seqs, model, tokenizer, device))
    del model, tokenizer
    release()
    report('Loading DPLM-2')
    model = DPLM2(paths['dplm2'], paths['tokenizer'], device)
    report('Extracting DPLM-2 features')
    second = normalize(pooling.extract_features(seqs, model, device))
    del model
    release()
    return np.concatenate([first, second], axis=1).astype(np.float32)


def normalize_descriptors(classic):
    """Match the column-by-column float32 accumulation used in training.

    The training descriptors were column-major. With only one row even a
    Fortran-ordered array is C-contiguous, so make the sum order explicit.
    """
    squares = np.square(classic, dtype=np.float32)
    norms = np.sqrt(np.cumsum(squares, axis=1, dtype=np.float32)[:, -1:])
    # Preserve sklearn.normalize's handling of zero and near-zero norms.
    norms[norms < 10 * np.finfo(np.float32).eps] = 1.0
    return classic / norms


def assemble(seqs, joint, chosen):
    classic = np.asarray([descriptors(seq) for seq in seqs], dtype=np.float32)
    blocks = [pos.extract_onehot(seqs), pos.extract_phys(seqs), pos.extract_windows(seqs)]
    x = np.concatenate([joint[:, chosen], normalize_descriptors(classic), *(normalize(b) for b in blocks)], axis=1)
    if x.shape != (len(seqs), 2270) or not np.isfinite(x).all():
        raise ValueError('Invalid feature matrix')
    return np.ascontiguousarray(x, dtype=np.float32)


"""Shapley values for feature blocks over a finite empirical background."""
from math import comb

import numpy as np


def explain_grouped(predict, X, background, groups, *, batch_rows):
    """Compute exact grouped values for each output of the score function."""
    X = np.asarray(X, dtype=np.float32)
    background = np.asarray(background, dtype=np.float32)
    if (X.ndim != 2 or background.ndim != 2 or not X.shape[1] or X.shape[1] != background.shape[1]
            or not len(background) or not np.isfinite(X).all() or not np.isfinite(background).all()):
        raise ValueError('Grouped SHAP requires finite rows and an aligned nonempty background')
    if type(batch_rows) is not int or batch_rows < 1 or not groups:
        raise ValueError('Grouped SHAP requires groups and a positive batch size')
    indices = np.concatenate(groups)
    if indices.dtype.kind not in 'iu' or not np.array_equal(np.sort(indices), np.arange(X.shape[1])):
        raise ValueError('SHAP groups must partition all feature columns')

    bg_scores = np.asarray(predict(background), dtype=np.float64)
    if (bg_scores.ndim != 2 or bg_scores.shape[0] != len(background) or not bg_scores.shape[1]
            or not np.isfinite(bg_scores).all()):
        raise ValueError('Invalid background score matrix')
    baseline = bg_scores.mean(axis=0)
    n_outputs = len(baseline)
    # Empty blocks are dummy players and have zero contribution.
    active = [(i, cols) for i, cols in enumerate(groups) if len(cols)]
    count = len(active)
    full = (1 << count) - 1
    weights = [1.0 / (count * comb(count - 1, size)) for size in range(count)]
    values = np.zeros((len(X), n_outputs, len(groups)), dtype=np.float64)

    for start in range(0, len(X), batch_rows):
        rows = X[start:start + batch_rows]
        span = slice(start, start + len(rows))
        coalition = np.empty((full + 1, len(rows), n_outputs), dtype=np.float64)
        coalition[0] = baseline
        coalition[full] = predict(rows)
        mixed = np.broadcast_to(background, (len(rows), *background.shape)).copy()
        previous = 0
        # Gray order exchanges a single block between neighbors. Other blocks
        # stay tied to the same background row.
        for step in range(1, full + 1):
            mask = step ^ (step >> 1)
            changed = mask ^ previous
            _, cols = active[changed.bit_length() - 1]
            mixed[:, :, cols] = rows[:, None, cols] if mask & changed else background[None, :, cols]
            previous = mask
            if mask != full:
                scores = predict(mixed.reshape(-1, X.shape[1]))
                coalition[mask] = np.reshape(scores, (len(rows), len(background), n_outputs)).mean(
                    axis=1, dtype=np.float64)
        if not np.isfinite(coalition).all():
            raise ValueError('Non-finite coalition scores')
        for bit_index, (group_index, _) in enumerate(active):
            bit = 1 << bit_index
            for mask in range(full):
                if not mask & bit:
                    values[span, :, group_index] += (
                        coalition[mask | bit] - coalition[mask]) * weights[mask.bit_count()]
        np.testing.assert_allclose(values[span].sum(axis=2) + baseline, coalition[full],
                                   rtol=1e-8, atol=1e-8, err_msg='Grouped SHAP additivity failed')
    return values, baseline

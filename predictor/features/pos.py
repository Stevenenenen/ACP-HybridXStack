"""POS单特征内核：返回三个原始子块；归一化与拼接由实验决定。

顺序和固定数值来自配套原A1/A4，未知残基/短序列行为保留原算法。
"""
import numpy as np

POS_AA = "ACDEFGHIKLMNPQRSTVWY"
POS_AI = {a: i for i, a in enumerate(POS_AA)}

POS_SCALES = {
    "kd_hydro": [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3],
    "hw_phil":  [-0.5, -1.0, 3.0, 3.0, -2.5, 0.0, -0.5, -1.8, 3.0, -1.8, -1.3, 0.2, 0.0, 0.2, 3.0, 0.3, -0.4, -1.5, -3.4, -2.3],
    "volume":   [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6, 166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0, 227.8, 193.6],
    "polarity": [8.1, 5.5, 13.0, 12.3, 5.2, 9.0, 10.4, 5.2, 11.3, 4.9, 5.7, 11.6, 8.0, 10.5, 10.5, 9.2, 8.6, 5.9, 5.4, 6.2],
    "charge":   [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}
POS_SCALE_NAMES = list(POS_SCALES.keys())
POS_WS = (3, 5, 7, 9)


def pos_oh_term(seq, kn, kc):
    """N 端起 kn 位 + C 端起 kc 位，每位 20 维 one-hot；越界全 0。"""
    L = len(seq)
    feats = []
    for k in range(kn):
        v = np.zeros(20, dtype=np.float32)
        if k < L and seq[k] in POS_AI:
            v[POS_AI[seq[k]]] = 1.0
        feats.append(v)
    for k in range(kc):
        v = np.zeros(20, dtype=np.float32)
        if k < L and seq[L - 1 - k] in POS_AI:
            v[POS_AI[seq[L - 1 - k]]] = 1.0
        feats.append(v)
    return np.concatenate(feats) if feats else np.zeros(0, dtype=np.float32)


def pos_phys_term(seq, kn, kc):
    """按标度依次记录N端kn位和C端kc位，共5*(kn+kc)维；越界为0。"""
    L = len(seq)
    feats = []
    for nm in POS_SCALE_NAMES:
        sc = POS_SCALES[nm]
        for k in range(kn):
            feats.append(sc[POS_AI[seq[k]]] if (k < L and seq[k] in POS_AI) else 0.0)
        for k in range(kc):
            feats.append(sc[POS_AI[seq[L - 1 - k]]] if (k < L and seq[L - 1 - k] in POS_AI) else 0.0)
    return np.array(feats, dtype=np.float32)


def pos_scales_lookup(c):
    j = POS_AI.get(c, -1)
    if j < 0:
        return [0.0] * 5
    return [POS_SCALES[nm][j] for nm in POS_SCALE_NAMES]


def pos_win_feat(seq):
    """滑窗极值：窗长 (3,5,7,9)，每标度每窗 max/min/归一化 argmax/argmin + 全局 max/min/mean/std。"""
    vals_all = np.array([pos_scales_lookup(c) for c in seq], dtype=np.float32)
    L = len(vals_all)
    out = []
    if L == 0:
        vals_all = np.zeros((1, 5), dtype=np.float32)
        L = 1
    for si in range(5):
        v = vals_all[:, si]
        for w in POS_WS:
            if L >= w:
                cs = np.concatenate([[0.0], np.cumsum(v)])
                means = (cs[w:] - cs[:-w]) / w
                out += [means.max(), means.min(),
                        float(np.argmax(means)) / max(len(means) - 1, 1),
                        float(np.argmin(means)) / max(len(means) - 1, 1)]
            else:
                out += [v.mean(), v.mean(), 0.0, 0.0]
        out += [v.max(), v.min(), v.mean(), float(v.std())]
    return np.array(out, dtype=np.float32)


def extract_onehot(sequences, kn=20, kc=20):
    return np.stack([pos_oh_term(s, kn, kc) for s in sequences]).astype(np.float32)


def extract_phys(sequences, kn=20, kc=20):
    return np.stack([pos_phys_term(s, kn, kc) for s in sequences]).astype(np.float32)


def extract_windows(sequences):
    return np.stack([pos_win_feat(s) for s in sequences]).astype(np.float32)


def column_definitions(kn=20, kc=20):
    """严格按one-hot、phys、window各自的实际循环顺序描述原始列。"""
    rows = []
    def add(group, name, definition, **details):
        rows.append(dict(pos_index=len(rows), source_index=sum(r['group'] == group for r in rows),
            group=group, feature_name=name, descriptor_column=name, definition=definition,
            normalization=f'{group}子块单独逐样本L2；最终拼接后不再归一化。', **details))
    for terminal, count in [('N', kn), ('C', kc)]:
        for k in range(count):
            for aa in POS_AA:
                add('POS_OH', f'POS_OH_{terminal}{k+1:02d}_{aa}',
                    f'从{terminal}端起第{k+1}个残基是否为{aa}；原始值0/1，越界为0。N端从首位起，C端从末位反向计数；短序列两端可以覆盖同一残基。',
                    terminal=terminal, position=k+1, amino_acid=aa)
    for scale in POS_SCALE_NAMES:
        mapping = ', '.join(f'{aa}:{value:g}' for aa, value in zip(POS_AA, POS_SCALES[scale]))
        for terminal, count in [('N', kn), ('C', kc)]:
            for k in range(count):
                add('POS_PHYS', f'POS_PHYS_{scale}_{terminal}{k+1:02d}',
                    f'从{terminal}端起第{k+1}个残基的原脚本{scale}标度值；越界为0。固定映射：{mapping}。charge是固定编码（含H=0.1），不等于按环境pH计算的电荷。',
                    terminal=terminal, position=k+1, property=scale)
    for scale in POS_SCALE_NAMES:
        for window in POS_WS:
            for stat, meaning in [('max', '滑窗均值最大值'), ('min', '滑窗均值最小值'),
                                  ('argmax', '首次最大滑窗均值的位置'), ('argmin', '首次最小滑窗均值的位置')]:
                detail = ('位置为0起始窗起点下标除以max(有效窗数-1,1)，取值0..1；并列时取首次。'
                          if stat.startswith('arg') else '先将每个完整窗口内标度值求均值，再求该统计量。')
                add('POS_WIN', f'POS_WIN_{scale}_w{window}_{stat}',
                    f'原脚本{scale}标度，窗长{window}，{meaning}。{detail}序列短于窗口时，max/min用全序列均值，argmax/argmin为0。',
                    property=scale, window=window, statistic=stat)
        for stat, meaning in [('max', '最大值'), ('min', '最小值'), ('mean', '均值'), ('std', '总体标准差（ddof=0）')]:
            add('POS_WIN', f'POS_WIN_{scale}_global_{stat}', f'全序列原脚本{scale}标度值的{meaning}。',
                property=scale, window=None, statistic=stat)
    assert len(rows) == (kn+kc)*25 + 100
    return rows

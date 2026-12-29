import torch
import numpy as np
from tqdm import tqdm


def encode_aa_only(seq, tokenizer, max_length=512):
    """将氨基酸序列编码为 DPLM-2 所需的格式。"""
    seq = seq[:max_length]
    L = len(seq)

    try:
        struct_cls_id = tokenizer._token_to_id["<cls_struct>"]
        struct_mask_id = tokenizer._token_to_id["<mask_struct>"]
        struct_eos_id = tokenizer._token_to_id["<eos_struct>"]
        aa_cls_id = tokenizer._token_to_id["<cls_aa>"]
        aa_eos_id = tokenizer._token_to_id["<eos_aa>"]
        unk_aa_id = tokenizer._token_to_id.get("<unk_aa>", 0)
    except KeyError as e:
        print(f"Tokenizer keys: {list(tokenizer._token_to_id.keys())[:20]}...")
        raise ValueError(f"Missing token in tokenizer: {e}")

    aa_ids = []
    for aa in seq:
        if aa in tokenizer._token_to_id:
            aa_ids.append(tokenizer._token_to_id[aa])
        else:
            print(f"Warning: Unknown amino acid '{aa}', using <unk_aa>")
            aa_ids.append(unk_aa_id)

    struct_ids = [struct_cls_id] + [struct_mask_id] * L + [struct_eos_id]
    aa_part = [aa_cls_id] + aa_ids + [aa_eos_id]

    input_ids = torch.tensor([struct_ids + aa_part], dtype=torch.long)

    return input_ids

def extract_features(sequences, model, device, max_length=512):
    """提取 DPLM-2 的序列级全局特征（aa 段 mean pooling）。

    DPLM-2 的隐藏层维度取决于模型大小：
        - 150M: hidden_size = 640
        - 650M: hidden_size = 1280
        - 3B:   hidden_size = 2560

    输出特征形状：(样本数, hidden_size)
    """
    tokenizer = model.tokenizer
    features = []

    with torch.no_grad():
        for seq in tqdm(sequences, desc="提取DPLM-2特征"):
            input_ids = encode_aa_only(seq, tokenizer, max_length=max_length).to(device)

            outputs = model(input_ids)
            last_hidden = outputs["last_hidden_state"]  # [1, 2*(L+2), hidden_size]

            total_len = input_ids.shape[1]
            half = total_len // 2  # L+2

            # aa 部分的隐藏状态：后半段，去掉首尾 <cls_aa> 和 <eos_aa>
            aa_hidden = last_hidden[:, half + 1 : half + 1 + len(seq), :]  # [1, L, hidden_size]

            seq_features = aa_hidden.mean(dim=1)  # [1, hidden_size]
            features.append(seq_features.cpu().float().numpy())

    final_features = np.concatenate(features, axis=0)  # [N, hidden_size]
    return final_features

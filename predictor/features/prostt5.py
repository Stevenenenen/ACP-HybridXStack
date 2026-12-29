"""ProstT5单编码器；返回原始池化特征，不选择特征组合或归一化配方。"""
import numpy as np
import torch
from torch import clamp
from tqdm import tqdm


def load_model(model_path, device):
    from transformers import T5EncoderModel, T5Tokenizer
    model = T5EncoderModel.from_pretrained(str(model_path), local_files_only=True).to(device).eval()
    tokenizer = T5Tokenizer.from_pretrained(str(model_path), do_lower_case=False, local_files_only=True)
    return model, tokenizer


def extract_features(sequences, model, tokenizer, device):
    """提取 ProstT5 序列级特征并做 attention mask 平均池化。
    Returns:
        np.ndarray: 序列特征矩阵，shape=(N, PROSTT5_DIM)，dtype=float32。
    Notes:
        - 采用字符级空格分词（"A C D ..."）与模型词表兼容。
        - 使用 mask-aware mean pooling，避免 padding 位置干扰。
    """
    features = []
    with torch.no_grad():
        for seq in tqdm(sequences, desc="ProstT5 特征提取"):
            tokenized_seq = " ".join(list(seq))
            token_encoding = tokenizer(
                [tokenized_seq], add_special_tokens=True, padding="longest"
            )
            input_ids = torch.tensor(token_encoding["input_ids"]).to(device)
            attention_mask = torch.tensor(token_encoding["attention_mask"]).to(device)

            embedding_repr = model(input_ids, attention_mask=attention_mask)
            sentence_embs = embedding_repr.last_hidden_state.clone()

            input_mask_expanded = attention_mask.unsqueeze(-1).expand(sentence_embs.size()).float()
            sequence_embedding = torch.sum(sentence_embs * input_mask_expanded, dim=1) / clamp(
                torch.sum(input_mask_expanded, dim=1), min=1e-9
            )

            features.append(sequence_embedding.cpu().float().numpy())

    return np.concatenate(features, axis=0)

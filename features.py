# features.py
import numpy as np
import pandas as pd
from collections import Counter
from itertools import product
import math

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")  # 20 standard amino acids

def protein_kmer_counts(seq: str, k=3):
    """
    Returns normalized k-mer frequency vector for a protein sequence.
    For memory reasons we use a sparse dict and convert to pandas Series.
    """
    seq = seq.upper()
    counts = Counter()
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i+k]
        # skip kmers with non-standard amino acids
        if any(c not in AMINO_ACIDS for c in kmer):
            continue
        counts[kmer] += 1
    total = sum(counts.values()) or 1
    # normalized frequencies
    for kmer in list(counts):
        counts[kmer] = counts[kmer] / total
    return counts

def build_kmer_feature_df(df: pd.DataFrame, k=3, top_n_kmers=2000):
    """
    Build k-mer features for each sequence in df['sequence'].
    Steps:
      - compute counts for each sequence
      - find top N kmers across dataset (by total freq)
      - produce dense DataFrame of shape (n_samples, top_n_kmers)
    """
    # compute k-mer counters
    counters = []
    all_counts = Counter()
    for seq in df['sequence'].fillna(""):
        c = protein_kmer_counts(seq, k=k)
        counters.append(c)
        all_counts.update(c)

    top_kmers = [kmer for kmer, _ in all_counts.most_common(top_n_kmers)]
    print("Top kmers chosen:", len(top_kmers))

    # build matrix
    data = []
    for c in counters:
        row = [c.get(kmer, 0.0) for kmer in top_kmers]
        data.append(row)
    X = pd.DataFrame(data, columns=[f"kmer_{k}" for k in top_kmers])
    return X

# Optional: ProtBERT embeddings (requires transformers & torch & internet to download)
def get_protbert_embeddings(seqs, model_name="Rostlab/prot_bert", batch_size=8, device="cpu"):
    """
    Return embeddings (mean pooled) for a list of protein sequences.
    NOTE: this requires huggingface transformers and internet to download model.
    """
    from transformers import AutoTokenizer, AutoModel
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    embeddings = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i:i+batch_size]
            # format sequences like "A B C D ..." with spaces per prot model requirement
            batch_tokens = [" ".join(list(s)) for s in batch]
            enc = tokenizer(batch_tokens, return_tensors="pt", padding=True, truncation=True)
            enc = {k:v.to(device) for k,v in enc.items()}
            out = model(**enc)
            # mean pool last_hidden_state (skip padding)
            last = out.last_hidden_state.cpu()
            attention_mask = enc['attention_mask'].cpu().unsqueeze(-1)
            mask_sum = attention_mask.sum(1)
            pooled = (last * attention_mask).sum(1) / mask_sum
            embeddings.append(pooled.numpy())
    embeddings = np.vstack(embeddings)
    return embeddings

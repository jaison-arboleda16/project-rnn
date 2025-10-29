import re
import json
import math
import random
from collections import Counter, defaultdict
import numpy as np
import torch

SPECIAL_TOKENS = ['<pad>', '<s>', '</s>', '<unk>']


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def remove_bom(s: str) -> str:
    # Remove UTF BOM if present
    return s.replace('\ufeff', '')


def clean_line(line: str) -> str:
    # Basic cleaning: strip, lowercase, collapse spaces
    if line is None:
        return ''
    line = remove_bom(line)
    line = line.replace('\r', '')
    line = line.strip().lower()
    line = re.sub(r"\s+", ' ', line)
    return line


def detect_text_column(df):
    # Choose the column with the largest total text length (non-null)
    text_cols = []
    for c in df.columns:
        # only consider object columns
        if df[c].dtype == object:
            total = df[c].dropna().astype(str).map(len).sum()
            text_cols.append((total, c))
    if not text_cols:
        raise ValueError('No text-like column found in CSV')
    text_cols.sort(reverse=True)
    return text_cols[0][1]


def lines_from_text_block(text_block: str):
    # Preserve stanza breaks: separate by blank lines; return list of verse lines
    if not isinstance(text_block, str):
        return []
    # Normalize newlines
    text_block = text_block.replace('\r\n', '\n').replace('\r', '\n')
    # Split into lines and keep empty lines between stanzas
    lines = [clean_line(l) for l in text_block.split('\n')]
    # Keep lines as-is (empty lines allowed)
    return lines


def build_vocab(lines, max_vocab=8000):
    # lines: iterable of strings (each line is a verse or blank)
    words = []
    for l in lines:
        if not l:
            continue
        tokens = l.split()
        words.extend(tokens)
    freq = Counter(words)
    most = [w for w, _ in freq.most_common(max_vocab)]
    token_to_idx = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for w in most:
        if w in token_to_idx:
            continue
        token_to_idx[w] = len(token_to_idx)
    idx_to_token = {i: t for t, i in token_to_idx.items()}
    return token_to_idx, idx_to_token, freq


def tokens_to_indices(tokens, token_to_idx, max_words=None):
    # tokens: list of token strings
    res = []
    for t in tokens:
        res.append(token_to_idx.get(t, token_to_idx['<unk>']))
    if max_words is not None:
        res = res[:max_words]
    return res


def indices_to_tokens(indices, idx_to_token):
    return [idx_to_token.get(i, '<unk>') for i in indices]


def get_rhyme_suffix(word: str, rhyme_suffix_len=3):
    if not word:
        return ''
    w = re.sub(r"[^\wáéíóúüñÁÉÍÓÚÜÑ]", '', word, flags=re.UNICODE)
    w = w.lower()
    return w[-rhyme_suffix_len:] if len(w) >= rhyme_suffix_len else w


def build_rhyme_labels(vocab_words, rhyme_suffix_len=3):
    # vocab_words: iterable of words
    # returns: word2label (word->label like 'A','B'...), suffix2label
    suffix_counts = Counter()
    word_suffix = {}
    for w in vocab_words:
        s = get_rhyme_suffix(w, rhyme_suffix_len)
        word_suffix[w] = s
        suffix_counts[s] += 1
    # Assign labels A,B,C... by frequency order
    labels = {}
    label_map = {}
    for i, (suf, _) in enumerate(suffix_counts.most_common()):
        label = chr(ord('A') + (i % 26))
        label_map[suf] = label
    word2label = {w: label_map[word_suffix[w]] for w in vocab_words}
    return word2label, label_map


def top_k_sampling(probs, k=50):
    # probs: 1D numpy or torch tensor of probabilities (not logits), returns index
    if isinstance(probs, torch.Tensor):
        probs = probs.cpu().numpy()
    if k <= 0 or k >= len(probs):
        choices = np.arange(len(probs))
        p = probs
    else:
        idx = np.argpartition(-probs, k - 1)[:k]
        p = probs[idx]
        p = p / p.sum()
        choices = idx
    return np.random.choice(choices, p=p)


def constrained_last_word_sampling(logits, idx_to_token, token_to_idx, word2label, target_label, topk=50, temp=1.0):
    # logits: 1D torch.Tensor of shape (vocab_size,)
    probs = torch.softmax(logits / max(1e-8, temp), dim=-1).cpu().numpy()
    # Find candidate indices whose word maps to target_label
    candidates = [i for i, w in idx_to_token.items() if word2label.get(w) == target_label]
    if len(candidates) > 0:
        cand_probs = probs[candidates]
        s = cand_probs.sum()
        if s <= 0:
            # fallback to topk
            return top_k_sampling(probs, k=topk)
        cand_probs = cand_probs / s
        return np.random.choice(candidates, p=cand_probs)
    # fallback: top-k sampling
    return top_k_sampling(probs, k=topk)

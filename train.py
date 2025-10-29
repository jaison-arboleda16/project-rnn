import os
import json
import argparse
from collections import defaultdict
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from tqdm import tqdm

from utils import (
    set_seed,
    detect_text_column,
    lines_from_text_block,
    clean_line,
    build_vocab,
    tokens_to_indices,
    SPECIAL_TOKENS,
    build_rhyme_labels,
)
from model import PoetryModel


class VersesDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return torch.tensor(self.sequences[idx], dtype=torch.long)


def collate_fn(batch):
    lengths = [b.size(0) for b in batch]
    maxlen = max(lengths)
    padded = torch.full((len(batch), maxlen), fill_value=0, dtype=torch.long)
    for i, b in enumerate(batch):
        padded[i, : b.size(0)] = b
    return padded


def prepare_data(csv_path, out_txt='poetry.txt', max_words=None):
    df = pd.read_csv(csv_path, encoding='utf-8')
    text_col = detect_text_column(df)
    lines = []
    for v in df[text_col].astype(str).fillna(''):
        block_lines = lines_from_text_block(v)
        # split into verses, keep blank lines as stanza separators
        for l in block_lines:
            if l == '':
                # keep a blank line to signal stanza break
                lines.append('')
            else:
                toks = l.split()
                if max_words:
                    toks = toks[:max_words]
                lines.append(' '.join(toks))
    # write poetry.txt with newlines preserved
    with open(out_txt, 'w', encoding='utf-8') as f:
        for l in lines:
            f.write(l + '\n')
    return lines


def build_sequences(lines, token_to_idx, max_len=None):
    seqs = []
    for l in lines:
        if l == '':
            # keep stanza separator as empty line -> skip sequence
            continue
        toks = l.split()
        toks = ['<s>'] + toks + ['</s>']
        idxs = tokens_to_indices(toks, token_to_idx, max_words=None)
        seqs.append(idxs)
    return seqs


def train(args):
    set_seed(42)
    os.makedirs('checkpoints', exist_ok=True)
    print('Preparing data...')
    lines = prepare_data(args.csv, out_txt='poetry.txt', max_words=args.max_words)
    token_to_idx, idx_to_token, freq = build_vocab(lines, max_vocab=args.max_vocab)
    vocab_size = len(token_to_idx)
    print(f'Vocab size: {vocab_size}')
    # build rhyme labels
    word2label, suffix_map = build_rhyme_labels([w for w in token_to_idx.keys() if w not in SPECIAL_TOKENS], args.rhyme_suffix_len)
    # save vocab
    vocab = {'token_to_idx': token_to_idx, 'idx_to_token': idx_to_token, 'word2label': word2label, 'suffix2label': suffix_map}
    with open('vocab.json', 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    sequences = build_sequences(lines, token_to_idx)
    print(f'Number of verses (lines): {len(sequences)}')
    dataset = VersesDataset(sequences)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    device = torch.device(args.device)
    model = PoetryModel(vocab_size=vocab_size, embed_dim=128, hidden_size=256, num_layers=1, dropout=0.2, pad_idx=token_to_idx['<pad>'])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=token_to_idx['<pad>'])

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_tokens = 0
        for batch in tqdm(loader, desc=f'Epoch {epoch}'):
            batch = batch.to(device)
            # inputs and targets
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            optimizer.zero_grad()
            logits, _ = model(inputs)
            # logits: (batch, seq_len, vocab)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_tokens += 1
        avg_loss = total_loss / max(1, n_tokens)
        ckpt_path = os.path.join('checkpoints', f'model_epoch_{epoch}.pt')
        torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'vocab': vocab}, ckpt_path)
        print(f'Epoch {epoch} done. avg_loss={avg_loss:.4f} checkpoint={ckpt_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='poems.csv')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--max_vocab', type=int, default=8000)
    parser.add_argument('--rhyme_suffix_len', type=int, default=3)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max_words', type=int, default=None, help='Truncate lines to this many words during preprocessing')
    args = parser.parse_args()
    train(args)

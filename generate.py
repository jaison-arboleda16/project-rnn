import os
import json
import argparse
import random
import time
import torch
import numpy as np

from utils import set_seed, top_k_sampling, constrained_last_word_sampling
from model import PoetryModel


def load_vocab(vocab_path='vocab.json'):
    with open(vocab_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def pick_scheme_mapping(scheme, available_labels):
    # Map scheme letters (A,B,...) to actual rhyme labels from available_labels
    mapping = {}
    used = set()
    for ch in scheme:
        if ch in mapping:
            continue
        choices = [l for l in available_labels if l not in used]
        if not choices:
            choices = list(available_labels)
        sel = random.choice(choices)
        mapping[ch] = sel
        used.add(sel)
    return mapping


def generate(args):
    set_seed(42)
    device = torch.device(args.device)
    vocab = load_vocab(args.vocab)
    token_to_idx = vocab['token_to_idx']
    idx_to_token = {int(k): v for k, v in vocab['idx_to_token'].items()}
    word2label = vocab.get('word2label', {})
    vocab_size = len(token_to_idx)

    # load model
    ckpt = torch.load(args.model, map_location='cpu')
    model = PoetryModel(vocab_size=vocab_size, embed_dim=128, hidden_size=256, num_layers=1, dropout=0.2, pad_idx=token_to_idx['<pad>'])
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    scheme = args.scheme.upper()
    available_labels = set(word2label.values()) if word2label else set()
    mapping_template = pick_scheme_mapping(scheme, available_labels) if available_labels else {c: 'A' for c in set(scheme)}

    samples = []
    for s in range(args.stanzas):
        mapping = mapping_template.copy()  # same mapping per stanza
        stanza = []
        for l in range(args.lines_per_stanza):
            scheme_char = scheme[l % len(scheme)]
            target_label = mapping.get(scheme_char, None)
            # generate a line
            line_tokens = ['<s>']
            hidden = None
            for wi in range(args.max_words):
                input_idx = torch.tensor([[token_to_idx.get(line_tokens[-1], token_to_idx['<unk>'])]], dtype=torch.long).to(device)
                logits, hidden = model(input_idx)
                logits = logits[0, -1, :].detach()
                if wi == args.max_words - 1 and args.force_rhyme and target_label is not None:
                    chosen = constrained_last_word_sampling(logits, idx_to_token, token_to_idx, word2label, target_label, topk=args.topk, temp=args.temp)
                else:
                    probs = torch.softmax(logits / max(1e-8, args.temp), dim=-1).cpu().numpy()
                    chosen = top_k_sampling(probs, k=args.topk)
                w = idx_to_token.get(int(chosen), '<unk>')
                if w == '</s>':
                    break
                line_tokens.append(w)
            # remove initial <s>
            if line_tokens and line_tokens[0] == '<s>':
                line_tokens = line_tokens[1:]
            stanza.append(' '.join(line_tokens))
        samples.append('\n'.join(stanza))

    out = f"# Generated {args.stanzas} stanzas ({args.lines_per_stanza} lines each) scheme={args.scheme} time={time.asctime()}\n\n"
    out += '\n\n'.join(samples)
    with open(args.out, 'a', encoding='utf-8') as f:
        f.write(out + '\n\n')
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='checkpoints/model_epoch_6.pt')
    parser.add_argument('--vocab', default='vocab.json')
    parser.add_argument('--scheme', default='AABB')
    parser.add_argument('--stanzas', type=int, default=2)
    parser.add_argument('--lines_per_stanza', type=int, default=4)
    parser.add_argument('--max_words', type=int, default=10)
    parser.add_argument('--temp', type=float, default=1.0)
    parser.add_argument('--topk', type=int, default=50)
    parser.add_argument('--rhyme_suffix_len', type=int, default=3)
    parser.add_argument('--force_rhyme', type=lambda x: x.lower() in ('1','true','yes'), default=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', default='samples.txt')
    args = parser.parse_args()
    generate(args)

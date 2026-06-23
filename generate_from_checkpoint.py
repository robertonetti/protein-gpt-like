#!/usr/bin/env python3
"""Generate unaligned protein sequences from a trained GPTTransformer checkpoint."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from transformer import GPTTransformer


# -----------------------------------------------------------------------------
# Edit these values directly, then run:
# python3 transformer/generate_from_checkpoint.py
# -----------------------------------------------------------------------------
CHECKPOINT_PATH = "checkpoints/filtered/PF00085_GPT_L16_H16_E128/PF00085_GPT_iter5250.pt"
VOCAB_FASTA = "data/CL0172/PF00085_vs_PF08534/train.fasta"
N_SEQUENCES = 20_000
GENERATION_BATCH_SIZE = 1024
BLOCK_SIZE = 177
SEQUENCE_LENGTH = 175
N_LAYER = None  # None = infer from checkpoint folder name, e.g. L16.
N_HEAD = None  # None = infer from checkpoint folder name, e.g. H16.
N_EMBD = None  # None = infer from checkpoint folder name, e.g. E128.
DROPOUT = 0.1
TEMPERATURE = 1.0
TOP_K = None
SEED = 1337
OUTPUT_FASTA = None  # None = save next to checkpoint as <checkpoint>.generated_N<...>.fasta.
USE_TORCH_COMPILE = False  # Usually slower for this autoregressive generation without KV cache.


def read_fasta_sequences(path: Path) -> list[str]:
    sequences = []
    current = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    sequences.append("".join(current))
                    current = []
                continue
            current.append(line)
    if current:
        sequences.append("".join(current))
    return [seq for seq in sequences if seq]


def build_vocab(vocab_fasta: Path):
    sequences = read_fasta_sequences(vocab_fasta)
    chars = sorted(set("\n".join(sequences)))
    pad_token = "?"
    chars = chars + [pad_token]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos, stoi[pad_token]


def infer_architecture_from_checkpoint_name(checkpoint_path: Path):
    match = re.search(r"_L(\d+)_H(\d+)_E(\d+)", str(checkpoint_path))
    if match is None:
        return None
    return tuple(int(value) for value in match.groups())


def decode_generated(row, itos, pad_token_id, eos_id):
    chars = []
    for token in row[1:]:
        token = int(token)
        if token == pad_token_id or token == eos_id:
            break
        chars.append(itos[token])
    return "".join(chars)


def write_fasta(path: Path, records: list[tuple[str, str]], width: int = 80):
    with path.open("w", encoding="utf-8") as handle:
        for header, sequence in records:
            handle.write(f">{header}\n")
            for start in range(0, len(sequence), width):
                handle.write(sequence[start : start + width] + "\n")


@torch.inference_mode()
def generate_batch_fast(
    model,
    batch_size: int,
    max_new_tokens: int,
    block_size: int,
    bos_eos_token: int,
    pad_token: int,
    device,
    temperature: float,
    top_k: int | None,
):
    """Autoregressive batched sampling with preallocated token storage.

    This avoids the repeated torch.cat and duplicate probability computation used
    by the older notebook helper. The model still does not have KV cache, so each
    step recomputes the current context.
    """
    sequences = torch.full(
        (batch_size, max_new_tokens + 1),
        pad_token,
        dtype=torch.long,
        device=device,
    )
    sequences[:, 0] = bos_eos_token
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for step in range(max_new_tokens):
        end = step + 1
        start = max(0, end - block_size)
        idx_cond = sequences[:, start:end]
        logits = model(idx_cond)["logits"][:, -1, :]
        if temperature != 1.0:
            logits = logits / temperature
        if top_k is not None:
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < values[:, [-1]], -float("inf"))

        if finished.any():
            logits = logits.clone()
            logits[finished, :] = -float("inf")
            logits[finished, pad_token] = 0.0

        probs = F.softmax(logits, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
        sequences[:, step + 1] = next_tokens

        finished = finished | (next_tokens == bos_eos_token)
        if finished.all():
            break

    return sequences


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate FASTA sequences from a GPTTransformer checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint .pt path.")
    parser.add_argument(
        "--vocab-fasta",
        type=Path,
        default=None,
        help="FASTA used to reconstruct the training vocabulary.",
    )
    parser.add_argument("--n", type=int, default=None, help="Number of sequences to generate.")
    parser.add_argument("--batch-size", type=int, default=None, help="Generation batch size.")
    parser.add_argument("--block-size", type=int, default=None, help="Model context length.")
    parser.add_argument("--sequence-length", type=int, default=None, help="Max biological length.")
    parser.add_argument("--n-layer", type=int, default=None, help="Transformer layers.")
    parser.add_argument("--n-head", type=int, default=None, help="Attention heads.")
    parser.add_argument("--n-embd", type=int, default=None, help="Embedding dimension.")
    parser.add_argument("--dropout", type=float, default=None, help="Model dropout config.")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    parser.add_argument("--top-k", type=int, default=None, help="Optional top-k sampling.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--output", type=Path, default=None, help="Output FASTA path.")
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Do not call torch.compile. Recommended for autoregressive generation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    checkpoint = args.checkpoint if args.checkpoint is not None else Path(CHECKPOINT_PATH)
    vocab_fasta = args.vocab_fasta if args.vocab_fasta is not None else Path(VOCAB_FASTA)
    n_sequences = args.n if args.n is not None else N_SEQUENCES
    generation_batch_size = (
        args.batch_size if args.batch_size is not None else GENERATION_BATCH_SIZE
    )
    block_size = args.block_size if args.block_size is not None else BLOCK_SIZE
    sequence_length = args.sequence_length if args.sequence_length is not None else SEQUENCE_LENGTH
    dropout = args.dropout if args.dropout is not None else DROPOUT
    temperature = args.temperature if args.temperature is not None else TEMPERATURE
    top_k = args.top_k if args.top_k is not None else TOP_K
    seed = args.seed if args.seed is not None else SEED
    output_arg = args.output if args.output is not None else OUTPUT_FASTA
    use_torch_compile = USE_TORCH_COMPILE and not args.no_compile
    if not checkpoint.is_absolute():
        checkpoint = script_dir / checkpoint
    if not vocab_fasta.is_absolute():
        vocab_fasta = script_dir / vocab_fasta
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not vocab_fasta.exists():
        raise FileNotFoundError(vocab_fasta)

    inferred = infer_architecture_from_checkpoint_name(checkpoint)
    if inferred is not None:
        inferred_layers, inferred_heads, inferred_embd = inferred
        n_layer = args.n_layer if args.n_layer is not None else (N_LAYER or inferred_layers)
        n_head = args.n_head if args.n_head is not None else (N_HEAD or inferred_heads)
        n_embd = args.n_embd if args.n_embd is not None else (N_EMBD or inferred_embd)
    else:
        missing = [
            name
            for name, value in [
                ("--n-layer", args.n_layer),
                ("--n-head", args.n_head),
                ("--n-embd", args.n_embd),
            ]
            if value is None
        ]
        if N_LAYER is not None and N_HEAD is not None and N_EMBD is not None:
            n_layer = args.n_layer if args.n_layer is not None else N_LAYER
            n_head = args.n_head if args.n_head is not None else N_HEAD
            n_embd = args.n_embd if args.n_embd is not None else N_EMBD
        elif missing:
            raise ValueError(
                "Could not infer architecture from checkpoint path. Provide "
                + ", ".join(missing)
            )
        else:
            n_layer = args.n_layer
            n_head = args.n_head
            n_embd = args.n_embd

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    chars, stoi, itos, pad_token = build_vocab(vocab_fasta)
    bos_eos_token = stoi["\n"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = torch.load(checkpoint, map_location="cpu")
    model = GPTTransformer(
        vocab_size=len(chars),
        embed_dim=n_embd,
        num_layers=n_layer,
        num_heads=n_head,
        mlp_ratio=4,
        dropout_p=dropout,
        pad_id=pad_token,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    if use_torch_compile:
        # For generation with changing sequence lengths this can recompile often.
        # Keep it optional; --no-compile is usually faster for this model.
        model = torch.compile(model)

    output = None if output_arg is None else Path(output_arg)
    if output is None:
        output = checkpoint.parent / f"{checkpoint.stem}.generated_N{n_sequences}.fasta"
    elif not output.is_absolute():
        output = checkpoint.parent / output

    records = []
    generated_total = 0
    with torch.inference_mode():
        pbar = tqdm(total=n_sequences, desc="Generating", dynamic_ncols=True)
        while generated_total < n_sequences:
            current_batch = min(generation_batch_size, n_sequences - generated_total)
            tokens = generate_batch_fast(
                model=model,
                batch_size=current_batch,
                max_new_tokens=sequence_length + 1,
                block_size=block_size,
                bos_eos_token=bos_eos_token,
                pad_token=pad_token,
                device=device,
                temperature=temperature,
                top_k=top_k,
            )
            tokens = tokens.cpu()
            for row in tokens:
                seq = decode_generated(row, itos, pad_token, bos_eos_token)
                records.append((f"generated_{generated_total}", seq))
                generated_total += 1
            pbar.update(current_batch)
        pbar.close()

    nonempty_records = [(header, seq) for header, seq in records if seq]
    write_fasta(output, nonempty_records)

    lengths = [len(seq) for _, seq in nonempty_records]
    print(f"Checkpoint: {checkpoint}")
    print(f"Vocab FASTA: {vocab_fasta}")
    print(f"Device: {device}")
    print(f"Architecture: L={n_layer} H={n_head} E={n_embd} vocab={len(chars)}")
    print(f"Requested sequences: {n_sequences}")
    print(f"Non-empty sequences written: {len(nonempty_records)}")
    if lengths:
        print(
            f"Length summary: min={min(lengths)} mean={sum(lengths) / len(lengths):.2f} "
            f"max={max(lengths)}"
        )
    print(f"Output FASTA: {output}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)

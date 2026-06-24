"""
Sample sequences from a trained protein-gpt checkpoint and compute their likelihoods.

Called via the CLI:
    protein-gpt -sample -json sample_config.json
"""

from __future__ import annotations

import csv
import datetime
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .model import GPTTransformer
from .train import (
    BOS_EOS_TOKEN,
    DEFAULT_ALPHABET,
    PAD_TOKEN,
    extract_model_state_dict,
    strip_module_prefix,
    validate_checkpoint_dimensions,
)

_REQUIRED_FIELDS = {"n_sequences", "checkpoint", "n_embd", "n_head", "n_layer", "output_dir"}

_SAMPLE_DEFAULTS: dict[str, Any] = {
    "temperature": 1.0,
    "top_k": None,
    "seed": 1337,
    "batch_size": 256,
    "max_sequence_length": 261,
    "block_size": 262,
    "mlp_ratio": 4,
}


def sample_from_config(config: dict[str, Any]) -> None:
    missing = _REQUIRED_FIELDS - set(config)
    if missing:
        sys.exit(f"Sample config is missing required fields: {', '.join(sorted(missing))}")

    cfg = dict(_SAMPLE_DEFAULTS)
    cfg.update(config)

    checkpoint_path = Path(cfg["checkpoint"])
    output_dir = Path(cfg["output_dir"])
    n_sequences = int(cfg["n_sequences"])
    n_embd = int(cfg["n_embd"])
    n_head = int(cfg["n_head"])
    n_layer = int(cfg["n_layer"])
    batch_size = int(cfg["batch_size"])
    max_sequence_length = int(cfg["max_sequence_length"])
    block_size = int(cfg["block_size"])
    temperature = float(cfg["temperature"])
    top_k = int(cfg["top_k"]) if cfg["top_k"] is not None else None
    seed = int(cfg["seed"])
    mlp_ratio = int(cfg["mlp_ratio"])

    if not checkpoint_path.is_file():
        sys.exit(f"Checkpoint not found: {checkpoint_path}")

    chars = sorted(set(DEFAULT_ALPHABET) | {BOS_EOS_TOKEN}) + [PAD_TOKEN]
    stoi = {ch: idx for idx, ch in enumerate(chars)}
    itos = {idx: ch for ch, idx in stoi.items()}
    pad_id = stoi[PAD_TOKEN]
    bos_eos_id = stoi[BOS_EOS_TOKEN]
    vocab_size = len(chars)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = GPTTransformer(
        vocab_size=vocab_size,
        embed_dim=n_embd,
        num_layers=n_layer,
        num_heads=n_head,
        mlp_ratio=mlp_ratio,
        dropout_p=0.0,
        pad_id=pad_id,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = strip_module_prefix(extract_model_state_dict(checkpoint, checkpoint_path))
    validate_checkpoint_dimensions(model, state_dict, checkpoint_path)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Sampling {n_sequences} sequences from {checkpoint_path} on {device}...")
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    t_start = time.monotonic()

    sequences: list[str] = []
    for start in tqdm(range(0, n_sequences, batch_size), desc="Sampling"):
        bs = min(batch_size, n_sequences - start)
        tokens = _sample_batch(
            model, bs, max_sequence_length, block_size,
            pad_id, bos_eos_id, device, temperature, top_k, generator,
        )
        sequences.extend(_decode_tokens(tokens, bos_eos_id, pad_id, itos))

    print("Computing sequence likelihoods...")
    ll_results = _compute_likelihoods(
        model, sequences, stoi, pad_id, bos_eos_id, block_size, device, batch_size,
    )

    elapsed = time.monotonic() - t_start

    fasta_path = output_dir / "samples.fasta"
    csv_path = output_dir / "samples.csv"

    lengths: list[int] = []
    log_lls: list[float] = []
    ll_per_tokens: list[float] = []

    with (
        fasta_path.open("w", encoding="utf-8") as fasta_f,
        csv_path.open("w", newline="", encoding="utf-8") as csv_f,
    ):
        writer = csv.writer(csv_f)
        writer.writerow(["header", "sequence", "length", "log_likelihood", "log_likelihood_per_token"])
        for i, (seq, (ll, n_tokens)) in enumerate(zip(sequences, ll_results), start=1):
            length = len(seq)
            ll_per_token = ll / n_tokens if n_tokens > 0 else float("nan")
            lengths.append(length)
            log_lls.append(ll)
            ll_per_tokens.append(ll_per_token)
            fasta_header = f"sequence_{i} length={length} log_likelihood={ll:.6f} log_likelihood_per_token={ll_per_token:.6f}"
            fasta_f.write(f">{fasta_header}\n")
            for pos in range(0, max(length, 1), 80):
                fasta_f.write(seq[pos : pos + 80] + "\n")
            writer.writerow([f"sequence_{i}", seq, length, f"{ll:.6f}", f"{ll_per_token:.6f}"])

    _write_log(
        output_dir=output_dir,
        command="sample",
        cfg=cfg,
        device=device,
        elapsed=elapsed,
        lengths=lengths,
        log_lls=log_lls,
        ll_per_tokens=ll_per_tokens,
    )

    print(f"Saved {n_sequences} sequences to:")
    print(f"  {fasta_path}")
    print(f"  {csv_path}")


@torch.inference_mode()
def _sample_batch(
    model: GPTTransformer,
    batch_size: int,
    max_sequence_length: int,
    block_size: int,
    pad_id: int,
    bos_eos_id: int,
    device: torch.device,
    temperature: float,
    top_k: int | None,
    generator: torch.Generator,
) -> torch.Tensor:
    tokens = torch.full(
        (batch_size, max_sequence_length + 1), pad_id, dtype=torch.long, device=device
    )
    tokens[:, 0] = bos_eos_id
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for step in range(max_sequence_length):
        end = step + 1
        start = max(0, end - block_size)
        logits = model(tokens[:, start:end])["logits"][:, -1, :]

        if temperature != 1.0:
            logits = logits / temperature
        if top_k is not None:
            values, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < values[:, [-1]], -float("inf"))
        if finished.any():
            logits = logits.clone()
            logits[finished, :] = -float("inf")
            logits[finished, pad_id] = 0.0

        probs = F.softmax(logits, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)
        tokens[:, step + 1] = next_tokens
        finished = finished | (next_tokens == bos_eos_id) | (next_tokens == pad_id)
        if finished.all():
            break

    return tokens


def _decode_tokens(
    tokens: torch.Tensor, bos_eos_id: int, pad_id: int, itos: dict[int, str]
) -> list[str]:
    sequences: list[str] = []
    for row in tokens.cpu().tolist():
        chars: list[str] = []
        for token in row[1:]:
            if token in (bos_eos_id, pad_id):
                break
            chars.append(itos[token])
        sequences.append("".join(chars))
    return sequences


@torch.inference_mode()
def _compute_likelihoods(
    model: GPTTransformer,
    sequences: list[str],
    stoi: dict[str, int],
    pad_id: int,
    bos_eos_id: int,
    block_size: int,
    device: torch.device,
    batch_size: int,
) -> list[tuple[float, int]]:
    """Return (total_log_likelihood, n_scored_tokens) for each sequence (scores seq + EOS)."""
    results: list[tuple[float, int]] = []
    max_len = block_size + 1

    for start in tqdm(range(0, len(sequences), batch_size), desc="Likelihoods"):
        batch_seqs = sequences[start : start + batch_size]
        bs = len(batch_seqs)

        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        for i, seq in enumerate(batch_seqs):
            encoded = [bos_eos_id] + [stoi[ch] for ch in seq if ch in stoi] + [bos_eos_id]
            encoded = encoded[:max_len]
            input_ids[i, : len(encoded)] = torch.tensor(encoded, dtype=torch.long, device=device)

        x = input_ids[:, :-1]
        y = input_ids[:, 1:]

        logits = model(x)["logits"]
        log_probs = F.log_softmax(logits, dim=-1)
        target_log_probs = log_probs.gather(2, y.unsqueeze(-1)).squeeze(-1)
        mask = (y != pad_id)
        seq_ll = (target_log_probs * mask.float()).sum(dim=-1)
        n_tokens = mask.sum(dim=-1)

        for ll, n in zip(seq_ll.cpu().tolist(), n_tokens.cpu().tolist()):
            results.append((ll, int(n)))

    return results


def _write_log(
    output_dir: Path,
    command: str,
    cfg: dict,
    device: torch.device,
    elapsed: float,
    lengths: list[int],
    log_lls: list[float],
    ll_per_tokens: list[float],
    extra_lines: list[str] | None = None,
) -> None:
    import statistics as _stats

    n = len(lengths)
    seq_per_s = n / elapsed if elapsed > 0 else float("nan")

    def _fmt(vals: list[float]) -> str:
        if not vals:
            return "n/a"
        return (
            f"mean={_stats.mean(vals):.4f}  "
            f"std={(_stats.pstdev(vals) if len(vals) > 1 else 0.0):.4f}  "
            f"min={min(vals):.4f}  "
            f"max={max(vals):.4f}"
        )

    lines = [
        f"=== protein-gpt {command} ===",
        f"Date:       {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Device:     {device}",
        "",
        "--- Config ---",
        f"Checkpoint:            {cfg.get('checkpoint', 'n/a')}",
        f"n_sequences:           {cfg.get('n_sequences', n)}",
        f"batch_size:            {cfg.get('batch_size', 'n/a')}",
        f"seed:                  {cfg.get('seed', 'n/a')}",
        f"temperature:           {cfg.get('temperature', 'n/a')}",
        f"top_k:                 {cfg.get('top_k', 'n/a')}",
        f"max_sequence_length:   {cfg.get('max_sequence_length', 'n/a')}",
        "",
        "--- Results ---",
        f"Sequences generated:   {n}",
        f"Elapsed:               {elapsed:.1f}s  ({seq_per_s:.2f} seq/s)",
        "",
        "--- Sequence statistics ---",
        f"length:                    {_fmt([float(l) for l in lengths])}",
        f"log_likelihood:            {_fmt(log_lls)}",
        f"log_likelihood_per_token:  {_fmt(ll_per_tokens)}",
    ]
    if extra_lines:
        lines += [""] + extra_lines

    (output_dir / "run_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

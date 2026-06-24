"""Entry point for `protein-gpt -sample_mc`.
Generates protein sequences using Iterative Lookback Monte Carlo (ILMC).
"""

from __future__ import annotations

import csv
import datetime
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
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
from .mc import decode_state, run_ilmc_batch

_REQUIRED = {"n_sequences", "checkpoint", "n_embd", "n_head", "n_layer", "output_dir"}

_DEFAULTS: dict[str, Any] = {
    "beta":               1.0,
    "mc_block_size":      2,
    "window_size":        5,
    "num_resamples":      10,
    "max_sequence_length": 261,
    "block_size":         262,
    "batch_size":         64,
    "seed":               1337,
    "mlp_ratio":          4,
}


def sample_mc_from_config(config: dict[str, Any]) -> None:
    missing = _REQUIRED - set(config)
    if missing:
        sys.exit(f"Sample-MC config missing required fields: {', '.join(sorted(missing))}")

    cfg = dict(_DEFAULTS)
    cfg.update(config)

    checkpoint_path = Path(cfg["checkpoint"])
    output_dir      = Path(cfg["output_dir"])

    if not checkpoint_path.is_file():
        sys.exit(f"Checkpoint not found: {checkpoint_path}")

    chars      = sorted(set(DEFAULT_ALPHABET) | {BOS_EOS_TOKEN}) + [PAD_TOKEN]
    stoi       = {ch: idx for idx, ch in enumerate(chars)}
    itos       = {idx: ch for ch, idx in stoi.items()}
    pad_id     = stoi[PAD_TOKEN]
    bos_eos_id = stoi[BOS_EOS_TOKEN]
    vocab_size = len(chars)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(cfg["seed"]))
    generator = torch.Generator(device=device)
    generator.manual_seed(int(cfg["seed"]))

    model = GPTTransformer(
        vocab_size  = vocab_size,
        embed_dim   = int(cfg["n_embd"]),
        num_layers  = int(cfg["n_layer"]),
        num_heads   = int(cfg["n_head"]),
        mlp_ratio   = int(cfg["mlp_ratio"]),
        dropout_p   = 0.0,
        pad_id      = pad_id,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    sd   = strip_module_prefix(extract_model_state_dict(ckpt, checkpoint_path))
    validate_checkpoint_dimensions(model, sd, checkpoint_path)
    model.load_state_dict(sd, strict=True)
    model.eval()

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    n_sequences   = int(cfg["n_sequences"])
    batch_size    = int(cfg["batch_size"])
    max_seq_len   = int(cfg["max_sequence_length"])
    ctx_size      = int(cfg["block_size"])
    beta          = float(cfg["beta"])
    mc_block_size = int(cfg["mc_block_size"])
    window_size   = int(cfg["window_size"])
    num_resamples = int(cfg["num_resamples"])

    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"ILMC sampling: {n_sequences} sequences | β={beta} | "
        f"block={mc_block_size} | window={window_size} | "
        f"resamples={num_resamples} | device={device}"
    )

    all_seqs:    list[str]   = []
    all_lengths: list[int]   = []
    all_ll:      list[float] = []

    t_start = time.monotonic()

    n_batches = math.ceil(n_sequences / batch_size)
    for batch_idx, batch_start in enumerate(tqdm(range(0, n_sequences, batch_size), desc="Batches")):
        B     = min(batch_size, n_sequences - batch_start)
        print(f"\nBatch {batch_idx + 1}/{n_batches}  ({B} sequences)", flush=True)
        state = run_ilmc_batch(
            model, B, max_seq_len, beta, mc_block_size, window_size, num_resamples,
            pad_id, bos_eos_id, ctx_size, device, generator, verbose=True,
        )
        seqs = decode_state(state, itos, pad_id, bos_eos_id)
        for i, seq in enumerate(seqs):
            n_scored = int(state.lengths[i].item())   # amino acids + EOS
            total_ll = float(state.legacy_lp[i, 1:n_scored + 1].sum().item())
            all_seqs.append(seq)
            all_lengths.append(len(seq))
            all_ll.append(total_ll)

    elapsed = time.monotonic() - t_start

    _write_outputs(output_dir, all_seqs, all_lengths, all_ll)
    _write_log(output_dir, cfg, device, elapsed, all_lengths, all_ll)
    print(f"Saved {n_sequences} sequences to {output_dir}/")


def _write_outputs(
    output_dir:     Path,
    sequences:      list[str],
    lengths:        list[int],
    log_likelihoods: list[float],
) -> None:
    fasta_path = output_dir / "samples.fasta"
    csv_path   = output_dir / "samples.csv"

    with (
        fasta_path.open("w", encoding="utf-8") as ff,
        csv_path.open("w", newline="", encoding="utf-8") as cf,
    ):
        writer = csv.writer(cf)
        writer.writerow(["header", "sequence", "length", "log_likelihood", "log_likelihood_per_token"])
        for i, (seq, length, ll) in enumerate(zip(sequences, lengths, log_likelihoods), start=1):
            n_scored = length + 1       # amino acids + EOS token
            ll_pt    = ll / n_scored if n_scored > 0 else float("nan")
            header   = (
                f"sequence_{i} length={length} "
                f"log_likelihood={ll:.6f} log_likelihood_per_token={ll_pt:.6f}"
            )
            ff.write(f">{header}\n")
            for pos in range(0, max(length, 1), 80):
                ff.write(seq[pos : pos + 80] + "\n")
            writer.writerow([f"sequence_{i}", seq, length, f"{ll:.6f}", f"{ll_pt:.6f}"])


def _write_log(
    output_dir: Path,
    cfg: dict,
    device: torch.device,
    elapsed: float,
    lengths: list[int],
    log_lls: list[float],
) -> None:
    import statistics as _stats

    n = len(lengths)
    seq_per_s = n / elapsed if elapsed > 0 else float("nan")
    ll_per_tokens = [ll / (l + 1) for ll, l in zip(log_lls, lengths) if l + 1 > 0]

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
        "=== protein-gpt sample_mc ===",
        f"Date:       {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Device:     {device}",
        "",
        "--- Config ---",
        f"Checkpoint:            {cfg.get('checkpoint', 'n/a')}",
        f"n_sequences:           {cfg.get('n_sequences', n)}",
        f"batch_size:            {cfg.get('batch_size', 'n/a')}",
        f"seed:                  {cfg.get('seed', 'n/a')}",
        f"beta:                  {cfg.get('beta', 'n/a')}",
        f"mc_block_size:         {cfg.get('mc_block_size', 'n/a')}",
        f"window_size:           {cfg.get('window_size', 'n/a')}",
        f"num_resamples:         {cfg.get('num_resamples', 'n/a')}",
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
    (output_dir / "run_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

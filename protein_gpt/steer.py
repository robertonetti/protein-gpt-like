"""Entry point for `protein-gpt -steer`.
Generates protein sequences using ILMC with a second checkpoint as steering potential.

The steering model biases MH acceptance toward sequences it assigns high log-likelihood
without changing which model generates the tokens (always the base model).
Energy: E = -β·Σlog_p_base + Σlog_q_base - λ·Σlog_p_steer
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
from .mc import decode_state, run_ilmc_steered_batch

_REQUIRED = {
    "n_sequences", "checkpoint", "n_embd", "n_head", "n_layer",
    "steer_checkpoint", "steer_n_embd", "steer_n_head", "steer_n_layer",
    "output_dir",
}

_DEFAULTS: dict[str, Any] = {
    "beta":                1.0,
    "lambda_steer":        1.0,
    "mc_block_size":       2,
    "window_size":         5,
    "num_resamples":       10,
    "max_sequence_length": 261,
    "block_size":          262,
    "batch_size":          64,
    "seed":                1337,
    "mlp_ratio":           4,
    "steer_mlp_ratio":     4,
}


def steer_from_config(config: dict[str, Any]) -> None:
    missing = _REQUIRED - set(config)
    if missing:
        sys.exit(f"Steer config missing required fields: {', '.join(sorted(missing))}")

    cfg = dict(_DEFAULTS)
    cfg.update(config)

    base_ckpt_path  = Path(cfg["checkpoint"])
    steer_ckpt_path = Path(cfg["steer_checkpoint"])
    output_dir      = Path(cfg["output_dir"])

    for path in (base_ckpt_path, steer_ckpt_path):
        if not path.is_file():
            sys.exit(f"Checkpoint not found: {path}")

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

    def _load_model(ckpt_path: Path, n_embd: int, n_head: int, n_layer: int, mlp_ratio: int) -> GPTTransformer:
        m = GPTTransformer(
            vocab_size = vocab_size,
            embed_dim  = n_embd,
            num_layers = n_layer,
            num_heads  = n_head,
            mlp_ratio  = mlp_ratio,
            dropout_p  = 0.0,
            pad_id     = pad_id,
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        sd   = strip_module_prefix(extract_model_state_dict(ckpt, ckpt_path))
        validate_checkpoint_dimensions(m, sd, ckpt_path)
        m.load_state_dict(sd, strict=True)
        m.eval()
        return m

    base_model  = _load_model(
        base_ckpt_path,
        int(cfg["n_embd"]), int(cfg["n_head"]), int(cfg["n_layer"]), int(cfg["mlp_ratio"]),
    )
    steer_model = _load_model(
        steer_ckpt_path,
        int(cfg["steer_n_embd"]), int(cfg["steer_n_head"]), int(cfg["steer_n_layer"]),
        int(cfg["steer_mlp_ratio"]),
    )

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    n_sequences    = int(cfg["n_sequences"])
    batch_size     = int(cfg["batch_size"])
    max_seq_len    = int(cfg["max_sequence_length"])
    ctx_size       = int(cfg["block_size"])
    beta           = float(cfg["beta"])
    lambda_steer   = float(cfg["lambda_steer"])
    mc_block_size  = int(cfg["mc_block_size"])
    window_size    = int(cfg["window_size"])
    num_resamples  = int(cfg["num_resamples"])

    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"ILMC steered sampling: {n_sequences} sequences | β={beta} | λ={lambda_steer} | "
        f"block={mc_block_size} | window={window_size} | resamples={num_resamples} | device={device}"
    )
    print(f"  base model:    {base_ckpt_path}")
    print(f"  steer model:   {steer_ckpt_path}")

    all_seqs:        list[str]   = []
    all_lengths:     list[int]   = []
    all_ll:          list[float] = []
    all_steer_ll:    list[float] = []

    t_start = time.monotonic()

    n_batches = math.ceil(n_sequences / batch_size)
    for batch_idx, batch_start in enumerate(tqdm(range(0, n_sequences, batch_size), desc="Batches")):
        B = min(batch_size, n_sequences - batch_start)
        print(f"\nBatch {batch_idx + 1}/{n_batches}  ({B} sequences)", flush=True)
        state, steer_lp = run_ilmc_steered_batch(
            base_model, steer_model, B, max_seq_len, beta, lambda_steer,
            mc_block_size, window_size, num_resamples,
            pad_id, bos_eos_id, ctx_size, device, generator, verbose=True,
        )
        seqs = decode_state(state, itos, pad_id, bos_eos_id)
        for i, seq in enumerate(seqs):
            n_scored = int(state.lengths[i].item())
            total_ll       = float(state.legacy_lp[i, 1:n_scored + 1].sum().item())
            total_steer_ll = float(steer_lp[i, 1:n_scored + 1].sum().item())
            all_seqs.append(seq)
            all_lengths.append(len(seq))
            all_ll.append(total_ll)
            all_steer_ll.append(total_steer_ll)

    elapsed = time.monotonic() - t_start

    _write_outputs(output_dir, all_seqs, all_lengths, all_ll, all_steer_ll)
    _write_log(output_dir, cfg, device, elapsed, all_lengths, all_ll, all_steer_ll)
    print(f"Saved {n_sequences} sequences to {output_dir}/")


def _write_outputs(
    output_dir:   Path,
    sequences:    list[str],
    lengths:      list[int],
    log_lls:      list[float],
    steer_log_lls: list[float],
) -> None:
    fasta_path = output_dir / "samples.fasta"
    csv_path   = output_dir / "samples.csv"

    with (
        fasta_path.open("w", encoding="utf-8") as ff,
        csv_path.open("w", newline="", encoding="utf-8") as cf,
    ):
        writer = csv.writer(cf)
        writer.writerow([
            "header", "sequence", "length",
            "log_likelihood", "log_likelihood_per_token",
            "steer_log_likelihood", "steer_log_likelihood_per_token",
        ])
        for i, (seq, length, ll, sll) in enumerate(
            zip(sequences, lengths, log_lls, steer_log_lls), start=1
        ):
            n_scored = length + 1
            ll_pt    = ll  / n_scored if n_scored > 0 else float("nan")
            sll_pt   = sll / n_scored if n_scored > 0 else float("nan")
            header   = (
                f"sequence_{i} length={length} "
                f"log_likelihood={ll:.6f} log_likelihood_per_token={ll_pt:.6f} "
                f"steer_log_likelihood={sll:.6f} steer_log_likelihood_per_token={sll_pt:.6f}"
            )
            ff.write(f">{header}\n")
            for pos in range(0, max(length, 1), 80):
                ff.write(seq[pos : pos + 80] + "\n")
            writer.writerow([
                f"sequence_{i}", seq, length,
                f"{ll:.6f}", f"{ll_pt:.6f}",
                f"{sll:.6f}", f"{sll_pt:.6f}",
            ])


def _write_log(
    output_dir: Path,
    cfg: dict,
    device: torch.device,
    elapsed: float,
    lengths: list[int],
    log_lls: list[float],
    steer_log_lls: list[float],
) -> None:
    import statistics as _stats

    n = len(lengths)
    seq_per_s = n / elapsed if elapsed > 0 else float("nan")
    ll_per_tokens       = [ll  / (l + 1) for ll, l  in zip(log_lls,       lengths) if l + 1 > 0]
    steer_ll_per_tokens = [sll / (l + 1) for sll, l in zip(steer_log_lls, lengths) if l + 1 > 0]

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
        "=== protein-gpt steer ===",
        f"Date:       {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Device:     {device}",
        "",
        "--- Config ---",
        f"Checkpoint:            {cfg.get('checkpoint', 'n/a')}",
        f"Steer checkpoint:      {cfg.get('steer_checkpoint', 'n/a')}",
        f"n_sequences:           {cfg.get('n_sequences', n)}",
        f"batch_size:            {cfg.get('batch_size', 'n/a')}",
        f"seed:                  {cfg.get('seed', 'n/a')}",
        f"beta:                  {cfg.get('beta', 'n/a')}",
        f"lambda_steer:          {cfg.get('lambda_steer', 'n/a')}",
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
        f"length:                         {_fmt([float(l) for l in lengths])}",
        f"log_likelihood:                 {_fmt(log_lls)}",
        f"log_likelihood_per_token:       {_fmt(ll_per_tokens)}",
        f"steer_log_likelihood:           {_fmt(steer_log_lls)}",
        f"steer_log_likelihood_per_token: {_fmt(steer_ll_per_tokens)}",
    ]
    (output_dir / "run_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

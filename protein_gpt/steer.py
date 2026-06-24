"""
Steered ILMC sampling: generate sequences biased toward a second checkpoint.

WHAT IT DOES:
    Generates protein sequences using steered ILMC (Iterative Lookback Monte Carlo
    with a steering potential).  Two GPTTransformer checkpoints are loaded:
    - Base model:    generates tokens and defines the base distribution.
    - Steering model: provides an additional log-likelihood term that biases
                      the Metropolis-Hastings acceptance toward sequences the
                      steering model considers likely.

    Tokens are ALWAYS sampled from the BASE model; the steering model only
    influences acceptance probability, not the generation step.

ENERGY FUNCTION:
    E(x) = -β · Σ log p_base(xᵢ | x<i)      base model (β=1)
           + Σ log q_base(xᵢ | x<i)          importance correction
           - λ · Σ log p_steer(xᵢ | x<i)    steering model potential

    A sequence with higher log-likelihood under p_steer has lower energy,
    making it more likely to be accepted by the MH criterion.

ALGORITHM:
    Same as sample_mc.py but uses run_ilmc_steered_batch() from mc.py, which:
        Phase 1: Generates tokens from the base model, simultaneously recording
                 both the base and steering model log-probs.
        Phase 2: Applies MH steps using the steered energy function, so proposals
                 are accepted/rejected based on both base and steering likelihoods.

OUTPUT:
    Saves FASTA and CSV files with per-sequence:
    - Base model log-likelihood  (from legacy_lp, β=1)
    - Steering model log-likelihood

CALLED VIA:
    protein-gpt steer -json steer_config.json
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

# Fields that must be present in the JSON config
_REQUIRED = {
    "n_sequences", "checkpoint", "n_embd", "n_head", "n_layer",
    "steer_checkpoint", "steer_n_embd", "steer_n_head", "steer_n_layer",
    "output_dir",
}

# Default values for optional config fields
_DEFAULTS: dict[str, Any] = {
    "beta":                1.0,   # inverse temperature for base model sampling
    "lambda_steer":        1.0,   # steering potential strength (higher = stronger bias)
    "mc_block_size":       2,     # tokens generated per outer ILMC iteration
    "window_size":         5,     # maximum lookback depth for MCMC proposals
    "num_resamples":       10,    # MH steps per outer iteration
    "max_sequence_length": 261,   # maximum amino acids (excluding BOS/EOS)
    "block_size":          262,   # context window (must match the base model)
    "batch_size":          64,    # sequences generated in parallel
    "seed":                1337,
    "mlp_ratio":           4,     # MLP expansion for the base model
    "steer_mlp_ratio":     4,     # MLP expansion for the steering model
}


def steer_from_config(config: dict[str, Any]) -> None:
    """Run a complete steered ILMC sampling job from a JSON configuration dictionary.

    Validates required fields, loads both models, generates sequences via
    steered ILMC, and saves all outputs to disk.
    """
    # Check that all required fields are present
    missing = _REQUIRED - set(config)
    if missing:
        sys.exit(f"Steer config missing required fields: {', '.join(sorted(missing))}")

    # Merge defaults with user-provided values
    cfg = dict(_DEFAULTS)
    cfg.update(config)

    base_ckpt_path  = Path(cfg["checkpoint"])
    steer_ckpt_path = Path(cfg["steer_checkpoint"])
    output_dir      = Path(cfg["output_dir"])

    # Validate that both checkpoint files exist before doing any computation
    for path in (base_ckpt_path, steer_ckpt_path):
        if not path.is_file():
            sys.exit(f"Checkpoint not found: {path}")

    # ---- Build the character vocabulary (same order as training) ----
    chars      = sorted(set(DEFAULT_ALPHABET) | {BOS_EOS_TOKEN}) + [PAD_TOKEN]
    stoi       = {ch: idx for idx, ch in enumerate(chars)}    # char → int
    itos       = {idx: ch for ch, idx in stoi.items()}         # int → char
    pad_id     = stoi[PAD_TOKEN]
    bos_eos_id = stoi[BOS_EOS_TOKEN]
    vocab_size = len(chars)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Seed both global and per-generator RNGs for reproducibility
    torch.manual_seed(int(cfg["seed"]))
    generator = torch.Generator(device=device)
    generator.manual_seed(int(cfg["seed"]))

    def _load_model(ckpt_path: Path, n_embd: int, n_head: int, n_layer: int, mlp_ratio: int) -> GPTTransformer:
        """Helper: instantiate a GPTTransformer and load weights from a checkpoint."""
        m = GPTTransformer(
            vocab_size = vocab_size,
            embed_dim  = n_embd,
            num_layers = n_layer,
            num_heads  = n_head,
            mlp_ratio  = mlp_ratio,
            dropout_p  = 0.0,    # no dropout during inference
            pad_id     = pad_id,
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        sd   = strip_module_prefix(extract_model_state_dict(ckpt, ckpt_path))
        validate_checkpoint_dimensions(m, sd, ckpt_path)
        m.load_state_dict(sd, strict=True)
        m.eval()   # inference mode (no dropout)
        return m

    # ---- Load both models ----
    base_model  = _load_model(
        base_ckpt_path,
        int(cfg["n_embd"]), int(cfg["n_head"]), int(cfg["n_layer"]), int(cfg["mlp_ratio"]),
    )
    steer_model = _load_model(
        steer_ckpt_path,
        int(cfg["steer_n_embd"]), int(cfg["steer_n_head"]), int(cfg["steer_n_layer"]),
        int(cfg["steer_mlp_ratio"]),
    )

    # Use high-precision matmul on CUDA for throughput
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    # ---- Parse hyperparameters ----
    n_sequences   = int(cfg["n_sequences"])
    batch_size    = int(cfg["batch_size"])
    max_seq_len   = int(cfg["max_sequence_length"])
    ctx_size      = int(cfg["block_size"])
    beta          = float(cfg["beta"])
    lambda_steer  = float(cfg["lambda_steer"])
    mc_block_size = int(cfg["mc_block_size"])
    window_size   = int(cfg["window_size"])
    num_resamples = int(cfg["num_resamples"])

    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"ILMC steered sampling: {n_sequences} sequences | β={beta} | λ={lambda_steer} | "
        f"block={mc_block_size} | window={window_size} | resamples={num_resamples} | device={device}"
    )
    print(f"  base model:    {base_ckpt_path}")
    print(f"  steer model:   {steer_ckpt_path}")

    # Accumulators for results across all batches
    all_seqs:        list[str]   = []
    all_lengths:     list[int]   = []
    all_ll:          list[float] = []     # base model log-likelihood (β=1)
    all_steer_ll:    list[float] = []     # steering model log-likelihood

    t_start = time.monotonic()

<<<<<<< Updated upstream
    n_batches = math.ceil(n_sequences / batch_size)
    for batch_idx, batch_start in enumerate(tqdm(range(0, n_sequences, batch_size), desc="Batches")):
        B = min(batch_size, n_sequences - batch_start)
        print(f"\nBatch {batch_idx + 1}/{n_batches}  ({B} sequences)", flush=True)
=======
    # ---- Steered ILMC generation loop ----
    for batch_start in tqdm(range(0, n_sequences, batch_size), desc="Batches"):
        B = min(batch_size, n_sequences - batch_start)

        # Run steered ILMC; returns (MCMCState, steer_lp tensor)
>>>>>>> Stashed changes
        state, steer_lp = run_ilmc_steered_batch(
            base_model, steer_model, B, max_seq_len, beta, lambda_steer,
            mc_block_size, window_size, num_resamples,
            pad_id, bos_eos_id, ctx_size, device, generator, verbose=True,
        )

        # Decode token IDs to amino acid strings
        seqs = decode_state(state, itos, pad_id, bos_eos_id)

        for i, seq in enumerate(seqs):
            # n_scored = amino acids + EOS (matches the length field in state)
            n_scored = int(state.lengths[i].item())

            # Base model log-likelihood: sum legacy_lp (β=1) over columns 1..n_scored
            total_ll = float(state.legacy_lp[i, 1:n_scored + 1].sum().item())

            # Steering model log-likelihood: sum steer_lp over the same range
            total_steer_ll = float(steer_lp[i, 1:n_scored + 1].sum().item())

            all_seqs.append(seq)
            all_lengths.append(len(seq))
            all_ll.append(total_ll)
            all_steer_ll.append(total_steer_ll)

    elapsed = time.monotonic() - t_start

    # ---- Write outputs ----
    _write_outputs(output_dir, all_seqs, all_lengths, all_ll, all_steer_ll)
    _write_log(output_dir, cfg, device, elapsed, all_lengths, all_ll, all_steer_ll)
    print(f"Saved {n_sequences} sequences to {output_dir}/")


def _write_outputs(
    output_dir:    Path,
    sequences:     list[str],
    lengths:       list[int],
    log_lls:       list[float],
    steer_log_lls: list[float],
) -> None:
    """Write sequences to FASTA and CSV files with base and steering likelihood metadata.

    Each entry includes:
    - log_likelihood:              total base model log-likelihood (β=1)
    - log_likelihood_per_token:    normalised by (length + 1) for EOS
    - steer_log_likelihood:        total steering model log-likelihood
    - steer_log_likelihood_per_token
    """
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
            n_scored = length + 1   # amino acids + EOS
            ll_pt    = ll  / n_scored if n_scored > 0 else float("nan")
            sll_pt   = sll / n_scored if n_scored > 0 else float("nan")

            header = (
                f"sequence_{i} length={length} "
                f"log_likelihood={ll:.6f} log_likelihood_per_token={ll_pt:.6f} "
                f"steer_log_likelihood={sll:.6f} steer_log_likelihood_per_token={sll_pt:.6f}"
            )
            ff.write(f">{header}\n")
            # Wrap sequence at 80 characters per line
            for pos in range(0, max(length, 1), 80):
                ff.write(seq[pos : pos + 80] + "\n")
            writer.writerow([
                f"sequence_{i}", seq, length,
                f"{ll:.6f}", f"{ll_pt:.6f}",
                f"{sll:.6f}", f"{sll_pt:.6f}",
            ])


def _write_log(
    output_dir:    Path,
    cfg:           dict,
    device:        torch.device,
    elapsed:       float,
    lengths:       list[int],
    log_lls:       list[float],
    steer_log_lls: list[float],
) -> None:
    """Write a human-readable run summary to output_dir/run_log.txt.

    Includes configuration, timing, and summary statistics (mean, std, min, max)
    for sequence length, base model log-likelihood, and steering log-likelihood.
    """
    import statistics as _stats

    n         = len(lengths)
    seq_per_s = n / elapsed if elapsed > 0 else float("nan")

    # Per-token values normalised by (amino acids + EOS)
    ll_per_tokens       = [ll  / (l + 1) for ll, l  in zip(log_lls,       lengths) if l + 1 > 0]
    steer_ll_per_tokens = [sll / (l + 1) for sll, l in zip(steer_log_lls, lengths) if l + 1 > 0]

    def _fmt(vals: list[float]) -> str:
        """Format a list of floats as 'mean= std= min= max='."""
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

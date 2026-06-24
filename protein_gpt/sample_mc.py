"""
ILMC (Iterative Lookback Monte Carlo) sampling from a trained protein-gpt checkpoint.

WHAT IT DOES:
    Generates protein sequences using the ILMC algorithm (implemented in mc.py),
    which combines autoregressive generation with Metropolis-Hastings resampling.
    Unlike plain autoregressive sampling, ILMC can sample from a modified
    distribution controlled by the inverse temperature β:
    - β = 1.0 → equivalent to standard autoregressive sampling.
    - β > 1.0 → sharper distribution (favours high-probability sequences).
    - β < 1.0 → flatter distribution (more diverse but less likely sequences).

    After generation, the log-likelihood (under β=1) is reported for every
    sequence.  Results are saved as FASTA, CSV, and a plain-text run log.

ALGORITHM:
    1. Load model and build vocabulary (same as plain sampling).
    2. For each batch:
         a. Call run_ilmc_batch() from mc.py — this alternates between:
              Phase 1: autoregressive extension of mc_block_size tokens.
              Phase 2: num_resamples MH steps, each resampling a random
                       lookback window of depth m ~ Uniform(1, window_size).
         b. Decode the final token IDs to amino acid strings.
         c. Compute the total log-likelihood from the stored legacy_lp values
            (the β=1 log-probs recorded during generation).
    3. Write outputs to disk.

CALLED VIA:
    protein-gpt sample_mc -json sample_mc_config.json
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

# Fields that must be present in the JSON config
_REQUIRED = {"n_sequences", "checkpoint", "n_embd", "n_head", "n_layer", "output_dir"}

# Default values for optional config fields
_DEFAULTS: dict[str, Any] = {
    "beta":                1.0,   # inverse temperature (1.0 = standard sampling)
    "mc_block_size":       2,     # tokens generated per outer ILMC iteration
    "window_size":         5,     # maximum lookback depth for MCMC proposals
    "num_resamples":       10,    # MH steps per outer iteration
    "max_sequence_length": 261,   # maximum amino acids (excluding BOS/EOS)
    "block_size":          262,   # context window (must match trained model)
    "batch_size":          64,    # sequences generated in parallel
    "seed":                1337,
    "mlp_ratio":           4,     # MLP expansion factor (must match trained model)
}


def sample_mc_from_config(config: dict[str, Any]) -> None:
    """Run a complete ILMC sampling job from a JSON configuration dictionary.

    Validates required fields, loads the model, generates sequences via ILMC,
    and saves all outputs to disk.
    """
    # Validate that all required fields are present in the config
    missing = _REQUIRED - set(config)
    if missing:
        sys.exit(f"Sample-MC config missing required fields: {', '.join(sorted(missing))}")

    # Merge defaults with user-provided values (user values take priority)
    cfg = dict(_DEFAULTS)
    cfg.update(config)

    checkpoint_path = Path(cfg["checkpoint"])
    output_dir      = Path(cfg["output_dir"])

    if not checkpoint_path.is_file():
        sys.exit(f"Checkpoint not found: {checkpoint_path}")

    # ---- Build the character vocabulary (same order as training) ----
    chars      = sorted(set(DEFAULT_ALPHABET) | {BOS_EOS_TOKEN}) + [PAD_TOKEN]
    stoi       = {ch: idx for idx, ch in enumerate(chars)}    # char → int
    itos       = {idx: ch for ch, idx in stoi.items()}         # int → char
    pad_id     = stoi[PAD_TOKEN]
    bos_eos_id = stoi[BOS_EOS_TOKEN]
    vocab_size = len(chars)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Seed both Python/PyTorch global RNGs and the per-generator RNG
    torch.manual_seed(int(cfg["seed"]))
    generator = torch.Generator(device=device)
    generator.manual_seed(int(cfg["seed"]))

    # ---- Instantiate the model and load checkpoint weights ----
    model = GPTTransformer(
        vocab_size  = vocab_size,
        embed_dim   = int(cfg["n_embd"]),
        num_layers  = int(cfg["n_layer"]),
        num_heads   = int(cfg["n_head"]),
        mlp_ratio   = int(cfg["mlp_ratio"]),
        dropout_p   = 0.0,    # no dropout during inference
        pad_id      = pad_id,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    sd   = strip_module_prefix(extract_model_state_dict(ckpt, checkpoint_path))
    validate_checkpoint_dimensions(model, sd, checkpoint_path)
    model.load_state_dict(sd, strict=True)
    model.eval()   # switch to inference mode

    # Use high-precision matmul on CUDA (improves throughput with little accuracy loss)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    # ---- Parse sampling hyperparameters ----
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

    # Accumulators for results across all batches
    all_seqs:    list[str]   = []
    all_lengths: list[int]   = []
    all_ll:      list[float] = []

    t_start = time.monotonic()   # start timing

<<<<<<< Updated upstream
    n_batches = math.ceil(n_sequences / batch_size)
    for batch_idx, batch_start in enumerate(tqdm(range(0, n_sequences, batch_size), desc="Batches")):
        B     = min(batch_size, n_sequences - batch_start)
        print(f"\nBatch {batch_idx + 1}/{n_batches}  ({B} sequences)", flush=True)
=======
    # ---- ILMC generation loop (process in batches) ----
    for batch_start in tqdm(range(0, n_sequences, batch_size), desc="Batches"):
        B     = min(batch_size, n_sequences - batch_start)   # actual batch size for this iteration

        # Run the ILMC algorithm; returns the final MCMCState for B sequences
>>>>>>> Stashed changes
        state = run_ilmc_batch(
            model, B, max_seq_len, beta, mc_block_size, window_size, num_resamples,
            pad_id, bos_eos_id, ctx_size, device, generator, verbose=True,
        )

        # Decode token IDs back to amino acid strings
        seqs = decode_state(state, itos, pad_id, bos_eos_id)

        for i, seq in enumerate(seqs):
            # n_scored = amino acids generated + EOS (matches the length stored in state)
            n_scored = int(state.lengths[i].item())

            # Sum the β=1 log-probs over columns 1..n_scored (skip BOS at col 0)
            total_ll = float(state.legacy_lp[i, 1:n_scored + 1].sum().item())

            all_seqs.append(seq)
            all_lengths.append(len(seq))
            all_ll.append(total_ll)

    elapsed = time.monotonic() - t_start   # total wall-clock time

    # ---- Write outputs ----
    _write_outputs(output_dir, all_seqs, all_lengths, all_ll)
    _write_log(output_dir, cfg, device, elapsed, all_lengths, all_ll)
    print(f"Saved {n_sequences} sequences to {output_dir}/")


def _write_outputs(
    output_dir:      Path,
    sequences:       list[str],
    lengths:         list[int],
    log_likelihoods: list[float],
) -> None:
    """Write sequences to FASTA and CSV files with likelihood metadata.

    FASTA headers include: sequence index, length, log_likelihood,
    and log_likelihood_per_token (normalised by amino acids + EOS).
    """
    fasta_path = output_dir / "samples.fasta"
    csv_path   = output_dir / "samples.csv"

    with (
        fasta_path.open("w", encoding="utf-8") as ff,
        csv_path.open("w", newline="", encoding="utf-8") as cf,
    ):
        writer = csv.writer(cf)
        writer.writerow(["header", "sequence", "length", "log_likelihood", "log_likelihood_per_token"])

        for i, (seq, length, ll) in enumerate(zip(sequences, lengths, log_likelihoods), start=1):
            n_scored = length + 1           # amino acids + EOS token
            ll_pt    = ll / n_scored if n_scored > 0 else float("nan")

            header = (
                f"sequence_{i} length={length} "
                f"log_likelihood={ll:.6f} log_likelihood_per_token={ll_pt:.6f}"
            )

            ff.write(f">{header}\n")
            # Wrap sequence at 80 characters (standard FASTA line width)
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
    """Write a human-readable run summary to output_dir/run_log.txt.

    Includes configuration, timing, and summary statistics (mean, std, min, max)
    for sequence length and log-likelihood metrics.
    """
    import statistics as _stats

    n         = len(lengths)
    seq_per_s = n / elapsed if elapsed > 0 else float("nan")

    # Per-token log-likelihood: normalise by amino acids + EOS
    ll_per_tokens = [ll / (l + 1) for ll, l in zip(log_lls, lengths) if l + 1 > 0]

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

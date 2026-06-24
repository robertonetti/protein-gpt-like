"""
Score existing protein sequences from FASTA files using a trained checkpoint.

WHAT IT DOES:
    Given one or more FASTA files and a trained GPTTransformer checkpoint,
    computes the log-likelihood of each input sequence under the model.
    Sequences with non-standard amino acid residues are skipped with a warning.
    Results are saved as a FASTA file (with scores in the header) and a CSV.

ALGORITHM:
    1. Build vocabulary (20 AAs + BOS/EOS + PAD) — must match training vocab.
    2. Load the model from the checkpoint.
    3. Read all (header, sequence) records from the FASTA file(s).
    4. Filter out sequences with non-standard residues.
    5. For each batch of sequences:
         a. Encode: BOS + amino_acid_ids + EOS, zero-padded to block_size+1.
         b. x = tokens[:-1], y = tokens[1:]  (next-token prediction format).
         c. Forward pass → log-softmax → gather log-prob of each target token.
         d. Mask PAD positions and sum log-probs → total log-likelihood.
         e. Count scored tokens (amino acids + EOS).
    6. Write results to FASTA and CSV files.

CALLED VIA:
    protein-gpt score -json score_config.json
"""

from __future__ import annotations

import csv
import sys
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
    parse_fasta,
    strip_module_prefix,
    validate_checkpoint_dimensions,
)

# Fields that must be present in the JSON config
_REQUIRED_FIELDS = {"checkpoint", "n_embd", "n_head", "n_layer", "output_dir"}

# Default values for optional config fields
_SCORE_DEFAULTS: dict[str, Any] = {
    "batch_size": 256,   # number of sequences scored in parallel
    "block_size": 262,   # context window (must match the trained model)
    "mlp_ratio":  4,     # MLP expansion factor (must match the trained model)
}

# Set of valid single-letter amino acid codes
_VALID_AA = set(DEFAULT_ALPHABET)


def score_from_config(config: dict[str, Any]) -> None:
    """Run a complete scoring job from a JSON configuration dictionary.

    Validates required fields, loads the model, reads sequences,
    scores them, and saves all outputs to disk.
    """
    # Validate that all required fields are present
    missing = _REQUIRED_FIELDS - set(config)
    if missing:
        sys.exit(f"Score config is missing required fields: {', '.join(sorted(missing))}")

    # Must provide at least one FASTA input path
    if "fasta_files" not in config and "fasta_file" not in config:
        sys.exit("Score config must specify 'fasta_files' (list) or 'fasta_file' (string).")

    # Merge defaults with user-provided values
    cfg = dict(_SCORE_DEFAULTS)
    cfg.update(config)

    # ---- Parse config values into typed variables ----
    checkpoint_path = Path(cfg["checkpoint"])
    output_dir      = Path(cfg["output_dir"])
    n_embd          = int(cfg["n_embd"])
    n_head          = int(cfg["n_head"])
    n_layer         = int(cfg["n_layer"])
    batch_size      = int(cfg["batch_size"])
    block_size      = int(cfg["block_size"])
    mlp_ratio       = int(cfg["mlp_ratio"])

    # Accept either a list of FASTA files or a single FASTA file
    if "fasta_files" in cfg:
        fasta_paths = [Path(p) for p in cfg["fasta_files"]]
    else:
        fasta_paths = [Path(cfg["fasta_file"])]

    # Validate that all input files exist before doing any heavy computation
    for p in fasta_paths:
        if not p.is_file():
            sys.exit(f"FASTA file not found: {p}")
    if not checkpoint_path.is_file():
        sys.exit(f"Checkpoint not found: {checkpoint_path}")

    # ---- Build the character vocabulary (same order as training) ----
    chars      = sorted(set(DEFAULT_ALPHABET) | {BOS_EOS_TOKEN}) + [PAD_TOKEN]
    stoi       = {ch: idx for idx, ch in enumerate(chars)}   # char → int
    itos       = {idx: ch for ch, idx in stoi.items()}        # int → char
    pad_id     = stoi[PAD_TOKEN]
    bos_eos_id = stoi[BOS_EOS_TOKEN]
    vocab_size = len(chars)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Instantiate the model and load checkpoint weights ----
    model = GPTTransformer(
        vocab_size=vocab_size,
        embed_dim=n_embd,
        num_layers=n_layer,
        num_heads=n_head,
        mlp_ratio=mlp_ratio,
        dropout_p=0.0,    # no dropout during inference
        pad_id=pad_id,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = strip_module_prefix(extract_model_state_dict(checkpoint, checkpoint_path))
    validate_checkpoint_dimensions(model, state_dict, checkpoint_path)
    model.load_state_dict(state_dict, strict=True)
    model.eval()   # switch to inference mode

    # ---- Read all sequences from the input FASTA files ----
    records: list[tuple[str, str]] = []
    for p in fasta_paths:
        records.extend(parse_fasta(p))   # accumulate (header, sequence) pairs

    if not records:
        sys.exit("No sequences found in the provided FASTA file(s).")

    # ---- Filter out sequences with non-standard residues ----
    valid_records: list[tuple[str, str]] = []
    skipped = 0
    for header, seq in records:
        cleaned = seq.strip().upper()
        invalid = set(cleaned) - _VALID_AA   # characters not in the 20-AA alphabet
        if invalid:
            print(f"  WARNING: skipping '{header}' — non-standard residues: {invalid}")
            skipped += 1
        else:
            valid_records.append((header, cleaned))

    if skipped:
        print(f"Skipped {skipped} sequence(s) with non-standard residues.")

    if not valid_records:
        sys.exit("No valid sequences remain after filtering.")

    # Separate headers from sequences for downstream processing
    headers   = [h for h, _ in valid_records]
    sequences = [s for _, s in valid_records]

    print(f"Scoring {len(sequences)} sequences from {len(fasta_paths)} FASTA file(s) "
          f"with {checkpoint_path} on {device}...")

    # ---- Compute log-likelihoods ----
    ll_results = _compute_likelihoods(
        model, sequences, stoi, pad_id, bos_eos_id, block_size, device, batch_size,
    )

    # ---- Write outputs ----
    output_dir.mkdir(parents=True, exist_ok=True)
    fasta_out = output_dir / "scores.fasta"
    csv_out   = output_dir / "scores.csv"

    with (
        fasta_out.open("w", encoding="utf-8") as fasta_f,
        csv_out.open("w", newline="", encoding="utf-8") as csv_f,
    ):
        writer = csv.writer(csv_f)
        writer.writerow(["header", "sequence", "length", "log_likelihood", "log_likelihood_per_token"])

        for original_header, seq, (ll, n_tokens) in zip(headers, sequences, ll_results):
            length       = len(seq)
            ll_per_token = ll / n_tokens if n_tokens > 0 else float("nan")

            # Append scoring metadata to the original FASTA header
            new_header = (
                f"{original_header} "
                f"length={length} "
                f"log_likelihood={ll:.6f} "
                f"log_likelihood_per_token={ll_per_token:.6f}"
            )
            fasta_f.write(f">{new_header}\n")
            # Wrap sequence lines at 80 characters
            for pos in range(0, max(length, 1), 80):
                fasta_f.write(seq[pos : pos + 80] + "\n")
            writer.writerow([original_header, seq, length, f"{ll:.6f}", f"{ll_per_token:.6f}"])

    print(f"Saved scores for {len(sequences)} sequences to:")
    print(f"  {fasta_out}")
    print(f"  {csv_out}")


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
    """Return (total_log_likelihood, n_scored_tokens) per sequence.

    Scores amino acid tokens AND the final EOS token; PAD positions are excluded.

    Algorithm per batch:
        1. Encode each sequence as [BOS, aa_1, ..., aa_N, EOS], zero-padded.
        2. x = input[:-1], y = input[1:]  (next-token prediction format).
        3. Forward pass → log-softmax → gather log-prob of each target token.
        4. Zero out log-probs at PAD positions with a boolean mask.
        5. Sum log-probs to get total log-likelihood; count non-PAD tokens.

    Args:
        model:     The model used for scoring.
        sequences: List of amino acid strings to score.
        stoi:      Character-to-index vocabulary mapping.
        pad_id:    PAD token index.
        bos_eos_id: BOS/EOS token index.
        block_size: Context window length.
        device:    Computation device.
        batch_size: Number of sequences processed at once.

    Returns:
        List of (log_likelihood, n_tokens) tuples, one per input sequence.
    """
    results: list[tuple[float, int]] = []
    max_len = block_size + 1   # BOS + up to block_size amino acids + EOS

    for start in tqdm(range(0, len(sequences), batch_size), desc="Scoring"):
        batch_seqs = sequences[start : start + batch_size]
        bs = len(batch_seqs)

        # Allocate token buffer filled with PAD
        input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)

        for i, seq in enumerate(batch_seqs):
            # Encode: [BOS, aa_ids..., EOS]; truncate to max_len if necessary
            encoded = [bos_eos_id] + [stoi[ch] for ch in seq if ch in stoi] + [bos_eos_id]
            encoded = encoded[:max_len]
            input_ids[i, : len(encoded)] = torch.tensor(encoded, dtype=torch.long, device=device)

        x = input_ids[:, :-1]   # model input: tokens 0..T-1
        y = input_ids[:, 1:]    # targets:     tokens 1..T   (next-token prediction)

        # Run the model to get un-normalised logits
        logits    = model(x)["logits"]                                      # (B, T, vocab_size)
        log_probs = F.log_softmax(logits, dim=-1)                           # (B, T, vocab_size)

        # For each position, gather the log-prob of the actual target token
        target_log_probs = log_probs.gather(2, y.unsqueeze(-1)).squeeze(-1) # (B, T)

        # Create a mask that is True only at real (non-PAD) token positions
        mask    = (y != pad_id)                                              # (B, T)
        seq_ll  = (target_log_probs * mask.float()).sum(dim=-1)             # sum per sequence
        n_tokens = mask.sum(dim=-1)                                          # count per sequence

        for ll, n in zip(seq_ll.cpu().tolist(), n_tokens.cpu().tolist()):
            results.append((ll, int(n)))

    return results

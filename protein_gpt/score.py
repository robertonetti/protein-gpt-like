"""
Score sequences from FASTA files with a trained protein-gpt checkpoint.

Called via the CLI:
    protein-gpt -score -json score_config.json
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

_REQUIRED_FIELDS = {"checkpoint", "n_embd", "n_head", "n_layer", "output_dir"}

_SCORE_DEFAULTS: dict[str, Any] = {
    "batch_size": 256,
    "block_size": 262,
    "mlp_ratio": 4,
}

_VALID_AA = set(DEFAULT_ALPHABET)


def score_from_config(config: dict[str, Any]) -> None:
    missing = _REQUIRED_FIELDS - set(config)
    if missing:
        sys.exit(f"Score config is missing required fields: {', '.join(sorted(missing))}")

    if "fasta_files" not in config and "fasta_file" not in config:
        sys.exit("Score config must specify 'fasta_files' (list) or 'fasta_file' (string).")

    cfg = dict(_SCORE_DEFAULTS)
    cfg.update(config)

    checkpoint_path = Path(cfg["checkpoint"])
    output_dir = Path(cfg["output_dir"])
    n_embd = int(cfg["n_embd"])
    n_head = int(cfg["n_head"])
    n_layer = int(cfg["n_layer"])
    batch_size = int(cfg["batch_size"])
    block_size = int(cfg["block_size"])
    mlp_ratio = int(cfg["mlp_ratio"])

    # Accept either a list or a single string
    if "fasta_files" in cfg:
        fasta_paths = [Path(p) for p in cfg["fasta_files"]]
    else:
        fasta_paths = [Path(cfg["fasta_file"])]

    for p in fasta_paths:
        if not p.is_file():
            sys.exit(f"FASTA file not found: {p}")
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

    # Read all sequences from the FASTA files
    records: list[tuple[str, str]] = []
    for p in fasta_paths:
        records.extend(parse_fasta(p))

    if not records:
        sys.exit("No sequences found in the provided FASTA file(s).")

    # Filter out sequences with non-standard residues
    valid_records: list[tuple[str, str]] = []
    skipped = 0
    for header, seq in records:
        cleaned = seq.strip().upper()
        invalid = set(cleaned) - _VALID_AA
        if invalid:
            print(f"  WARNING: skipping '{header}' — non-standard residues: {invalid}")
            skipped += 1
        else:
            valid_records.append((header, cleaned))

    if skipped:
        print(f"Skipped {skipped} sequence(s) with non-standard residues.")

    if not valid_records:
        sys.exit("No valid sequences remain after filtering.")

    headers = [h for h, _ in valid_records]
    sequences = [s for _, s in valid_records]

    print(f"Scoring {len(sequences)} sequences from {len(fasta_paths)} FASTA file(s) "
          f"with {checkpoint_path} on {device}...")

    ll_results = _compute_likelihoods(
        model, sequences, stoi, pad_id, bos_eos_id, block_size, device, batch_size,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fasta_out = output_dir / "scores.fasta"
    csv_out = output_dir / "scores.csv"

    with (
        fasta_out.open("w", encoding="utf-8") as fasta_f,
        csv_out.open("w", newline="", encoding="utf-8") as csv_f,
    ):
        writer = csv.writer(csv_f)
        writer.writerow(["header", "sequence", "length", "log_likelihood", "log_likelihood_per_token"])
        for original_header, seq, (ll, n_tokens) in zip(headers, sequences, ll_results):
            length = len(seq)
            ll_per_token = ll / n_tokens if n_tokens > 0 else float("nan")
            new_header = (
                f"{original_header} "
                f"length={length} "
                f"log_likelihood={ll:.6f} "
                f"log_likelihood_per_token={ll_per_token:.6f}"
            )
            fasta_f.write(f">{new_header}\n")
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
    """Return (total_log_likelihood, n_scored_tokens) per sequence (scores seq + EOS)."""
    results: list[tuple[float, int]] = []
    max_len = block_size + 1

    for start in tqdm(range(0, len(sequences), batch_size), desc="Scoring"):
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

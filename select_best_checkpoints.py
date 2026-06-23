#!/usr/bin/env python3
"""
Select the best checkpoint from configured Transformer training folders.

The selector reads training_log.txt files, considers only train_loss and
validation_loss from EVAL lines, and ignores validation2_loss for ranking.

Example:
  1. Edit CHECKPOINT_FOLDERS and OUTPUT_DIR in the configuration block below.
  2. From the transformer folder run:

       python3 select_best_checkpoints.py
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeAlias


PathLike: TypeAlias = str | Path


# -----------------------------------------------------------------------------
# Editable configuration
# -----------------------------------------------------------------------------
# Set these values, then run:
#   python3 select_best_checkpoints.py
#
# Paths can be absolute or relative. Relative paths are resolved from this
# script's folder first, so "checkpoints/..." works when this file is inside
# the transformer folder.
CHECKPOINT_FOLDERS: list[dict[str, PathLike]] = [
    {
        "label": "all_expanded_to_5k",
        "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70_expanded_to_5k/all_expanded_to_5k/NTR_GPT_L4_H4_E96_lr_0.001/NTR_GPT_L4_H4_E96",
    }
    # {
    #     "label": "all_except_Frm2_finetune_Frm2_100",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/all_except_Frm2_finetune_Frm2_100/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "all_except_Frm2_finetune_Frm2_300",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/all_except_Frm2_finetune_Frm2_300/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "all_except_Frm2_finetune_Frm2_600",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/all_except_Frm2_finetune_Frm2_600/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "all_except_Frm2_finetune_Frm2_900",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/all_except_Frm2_finetune_Frm2_900/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "all_except_Frm2_finetune_Frm2_1200",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/all_except_Frm2_finetune_Frm2_1200/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "all_except_Frm2_finetune_Frm2_1500",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/all_except_Frm2_finetune_Frm2_1500/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "Frm2_100",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/Frm2_100/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "Frm2_300",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/Frm2_300/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "Frm2_600",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/Frm2_600/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "Frm2_900",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/Frm2_900/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "Frm2_1200",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/Frm2_1200/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "Frm2_1500",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/fine_tuning/on_Frm2/Frm2_1500/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "NfsB_expanded_to_5k",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70_expanded_to_5k/NfsB_expanded_to_5k/NTR_GPT_L4_H4_E96_lr_0.001/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "SagB_expanded_to_5k",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70_expanded_to_5k/SagB_expanded_to_5k/NTR_GPT_L4_H4_E96_lr_0.001/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "unk1_expanded_to_5k",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70_expanded_to_5k/unk1_expanded_to_5k/NTR_GPT_L4_H4_E96_lr_0.001/NTR_GPT_L4_H4_E96",
    # }
    # {
    #     "label": "not_RutE",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/all_except_Frm2_RutE/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "not_SagB",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/all_except_Frm2_SagB/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "not_TdsD",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/all_except_Frm2_TdsD/NTR_GPT_L4_H4_E96",
    # },
    # {
    #     "label": "not_unk1",
    #     "path": "transformer/checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/all_except_Frm2_unk1/NTR_GPT_L4_H4_E96",
    # },
    # Add more folders here, for example:
    # {
    #     "label": "BluB",
    #     "path": "checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/BluB_default",
    # },
]

# Best checkpoints are copied directly here as <label>.pt.
OUTPUT_DIR: PathLike = (
    "checkpoints/filtered_special_tokens/train_validation_mmseqs_id70/selected_models/expanded_to_5k"
)

DRY_RUN = False

SCRIPT_DIR = Path(__file__).resolve().parent
RUN_RE = re.compile(r"^RUN\s+(?P<body>.*)$")

EVAL_RE = re.compile(
    r"^EVAL\s+iter=(?P<iter>\d+)\s+"
    r"train_loss=(?P<train_loss>[-+0-9.eE]+)\s+"
    r"validation_loss=(?P<validation_loss>[-+0-9.eE]+)"
)
ARCH_RE = re.compile(r"NTR_GPT_(?P<arch>L\d+_H\d+_E\d+)$")
SAFE_OUTPUT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class ConfiguredFolder:
    label: str
    path: Path


@dataclass(frozen=True)
class Candidate:
    label: str
    arch: str
    run_folder: str
    iter: int
    train_loss: float
    validation_loss: float
    checkpoint: str
    checkpoint_exists: bool
    log: str


@dataclass(frozen=True)
class Selected:
    label: str
    arch: str
    run_folder: str
    iter: int
    train_loss: float
    validation_loss: float
    checkpoint: str
    checkpoint_exists: bool
    log: str
    selected_path: str
    copied: bool


def parse_key_values(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for token in text.split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        values[key] = value
    return values


def relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def infer_arch(run_dir: Path, run_config: dict[str, str]) -> str:
    match = ARCH_RE.match(run_dir.name)
    if match:
        return match.group("arch")

    model_name = run_config.get("model", "")
    match = ARCH_RE.match(model_name)
    if match:
        return match.group("arch")

    return run_dir.name


def find_logs(input_dir: Path) -> list[Path]:
    logs: list[Path] = []
    seen: set[Path] = set()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a folder: {input_dir}")

    found = [input_dir / "training_log.txt"] if (input_dir / "training_log.txt").is_file() else []
    found.extend(
        path
        for path in input_dir.rglob("training_log.txt")
        if "selected_models" not in path.parts
    )
    for log_path in found:
        resolved = log_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        logs.append(log_path)
    return sorted(logs)


def best_candidate_from_log(log_path: Path, repo_root: Path, label: str) -> Candidate:
    run_config: dict[str, str] = {}
    evals: list[tuple[int, float, float]] = []

    with log_path.open("rt", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            run_match = RUN_RE.match(line)
            if run_match:
                run_config = parse_key_values(run_match.group("body"))
                continue

            eval_match = EVAL_RE.match(line)
            if not eval_match:
                continue

            iteration = int(eval_match.group("iter"))
            train_loss = float(eval_match.group("train_loss"))
            validation_loss = float(eval_match.group("validation_loss"))
            evals.append((iteration, train_loss, validation_loss))

    if not evals:
        raise ValueError(f"No EVAL lines with train_loss and validation_loss found in {log_path}")

    run_dir = log_path.parent
    available_evals = [
        row for row in evals if (run_dir / f"NTR_GPT_iter{row[0]}.pt").is_file()
    ]
    ranked_evals = available_evals if available_evals else evals
    iteration, train_loss, validation_loss = min(
        ranked_evals,
        key=lambda row: (row[2], row[1], row[0]),
    )
    checkpoint = run_dir / f"NTR_GPT_iter{iteration}.pt"

    return Candidate(
        label=label,
        arch=infer_arch(run_dir, run_config),
        run_folder=run_dir.parent.name if ARCH_RE.match(run_dir.name) else run_dir.name,
        iter=iteration,
        train_loss=train_loss,
        validation_loss=validation_loss,
        checkpoint=relative(checkpoint, repo_root),
        checkpoint_exists=checkpoint.is_file(),
        log=relative(log_path, repo_root),
    )


def best_candidate(candidates: list[Candidate]) -> Candidate:
    if not candidates:
        raise ValueError("Cannot select the best checkpoint from an empty candidate list.")

    return min(
        candidates,
        key=lambda candidate: (
            not candidate.checkpoint_exists,
            candidate.validation_loss,
            candidate.train_loss,
            candidate.iter,
        ),
    )


def validate_unique_labels(configured_folders: list[ConfiguredFolder]) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for configured_folder in configured_folders:
        label = configured_folder.label
        if label in seen:
            duplicates.add(label)
        seen.add(label)

    if duplicates:
        duplicate_list = ", ".join(sorted(duplicates))
        raise ValueError(f"Duplicate labels in CHECKPOINT_FOLDERS: {duplicate_list}")


def resolve_path(path: PathLike) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path

    cwd_path = Path.cwd() / path
    script_path = SCRIPT_DIR / path
    repo_path = SCRIPT_DIR.parent / path

    for candidate in (cwd_path, script_path, repo_path):
        if candidate.exists() or candidate.parent.exists():
            return candidate

    return script_path


def configured_folders() -> list[ConfiguredFolder]:
    folders: list[ConfiguredFolder] = []
    for row in CHECKPOINT_FOLDERS:
        label = str(row["label"]).strip()
        if not label:
            raise ValueError("Every CHECKPOINT_FOLDERS entry must have a non-empty label.")
        if not SAFE_OUTPUT_RE.match(label):
            raise ValueError(
                f"Invalid label {label!r}. Use only letters, numbers, underscore, dot, and dash."
            )
        folders.append(ConfiguredFolder(label=label, path=resolve_path(row["path"])))

    validate_unique_labels(folders)
    return folders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy the best checkpoint for each configured folder into OUTPUT_DIR as <label>.pt."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination folder. If omitted, OUTPUT_DIR from this file is used.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="Print the manifest without copying files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    folders = configured_folders()
    destination_dir = resolve_path(args.output_dir or OUTPUT_DIR)
    dry_run = DRY_RUN if args.dry_run is None else args.dry_run

    repo_root = SCRIPT_DIR.parent
    selected: list[Candidate] = []
    errors: list[str] = []

    for folder in folders:
        try:
            logs = find_logs(folder.path)
            if not logs:
                raise ValueError(f"No training_log.txt files found in {folder.path}")

            candidates = [
                best_candidate_from_log(log_path, repo_root, folder.label)
                for log_path in logs
            ]
            selected.append(best_candidate(candidates))
        except (OSError, ValueError) as exc:
            errors.append(str(exc))

    if errors:
        raise SystemExit("Could not process every log:\n" + "\n".join(f"- {error}" for error in errors))

    manifest: list[Selected] = []

    if not dry_run:
        destination_dir.mkdir(parents=True, exist_ok=True)

    for candidate in sorted(selected, key=lambda row: row.label):
        checkpoint = repo_root / candidate.checkpoint
        destination = destination_dir / f"{candidate.label}.pt"
        copied = False
        if candidate.checkpoint_exists and not dry_run:
            shutil.copy2(checkpoint, destination)
            copied = True

        manifest.append(
            Selected(
                **asdict(candidate),
                selected_path=relative(destination, repo_root),
                copied=copied,
            )
        )

    manifest_path = destination_dir / "manifest.json"
    manifest_json = json.dumps([asdict(row) for row in manifest], indent=2)
    if dry_run:
        print(manifest_json)
    else:
        manifest_path.write_text(manifest_json + "\n", encoding="utf-8")
        print(f"Selected {len(manifest)} checkpoints into {destination_dir}")
        missing = [row for row in manifest if not row.checkpoint_exists]
        if missing:
            print("Missing checkpoint files, not copied:")
            for row in missing:
                print(f"- {row.label}: {row.checkpoint}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


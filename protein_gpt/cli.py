"""CLI entry point for the protein-gpt package.

Local usage (jobs run sequentially in the current process):
    protein-gpt -train -json <path/to/training_jobs.json>

SLURM usage (each enabled job submitted as an independent batch job):
    protein-gpt -train -json <path/to/training_jobs.json> --slurm
    protein-gpt -train -json <path/to/training_jobs.json> --slurm --partition gpu --gres gpu:a100:1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .train import train_from_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="protein-gpt",
        description="GPT-style autoregressive protein language model trainer.",
    )
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train", help="Run training jobs from a JSON config file.")
    train_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to training_jobs.json with one or more job definitions.",
    )
    train_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )

    slurm_group = train_parser.add_argument_group("SLURM options")
    slurm_group.add_argument(
        "--slurm",
        action="store_true",
        help="Submit each enabled job as an independent SLURM batch job instead of running locally.",
    )
    slurm_group.add_argument(
        "--partition",
        type=str,
        default="",
        metavar="NAME",
        help="SLURM partition (--partition). Leave empty to use cluster default.",
    )
    slurm_group.add_argument(
        "--gres",
        type=str,
        default="",
        metavar="SPEC",
        help="SLURM generic resources (--gres), e.g. 'gpu:a100:1'.",
    )
    slurm_group.add_argument(
        "--conda-init",
        type=str,
        default="/software/python/anaconda3/etc/profile.d/conda.sh",
        metavar="PATH",
        help="Path to conda.sh to source before activating the environment in the batch script.",
    )
    slurm_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the sbatch scripts without actually submitting them.",
    )

    return parser


def _load_jobs(json_path: Path) -> list[dict]:
    if not json_path.exists():
        sys.exit(f"Config file not found: {json_path}")
    config = json.loads(json_path.read_text(encoding="utf-8"))
    jobs = config.get("jobs")
    if not isinstance(jobs, list):
        sys.exit("JSON config must contain a top-level 'jobs' list.")
    return jobs


def _run_local(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting job: {name}")
        train_from_config(job)
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} job(s).")


def _build_sbatch_script(
    job: dict,
    json_path: Path,
    partition: str,
    gres: str,
    conda_init: str,
) -> str:
    name = job.get("name", "unnamed")
    time_limit = job.get("time", "5:00:00")
    conda_env = job.get("conda_env", "")
    mem = job.get("mem", "")

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=NTR_{name}",
        f"#SBATCH --output=slurm_output/{name}_%j.out",
        f"#SBATCH --error=slurm_output/{name}_%j.err",
        "#SBATCH --nodes=1",
        f"#SBATCH --time={time_limit}",
    ]
    if mem:
        lines.append(f"#SBATCH --mem={mem}")
    if partition:
        lines.append(f"#SBATCH --partition={partition}")
    if gres:
        lines.append(f"#SBATCH --gres={gres}")

    lines += [
        "",
        "set -euo pipefail",
        "",
        '[ -n "${SLURM_SUBMIT_DIR:-}" ] && cd "$SLURM_SUBMIT_DIR"',
        "",
    ]

    if conda_env:
        lines += [
            f'if [ -f "{conda_init}" ]; then',
            f'  source "{conda_init}"',
            f'  conda activate "{conda_env}"',
            "fi",
            "",
        ]

    abs_json = json_path.resolve()
    lines.append(f'protein-gpt train -json "{abs_json}" --job-name "{name}"')

    return "\n".join(lines) + "\n"


def _submit_slurm(
    json_path: Path,
    jobs: list[dict],
    partition: str,
    gres: str,
    conda_init: str,
    dry_run: bool,
) -> None:
    Path("slurm_output").mkdir(exist_ok=True)
    submitted = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if not job.get("enabled", True):
            print(f"Skipping disabled job #{idx}: {name}")
            continue

        script = _build_sbatch_script(job, json_path, partition, gres, conda_init)

        if dry_run:
            print(f"--- DRY RUN: job #{idx} '{name}' ---")
            print(script)
            continue

        result = subprocess.run(
            ["sbatch"],
            input=script,
            text=True,
            capture_output=True,
        )
        if result.returncode != 0:
            print(f"ERROR submitting '{name}': {result.stderr.strip()}", file=sys.stderr)
        else:
            print(f"Submitted '{name}': {result.stdout.strip()}")
            submitted += 1

    if not dry_run:
        print(f"Done. Submitted {submitted} job(s).")


def main() -> None:
    # Normalize --train / -train into the subcommand form so both styles work:
    #   protein-gpt train -json ...
    #   protein-gpt -train -json ...
    #   protein-gpt --train -json ...
    raw = sys.argv[1:]
    normalized: list[str] = []
    for tok in raw:
        if tok in ("--train", "-train"):
            normalized.insert(0, "train")
        else:
            normalized.append(tok)

    if not normalized or normalized[0] not in ("train",):
        _build_parser().print_help()
        sys.exit(0)

    sys.argv[1:] = normalized
    args = _build_parser().parse_args()

    if args.command == "train":
        jobs = _load_jobs(args.json)

        if args.slurm:
            _submit_slurm(
                json_path=args.json,
                jobs=jobs,
                partition=args.partition,
                gres=args.gres,
                conda_init=args.conda_init,
                dry_run=args.dry_run,
            )
        else:
            _run_local(args.json, jobs, args.job_name)


if __name__ == "__main__":
    main()

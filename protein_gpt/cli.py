"""CLI entry point for the protein-gpt package.

Local usage:
    protein-gpt -train -json <path/to/training_jobs.json>
    protein-gpt -sample -json <path/to/sample_jobs.json>

SLURM usage (each enabled job submitted as an independent batch job):
    protein-gpt -train  -json <path/to/training_jobs.json> --slurm
    protein-gpt -sample -json <path/to/sample_jobs.json>   --slurm
    protein-gpt -sample -json <path/to/sample_jobs.json>   --slurm --gpus a100:1 --cpus-per-task 2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .train import train_from_config
from .sample import sample_from_config
from .sample_mc import sample_mc_from_config
from .steer import steer_from_config
from .score import score_from_config

# Defaults mirror the working slurm_train.sh so that GPU-backed jobs get a GPU
# and enough CPUs. Without a GPU request the job falls back to CPU and the first
# training/sampling batch blows up host RAM (OOM at iteration 0).
DEFAULT_GPUS = "a100_3g.40gb:1"
DEFAULT_CPUS_PER_TASK = 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="protein-gpt",
        description="GPT-style autoregressive protein language model trainer.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # ------------------------------------------------------------------ train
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
    _add_slurm_group(train_parser)

    # ----------------------------------------------------------------- sample
    sample_parser = subparsers.add_parser("sample", help="Sample sequences from trained checkpoints.")
    sample_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to sample_jobs.json with one or more sampling job definitions.",
    )
    sample_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )
    _add_slurm_group(sample_parser)

    # ------------------------------------------------------------- sample_mc
    sample_mc_parser = subparsers.add_parser(
        "sample_mc",
        help="Sample sequences via Iterative Lookback Monte Carlo (ILMC).",
    )
    sample_mc_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to sample_mc_jobs.json with one or more ILMC sampling job definitions.",
    )
    sample_mc_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )
    _add_slurm_group(sample_mc_parser)

    # ------------------------------------------------------------------ steer
    steer_parser = subparsers.add_parser(
        "steer",
        help="Sample via ILMC with a second checkpoint as steering potential.",
    )
    steer_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to steer_jobs.json with one or more steered ILMC job definitions.",
    )
    steer_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )
    _add_slurm_group(steer_parser)

    # ------------------------------------------------------------------ score
    score_parser = subparsers.add_parser(
        "score",
        help="Score sequences from FASTA files with a trained checkpoint.",
    )
    score_parser.add_argument(
        "-json", "--json",
        type=Path,
        required=True,
        metavar="CONFIG",
        help="Path to score_jobs.json with one or more scoring job definitions.",
    )
    score_parser.add_argument(
        "--job-name",
        type=str,
        default=None,
        metavar="NAME",
        help="Run only the named job from the JSON. Used internally by --slurm.",
    )
    _add_slurm_group(score_parser)

    return parser


def _add_slurm_group(subparser: argparse.ArgumentParser) -> None:
    """Attach the common SLURM argument group to a subparser."""
    g = subparser.add_argument_group("SLURM options")
    g.add_argument(
        "--slurm",
        action="store_true",
        help="Submit each enabled job as an independent SLURM batch job instead of running locally.",
    )
    g.add_argument(
        "--partition",
        type=str,
        default="",
        metavar="NAME",
        help="SLURM partition (--partition). Leave empty to use cluster default.",
    )
    g.add_argument(
        "--gres",
        type=str,
        default=None,
        metavar="SPEC",
        help="SLURM generic resources (--gres), e.g. 'gpu:a100:1'. Overrides the JSON 'gres' field.",
    )
    g.add_argument(
        "--gpus",
        type=str,
        default=None,
        metavar="SPEC",
        help=f"SLURM GPU request (--gpus), e.g. 'a100:1'. Overrides the JSON 'gpus' field. "
             f"Default when neither is set: '{DEFAULT_GPUS}'.",
    )
    g.add_argument(
        "--cpus-per-task",
        type=int,
        default=None,
        metavar="N",
        help=f"SLURM CPUs per task (--cpus-per-task). Overrides the JSON 'cpus_per_task' field. "
             f"Default when neither is set: {DEFAULT_CPUS_PER_TASK}.",
    )
    g.add_argument(
        "--mem",
        type=str,
        default=None,
        metavar="SIZE",
        help="SLURM host RAM request (--mem), e.g. '32G'. Overrides the JSON 'mem' field.",
    )
    g.add_argument(
        "--conda-init",
        type=str,
        default="/software/python/anaconda3/etc/profile.d/conda.sh",
        metavar="PATH",
        help="Path to conda.sh to source before activating the environment in the batch script.",
    )
    g.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the sbatch scripts without actually submitting them.",
    )


def _load_jobs(json_path: Path) -> list[dict]:
    if not json_path.exists():
        sys.exit(f"Config file not found: {json_path}")
    config = json.loads(json_path.read_text(encoding="utf-8"))
    jobs = config.get("jobs")
    if not isinstance(jobs, list):
        sys.exit("JSON config must contain a top-level 'jobs' list.")
    return jobs


def _run_local_train(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting training job: {name}")
        train_from_config(job)
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No training job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} training job(s).")


def _run_local_sample_mc(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting ILMC sampling job: {name}")
        sample_mc_from_config(job)
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No ILMC sampling job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} ILMC sampling job(s).")


def _run_local_steer(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting steered ILMC job: {name}")
        steer_from_config(job)
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No steered ILMC job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} steered ILMC job(s).")


def _run_local_score(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting scoring job: {name}")
        score_from_config(job)
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No scoring job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} scoring job(s).")


def _run_local_sample(json_path: Path, jobs: list[dict], job_name: str | None) -> None:
    ran = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if job_name is not None and name != job_name:
            continue
        if not job.get("enabled", True):
            if job_name is None:
                print(f"Skipping disabled job #{idx}: {name}")
            continue
        print(f"[{idx}/{len(jobs)}] Starting sampling job: {name}")
        sample_from_config(job)
        ran += 1

    if job_name is not None and ran == 0:
        sys.exit(f"No sampling job named '{job_name}' found (or it is disabled).")
    if job_name is None:
        print(f"Done. Ran {ran} sampling job(s).")


def _resolve(cli_value, job: dict, key: str, default=None):
    """CLI override (if given) > JSON job field (if present) > default."""
    if cli_value is not None:
        return cli_value
    if job.get(key) not in (None, ""):
        return job[key]
    return default


def _build_sbatch_script(
    job: dict,
    json_path: Path,
    args: argparse.Namespace,
    subcommand: str,
) -> str:
    name = job.get("name", "unnamed")
    time_limit = job.get("time", "5:00:00")
    conda_env = job.get("conda_env", "")
    conda_init = args.conda_init

    partition = _resolve(args.partition or None, job, "partition")
    mem = _resolve(args.mem, job, "mem")
    cpus_per_task = _resolve(args.cpus_per_task, job, "cpus_per_task", DEFAULT_CPUS_PER_TASK)

    # gres and gpus are alternative ways to request a GPU. If the user supplies a
    # gres (CLI or JSON) we honour it; otherwise we fall back to a --gpus request,
    # defaulting to the same GPU the working slurm_train.sh used.
    gres = _resolve(args.gres, job, "gres")
    gpus = _resolve(args.gpus, job, "gpus", None if gres else DEFAULT_GPUS)

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=NTR_{name}",
        f"#SBATCH --output=slurm_output/{name}_%j.out",
        f"#SBATCH --error=slurm_output/{name}_%j.err",
        "#SBATCH --nodes=1",
        f"#SBATCH --cpus-per-task={cpus_per_task}",
        f"#SBATCH --time={time_limit}",
    ]
    if gres:
        lines.append(f"#SBATCH --gres={gres}")
    if gpus:
        lines.append(f"#SBATCH --gpus={gpus}")
    if mem:
        lines.append(f"#SBATCH --mem={mem}")
    if partition:
        lines.append(f"#SBATCH --partition={partition}")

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
    lines.append(f'protein-gpt {subcommand} -json "{abs_json}" --job-name "{name}"')

    return "\n".join(lines) + "\n"


def _submit_slurm(
    json_path: Path,
    jobs: list[dict],
    args: argparse.Namespace,
    dry_run: bool,
    subcommand: str,
) -> None:
    Path("slurm_output").mkdir(exist_ok=True)
    submitted = 0
    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"<job {idx}>")
        if not job.get("enabled", True):
            print(f"Skipping disabled job #{idx}: {name}")
            continue

        script = _build_sbatch_script(job, json_path, args, subcommand)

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
    # Normalize --train / -train / --sample / -sample into the subcommand form
    # so both styles work:
    #   protein-gpt train  -json ...
    #   protein-gpt -train -json ...
    #   protein-gpt -sample -json ...
    _ALIASES = {
        "--train":     "train",
        "-train":      "train",
        "--sample":    "sample",
        "-sample":     "sample",
        "--sample_mc": "sample_mc",
        "-sample_mc":  "sample_mc",
        "--sample-mc": "sample_mc",
        "-sample-mc":  "sample_mc",
        "--steer":     "steer",
        "-steer":      "steer",
        "--score":     "score",
        "-score":      "score",
    }
    _SUBCOMMANDS = ("train", "sample", "sample_mc", "steer", "score")

    raw = sys.argv[1:]
    normalized: list[str] = []
    for tok in raw:
        if tok in _ALIASES:
            normalized.insert(0, _ALIASES[tok])
        else:
            normalized.append(tok)

    if not normalized or normalized[0] not in _SUBCOMMANDS:
        _build_parser().print_help()
        sys.exit(0)

    sys.argv[1:] = normalized
    args = _build_parser().parse_args()

    if args.command == "train":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="train")
        else:
            _run_local_train(args.json, jobs, args.job_name)

    elif args.command == "sample":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="sample")
        else:
            _run_local_sample(args.json, jobs, args.job_name)

    elif args.command == "sample_mc":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="sample_mc")
        else:
            _run_local_sample_mc(args.json, jobs, args.job_name)

    elif args.command == "steer":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="steer")
        else:
            _run_local_steer(args.json, jobs, args.job_name)

    elif args.command == "score":
        jobs = _load_jobs(args.json)
        if args.slurm:
            _submit_slurm(args.json, jobs, args, args.dry_run, subcommand="score")
        else:
            _run_local_score(args.json, jobs, args.job_name)


if __name__ == "__main__":
    main()

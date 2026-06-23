#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ENV_KEYS = {
    "train_files": "TRAIN_FILES",
    "validation_files": "VALIDATION_FILES",
    "validation2_files": "VALIDATION2_FILES",
    "checkpoint_root": "CHECKPOINT_ROOT",
    "input_checkpoint": "INPUT_CHECKPOINT",
    "checkpoint": "INPUT_CHECKPOINT",
    "model_name": "MODEL_NAME",
    "max_iters": "MAX_ITERS",
    "batch_size": "BATCH_SIZE",
    "eval_interval": "EVAL_INTERVAL",
    "eval_batches": "EVAL_BATCHES",
    "log_interval": "LOG_INTERVAL",
    "learning_rate": "LEARNING_RATE",
    "scheduler_step_size": "SCHEDULER_STEP_SIZE",
    "block_size": "BLOCK_SIZE",
    "dropout": "DROPOUT",
    "n_embd": "N_EMBD",
    "n_head": "N_HEAD",
    "n_layer": "N_LAYER",
    "dtype": "DTYPE",
    "seed": "SEED",
    "num_workers": "NUM_WORKERS",
    "train_sample_size": "TRAIN_SAMPLE_SIZE",
    "train_sample_fraction": "TRAIN_SAMPLE_FRACTION",
    "conda_env": "CONDA_ENV",
    "torch_compile": "TORCH_COMPILE",
    "write_aggregated_fastas": "WRITE_AGGREGATED_FASTAS",
}

REQUIRED = ["name", "train_files", "validation_files", "validation2_files", "checkpoint_root"]


def shell_join(parts: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def env_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, list):
        return shell_join([str(item) for item in value])
    return str(value)


def validate_job(job: dict[str, Any], idx: int) -> None:
    missing = [key for key in REQUIRED if not job.get(key)]
    if missing:
        raise SystemExit(f"Job #{idx} is missing required keys: {', '.join(missing)}")
    for key in ["train_files", "validation_files", "validation2_files"]:
        if not isinstance(job[key], list) or not job[key]:
            raise SystemExit(f"Job {job['name']}: {key} must be a non-empty JSON list")
    for key in ["input_checkpoint", "checkpoint"]:
        if key in job and job[key] is not None and not isinstance(job[key], str):
            raise SystemExit(f"Job {job['name']}: {key} must be a string path or null")


def build_env(job: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    for json_key, env_key in ENV_KEYS.items():
        if json_key not in job:
            continue
        value = env_value(job[json_key])
        if value is not None:
            env[env_key] = value
    return env


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    os.chdir(script_dir)
    Path("slurm_output").mkdir(exist_ok=True)

    config_path = Path(os.environ.get("CONFIG_FILE", "training_jobs_expanded_datasets.json"))
    dry_run = os.environ.get("DRY_RUN", "0") == "1"
    partition = os.environ.get("PARTITION", "")
    gres = os.environ.get("GRES", "")

    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    jobs = config.get("jobs")
    if not isinstance(jobs, list):
        raise SystemExit("JSON config must contain a top-level 'jobs' list")

    submitted = 0
    for idx, job in enumerate(jobs, start=1):
        if not job.get("enabled", True):
            print(f"Skipping disabled job #{idx}: {job.get('name', '<unnamed>')}")
            continue
        validate_job(job, idx)
        env = build_env(job)
        job_name = str(job["name"])
        time_limit = str(job.get("time", "5:00:00"))
        cmd = ["sbatch", "--export=ALL", "--time", time_limit, "--job-name", f"NTR_{job_name}"]
        if partition:
            cmd.extend(["--partition", partition])
        if gres:
            cmd.extend(["--gres", gres])
        cmd.append("slurm_train.sh")

        print(f"Submitting {job_name}")
        print(f"  train_files: {env['TRAIN_FILES']}")
        print(f"  validation_files: {env['VALIDATION_FILES']}")
        print(f"  validation2_files: {env['VALIDATION2_FILES']}")
        print(f"  checkpoint_root: {env['CHECKPOINT_ROOT']}")
        if env.get("INPUT_CHECKPOINT"):
            print(f"  input_checkpoint: {env['INPUT_CHECKPOINT']}")
        if env.get("TRAIN_SAMPLE_SIZE"):
            print(f"  train_sample_size: {env['TRAIN_SAMPLE_SIZE']}")
        if env.get("TRAIN_SAMPLE_FRACTION"):
            print(f"  train_sample_fraction: {env['TRAIN_SAMPLE_FRACTION']}")
        if dry_run:
            shown_env = {key: env[key] for key in sorted(ENV_KEYS.values()) if key in env}
            print("  DRY_RUN env:")
            for key, value in shown_env.items():
                print(f"    {key}={value}")
            print("  DRY_RUN cmd:", shell_join(cmd))
            continue
        subprocess.run(cmd, check=True, env=env)
        submitted += 1
    print(f"Done. Submitted {submitted} job(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

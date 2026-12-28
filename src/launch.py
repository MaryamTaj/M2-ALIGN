"""Submit one experiment as a chain of Slurm jobs, and collect the results.

    python -m src.launch submit --approach mapping --backbone qwen-8b --encoder nllb-600m \\
        --stages 1,2,3 --benchmarks xgqa,cvqa,cvqa_mcq
    python -m src.launch collect

submit checks the flags, works out every path, and submits:
  1. one train.py job per stage, each starting after the one before it
     succeeds, and each loading the previous stage's checkpoint;
  2. one evaluate.py job per benchmark, starting after training succeeds.
direct and translate-then-test train nothing, so they submit only step 2.

Each run has its own folder, named from its settings:

    $SCRATCH/M2-ALIGN/runs/mapping_qwen-8b_nllb-600m_stages123_seed42/
        run.json                    the settings of this run
        stage{N}/mapping.pt         one checkpoint per trained stage
        results/{benchmark}/        evaluate.py's records and summary.json
        logs/                       the Slurm logs

collect reads every run's summary.json files into runs/results.tsv.

This file imports no torch, so it runs instantly on a login node.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(os.environ.get("SCRATCH", "."), "M2-ALIGN", "runs")
SEED = 42
ACCOUNT = "def-annielee"
MAIL_USER = "maryam.taj@mail.utoronto.ca"

APPROACHES = ["direct", "translate-then-test", "mapping"]
ENCODER_NAMES = ["nllb-600m", "nllb-3.3b", "mt5-large", "mt5-xl"]
BACKBONE_NAMES = ["qwen-2b", "qwen-8b", "qwen-32b", "gemma-12b", "llava-ov-8b"]
# Comparison models: --approach direct only.
EVAL_ONLY_BACKBONES = ["pangea-7b", "aya-vision-8b", "llava-ov-8b-vfa"]
BENCHMARK_NAMES = [
    "xgqa", "cvqa", "cvqa_english", "cvqa_mcq", "xgqa_pangea", "cvqa_mcq_pangea",
    "xgqa_pangeabench", "cvqa_pangeabench_local", "cvqa_pangeabench_en",
    "worldcuisines_task1", "worldcuisines_task2", "mgsm", "msvamp",
]

# Slurm resources per training stage. On Narval's A100s the longest runs took
# about 15 h (stage 1), 6 h (stage 2) and 21 h (stage 3), so 24 h covers each.
# 24 h is also the longest GPU job Trillium allows.
RESOURCES = {
    1: {"gpus": 4, "cpus": 48, "mem": "490G", "time": "1-00:00:00"},
    2: {"gpus": 1, "cpus": 8, "mem": "64G", "time": "1-00:00:00"},
    3: {"gpus": 1, "cpus": 8, "mem": "64G", "time": "1-00:00:00"},
}
# --epoch-jobs: train.py's number of epochs, and the time limit for one epoch of each stage.
EPOCHS = 3
EPOCH_TIME = {1: "14:00:00", 2: "12:00:00", 3: "23:00:00"}
EVAL_RESOURCES = {"gpus": 1, "cpus": 8, "mem": "64G", "time": "12:00:00"}
# xGQA has about 12,600 questions in each of its 7 languages.
EVAL_TIME = {"xgqa": "1-00:00:00", "xgqa_pangea": "1-00:00:00", "xgqa_pangeabench": "1-00:00:00"}

# Ontario Tech's cluster. Set M2_CLUSTER=otu there. Its limit is 7 days per job.
# Stages 2 and 3 train on M2_TRAIN_GPU: a whole H200, or a 71 GB slice with 3/7 of
# its speed, which gets twice the time. Stage 1 needs whole cards, because slices
# cannot be combined. Cores and memory come with the GPU, so they are not requested.
ON_OTU = os.environ.get("M2_CLUSTER") == "otu"
if ON_OTU:
    WHOLE_GPU, GPU_SLICE = "h200_nvl", "h200_nvl_3g.71gb"
    TRAIN_GPU = os.environ.get("M2_TRAIN_GPU", WHOLE_GPU)
    ON_SLICE = TRAIN_GPU != WHOLE_GPU
    RESOURCES = {
        1: {"gpus": 2, "gpu_type": WHOLE_GPU, "time": "4-00:00:00"},
        2: {"gpus": 1, "gpu_type": TRAIN_GPU, "time": "4-00:00:00" if ON_SLICE else "2-00:00:00"},
        3: {"gpus": 1, "gpu_type": TRAIN_GPU, "time": "7-00:00:00" if ON_SLICE else "5-00:00:00"},
    }
    EPOCH_TIME = {
        1: "1-12:00:00",
        2: "2-00:00:00" if ON_SLICE else "1-00:00:00",
        3: "4-00:00:00" if ON_SLICE else "2-00:00:00",
    }
    EVAL_RESOURCES = {"gpus": 1, "gpu_type": GPU_SLICE, "time": "1-12:00:00"}
    EVAL_TIME = {benchmark: "3-00:00:00" for benchmark in EVAL_TIME}


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit M2-ALIGN runs and collect their results.")
    commands = parser.add_subparsers(dest="command", required=True)

    submit_parser = commands.add_parser("submit", help="Submit the training and evaluation jobs for one run.")
    submit_parser.add_argument("--approach", required=True, choices=APPROACHES)
    submit_parser.add_argument("--backbone", required=True, choices=BACKBONE_NAMES + EVAL_ONLY_BACKBONES)
    submit_parser.add_argument("--encoder", default="", help="mapping only.")
    submit_parser.add_argument("--no-replay", action="store_true", help="Disable all stage-3 replay.")
    submit_parser.add_argument("--cg50", action="store_true", help="Use six mixed cultural donor files in stage 3.")
    submit_parser.add_argument("--stages", default="", help="mapping only, e.g. 1,2,3 or 2,3.")
    submit_parser.add_argument("--benchmarks", required=True, help="Comma-separated, e.g. xgqa,cvqa,cvqa_mcq.")
    submit_parser.add_argument("--seed", type=int, default=SEED)
    submit_parser.add_argument("--load-from", default="", help="mapping only: start the first stage from this checkpoint.")
    submit_parser.add_argument("--epoch-jobs", action="store_true",
                               help="mapping only: one job per epoch, for stages longer than the cluster's time limit.")
    submit_parser.add_argument("--eval-only", action="store_true", help="mapping only: evaluate checkpoints already trained.")
    submit_parser.add_argument("--images", choices=["train", "reference"], default="train",
                               help="direct only: reference evaluates at the image size of the model's own paper.")
    submit_parser.add_argument("--max-examples", type=int, default=0, help="Score only the first N rows per language.")
    submit_parser.add_argument("--cvqa-pixels", type=int, help="Override the visual budget only for CVQA evaluation.")
    submit_parser.add_argument("--skip-submitted", action="store_true", help="Reserve each run once before submission.")
    submit_parser.add_argument("--dry-run", action="store_true", help="Print the sbatch commands, submit nothing.")
    submit_parser.add_argument("--overwrite", action="store_true", help="Replace checkpoints or results that already exist.")

    commands.add_parser("collect", help="Gather every run's results into runs/results.tsv.")

    args = parser.parse_args()
    if args.command == "collect":
        collect()
        return
    args.stages = [int(s) for s in args.stages.split(",") if s.strip()]
    args.benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    problem = check_run(args)
    if problem:
        parser.error(problem)
    submit(args)


def check_run(args) -> str:
    """Return what is wrong with the flags, or an empty string if nothing is."""
    unknown = [b for b in args.benchmarks if b not in BENCHMARK_NAMES]
    if unknown:
        return f"unknown benchmarks {unknown}; choose from {BENCHMARK_NAMES}"
    if not args.benchmarks:
        return "--benchmarks is empty"
    if args.backbone in EVAL_ONLY_BACKBONES and args.approach != "direct":
        return f"{args.backbone} is a comparison model: use --approach direct"
    if args.no_replay and (args.approach != "mapping" or 3 not in args.stages):
        return "--no-replay requires mapping with stage 3"
    if args.cg50 and (args.approach != "mapping" or 3 not in args.stages):
        return "--cg50 requires mapping with stage 3"
    if args.epoch_jobs and (args.approach != "mapping" or (3 in args.stages and not args.no_replay)):
        return "--epoch-jobs requires mapping, and --no-replay with stage 3"
    if args.approach != "mapping":
        if args.encoder or args.stages or args.eval_only:
            return f"--approach {args.approach} trains nothing, so it takes no --encoder, --stages or --eval-only"
        return ""
    if args.encoder not in ENCODER_NAMES:
        return f"--approach mapping needs --encoder, one of {ENCODER_NAMES}"
    if not args.stages:
        return "--approach mapping needs --stages, e.g. 1,2,3"
    if any(s not in RESOURCES for s in args.stages) or args.stages != sorted(set(args.stages)):
        return f"--stages must be distinct stages from {sorted(RESOURCES)}, in order, e.g. 1,2,3"
    if args.load_from and not os.path.exists(args.load_from):
        return f"--load-from: no checkpoint at {args.load_from}"
    if args.eval_only and not os.path.exists(checkpoint_path(args, args.stages[-1])):
        return f"--eval-only needs a trained checkpoint at {checkpoint_path(args, args.stages[-1])}"
    return ""


# Paths
def run_dir(args) -> str:
    if args.approach == "mapping":
        stages = "".join(str(s) for s in args.stages)
        name = f"mapping_{args.backbone}_{args.encoder}_stages{stages}_seed{args.seed}"
    else:
        # Greedy decoding with a frozen backbone does not depend on the seed.
        name = f"{args.approach}_{args.backbone}"
    if args.load_from:
        # e.g. .../stage2/mapping.pt -> _from_stage2
        name += "_from_" + os.path.basename(os.path.dirname(args.load_from))
    if args.cg50:
        name += "_cg50"
    if args.no_replay:
        name += "_no_replay"
    if args.images == "reference":
        name += "_refimages"
    if args.max_examples:
        name += f"_first{args.max_examples}"
    return os.path.join(RUNS_DIR, name)


def checkpoint_path(args, stage: int) -> str:
    return os.path.join(run_dir(args), f"stage{stage}", "mapping.pt")


def results_dir(args, benchmark: str) -> str:
    return os.path.join(run_dir(args), "results", benchmark)


# Submitting
def submit(args) -> None:
    folder = run_dir(args)
    if args.skip_submitted and not args.dry_run:
        try:
            os.makedirs(folder, exist_ok=False)
        except FileExistsError:
            print(f"Existing run, skipping: {folder}")
            return
    train_stages = [] if args.eval_only else args.stages
    outputs = [checkpoint_path(args, s) for s in train_stages] + [results_dir(args, b) for b in args.benchmarks]
    existing = [p for p in outputs if os.path.exists(p)]
    if existing and not args.overwrite and not args.dry_run:
        sys.exit("These already exist. Pass --overwrite to replace them:\n  " + "\n  ".join(existing))
    if not args.dry_run:
        os.makedirs(os.path.join(folder, "logs"), exist_ok=True)
        for stage in train_stages:
            # With --overwrite, a finished run's saved progress would make --one-epoch skip training.
            progress = os.path.join(folder, f"stage{stage}", "training_state.pt")
            if os.path.exists(progress):
                os.remove(progress)
        settings = {
            k: getattr(args, k)
            for k in ("approach", "backbone", "encoder", "stages", "seed", "load_from", "cg50", "no_replay", "images", "max_examples")
        }
        if args.cvqa_pixels:
            settings["cvqa_pixels"] = args.cvqa_pixels
            settings["visual_pixels"] = int(os.environ.get("VISUAL_PIXELS", 65536))
        with open(os.path.join(folder, "run.json"), "w") as f:
            json.dump(settings, f, indent=2)

    after = ""
    for stage in train_stages:
        if not args.epoch_jobs:
            after = sbatch(args, f"stage{stage}", train_command(args, stage), RESOURCES[stage], after)
            continue
        for epoch in range(EPOCHS):
            resources = {**RESOURCES[stage], "time": EPOCH_TIME[stage]}
            after = sbatch(args, f"stage{stage}_epoch{epoch}", train_command(args, stage) + ["--one-epoch"], resources, after)
    for benchmark in args.benchmarks:
        resources = {**EVAL_RESOURCES, "time": EVAL_TIME.get(benchmark, EVAL_RESOURCES["time"])}
        sbatch(args, f"eval_{benchmark}", eval_command(args, benchmark), resources, after)
    print(f"run folder: {folder}")


def train_command(args, stage: int) -> list[str]:
    command = [
        "-m", "src.train", "--backbone", args.backbone, "--encoder", args.encoder, "--stage", str(stage),
        "--save-to", checkpoint_path(args, stage), "--seed", str(args.seed),
    ]
    if stage == 3 and args.cg50:
        command.append("--cg50")
    # Every stage after the first starts from the stage before it.
    if stage != args.stages[0]:
        previous = args.stages[args.stages.index(stage) - 1]
        command += ["--load-from", checkpoint_path(args, previous)]
    elif args.load_from:
        command += ["--load-from", args.load_from]
    # w/o Stage 1 also drops translation replay. Math replay is always on.
    if args.no_replay and stage == 3:
        command.append("--no-replay")
    elif 1 in args.stages:
        command.append("--translation-replay")
    gpus = RESOURCES[stage]["gpus"]
    launcher = ["torchrun", "--standalone", f"--nproc-per-node={gpus}"] if gpus > 1 else ["python"]
    return launcher + command


def eval_command(args, benchmark: str) -> list[str]:
    command = [
        "python", "-m", "src.evaluate", "--approach", args.approach, "--backbone", args.backbone,
        "--benchmark", benchmark, "--results", results_dir(args, benchmark),
    ]
    if args.approach == "mapping":
        command += ["--encoder", args.encoder, "--checkpoint", checkpoint_path(args, args.stages[-1])]
    if args.images != "train":
        command += ["--images", args.images]
    if args.max_examples:
        command += ["--max-examples", str(args.max_examples)]
    if args.cvqa_pixels and benchmark in ("cvqa", "cvqa_english", "cvqa_mcq"):
        command = ["env", f"VISUAL_PIXELS={args.cvqa_pixels}", *command]
    return command


def sbatch(args, job: str, command: list[str], resources: dict, after: str) -> str:
    """Submit command through job.sh. Starts only after job id `after` succeeds, if given. Returns the new job id."""
    name = f"{os.path.basename(run_dir(args))}_{job}"
    sbatch_args = [
        "sbatch", "--parsable", *account_flags(), f"--job-name={name}", f"--chdir={REPO}",
        *([] if args.skip_submitted else mail_flags()),
        f"--output={os.path.join(run_dir(args), 'logs', job + '_%j.log')}",
        *hardware_flags(resources), f"--time={resources['time']}",
    ]
    if after:
        sbatch_args += [f"--dependency=afterok:{after}", "--kill-on-invalid-dep=yes"]
    full = sbatch_args + [os.path.join(REPO, "job.sh")] + command
    if args.dry_run:
        print(" ".join(full) + "\n")
        return f"<{job}>"
    job_id = subprocess.run(full, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]
    if args.skip_submitted:
        with open(os.path.join(run_dir(args), "jobs.tsv"), "a") as log:
            log.write(f"{job}\t{job_id}\n")
    print(f"{job}: job {job_id}" + (f" (after {after})" if after else ""))
    return job_id


def account_flags() -> list[str]:
    """OTU charges your own lab by default, so it needs no account."""
    return [] if ON_OTU else [f"--account={ACCOUNT}"]


def mail_flags() -> list[str]:
    """OTU only mails your university address, so it takes no --mail-user."""
    return ["--mail-type=END,FAIL"] + ([] if ON_OTU else [f"--mail-user={MAIL_USER}"])


def hardware_flags(resources: dict) -> list[str]:
    """The sbatch flags that request GPUs, cores and memory on this cluster."""
    if ON_OTU:
        # OTU may stop a job and restart it. Append, so the log keeps both parts.
        return [f"--gres=gpu:{resources['gpu_type']}:{resources['gpus']}", "--open-mode=append"]
    if os.environ.get("CC_CLUSTER") == "trillium":
        # Trillium hands out 1 GPU or a whole 4-GPU node. Cores and memory come
        # with the GPUs (24 cores and 192 GB each), so they are not requested.
        return ["--nodes=1", f"--gpus-per-node={resources['gpus']}"]
    return [f"--gres=gpu:{resources['gpus']}", f"--cpus-per-task={resources['cpus']}", f"--mem={resources['mem']}"]


# Collecting
def collect() -> None:
    """Write runs/results.tsv: one line per run, benchmark and language."""
    columns = ["run", "approach", "backbone", "encoder", "stages", "seed", "benchmark", "lang", "accuracy", "n"]
    lines = ["\t".join(columns)]
    for run in sorted(os.listdir(RUNS_DIR)) if os.path.isdir(RUNS_DIR) else []:
        config_path = os.path.join(RUNS_DIR, run, "run.json")
        results = os.path.join(RUNS_DIR, run, "results")
        if not (os.path.exists(config_path) and os.path.isdir(results)):
            continue
        with open(config_path) as f:
            config = json.load(f)
        for benchmark in sorted(os.listdir(results)):
            summary_path = os.path.join(results, benchmark, "summary.json")
            if not os.path.exists(summary_path):
                continue
            with open(summary_path) as f:
                summary = json.load(f)
            for lang, score in summary.items():
                values = [
                    run, config["approach"], config["backbone"], config["encoder"] or "-",
                    ",".join(map(str, config["stages"])) or "-", str(config["seed"]),
                    benchmark, lang, str(score["accuracy"]), str(score["n"]),
                ]
                lines.append("\t".join(values))
    out = os.path.join(RUNS_DIR, "results.tsv")
    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} results -> {out}")


if __name__ == "__main__":
    main()

"""Submit the three Qwen/mT5-XL seeds from a staged Trillium checkout."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import subprocess
from types import SimpleNamespace

from src import launch
from trillium.pack_training import SEEDS, CVQA, run_name

REPO = Path(launch.REPO)
ROOT = REPO / "M2-ALIGN"


def plan(seed, completed):
    args = SimpleNamespace(approach="mapping", backbone="qwen-8b", encoder="mt5-xl",
                           stages=[1, 2, 3], seed=seed, cg50=True, no_replay=True,
                           images="train", max_examples=0, cvqa_pixels=602112)
    for stage in range(completed + 1, 4):
        train = launch.train_command(args, stage)
        if stage == 3:
            for epoch in (1, 2, 3):
                yield f"s3e{epoch}", 1, "24:00:00", train + ["--single-epoch", str(epoch)]
        else:
            yield f"s{stage}", launch.RESOURCES[stage]["gpus"], "24:00:00", train
    for bench in ("xgqa", "cvqa_mcq", "cvqa"):
        yield bench, 1, "12:00:00" if bench == "xgqa" else "06:00:00", launch.eval_command(args, bench)


def translation_baseline(preview):
    cache = ROOT / "data/eval_translated/cvqa"
    if not all((cache / f"{lang}.jsonl").is_file() for lang in CVQA):
        print("No complete CVQA translation cache. Skipping translate-then-test.", file=sys.stderr)
        return
    for lang, n in CVQA.items():
        native = ROOT / "data/eval/cvqa" / f"{lang}.jsonl"
        rows = [json.loads(line) for line in native.read_text().splitlines()]
        translated = [json.loads(line) for line in (cache / native.name).read_text().splitlines()]
        fields = ("id", "choices", "answer_index")
        if len(rows) != n or len(translated) != n or any(
                a["question"] != b.get("question_native") or any(a.get(k) != b.get(k) for k in fields)
                for a, b in zip(rows, translated)):
            print(f"Translation panel mismatch for {lang}, skipping baseline.", file=sys.stderr)
            return
    out = ROOT / "runs/translate-then-test_qwen-8b"
    if (out / "trillium.tsv").exists() or (out / "results/cvqa").exists():
        return
    cmd = ["sbatch", "--parsable", "--account=" + os.environ.get("M2_ACCOUNT", launch.ACCOUNT),
           "--nodes=1", "--ntasks=1", "--gpus-per-node=1", "--time=06:00:00", f"--chdir={REPO}",
           "--job-name=m2-translate-cvqa", f"--output={out}/cvqa_%j.log", "trillium/job.sh",
           "env", "VISUAL_PIXELS=602112", "python", "-m", "src.evaluate", "--approach", "translate-then-test",
           "--backbone", "qwen-8b", "--benchmark", "cvqa", "--results", str(out / "results/cvqa")]
    if preview:
        print(shlex.join(cmd))
        return
    out.mkdir(parents=True, exist_ok=True)
    job = subprocess.check_output(cmd, cwd=REPO, text=True).strip().split(";")[0]
    (out / "trillium.tsv").write_text(f"cvqa\t{job}\n")
    print("translate-then-test", job)


def retry_s2(folder, failed_id, preview):
    """Retire the failed S2 chain once. Leave other seeds and later attempts intact."""
    record = folder / "trillium.tsv"
    backup = folder / f"trillium.failed-{failed_id}.tsv"
    if backup.exists():
        return
    jobs = dict(row.split() for row in record.read_text().splitlines())
    if jobs.get("s2") != failed_id or "s1" in jobs or not failed_id.isdigit():
        raise SystemExit(f"Not the original Stage 2 chain for {folder}: {failed_id}")
    state = subprocess.check_output(
        ["sacct", "-X", "-nP", "-j", failed_id, "--format=State"], text=True).strip()
    if state.split("|")[0] != "FAILED":
        raise SystemExit(f"Expected FAILED for {failed_id}, got {state}")
    active = subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i"],
                                     text=True).split()
    if set(active).intersection(jobs.values()) or (folder / "stage2/mapping.pt").exists():
        raise SystemExit(f"Active jobs or existing Stage 2 checkpoint in {folder}")
    print(f"Retrying Stage 2 from {folder}/stage1/mapping.pt")
    if not preview:
        record.rename(backup)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-s2", nargs="+", metavar="SEED:FAILED_JOB",
                        help="Resubmit only these failed Stage 2 chains from imported Stage 1 checkpoints")
    args = parser.parse_args()
    retries = {}
    for pair in args.retry_s2 or []:
        seed, _, job = pair.partition(":")
        if not seed.isdigit() or int(seed) not in SEEDS or not job.isdigit():
            parser.error(f"Invalid SEED:FAILED_JOB: {pair}")
        retries[int(seed)] = job
    selected = tuple(retries) or SEEDS
    states = json.loads((ROOT / "training.json").read_text())
    launch.RUNS_DIR = str(ROOT / "runs")
    for seed in selected:
        done, job = states[str(seed)]
        if retries and done != 1:
            parser.error(f"Expected imported Stage 1 checkpoint for seed {seed}")
        if done not in (0, 1, 2, 3):
            parser.error(f"Invalid stage for {seed}")
        if done and not (ROOT / "runs" / run_name(seed) / f"stage{done}/mapping.pt").is_file():
            parser.error(f"Missing seed {seed} stage {done} checkpoint from {job}")
    for seed in selected:
        folder = ROOT / "runs" / run_name(seed)
        logs = folder / "logs"
        record = folder / "trillium.tsv"
        reset = retries and retry_s2(folder, retries[seed], args.dry_run)
        submitted = {}
        if not reset and record.exists():
            submitted = dict(row.split() for row in record.read_text().splitlines())
        if not args.dry_run:
            logs.mkdir(parents=True, exist_ok=True)
        after = ""
        for name, gpus, limit, run in plan(seed, states[str(seed)][0]):
            cmd = ["sbatch", "--parsable", "--account=" + os.environ.get("M2_ACCOUNT", launch.ACCOUNT),
                   "--nodes=1", "--ntasks=1", f"--gpus-per-node={gpus}", f"--time={limit}",
                   f"--chdir={REPO}", f"--job-name=m2-{seed}-{name}", f"--output={logs}/{name}_%j.log"]
            if after:
                cmd.append(f"--dependency=afterok:{after}")
            cmd += ["trillium/job.sh", "env", "VISUAL_PIXELS=65536", *run]
            if name in submitted:
                job = submitted[name]
                print(seed, name, "already submitted", job)
            elif args.dry_run:
                print(shlex.join(cmd))
                job = f"{seed}-{name}"
            else:
                job = subprocess.check_output(cmd, cwd=REPO, text=True).strip().split(";")[0]
                if not job.isdigit():
                    raise RuntimeError(f"Unexpected sbatch output: {job}")
                with record.open("a") as log:
                    print(name, job, sep="\t", file=log)
                print(seed, name, job, flush=True)
            if name.startswith("s"):
                after = job
    if not retries:
        translation_baseline(args.dry_run)


if __name__ == "__main__":
    main()

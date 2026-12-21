"""Evaluate saved Qwen/mT5-XL ablations on CVQA with hidden answer options."""
import argparse
import json
import os
from pathlib import Path
import shlex
from statistics import mean
import subprocess
import tempfile

from src.launch import ACCOUNT, EVAL_RESOURCES, REPO, SEED

LANGS = "bn ga id jv ko mn pt ru si zh".split()


def checkpoints(root, args):
    def path(stages, suffix):
        run = f"mapping_qwen-8b_mt5-xl_stages{stages}_seed{args.seed}{suffix}"
        return root / "runs" / run / f"stage{stages[-1]}" / "mapping.pt"

    mixed = "_cg50_no_replay"
    full = args.full or path("123", mixed)
    rows = {
        "direct": None,
        "full": full,
        "no_stage3": args.no_stage3 or full.parent.parent / "stage2" / "mapping.pt",
        "control": args.control or path("123", "_no_replay"),
    }
    if args.all_ablations:
        rows.update(no_stage1=path("23", mixed), no_stage2=path("13", mixed))
    return rows


def command(name, checkpoint, out):
    r = EVAL_RESOURCES
    cmd = [
        "sbatch", "--parsable", f"--account={ACCOUNT}", f"--chdir={REPO}",
        f"--job-name=cvqa-lik-{name}", f"--output={out}/{name}_%j.log",
        f"--gres=gpu:{r['gpus']}", f"--cpus-per-task={r['cpus']}",
        f"--mem={r['mem']}", f"--time={r['time']}", f"{REPO}/job.sh",
        "env", "VISUAL_PIXELS=602112", "python", "-m", "src.evaluate",
        "--backbone", "qwen-8b", "--benchmark", "cvqa", "--results", str(out / name),
    ]
    if checkpoint is None:
        return cmd + ["--approach", "direct"]
    return cmd + ["--approach", "mapping", "--encoder", "mt5-xl", "--checkpoint", str(checkpoint)]


def collect(out):
    rows = json.loads((out / "checkpoints.json").read_text())
    panels = {}
    scores = {}
    for name in rows:
        scores[name] = []
        for lang in LANGS:
            path = out / name / f"{lang}.jsonl"
            if not path.is_file():
                raise SystemExit(f"Waiting for {path}")
            records = [json.loads(line) for line in path.read_text().splitlines()]
            panel = [(r.get("id"), r["image"], r["question"], r["choices"], r["answer_index"])
                     for r in records]
            if not panel or panel != panels.setdefault(lang, panel):
                raise SystemExit(f"Empty or mismatched panel: {path}")
            scores[name].append(100 * mean(r["correct"] for r in records))
    print("\t".join(["row", *LANGS, "macro"]))
    for name, values in scores.items():
        print(name, *(f"{v:.2f}" for v in [*values, mean(values)]), sep="\t")
    delta = [f - q for f, q in zip(scores["full"], scores["direct"])]
    print("full-direct (pp)", *(f"{v:+.2f}" for v in [*delta, mean(delta)]), sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--full", type=Path, help="Full CG50 stage 3 mapping.pt")
    parser.add_argument("--no-stage3", type=Path, help="Stage 2 mapping.pt used for the MCQ row")
    parser.add_argument("--control", type=Path, help="Translated-only stage 3 mapping.pt")
    parser.add_argument("--all-ablations", action="store_true", help="Include stages 23 and 13")
    parser.add_argument("--dry-run", action="store_true", help="Print paths and commands without submitting")
    parser.add_argument("--collect", type=Path, help="Print per-language accuracy for a completed output folder")
    args = parser.parse_args()
    if args.collect:
        return collect(args.collect)
    if not os.environ.get("SCRATCH"):
        parser.error("Set SCRATCH to the directory containing M2-ALIGN")
    root = Path(os.environ["SCRATCH"]).resolve() / "M2-ALIGN"
    rows = {name: p.resolve() if p else None for name, p in checkpoints(root, args).items()}
    out = root / "cvqa-likelihood-preview"
    if not args.dry_run:
        files = [p for p in rows.values() if p]
        files += [root / "data" / "eval" / "cvqa" / f"{lang}.jsonl" for lang in LANGS]
        missing = [str(p) for p in files if not p.is_file() or not p.stat().st_size or not os.access(p, os.R_OK)]
        if missing:
            parser.error("Missing, empty or unreadable files:\n" + "\n".join(missing))
        out = Path(tempfile.mkdtemp(prefix="cvqa-likelihood-", dir=root))
        (out / "checkpoints.json").write_text(json.dumps(rows, default=str, indent=2))
        print(f"Results: {out}", flush=True)
    for name, checkpoint in rows.items():
        cmd = command(name, checkpoint, out)
        if args.dry_run:
            print(shlex.join(cmd))
        else:
            job = subprocess.check_output(cmd, text=True).strip()
            print(name, job, flush=True)
            with (out / "jobs.tsv").open("a") as log:
                print(name, job, sep="\t", file=log)


if __name__ == "__main__":
    main()

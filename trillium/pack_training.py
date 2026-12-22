"""Export the remaining three-seed training inputs on Rorqual. No model downloads."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from src.cultural import DONORS

CVQA = dict(bn=286, ga=326, id=412, jv=297, ko=290, mn=312, pt=284, ru=200, si=225, zh=311)
SEEDS = (42, 13, 7)
LANGS = "bn ru de zh pt id ko jv mn si ga".split()


def run_name(seed):
    return f"mapping_qwen-8b_mt5-xl_stages123_seed{seed}_cg50_no_replay"


def completed(run):
    jobs = dict(line.split() for line in (run / "jobs.tsv").read_text().splitlines() if line.strip())
    ids = [jobs[f"stage{s}"] for s in (1, 2, 3)]
    records = subprocess.check_output(["sacct", "-X", "-nP", "-j", ",".join(ids),
                                       "--format=JobID,State,ExitCode"], text=True)
    states = {line.split("|")[0]: line.split("|")[1:3] for line in records.splitlines()}
    print(run.name, states, flush=True)
    if any(i not in states for i in ids):
        raise RuntimeError(f"Incomplete Slurm accounting for {ids}")
    for stage in (3, 2, 1):
        if states[ids[stage-1]] == ["COMPLETED", "0:0"]:
            return stage, ids[stage-1]
    return 0, None


def write_rows(root, path, archive, images, stage, expected_cultural, expected_rows=None):
    count = cultural = 0
    with path.open() as src, tempfile.TemporaryFile() as tmp:
        for line in src:
            if not line.strip():
                continue
            if stage == 1:
                tmp.write(line.encode())
            else:
                row = json.loads(line)
                image = root / row["image"]
                if image not in images:
                    images[image] = f"data/training_images/{len(images)//1000}/{len(images)}{image.suffix}"
                row["image"] = images[image]
                tmp.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                cultural += row.get("source_dataset") == "culturalground_refined_oe"
            count += 1
        if not count or (expected_rows and count != expected_rows) or (stage == 3 and (count != 30000 or cultural != expected_cultural)):
            raise ValueError(f"{path}: {count} rows, {cultural} cultural")
        info = tarfile.TarInfo(str(path.relative_to(root)))
        info.size = tmp.tell()
        tmp.seek(0)
        archive.addfile(info, tmp)
    print(path, count, flush=True)


def main():
    root = Path(os.environ["SCRATCH"]) / "M2-ALIGN"
    out = root.parent / "m2-train.tar"
    if out.exists():
        raise SystemExit(f"Already exported: {out}")
    if "--submit" in sys.argv:
        states = {seed: completed(root / "runs" / run_name(seed)) for seed in SEEDS}
        subprocess.run(["sbatch", "--output=" + str(root.parent / "m2-pack-%j.log"),
                        "trillium/pack.sh", json.dumps(states, separators=(",", ":"))], check=True)
        return
    states = {int(k): v for k, v in json.loads(sys.argv[1]).items()}
    first = min(stage for stage, _ in states.values()) + 1
    images = {}
    tmp = out.with_suffix(".tar.partial")
    with tarfile.open(tmp, "x", dereference=True) as archive:
        for seed, (stage, _) in states.items():
            if stage:
                name = f"runs/{run_name(seed)}/stage{stage}/mapping.pt"
                path = root / name
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(path)
                archive.add(path, name, recursive=False)
        for stage in range(first, 4):
            for lang in LANGS + (["en"] if stage == 3 else []):
                mixed = stage == 3 and lang in DONORS
                folder = "stage3_cg50" if mixed else f"stage{stage}"
                path = root / "data" / folder / f"{lang}.jsonl"
                write_rows(root, path, archive, images, stage, 15000 if mixed else 0)
        cache = root / "data/eval_translated/cvqa"
        if all((cache / f"{lang}.jsonl").is_file() for lang in CVQA):
            for lang, n in CVQA.items():
                write_rows(root, cache / f"{lang}.jsonl", archive, images, 0, 0, n)
        else:
            print("Skipping optional translate-then-test cache: incomplete", flush=True)
        for i, (path, name) in enumerate(images.items()):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
            archive.add(path, name, recursive=False)
            if i % 10000 == 0:
                print(i, "/", len(images), flush=True)
        manifest = json.dumps(states).encode()
        info = tarfile.TarInfo("training.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    tmp.rename(out)
    print("Ready for Globus:", out, out.stat().st_size, flush=True)


if __name__ == "__main__":
    main()

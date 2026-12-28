"""Check that the packages, models, rows and images are all in place. Needs no GPU."""
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from download_models import CACHE, MODELS

ROOT = Path(os.environ["SCRATCH"]) / "M2-ALIGN"
EXPECTED_ROWS = {
    "stage2": 122_177, "stage3": 360_000, "stage3_cg50": 180_000,
    "eval/xgqa": 100_624, "eval/cvqa": 2_943, "eval_translated/xgqa": 88_046,
}


def package_problems() -> list[str]:
    problems = []
    for line in (Path(__file__).parent / "requirements.txt").read_text().split():
        name, wanted = line.split("==")
        installed = version(name).split("+")[0]
        if installed != wanted:
            problems.append(f"{name} is {installed}, expected {wanted}")
    return problems


def model_problems() -> list[str]:
    return [
        f"model {name} is missing: run otu/download_models.py"
        for name, commit in MODELS.items()
        if not (CACHE / f"models--{name.replace('/', '--')}" / "snapshots" / commit / "config.json").exists()
    ]


def data_problems() -> list[str]:
    problems, images = [], set()
    for folder, expected in EXPECTED_ROWS.items():
        rows = 0
        for path in (ROOT / "data" / folder).glob("*.jsonl"):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    rows += 1
                    image = json.loads(line).get("image")
                    if image:
                        images.add(image)
        if rows != expected:
            problems.append(f"data/{folder} has {rows} rows, expected {expected}")
    missing = [image for image in images if not (ROOT / image).exists()]
    if missing:
        problems.append(f"{len(missing)} of {len(images)} images are missing, e.g. {missing[0]}")
    return problems


def main() -> None:
    problems = package_problems() + model_problems() + data_problems()
    if problems:
        sys.exit("NOT READY\n  " + "\n  ".join(problems))
    print("ALL GOOD")


if __name__ == "__main__":
    main()

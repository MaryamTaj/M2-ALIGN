"""Reuse native data, converting missing training files from the previous pooled layout."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.cultural import DONORS

ROOT = Path(os.environ["SCRATCH"]) / "M2-ALIGN"
OLD = Path(os.environ.get("DT", ROOT.parent / "datatransfer"))
LANGS = dict(bn="Bengali", ru="Russian", de="German", zh="Chinese", pt="Portuguese",
             id="Indonesian", ko="Korean", jv="Javanese", mn="Mongolian", si="Sinhalese", ga="Irish")


def sources(stage, lang):
    if stage == 1:
        return [OLD / "Stage1/data" / f"{LANGS[lang]}_to_English.jsonl"]
    if stage == 2:
        return [OLD / "Stage2/data" / lang / f"{kind}_pairs.jsonl" for kind in ("wit", "cc3m")]
    suffix = "_cg50" if lang in DONORS else ""
    return [OLD / "Stage3/data" / f"{lang}{suffix}.jsonl"]


@lru_cache(maxsize=100000)
def usable_caption(image):
    from PIL import Image

    try:
        with Image.open(image) as picture:
            width, height = picture.size
            if max(width, height) > 200 * min(width, height):
                return False
            picture.verify()
    except (OSError, ValueError, SyntaxError):
        return False
    return True


def convert(stage, lang, paths):
    for path in paths:
        with path.open() as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if stage == 1:
                    yield dict(task="translation", lang=lang, source=row["source"], target=row["target"])
                elif stage == 2:
                    folder = path.parent if path.name == "wit_pairs.jsonl" else path.parent.parent / "cc3m"
                    key = hashlib.sha1(row["image_url"].encode()).hexdigest()
                    image = folder / "image_cache" / f"{key}.jpg"
                    # The previous caption loader skipped missing, corrupt and extreme-aspect images.
                    if not usable_caption(image):
                        continue
                    yield dict(task="caption", lang=lang, image=str(image),
                               source=row["caption_text"], target=row["target_caption"])
                else:
                    stem = path.parent / "gqa/images" / str(row["vg_image_id"])
                    for ext in (".jpg", ".jpeg", ".png"):
                        image = Path(str(stem) + ext)
                        if image.is_file():
                            break
                    else:
                        raise SystemExit(f"Missing VQA image: {stem}")
                    yield dict(task="vqa", lang=lang, image=str(image), source=row["query"],
                               target=row["answer"], source_dataset=row.get("source_dataset", "gqa"))


def main():
    missing = []
    todo = []
    for stage in (1, 2, 3):
        for lang in list(LANGS) + (["en"] if stage == 3 else []):
            folder = "stage3_cg50" if stage == 3 and lang in DONORS else f"stage{stage}"
            dest = ROOT / "data" / folder / f"{lang}.jsonl"
            if dest.is_file() and dest.stat().st_size:
                continue
            paths = sources(stage, lang)
            missing.extend(str(p) for p in paths if not p.is_file() or not p.stat().st_size)
            todo.append((stage, lang, paths, dest))
    for bench, langs in (("xgqa", "bn de id ko pt ru zh"), ("cvqa", "bn ga id jv ko mn pt ru si zh")):
        for lang in langs.split():
            panel = ROOT / "data/eval" / bench / f"{lang}.jsonl"
            if not panel.is_file() or not panel.stat().st_size:
                missing.append(str(panel))
    if missing:
        raise SystemExit("Missing input files:\n" + "\n".join(missing))
    for stage, lang, paths, dest in todo:
        dest.parent.mkdir(parents=True, exist_ok=True)
        count = cultural = 0
        with NamedTemporaryFile("w", dir=dest.parent, delete=False) as tmp:
            try:
                for row in convert(stage, lang, paths):
                    tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
                    cultural += row.get("source_dataset") == "culturalground_refined_oe"
                if not count or (stage == 3 and (count != 30000 or cultural != (15000 if lang in DONORS else 0))):
                    raise SystemExit(f"Unexpected pool {lang}: {count} rows, {cultural} cultural")
                tmp.close()
                os.replace(tmp.name, dest)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        print(f"{dest}: {count} rows", flush=True)


if __name__ == "__main__":
    main()

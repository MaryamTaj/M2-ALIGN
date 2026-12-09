"""Build six fixed-budget CulturalGround mixtures for stage 3. Run from the repo root."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import tempfile
import random
import sys
import tarfile
from pathlib import Path

REPO = "neulab/CulturalGround"
OPEN_ENDED = "CulturalGround-Recipes/CulturalGround-Refined-OE/{country}_refined.jsonl"
IMAGES = "CultureGroundImages/{country}.tar.gz"
SOURCE_DATASET = "culturalground_refined_oe"

NLLB = {
    "bn": ("Bengali", "ben_Beng"),
    "en": ("English", "eng_Latn"),
    "id": ("Indonesian", "ind_Latn"),
    "ru": ("Russian", "rus_Cyrl"),
    "zh": ("Chinese", "zho_Hans"),
    "pt": ("Portuguese", "por_Latn"),
    "ko": ("Korean", "kor_Hang"),
    "de": ("German", "deu_Latn"),
}
# This project's zero-shot transfer targets; training on one ends its claim.
FORBIDDEN = ("jv", "mn", "ga", "si", "su")

# Filled in from --probe output. Each value is the list of row keys that may hold
# the field, tried in order, so the builder fails loudly naming the real keys
# rather than silently emitting empty questions.
# Confirmed against `--probe --country india` (717,590 rows): the questions are
# `reformulated_question` (natural phrasing) with `original_question` as the
# Wikidata-derived fallback; the short answer is `label`, the long ones being
# `reformulated_answer`/`original_answer`; and the image filename lives in
# `image` when it holds one -- a path like `india/Q1149_....jpg`. `media` is NOT a
# filename: it is the Commons page name ("Narendra_Modi"), with no directory and
# no extension, so a row whose `image` is the string "None" has no image we can
# resolve and is dropped rather than guessed at.
FIELDS = {
    "question": ["reformulated_question", "original_question", "question", "text"],
    "answer": ["label", "answer", "response"],
    "image": ["image", "image_path", "file_name"],
    "language": ["language", "lang"],
    "identifier": ["id", "qa_id", "uid"],
    # The answer belongs to an (entity, property, question type), not to a row,
    # which is what lets the English answer be joined onto a Bengali question.
    "property": ["property_id"],
    "question_type": ["question_type"],
}

# These rows spell a missing value as the string "None", so `row[key] not in
# (None, "")` is not enough and a bare str() would emit the word into a prompt.
MISSING = {"none", "null", "nan", ""}

# What the stage-3 trainer can actually open: `train_stage3_vqa.py:_load_image`
# appends exactly these, lowercase, to the row's `vg_image_id`. Wikimedia Commons
# also ships .tiff, .svg and .webp, and a row pointing at one of those trains for
# fifteen minutes and then dies in a DataLoader worker (job 22750351). A case
# variant like .JPG is the same bytes under a name the trainer will not try, so
# those are written with a lowercased extension rather than dropped.
LOADABLE = (".jpg", ".jpeg", ".png")


def opens(path: Path) -> bool:
    """Can the trainer actually decode this file?

    `train_stage3_vqa._load_image` does `Image.open(path).convert("RGB")`, so the
    bytes have to decode fully, not merely exist under a known extension.
    CulturalGround ships truncated images -- one of its JPEGs is exactly 5 MiB and
    stops mid-scan -- and a row pointing at one of those trains for three hours
    before dying in a DataLoader worker (job 22777617). `Image.open` alone would
    not catch it; the decode is what catches it.
    """
    from PIL import Image

    try:
        with Image.open(path) as image:
            image.load()
        return True
    except Exception:
        return False


def loadable_name(base: str) -> str | None:
    """`base` under a name the trainer will find, or None if it cannot open it."""
    suffix = Path(base).suffix
    if suffix.lower() not in LOADABLE:
        return None
    return Path(base).stem + suffix.lower()


def fail(message: str):
    raise SystemExit(f"build_culturalground: {message}")


def donor_tag(lang: str) -> tuple[str, str]:
    if any(lang.startswith(t) for t in FORBIDDEN):
        fail(f"{lang} is a zero-shot transfer target: training on it ends the zero-shot "
             "claim for that language. Use a donor language instead")
    if lang not in NLLB:
        fail(f"no NLLB tag recorded for {lang}; add it to NLLB first")
    return NLLB[lang]


def pick(row: dict, field: str):
    """The first candidate key this row actually carries."""
    for key in FIELDS[field]:
        if key in row and row[key] is not None and str(row[key]).strip().lower() not in MISSING:
            return row[key]
    return None


def stable_id(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def download(path_template: str, country: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, path_template.format(country=country), repo_type="dataset"))


def probe(country: str, lang: str = "bn") -> None:
    rows = list(read_jsonl(download(OPEN_ENDED, country)))
    print(f"{country}: {len(rows)} rows")
    print(f"keys: {sorted(rows[0])}")
    for field in FIELDS:
        found = [k for k in FIELDS[field] if k in rows[0]]
        print(f"  {field:11s} -> {found or 'NONE OF ' + str(FIELDS[field])}")
    langs = collections.Counter(str(pick(r, "language")) for r in rows)
    print(f"languages: {langs.most_common(10)}")

    # What the build actually depends on, counted before anyone spends an hour
    # on it: a question, a resolvable English answer and an image filename.
    wanted = {lang.lower(), NLLB[lang][0].lower()} if lang in NLLB else {lang.lower()}
    mine = [r for r in rows
            if any(str(pick(r, "language") or "").lower().startswith(w) for w in wanted)]
    answers = english_answers(rows)
    usable = sum(1 for r in mine if pick(r, "question") and pick(r, "image")
                 and answers.get(answer_key(r)))
    print(f"{lang}: {len(mine)} rows, {usable} with question + image + English answer "
          f"({len(answers)} English answers joinable)")
    no_image = sum(1 for r in mine if not pick(r, "image"))
    print(f"  {no_image} of {len(mine)} carry no resolvable image path "
          f"(`media` is a Commons page name, not a filename)")
    for field in ("question", "answer", "image"):
        sample = [str(pick(r, field)) for r in mine[:200] if pick(r, field)][:2]
        print(f"  {field:9s} sample: {sample}")
    print("first row of this language (truncated):")
    if mine:
        print(json.dumps({k: str(v)[:120] for k, v in mine[0].items()},
                         ensure_ascii=False, indent=1))


def select(rows, lang: str, sample: int, per_image: int, seed: int):
    """Deterministic prefix of a seeded shuffle, capped per image.

    The prefix is stable under a larger --sample so raising it keeps every row
    already built. The cap matters because these rows are generated per cultural
    entity, so one entity can carry many questions.
    """
    # CulturalGround's `language` may hold the code or the name, so accept both
    # rather than spending a round trip on the cluster to find out which.
    wanted = {lang.lower(), NLLB[lang][0].lower()}
    kept = [r for r in rows
            if any(str(pick(r, "language") or "").lower().startswith(w) for w in wanted)]
    if not kept:
        seen = collections.Counter(str(pick(r, "language")) for r in rows)
        fail(f"no rows matching {sorted(wanted)}; this file carries {seen.most_common(6)}")
    kept.sort(key=lambda r: str(pick(r, "identifier")))
    random.Random(seed).shuffle(kept)
    taken, per_entity = [], collections.Counter()
    for row in kept:
        image = str(pick(row, "image"))
        if per_entity[image] >= per_image:
            continue
        per_entity[image] += 1
        taken.append(row)
        if len(taken) >= sample:
            break
    return taken


def extract_images(country: str, wanted: set[str], images_dir: Path) -> set[str]:
    """Extract only the wanted members, reading each with extractfile().

    Never extractall(): an archive member can carry an absolute path or `..` and
    write outside the destination. The names are also flattened to `cg_<basename>`
    so they cannot collide with GQA's numeric ids in the shared images directory.
    """
    archive = download(IMAGES, country)
    written = set()
    corrupt = set()
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():
                continue
            base = Path(member.name).name
            if base not in wanted:
                continue
            name = loadable_name(base)
            if name is None:
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            target = images_dir / f"cg_{name}"
            if not target.exists():
                target.write_bytes(handle.read())
            if not opens(target):
                # Leaving it behind would be a landmine for the next build: the
                # cg_ namespace is ours, so the broken file goes.
                target.unlink(missing_ok=True)
                corrupt.add(base)
                continue
            written.add(base)
    if corrupt:
        print(f"{len(corrupt)} extracted images do not decode and were deleted; "
              "their rows are dropped", file=sys.stderr)
    return written


def answer_key(row) -> tuple:
    """What an answer is about: the entity, the property, the question type.

    Joining on the entity alone would mix a property answer ("its capital") with
    an entity answer ("Narendra Modi") whenever one entity carries both.
    """
    return (str(pick(row, "identifier")), str(pick(row, "property")),
            str(pick(row, "question_type")))


def english_answers(rows) -> dict:
    """(entity, property, type) -> English answer, when it is unambiguous.

    CulturalGround's `label` is in the row's own language, but our stage-3 rows
    are native question with **English** answer — that is the format CVQA is
    scored in and the one the translated-GQA rows use. Taking the Bengali label
    would change the output language as well as the knowledge, and the language
    change would dominate. India ships 100,191 English rows against 48,562
    Bengali ones, and the entity id is shared, so the English answer is a join
    rather than a translation.
    """
    by_key: dict = {}
    for row in rows:
        if str(pick(row, "language") or "").lower()[:2] != "en":
            continue
        answer = str(pick(row, "answer") or "").strip()
        if not answer:
            continue
        by_key.setdefault(answer_key(row), set()).add(answer)
    return {k: v.pop() for k, v in by_key.items() if len(v) == 1}


def build_rows(selected, lang: str, country: str, images_dir: Path,
               answers: dict | None = None) -> list[dict]:
    donor_tag(lang)
    wanted = {Path(str(pick(r, "image") or "")).name for r in selected}
    unreadable = {b for b in wanted if loadable_name(b) is None}
    if unreadable:
        print(f"{len(unreadable)} of {len(wanted)} images are in a format the trainer "
              f"cannot open ({sorted({Path(b).suffix.lower() for b in unreadable})}); "
              "their rows are dropped", file=sys.stderr)
    have = extract_images(country, wanted - unreadable, images_dir)
    missing = len(wanted - unreadable - have)
    if missing:
        print(f"{missing} of {len(wanted) - len(unreadable)} images were not in the archive",
              file=sys.stderr)
    out = []
    unresolved = 0
    for row in selected:
        question = str(pick(row, "question") or "").strip()
        if answers is None:
            answer = str(pick(row, "answer") or "").strip()
        else:
            answer = answers.get(answer_key(row), "")
            if not answer:
                unresolved += 1
        base = Path(str(pick(row, "image") or "")).name
        if not question or not answer or base not in have:
            continue
        out.append({
            "id": stable_id(SOURCE_DATASET, country, lang, pick(row, "identifier"),
                            pick(row, "property"), pick(row, "question_type")),
            "image": f"data/images/culturalground/{country}/cg_{loadable_name(base)}",
            "task": "vqa",
            "lang": lang,
            "source": question,
            "target": answer,
            "source_dataset": SOURCE_DATASET,
        })
    if unresolved:
        print(f"{unresolved} of {len(selected)} rows had no unambiguous English answer",
              file=sys.stderr)
    return out


def mix(cultural: list[dict], gqa_path: Path, fraction: float, seed: int) -> list[dict]:
    """Replace `fraction` of the GQA rows, holding the total row count fixed."""
    gqa = list(read_jsonl(gqa_path))
    total = len(gqa)
    want = round(fraction * total)
    if want > len(cultural):
        fail(f"need {want} cultural rows for fraction {fraction} of {total}, built "
             f"{len(cultural)}: raise --sample or add another --country")
    rng = random.Random(seed)
    keep = sorted(gqa, key=lambda r: r.get("id", ""))
    rng.shuffle(keep)
    mixed = keep[: total - want] + cultural[:want]
    rng.shuffle(mixed)
    return mixed


def main() -> None:
    from src.cultural import DONORS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=DONORS, help="Build a single donor instead of all six.")
    args = parser.parse_args()
    root = Path(os.environ.get("SCRATCH", ".")) / "M2-ALIGN"
    out_dir = root / "data/stage3_cg50"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang in ([args.lang] if args.lang else DONORS):
        country = DONORS[lang]
        images_dir = root / "data/images/culturalground" / country
        images_dir.mkdir(parents=True, exist_ok=True)
        base = root / "data/stage3" / f"{lang}.jsonl"
        baseline = list(read_jsonl(base))
        if len(baseline) != 30000 or any(r.get("lang") != lang or r.get("task") != "vqa" for r in baseline):
            fail(f"{base}: expected 30,000 VQA rows in {lang}")
        raw = list(read_jsonl(download(OPEN_ENDED, country)))
        selected = select(raw, lang, sample=20000, per_image=4, seed=13)
        cultural = build_rows(selected, lang, country, images_dir, english_answers(raw))
        mixed = mix(cultural, base, 0.5, 13)
        path = out_dir / f"{lang}.jsonl"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=out_dir, delete=False) as tmp:
            for row in mixed:
                tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp.name, path)
        print(f"{lang}: wrote {len(mixed)} rows to {path}")


if __name__ == "__main__":
    main()

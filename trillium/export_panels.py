"""Stream a portable evaluation dataset to stdout on the source cluster."""
import io
import json
import os
from pathlib import Path
import sys
import tarfile

PANELS = {
    "xgqa": dict.fromkeys("bn de id ko pt ru zh".split(), 12578),
    "cvqa": dict(bn=286, ga=326, id=412, jv=297, ko=290, mn=312, pt=284, ru=200, si=225, zh=311),
}


def export(root, stream, panels=PANELS):
    images = {}
    with tarfile.open(fileobj=stream, mode="w|", dereference=True) as archive:
        for task, languages in panels.items():
            for lang, count in languages.items():
                name = f"data/eval/{task}/{lang}.jsonl"
                buf = io.BytesIO()
                with (root / name).open() as source:
                    n = 0
                    for line in source:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        image = root / row["image"]
                        if image not in images:
                            if not image.is_file() or not image.stat().st_size:
                                raise SystemExit(f"Missing image: {image}")
                            images[image] = f"data/images/eval/{len(images)}{image.suffix}"
                        row["image"] = images[image]
                        buf.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                        n += 1
                if n != count:
                    raise SystemExit(f"{name}: expected {count}, got {n}")
                info = tarfile.TarInfo(name)
                info.size = buf.tell()
                buf.seek(0)
                archive.addfile(info, buf)
                print(name, n, file=sys.stderr)
        for image, name in images.items():
            archive.add(image, arcname=name, recursive=False)
    print(f"Exported {len(images)} images", file=sys.stderr)


if __name__ == "__main__":
    export(Path(os.environ["SCRATCH"]) / "M2-ALIGN", sys.stdout.buffer)

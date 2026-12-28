"""Download the two models, at the exact versions used for the other results."""
import os
from pathlib import Path

from huggingface_hub import snapshot_download

CACHE = Path(os.environ["SCRATCH"]) / "huggingface" / "hub"
MODELS = {
    "google/gemma-3-12b-it": "96b6f1eccf38110c56df3a15bffe176da04bfd80",
    "google/mt5-xl": "63fc6450d80515b48e026b69ef2fbbd426433e84",
}
UNUSED_FILES = ["*.h5", "*.msgpack", "*.ot", "onnx/*"]


def main() -> None:
    for name, version in MODELS.items():
        snapshot_download(name, revision=version, cache_dir=CACHE, ignore_patterns=UNUSED_FILES)
        # Jobs run offline and ask for "main". Point "main" at the exact version.
        main_ref = CACHE / f"models--{name.replace('/', '--')}" / "refs" / "main"
        main_ref.parent.mkdir(parents=True, exist_ok=True)
        main_ref.write_text(version)
        print(f"ready: {name}")


if __name__ == "__main__":
    main()

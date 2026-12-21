import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest

from trillium.export_panels import export

REPO = Path(__file__).resolve().parents[1]


class TrilliumTest(unittest.TestCase):
    def test_portable_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "data/eval/cvqa/bn.jsonl"
            path.parent.mkdir(parents=True)
            (root / "img.jpg").write_bytes(b"image")
            (root / "link.jpg").symlink_to(root / "img.jpg")
            path.write_text((json.dumps(dict(id="a", image=str(root / "link.jpg"))) + "\n") * 2)
            buf = io.BytesIO()
            export(root, buf, {"cvqa": {"bn": 2}})
            buf.seek(0)
            with tarfile.open(fileobj=buf) as archive:
                self.assertEqual(len(archive.getnames()), 2)
                row = json.loads(archive.extractfile("data/eval/cvqa/bn.jsonl").readline())
                self.assertEqual(archive.extractfile(row["image"]).read(), b"image")
                self.assertEqual(row["id"], "a")
            with self.assertRaises(SystemExit):
                export(root, io.BytesIO(), {"cvqa": {"bn": 3}})

    def test_dependency_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO / "trillium", root / "trillium")
            for data in ("xgqa", "cvqa"):
                panel = root / "M2-ALIGN/data/eval" / data / "bn.jsonl"
                panel.parent.mkdir(parents=True)
                panel.write_text("{}\n")
            fake = root / "sbatch"
            fake.write_text('#!/bin/bash\necho "$*" >> calls\necho $((100 + $(wc -l < calls)))\n')
            fake.chmod(0o755)
            subprocess.run(["bash", "trillium/submit.sh"], check=True, cwd=root,
                           env=dict(os.environ, VFA_JOB="79", PATH=tmp + ":" + os.environ["PATH"]),
                           capture_output=True)
            jobs = (root / "calls").read_text().splitlines()
            self.assertEqual(len(jobs), 12)
            for i, job in enumerate(jobs):
                self.assertIn("--gpus-per-node=1", job)
                self.assertNotIn("--kill-on-invalid-dep", job)
                self.assertNotIn("--mem", job)
                self.assertNotIn("--cpus-per-task", job)
                self.assertIn("src.evaluate --approach direct", job)
                self.assertIn("VISUAL_PIXELS=" + ("65536" if i % 4 < 2 else "602112"), job)
                if i % 2:
                    self.assertIn(f"--dependency=afterok:{100+i}", job)
                    self.assertNotIn("--max-examples", job)
                else:
                    self.assertIn("--max-examples 1", job)
                    if i >= 8:
                        self.assertIn("--dependency=afterok:79", job)

            partial = root / "results.partial"
            partial.mkdir()
            (partial / "jobs.tsv").write_text("test-pangea-7b-xgqa\t1610194\n")
            for _ in range(2):
                subprocess.run(["bash", "trillium/submit.sh", "--resume", partial.name, "pangea-7b"],
                               check=True, cwd=root, capture_output=True,
                               env=dict(os.environ, PATH=tmp + ":" + os.environ["PATH"]))
            added = (root / "calls").read_text().splitlines()[12:]
            self.assertEqual(len(added), 3)
            self.assertIn("--dependency=afterok:1610194", added[0])
            self.assertIn("--dependency=afterok:114", added[2])
            (partial / "jobs.tsv").write_text("test-pangea-7b-xgqa\t1610194\n")
            smoke = partial / "smoke/pangea-7b/xgqa"
            smoke.mkdir(parents=True)
            (smoke / "summary.json").write_text("{}")
            accounting = root / "sacct"
            accounting.write_text("#!/bin/bash\necho COMPLETED\n")
            accounting.chmod(0o755)
            subprocess.run(["bash", "trillium/submit.sh", "--resume", partial.name, "pangea-7b"],
                           check=True, cwd=root, capture_output=True,
                           env=dict(os.environ, PATH=tmp + ":" + os.environ["PATH"]))
            self.assertNotIn("--dependency", (root / "calls").read_text().splitlines()[15])

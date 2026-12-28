from importlib.util import find_spec
import io
import json
from pathlib import Path
import random
from types import SimpleNamespace
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from trillium import pack_training as pack
from trillium.train_seeds import plan


class MoveTest(unittest.TestCase):
    def test_plan(self):
        for seed, done in [(42, 1), (13, 2), (7, 0)]:
            jobs = list(plan(seed, done))
            self.assertEqual(len(jobs), 8 - done)
            self.assertEqual(jobs[0][1], 4 if not done else 1)
            for i, (_, _, _, cmd) in enumerate(jobs[-6:-3], 1):
                self.assertIn("--cg50", cmd)
                self.assertIn("--no-replay", cmd)
                self.assertIn(pack.run_name(seed), cmd[cmd.index("--load-from") + 1])
                self.assertEqual(cmd[-2:], ["--single-epoch", str(i)])
            self.assertEqual([x[0] for x in jobs[-3:]], ["xgqa", "cvqa_mcq", "cvqa"])
            self.assertIn("VISUAL_PIXELS=602112", jobs[-1][-1])

    def test_archive_and_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "jobs.tsv").write_text("stage1 1\nstage2 2\nstage3 3\n")
            with patch("subprocess.check_output", return_value="1|COMPLETED|0:0\n2|RUNNING|0:0\n3|PENDING|0:0\n"):
                self.assertEqual(pack.completed(root), (1, "1"))
            src = root / "data/stage2/id.jsonl"
            src.parent.mkdir(parents=True)
            src.write_text(json.dumps(dict(image="/scratch/old/abc.jpg", target="hola"))+"\n")
            buf = io.BytesIO()
            images = {}
            with tarfile.open(fileobj=buf, mode="w") as archive:
                pack.write_rows(root, src, archive, images, 2, 0)
            buf.seek(0)
            with tarfile.open(fileobj=buf) as archive:
                row = json.loads(archive.extractfile("data/stage2/id.jsonl").read())
                self.assertEqual(row["image"], images[Path("/scratch/old/abc.jpg")])
                self.assertFalse(Path(row["image"]).is_absolute())

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs training dependencies")
    def test_resume(self):
        import torch
        from src.train import store_epoch, restore_epoch
        with tempfile.TemporaryDirectory() as tmp:
            path = tmp + "/resume"
            model = SimpleNamespace(mapping=torch.nn.Linear(3, 1))
            opt = torch.optim.AdamW(model.mapping.parameters())
            def update():
                opt.zero_grad()
                (model.mapping(torch.rand(4, 3)) * random.random()).sum().backward()
                opt.step()
                return model.mapping.weight.detach().clone()
            update()
            store_epoch(path, model, opt, 42, 1, 10, 1.5)
            expected = update()
            model.mapping = torch.nn.Linear(3, 1)
            opt = torch.optim.AdamW(model.mapping.parameters())
            with self.assertRaises(ValueError):
                restore_epoch(path, model, opt, 7, 1)
            self.assertEqual(restore_epoch(path, model, opt, 42, 1), (10, 1.5))
            self.assertTrue(torch.equal(expected, update()))

    def test_three_chains_and_duplicate_prevention(self):
        from trillium import train_seeds as ts
        import contextlib
        with tempfile.TemporaryDirectory() as tmp, patch.object(ts, "ROOT", Path(tmp)), \
                patch.object(ts.launch, "RUNS_DIR", tmp), patch("sys.argv", ["train_seeds"]), \
                patch("subprocess.check_output", side_effect=map(str, range(100, 123))) as sbatch, \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "training.json").write_text(json.dumps({42: [1, "1"], 13: [1, "2"], 7: [0, None]}))
            for seed in (42, 13):
                ck = root / "runs" / pack.run_name(seed) / "stage1/mapping.pt"
                ck.parent.mkdir(parents=True)
                ck.write_bytes(b"test")
            for directory in ["eval", "eval_translated"]:
                panel = root / "data" / directory / "cvqa"
                panel.mkdir(parents=True)
                row = json.dumps(dict(question="test", question_native="test")) + "\n"
                for lang, n in pack.CVQA.items():
                    (panel / f"{lang}.jsonl").write_text(row * n)
            ts.main()
            ts.main()
            self.assertEqual(sbatch.call_count, 23)
            jobs = [item.args[0] for item in sbatch.call_args_list]
            self.assertIn("--gpus-per-node=4", jobs[14])
            for j in jobs[4:7]:
                self.assertIn("--dependency=afterok:103", j)
            self.assertIn("translate-then-test", jobs[-1])

    def test_offline_cache_matches_download(self):
        import ast
        from fnmatch import fnmatch

        def exclusions(script):
            text = (Path(pack.__file__).parent / script).read_text()
            code = text.split("python - <<'PY'\n")[1].split("\nPY\n")[0]
            return next(ast.literal_eval(node.value) for node in ast.walk(ast.parse(code))
                        if isinstance(node, ast.keyword) and node.arg == "ignore_patterns")

        patterns = exclusions("start_training.sh")
        self.assertEqual(patterns, exclusions("cache_training.sh"))
        for item in ("flax_model.msgpack", "tf_model.h5"):
            self.assertTrue(any(fnmatch(item, p) for p in patterns))
        for item in ("pytorch_model.bin", "model.safetensors", "model-00001-of-00005.safetensors",
                     "config.json", "spiece.model"):
            self.assertFalse(any(fnmatch(item, p) for p in patterns))

    def test_retry_failed_stage2_only(self):
        from trillium import train_seeds as ts
        import contextlib
        import os
        with tempfile.TemporaryDirectory() as tmp, patch.object(ts, "ROOT", Path(tmp)), \
                patch.object(ts.launch, "RUNS_DIR", tmp), patch.dict(os.environ, USER="test"), \
                patch("sys.argv", ["train_seeds", "--retry-s2", "42:101", "13:201"]), \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "training.json").write_text(json.dumps({42: [1, "1"], 13: [1, "2"], 7: [0, None]}))
            for seed, job in [(42, 101), (13, 201)]:
                folder = root / "runs" / pack.run_name(seed)
                (folder / "stage1").mkdir(parents=True)
                (folder / "stage1/mapping.pt").write_bytes(b"test")
                (folder / "trillium.tsv").write_text(f"s2 {job}\ns3e1 {job+1}\n")
            with patch("subprocess.check_output", side_effect=["FAILED", "102\n"]):
                with self.assertRaises(SystemExit):
                    ts.main()
            results = ["FAILED", "300\n", *map(str, range(401, 408)),
                       "FAILED", "300\n", *map(str, range(501, 508))]
            with patch("subprocess.check_output", side_effect=results) as commands:
                ts.main()
                ts.main()
            jobs = [c.args[0] for c in commands.call_args_list if c.args[0][0] == "sbatch"]
            self.assertEqual(len(jobs), 14)
            self.assertIn("--dependency=afterok:401", jobs[1])
            self.assertIn("--dependency=afterok:501", jobs[8])
            self.assertEqual(len(list(root.glob("runs/*/trillium.failed-*.tsv"))), 2)

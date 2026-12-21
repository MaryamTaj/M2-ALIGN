import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import cvqa_likelihood as cvqa


class LikelihoodTest(unittest.TestCase):
    def test_submit_only_evaluations(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", SCRATCH=tmp), \
                patch("sys.argv", ["cvqa_likelihood", "--all-ablations"]), \
                patch("subprocess.check_output", return_value="123\n") as submit, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(tmp) / "M2-ALIGN"
            for lang in cvqa.LANGS:
                panel = root / "data" / "eval" / "cvqa" / f"{lang}.jsonl"
                panel.parent.mkdir(parents=True, exist_ok=True)
                panel.write_text("{}\n")
            for stages, suffix, stage in [("123", "_cg50", 2), ("123", "_cg50", 3),
                                          ("23", "_cg50", 3), ("13", "_cg50", 3), ("123", "", 3)]:
                run = f"mapping_qwen-8b_mt5-xl_stages{stages}_seed42{suffix}_no_replay"
                path = root / "runs" / run / f"stage{stage}" / "mapping.pt"
                path.parent.mkdir(parents=True)
                path.write_bytes(b"checkpoint")
            path.write_bytes(b"")
            with self.assertRaises(SystemExit):
                cvqa.main()
            submit.assert_not_called()
            path.write_bytes(b"checkpoint")
            cvqa.main()
            self.assertEqual(submit.call_count, 6)
            for call in submit.call_args_list:
                cmd = call.args[0]
                self.assertIn("src.evaluate", cmd)
                self.assertIn("VISUAL_PIXELS=602112", cmd)
                self.assertEqual(cmd[cmd.index("--benchmark") + 1], "cvqa")
            self.assertTrue(submit.call_args_list[2].args[0][-1].endswith("/stage2/mapping.pt"))

    def test_collect_macro_and_check_panels(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as output:
            out = Path(tmp)
            (out / "checkpoints.json").write_text('{"direct": null, "full": "mapping.pt"}')
            for name in ["direct", "full"]:
                (out / name).mkdir()
                for lang in cvqa.LANGS:
                    row = dict(question="Q", image="img", choices=["a", "b"], answer_index=0,
                               correct=name == "full" and lang == "zh")
                    path = out / name / f"{lang}.jsonl"
                    path.write_text((json.dumps(row) + "\n") * (2 if lang == "zh" else 1))
            cvqa.collect(out)
            self.assertTrue(output.getvalue().strip().endswith("+10.00"))
            path.write_text(json.dumps(dict(row, question="different")) + "\n")
            with self.assertRaisesRegex(SystemExit, "mismatched"):
                cvqa.collect(out)

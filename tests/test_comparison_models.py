"""Small CPU checks for the comparison models, without downloaded weights."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires evaluation dependencies")
class ComparisonModelsTest(unittest.TestCase):
    def test_pangea_counts_clip_cls_before_default_selection(self):
        import torch
        from src import backbones as b

        for name, expected in [("pangea-7b", 1), ("aya-vision-8b", 0)]:
            processor = SimpleNamespace(vision_feature_select_strategy=None, num_additional_image_tokens=0)
            model = torch.nn.Module()
            model.config = SimpleNamespace(image_token_id=7, vision_feature_select_strategy="default",
                                           vision_config=SimpleNamespace(patch_size=14))
            with patch.object(b.AutoProcessor, "from_pretrained", return_value=processor), \
                    patch.object(b.AutoModelForImageTextToText, "from_pretrained", return_value=model):
                b.EvalOnlyBackbone(b.BACKBONES[name][1])
            self.assertEqual(processor.num_additional_image_tokens, expected)
            if name == "pangea-7b":
                self.assertEqual(processor.patch_size, 14)
                self.assertEqual(processor.vision_feature_select_strategy, "default")

    def test_merge_skips_directories_and_preserves_merged_weights(self):
        import torch
        from safetensors.torch import save_file, load_file
        from src import build_vfa as vfa

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tensorboard").mkdir()
            (root / "config.json").write_text("{}")
            key = "model.layers.0.weight"
            save_file({key: torch.ones(4)}, root / "model.safetensors")
            args = SimpleNamespace(out=str(root / "out"), finetuned=tmp, density=1, alpha=1)
            with patch.object(vfa, "snapshot_download", return_value=tmp), \
                    patch.object(vfa, "TensorFolder") as folder, patch.object(torch.cuda, "is_available", return_value=False):
                folder.return_value.get.return_value = torch.zeros(4)
                vfa.build(args)
            out = Path(args.out)
            self.assertFalse((out / "tensorboard").exists())
            self.assertEqual((out / "config.json").read_text(), "{}")
            self.assertEqual(json.loads((out / "vfa_merge.json").read_text())["n_merged_tensors"], 1)
            self.assertTrue(torch.equal(load_file(out / "model.safetensors")[key], torch.ones(4)))

    def test_cvqa_english_changes_only_instruction(self):
        from src.evaluate import BENCHMARKS
        from unittest.mock import Mock

        row = dict(question="¿Qué ves?", choices=["dog", "cat"], answer_index=1)
        predictor = Mock()
        predictor.choice_scores.return_value = [-2.0, -0.5]
        original = BENCHMARKS["cvqa"].score(predictor, row)
        english = BENCHMARKS["cvqa_english"].score(predictor, row)
        self.assertEqual(original, english)
        self.assertTrue(english["correct"])
        for call, suffix in zip(predictor.choice_scores.call_args_list, ["", "\nAnswer in English."]):
            source, messages, choices = call.args
            self.assertEqual(source["question"], "¿Qué ves?")
            self.assertEqual(messages[-1]["content"], "Question: ¿Qué ves?" + suffix)
            self.assertEqual(choices, ["dog", "cat"])

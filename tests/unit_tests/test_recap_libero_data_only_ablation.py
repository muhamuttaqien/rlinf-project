"""CPU-only checks for the LIBERO-10 data-only SFT ablation."""

import ast
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "examples/offline_rl/config/experiments/libero10_task0"
MODEL = ROOT / "rlinf/models/embodiment/openpi_cfg/openpi_cfg_action_model.py"
WORKER = ROOT / "rlinf/workers/sft/fsdp_cfg_worker.py"
EVALUATOR = ROOT / "toolkits/recap_libero_sim7_eval.py"


class DataOnlySftAblationTests(unittest.TestCase):
    def test_configuration_matches_recap_except_ablation_controls(self):
        recap = yaml.safe_load((CFG / "cfg_rl_openpi.yaml").read_text())
        data_only = yaml.safe_load((CFG / "data_only_sft_openpi.yaml").read_text())

        self.assertEqual(data_only["runner"]["max_steps"], 3000)
        self.assertEqual(data_only["runner"]["save_interval"], 500)
        self.assertNotEqual(
            data_only["runner"]["logger"]["experiment_name"],
            recap["runner"]["logger"]["experiment_name"],
        )
        for key in ("train_data_paths", "balance_dataset_weights", "seed"):
            self.assertEqual(data_only["data"][key], recap["data"][key])
        self.assertEqual(data_only["actor"]["optim"], recap["actor"]["optim"])
        for key in ("micro_batch_size", "global_batch_size", "seed"):
            self.assertEqual(data_only["actor"][key], recap["actor"][key])
        self.assertEqual(
            data_only["actor"]["model"]["model_path"],
            recap["actor"]["model"]["model_path"],
        )
        ablation = data_only["actor"]["model"]["openpi"]
        self.assertIs(ablation["data_only_sft"], True)
        self.assertEqual(ablation["guidance_type"], "no_guide")
        self.assertIs(ablation["positive_only_conditional"], False)
        self.assertIsNone(data_only["data"]["advantage_tag"])

    def test_sft_forward_does_not_consult_advantages(self):
        source = MODEL.read_text()
        ast.parse(source)
        start = source.index("        if self.config.data_only_sft:\n")
        end = source.index('        if "advantage" in data:', start)
        body = source[start:end]
        self.assertIn("lang_tokens=lang_tokens", body)
        self.assertIn("self._compute_flow_losses(", body)
        self.assertNotIn('data["advantage"]', body)
        self.assertNotIn("positive_guidance_lang_tokens", body)
        self.assertNotIn("compute_cfg_routing_masks", body)

    def test_mixture_does_not_read_advantage_sidecar(self):
        source = WORKER.read_text()
        ast.parse(source)
        self.assertIn('data_only_sft = bool(openpi_cfg.get("data_only_sft", False))', source)
        self.assertIn("None if is_sft or data_only_sft", source)
        self.assertIn("force_positive=is_sft or data_only_sft", source)

    def test_eval_supports_no_cfg_for_finetuned_checkpoint(self):
        source = EVALUATOR.read_text()
        ast.parse(source)
        self.assertIn('"--checkpoint-guidance"', source)
        self.assertIn("cfg.actor.model.openpi.guidance_type = args.checkpoint_guidance", source)


if __name__ == "__main__":
    unittest.main()

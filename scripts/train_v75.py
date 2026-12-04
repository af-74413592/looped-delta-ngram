"""Historical Qwen3-8B V7.5 training helpers for reproducing archived runs.

This entry binds the existing trainer to fixed .99 bias-corrected EMA,
first-input-then-output successor features, and the slim V7.5 QA stream.
The underlying trainer still verifies all inputs, calibration, model and
resume identities. It performs no deployment or automatic run launch.
"""
from __future__ import annotations

import json
import sys

import train_v7_curriculum as training


WRITE_MODE = "fixed_bias_corrected_ema"
FEATURE_MODE = "first_input_then_output"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = training.parser_for_training()
    parser.prog = "train_v75.py"
    parser.description = __doc__
    parser.allow_abbrev = False
    parser.set_defaults(write_mode=WRITE_MODE, fixed_ema_alpha=.99,
                        next_token_feature=FEATURE_MODE)
    actions = {action.dest: action for action in parser._actions}
    actions["write_mode"].choices = (WRITE_MODE,)
    actions["write_mode"].help = "V7.5 fixed bias-corrected EMA (default)"
    actions["next_token_feature"].choices = (FEATURE_MODE,)
    actions["next_token_feature"].help = "V7.5 target-only successor feature (default)"
    actions["fixed_ema_alpha"].help = "V7.5 EMA decay; must be 0.99 (default)"
    actions["inputs_manifest"].help = "verified slim V7.5 QA manifest"
    actions["joint_inputs_manifest"].required = True
    actions["joint_inputs_manifest_sha256"].required = True
    actions["joint_inputs_manifest"].help = "frozen joint stream: four QA updates per raw update"
    args = parser.parse_args(argv)
    if (args.write_mode != WRITE_MODE or args.fixed_ema_alpha != .99
            or args.next_token_feature != FEATURE_MODE or args.seed != 17):
        parser.error("V7.5 requires seed17, fixed_bias_corrected_ema alpha=.99 "
                     "and first_input_then_output")
    if not args.joint_inputs_manifest or not args.joint_inputs_manifest_sha256:
        parser.error("V7.5 requires a frozen joint QA/raw manifest and its SHA256")
    try:
        if training.file_sha(args.inputs_manifest) != args.inputs_manifest_sha256:
            raise ValueError("V7.5 inputs manifest SHA256 differs")
        binding = json.loads(args.inputs_manifest.read_text(encoding="utf-8"))
        if (not isinstance(binding, dict)
                or binding.get("schema") != "v75_frozen_slim_inputs_v1"
                or not isinstance(binding.get("settings"), dict)
                or binding["settings"].get("long_fraction") != 0.):
            raise ValueError("V7.5 requires its slim input manifest with long_fraction=0")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    # Forward the original CLI exactly, with the verified recipe defaults made
    # explicit. The original trainer performs all remaining checks and records
    # these values in config.json and the checkpoint's method contract.
    return training.main(argv + [
        "--write-mode", WRITE_MODE, "--fixed-ema-alpha", ".99",
        "--next-token-feature", FEATURE_MODE,
    ])


if __name__ == "__main__":
    raise SystemExit("Two-slot V7.5 training is retired. Use train_v8_clean.py for a new 8B run.")

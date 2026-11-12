"""Freeze a reproducible slim V7.5 QA stream without loading model weights."""
import argparse
import json
from pathlib import Path

from v75_curriculum_inputs import prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "curriculum", "schedule", "validation-plan", "inputs-manifest", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--inputs-manifest-sha256", required=True)
    parser.add_argument("--extra-component", dest="extra_components", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--long-fraction", type=float, default=0.)
    parser.add_argument("--mix-window", type=int, default=128)
    receipt = prepare(**vars(parser.parse_args(argv)))
    print(json.dumps({"status": receipt["status"], "trainer_inputs": receipt["trainer_inputs"],
        "updates": receipt["slimming"]["updates"],
        "question_exposures": receipt["slimming"]["question_exposures"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

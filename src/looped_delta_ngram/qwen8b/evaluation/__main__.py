"""Run the frozen 8B evaluation pipeline one step at a time."""
import argparse
from importlib import import_module

COMMANDS = {
    "prepare": ("prepare_inputs", "Build the seven-task source and question manifest"),
    "chain": ("chain", "Write seven worlds and measure held-out and seen accuracy"),
    "addresses": ("address_and_timing", "Simulate addresses and run CPU timing checks"),
    "audit-probes": ("probe_data", "Check MATH and HumanEval records and grading keys"),
    "run": ("runner", "Measure drift, generate math/code answers or run native R LoCoMo"),
    "validate-wasi": ("validate_wasi", "Check the HumanEval guest on reference solutions and controls"),
    "grade": ("grade", "Score paired math and code endpoints on CPU"),
    "locomo-grade": ("locomo", "Verify and score native R LoCoMo records on CPU"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qwen8b-eval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        commands.add_parser(name, help=help_text, add_help=False)
    args, rest = parser.parse_known_args(argv)
    # A CPU grading process need not import model or training dependencies.
    module = import_module("." + COMMANDS[args.command][0], __package__)
    return module.main(rest)


if __name__ == "__main__":
    main()

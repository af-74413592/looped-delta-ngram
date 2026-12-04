"""Reject generation labels and obsolete mechanisms in the published tree."""
from pathlib import Path
import re


def audit(root):
    label = re.compile(r"(?i)(?<![a-z0-9])v\d+(?:[._]\d+)*(?:_clean)?")
    forbidden = ("Function"+"Type", "__"+"globals__", "b_"+"null")
    errors = []
    for path in root.rglob("*"):
        if any(part in (".git", "__pycache__", ".pytest_cache", ".venv", "artifacts") for part in path.parts):
            continue
        relative = path.relative_to(root)
        if label.search(str(relative)):
            errors.append(f"{relative}: historical name")
        if not path.is_file() or path.suffix not in (".py", ".md", ".json", ".toml", ".yaml", ".yml"):
            continue
        for number, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
            if "compat" not in relative.parts and label.search(line):
                errors.append(f"{relative}:{number}: historical label")
            if any(word in line for word in forbidden):
                errors.append(f"{relative}:{number}: obsolete mechanism")
    if errors:
        raise ValueError("\n".join(errors))
    return True


if __name__ == "__main__":
    audit(Path(__file__).resolve().parents[1])
    print("clean tree audit passed")

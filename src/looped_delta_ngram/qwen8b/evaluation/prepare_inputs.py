"""Compatibility imports for the original 8B evaluation namespace."""
from ...evaluation.prepare_inputs import (
    ANSWER_CUE, PROBES_PER_TASK, SCHEMA, SEEN_PROTOCOL, SEEN_SELECTION, TASKS, TRAIN_PER_TASK,
    _lemma, _seen_order, _validate_content, build, canonical, file_sha256, load_inputs, main, question_text,
    read_jsonl,
)

if __name__ == "__main__":
    main()

# Frozen regression reference

`legacy_reference_20261026.tar.gz` contains the unmodified pre-package Python sources and their SHA-256 manifest. It is a test fixture, outside the installed package, with no model weights, datasets, or checkpoints. The archive digest is stored in the adjacent `.sha256` file.

Pytest checks the archive digest and expands it into ignored `tmp/legacy_reference/` when needed. CPU parity tests import or extract this reference separately from the package. The GPU regression harness runs the old and new implementations in separate deterministic processes.

`mixed_baseline_scoring_160_v1.json` contains the 160 already-generated replies from the historical mixed baseline, their answer-contract metadata, and the original final-correctness flags. Dataset, prediction-file, and historical-scorer hashes identify the source. The fixture contains no model weights or fresh generations. The canonical baseline scorer must retain all 160 correctness decisions (37 correct); separate tests specify the intentional Unicode-whitespace and missing-prefix alignment with memory scoring.

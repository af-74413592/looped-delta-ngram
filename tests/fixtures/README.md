# Frozen regression reference

`legacy_reference_20261026.tar.gz` contains the unmodified pre-package Python sources and their SHA-256 manifest. It is a test fixture, outside the installed package, with no model weights, datasets, or checkpoints. The archive digest is stored in the adjacent `.sha256` file.

Pytest checks the archive digest and expands it into ignored `tmp/legacy_reference/` when needed. CPU parity tests import or extract this reference separately from the package. The GPU regression harness runs the old and new implementations in separate deterministic processes.

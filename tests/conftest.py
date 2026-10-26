"""Materialize the hashed, test-only legacy fixture for parity comparisons."""
import hashlib
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT/'tests/fixtures/legacy_reference_20261026.tar.gz'
REFERENCE = ROOT/'tmp/legacy_reference'
expected = ARCHIVE.with_suffix('.sha256').read_text(encoding='ascii').strip()
if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != expected:
    raise RuntimeError('legacy parity fixture archive hash mismatch')
if not (REFERENCE/'manifest.json').exists():
    REFERENCE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE) as archive:
        for member in archive.getmembers():
            target = (REFERENCE/member.name).resolve()
            if not member.isfile() or not target.is_relative_to(REFERENCE.resolve()):
                raise RuntimeError('unsafe legacy fixture member')
            content = archive.extractfile(member)
            target.write_bytes(content.read())

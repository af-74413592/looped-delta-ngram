"""Preserve the exact source hashes recorded by completed P1 runs."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--runs', nargs='+', required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    for name in args.runs:
        run = (root/'runs'/name).resolve()
        if not run.is_relative_to(root/'runs'):
            raise ValueError('run must be under the new experiment runs directory')
        config = json.loads((run/'config.json').read_text())
        snapshot = run/'source_snapshot'
        snapshot.mkdir(exist_ok=False)
        copied = {}
        for filename, expected in config['source_sha256'].items():
            source = (root/filename).resolve()
            if source.parent != root:
                raise ValueError('unexpected source filename')
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest != expected:
                raise ValueError(f'source changed after run started: {filename}')
            shutil.copy2(source,snapshot/filename)
            copied[filename] = digest
        for filename in ('README.md','weight_reuse_audit.md'):
            if (root/filename).is_file():
                shutil.copy2(root/filename,snapshot/filename)
        provenance = run/'provenance'
        provenance.mkdir(exist_ok=False)
        for filename in ('environment.json','nonbase-model-verification.json',
                         'nonbase-official-lfs-identity.json','nonbase-modelscope-download.json',
                         'nonbase-tokenizer-identity.json','m1_compatibility_cpu.json'):
            source = root/'logs'/filename
            if source.is_file():
                shutil.copy2(source,provenance/filename)
        (snapshot/'verified_manifest.json').write_text(json.dumps(copied,indent=2),encoding='utf-8')
        print(json.dumps({'run':name,'verified_source_files':len(copied)}))


if __name__ == '__main__':
    main()

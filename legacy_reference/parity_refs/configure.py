"""Generate portable reference locations without editing archived sources."""
from pathlib import Path
import argparse
import json

parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,required=True,help='new directory outside this archive')
args=parser.parse_args()
root=Path(__file__).resolve().parents[2]
destination=args.out.resolve()
if destination.is_relative_to(root):raise ValueError('write generated files outside the archive')
destination.mkdir(parents=True,exist_ok=False)
bucket=root/'legacy_reference/bucket_delta'
manifest={
    'mean_budget':str(root/'scripts/v7_budget.py'),
    'warm_budget':str(root/'src/looped_delta_ngram/train/qwen38/budget.py'),
    'bucket_budget':str(bucket/'src/bucket_delta/budget.py'),
    'addressing':str(bucket/'src/bucket_delta/addressing.py'),
    'text':str(bucket/'src/bucket_delta/text.py'),
    'scoring':str(root/'src/looped_delta_ngram/memory_qa_scoring.py')}
for path in manifest.values():
    if not Path(path).is_file():raise FileNotFoundError(path)
path=destination/'reference_paths.json'
path.write_text(json.dumps(manifest,indent=2),encoding='utf8')
print(json.dumps(dict(UNIFIED_REFERENCE_MANIFEST=str(path),LDN_BUCKET_REFERENCE=str(bucket),
    NATIVE_REFERENCE_ADAPTER=str(Path(__file__).with_name('native_reference_portable.py')),
    MEAN_SLOT_REFERENCE_FIXTURE=str(destination/'mean_reference.pt'),
    export_command=['python','-B',str(Path(__file__).with_name('mean_reference.py')),str(root),
                    str(destination/'mean_reference.pt')]),indent=2))

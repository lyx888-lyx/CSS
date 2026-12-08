#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
script=research_scripts/divide_frozen_test_v1/run.py
out=results/css_divide_frozen_test_v1
CUDA_VISIBLE_DEVICES=0 python -u "$script" evaluate --acknowledge-prior-test-exposure > "$out/launcher/test.log" 2>&1
python - <<'PY'
from pathlib import Path
import hashlib
import zipfile
import json
root=Path("results/css_divide_frozen_test_v1")
assert (root/"TEST_COMPLETED.json").is_file()
paths=[p for p in root.rglob("*") if p.is_file() and p.suffix!=".pt"]
paths += [p for p in Path("research_scripts/divide_frozen_test_v1").glob("*") if p.is_file()]
# Include the audited computational dependencies, not the dataset or checkpoints.
base=Path("research_scripts/dnr_css_v1")
for rel in ["css_original.py","data_original.py","dnr_css.py","train_dnr.py","vendor/divide_decomp.py","vendor/info_nce.py","vendor/LICENSE"]:
    paths.append(base/rel)
manifest={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
output=Path("CSS_DIVIDE_FROZEN_TEST_V1_delivery.zip")
with zipfile.ZipFile(output,"x",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(paths):
        z.write(p,p.as_posix())
    z.writestr("DELIVERY_SHA256.json",json.dumps(manifest,indent=2))
print(output)
PY
cat "$out/RESULTS.json"

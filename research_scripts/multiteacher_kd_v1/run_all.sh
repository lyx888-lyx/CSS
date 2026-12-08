#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
script=research_scripts/multiteacher_kd_v1/run_kd.py
out=results/css_multiteacher_kd_v1
for s in Ses02 Ses04; do
  for seed in 61078 2026; do
    if [[ -e "$out/$s/$seed" ]]; then
      echo "Existing result $out/$s/$seed: refusing overwrite" >&2
      exit 1
    fi
  done
done
python -m py_compile "$script"
python -u "$script" preflight
mkdir -p "$out/launcher"
sessions=(Ses02 Ses02 Ses04 Ses04)
seeds=(61078 2026 61078 2026)
gpus=(0 1 2 3)
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="${gpus[$i]}" python -u "$script" run "${sessions[$i]}" "${seeds[$i]}" > "$out/launcher/${sessions[$i]}_${seeds[$i]}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if [[ "$status" != 0 ]]; then
  echo "One or more workers failed; inspect $out/launcher. Do not delete previous artifacts." >&2
  exit 1
fi
python -u "$script" report > "$out/launcher/report.log"
python - <<'PY'
from pathlib import Path
import zipfile
root=Path("results/css_multiteacher_kd_v1")
out=Path("CSS_MULTITEACHER_KD_V1_delivery.zip")
with zipfile.ZipFile(out,"x",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix!=".pt":
            z.write(p,p.as_posix())
    for p in sorted(Path("research_scripts/multiteacher_kd_v1").glob("*")):
        if p.is_file():
            z.write(p,p.as_posix())
print(out)
PY
cat "$out/RESULTS.json"

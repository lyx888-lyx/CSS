#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
script=research_scripts/divide_frozen_test_v1/run.py
out=results/css_divide_frozen_test_v1
python -m py_compile "$script"
python -u "$script" self-test
CUDA_VISIBLE_DEVICES=0 python -u "$script" preflight
mkdir -p "$out/launcher"
seeds=(61078 61078 2026 2026)
arms=(A B A B)
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$i" python -u "$script" train "${seeds[$i]}" "${arms[$i]}" > "$out/launcher/${seeds[$i]}_${arms[$i]}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if [[ "$status" != 0 ]]; then
  echo "Training failed. Inspect $out/launcher; no test evaluation performed." >&2
  exit 1
fi
CUDA_VISIBLE_DEVICES=0 python -u "$script" lock-check > "$out/launcher/lock-check.log"
echo "ALL FOUR TERMINAL CHECKPOINTS LOCKED. No official test inference yet."
echo "Run bash research_scripts/divide_frozen_test_v1/evaluate_and_pack.sh to evaluate once."

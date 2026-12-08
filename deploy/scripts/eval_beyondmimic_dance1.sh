#!/bin/bash
# Batch: BeyondMimic dance1 policies x {stock MJCF, BeyondMimic-physics MJCF}; summaries under deploy/logs/bm_eval/.
cd "$(dirname "$0")/.." || exit 1
BM=/home/cst/repos/BeyondMimic
MOTION=$BM/motions/npz/dance1_subject1.npz
FULL30K=$BM/logs/rsl_rl/g1_flat/2026-11-10_17-51-21_dance1_subject1_8192_resume30k/exported/policy.onnx
WOSE3K=$BM/logs/rsl_rl/g1_flat/2026-11-10_09-30-53_dance1_subject1_8192_Wo-State-Estimation-v0/exported/policy.onnx
for robot in g1_29dof g1_29dof_bm; do
  bash scripts/eval_beyondmimic.sh "$FULL30K" "$MOTION" logs/bm_eval/full30k "$robot" "${@}"
  bash scripts/eval_beyondmimic.sh "$WOSE3K"  "$MOTION" logs/bm_eval/wose3k  "$robot" "${@}"
done

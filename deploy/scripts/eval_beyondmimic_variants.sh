#!/bin/bash
# Batch: one BeyondMimic policy x {stock MJCF, BeyondMimic-physics MJCF, floor friction 1.4, floor friction 0.6 / 0.5 / 0.4}.
# usage: bash scripts/eval_beyondmimic_variants.sh <tag> <policy.onnx> <motion.npz> [extra hydra overrides...]
# Summaries: deploy/logs/bm_eval/<tag>/{g1_29dof,g1_29dof_bm}.json and deploy/logs/bm_eval/<tag>_{mu14,floormu06,floormu05,floormu04}/g1_29dof.json
#
# Runs are sequential on purpose: parallel launches intermittently crash at import ("Error locating target ...BeyondMimicSimAgent").
# The low-friction legs use g1_29dof_floor_mu0.{6,5,4}.xml, which give the floor priority=1. Without it MuJoCo takes the
# larger friction of the two geoms (robot geoms are 1.0), so g1_29dof_floor_mu0.6_NO_EFFECT.xml changes nothing.
# What each MJCF variant changes: data/assets/g1/README.md
# A run that stops with reason ee_body_pos / anchor_pos is not necessarily a fall: the training limits are 0.25 m.
# Add mimic.policy.terminate_like_training=false to see whether the robot physically completes the clip.
TAG=$1; ONNX=$(readlink -f "$2"); MOTION=$(readlink -f "$3")
cd "$(dirname "$0")/.." || exit 1
for robot in g1_29dof g1_29dof_bm; do
  bash scripts/eval_beyondmimic.sh "$ONNX" "$MOTION" "logs/bm_eval/$TAG" "$robot" "${@:4}"
done
for v in mu14:g1_29dof_floor_mu1.4.xml floormu06:g1_29dof_floor_mu0.6.xml floormu05:g1_29dof_floor_mu0.5.xml floormu04:g1_29dof_floor_mu0.4.xml; do
  bash scripts/eval_beyondmimic.sh "$ONNX" "$MOTION" "logs/bm_eval/${TAG}_${v%%:*}" g1_29dof "robot.asset.asset_file=${v##*:}" "${@:4}"
done

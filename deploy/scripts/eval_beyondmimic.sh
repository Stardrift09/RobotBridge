#!/bin/bash
# Sim2sim evaluation of BeyondMimic ONNX policies in RobotBridge's MuJoCo simulator.
# usage: bash scripts/eval_beyondmimic.sh <policy.onnx> <motion.npz> <out_dir> [robot=g1_29dof|g1_29dof_bm] [extra hydra overrides...]
# Runs from deploy/ (relative asset paths). Writes <out_dir>/<robot>.json and <out_dir>/<robot>.log
# (and <out_dir>/<robot>.mp4 with mimic.policy.save_video=true; live window: robot.control.viewer=true robot.control.real_time=true).
set -u
ONNX=$(readlink -f "$1"); MOTION=$(readlink -f "$2"); OUT_DIR=$3; ROBOT=${4:-g1_29dof}
mkdir -p "$OUT_DIR"
cd "$(dirname "$0")/.." || exit 1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate rb
python run.py --config-name=beyondmimic_sim \
    robot="$ROBOT" \
    mimic.policy.checkpoint="$ONNX" \
    mimic.motion.motion_path="$MOTION" \
    mimic.policy.out="$OUT_DIR/$ROBOT.json" \
    mimic.policy.video_path="$OUT_DIR/$ROBOT.mp4" \
    "${@:5}" 2>&1 | tee "$OUT_DIR/$ROBOT.log"
echo "EXIT=${PIPESTATUS[0]}"

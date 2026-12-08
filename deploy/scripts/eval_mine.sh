cd /home/cst/repos/RobotBridge/deploy
G=/home/cst/repos/BeyondMimic/logs/rsl_rl/g1_flat
M=/home/cst/repos/BeyondMimic/motions/npz
DW=$G/2026-11-15_04-51-26_dance1_subject1_8192_Wo-State-Estimation-v0_resume14000/2026-11-15_04-51-26_dance1_subject1_8192_Wo-State-Estimation-v0_resume14000.onnx
DF=$G/2026-11-10_17-51-21_dance1_subject1_8192_resume30k/2026-11-10_17-51-21_dance1_subject1_8192_resume30k.onnx
JW=$G/2026-11-14_17-23-01_jumps1_subject1_8192_Wo-State-Estimation-v0/2026-11-14_17-23-01_jumps1_subject1_8192_Wo-State-Estimation-v0.onnx
JF=$G/2026-11-12_20-51-01_jumps1_subject1_8192/2026-11-12_20-51-01_jumps1_subject1_8192.onnx
NT=mimic.policy.terminate_like_training=false

# 第一批：原力矩上限 → logs/bm_eval/stock_20261115/
O=logs/bm_eval/stock_20261116
bash scripts/eval_beyondmimic.sh $DW $M/dance1_subject1.npz $O/dance1_wose_term   g1_29dof
bash scripts/eval_beyondmimic.sh $DW $M/dance1_subject1.npz $O/dance1_wose_noterm g1_29dof $NT
bash scripts/eval_beyondmimic.sh $DF $M/dance1_subject1.npz $O/dance1_full_term   g1_29dof
bash scripts/eval_beyondmimic.sh $DF $M/dance1_subject1.npz $O/dance1_full_noterm g1_29dof $NT
bash scripts/eval_beyondmimic.sh $JW $M/jumps1_subject1.npz $O/jumps1_wose_term   g1_29dof
bash scripts/eval_beyondmimic.sh $JW $M/jumps1_subject1.npz $O/jumps1_wose_noterm g1_29dof $NT
bash scripts/eval_beyondmimic.sh $JF $M/jumps1_subject1.npz $O/jumps1_full_term   g1_29dof
bash scripts/eval_beyondmimic.sh $JF $M/jumps1_subject1.npz $O/jumps1_full_noterm g1_29dof $NT

# 第二批：同一个 XML，训练力矩上限 → logs/bm_eval/stock_20261115_trainlimits/
O=logs/bm_eval/stock_20261116_trainlimits; A=robot.asset.asset_file=g1_29dof.xml
bash scripts/eval_beyondmimic.sh $DW $M/dance1_subject1.npz $O/dance1_wose_term   g1_29dof_bm $A
bash scripts/eval_beyondmimic.sh $DW $M/dance1_subject1.npz $O/dance1_wose_noterm g1_29dof_bm $A $NT
bash scripts/eval_beyondmimic.sh $DF $M/dance1_subject1.npz $O/dance1_full_term   g1_29dof_bm $A
bash scripts/eval_beyondmimic.sh $DF $M/dance1_subject1.npz $O/dance1_full_noterm g1_29dof_bm $A $NT
bash scripts/eval_beyondmimic.sh $JW $M/jumps1_subject1.npz $O/jumps1_wose_term   g1_29dof_bm $A
bash scripts/eval_beyondmimic.sh $JW $M/jumps1_subject1.npz $O/jumps1_wose_noterm g1_29dof_bm $A $NT
bash scripts/eval_beyondmimic.sh $JF $M/jumps1_subject1.npz $O/jumps1_full_term   g1_29dof_bm $A
bash scripts/eval_beyondmimic.sh $JF $M/jumps1_subject1.npz $O/jumps1_full_noterm g1_29dof_bm $A $NT

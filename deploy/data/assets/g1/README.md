# G1 MuJoCo 模型说明

## 文件来源

- **仓库自带，未改动**：`g1_29dof.xml`、`g1_12dof.xml`、`g1_23dof_gmt.xml`、`g1_23dof_lock_wrist.xml`、`g1_25dof_twist.xml`、`g1_29dof_anneal_23dof*.xml/.urdf`、`meshes/`。
- **新增（BeyondMimic sim2sim 测试用）**：其余所有 `g1_29dof_*.xml`。它们都是对 `g1_29dof.xml` 做文本替换得到的，**文件名列出了相对 `g1_29dof.xml` 的全部改动**。机器人本体（刚体、质量、惯量、关节限位、碰撞几何）一律没动。

`g1_29dof.xml` 和 BeyondMimic 的 `mjcf/g1.xml` 是同一台 29 自由度 G1：31 个刚体、30 个关节、72 个几何体，总质量 33.341 kg，位置、质量、惯量、关节限位全部一致。

## 三个关节参数是什么

| MuJoCo 参数 | 含义 | 单位 |
|---|---|---|
| `armature` | 电机转子经减速器折算到关节上的惯量，相当于给关节加了一个额外的转动惯量 | kg·m² |
| `damping` | 被动黏性阻尼：τ = −d·q̇，速度越快阻力越大，与控制器无关 | N·m·s/rad |
| `frictionloss` | 干摩擦（库仑摩擦）：只要关节在动或被推动，就有一个最大为该值的恒定阻力矩，与速度大小无关 | N·m |

注意：BeyondMimic `robots/g1.py` 里的 `damping=` 是 **PD 控制器的 Kd**，不是上表的被动阻尼。在 RobotBridge 里，PD 的 Kp/Kd 从 ONNX 元数据读取（`envs/mosaic.py` 的 `configure_from_modelmeta`），与 XML 无关，所以每个模型都使用训练时的 Kd。

## 原模型与 BeyondMimic 训练的差别

| | `g1_29dof.xml`（原模型） | BeyondMimic 训练（Isaac Lab） |
|---|---|---|
| armature | 所有关节统一 0.01 | 按电机型号，0.0036–0.025（见下） |
| 被动 damping | 0.001 | 0（URDF 没有 `<dynamics>`，执行器配置也没设） |
| frictionloss | 0.1 N·m | 0（同上） |

BeyondMimic 的 armature（来自 `robots/g1.py`）：

| 关节 | 电机 | armature |
|---|---|---|
| hip_pitch、hip_yaw、waist_yaw | 7520-14 | 0.010177520 |
| hip_roll、knee | 7520-22 | 0.025101925 |
| ankle_pitch、ankle_roll、waist_roll、waist_pitch | 2 × 5020 | 0.007219450 |
| shoulder_pitch/roll/yaw、elbow、wrist_roll | 5020 | 0.003609725 |
| wrist_pitch、wrist_yaw | 4010 | 0.004250000 |

## 新增文件逐个说明

除 `g1_29dof_bm_armature_no_damping_no_frictionloss.xml` 外，**其他变体都保留原模型的关节参数**（armature 0.01、damping 0.001、frictionloss 0.1），不是 BeyondMimic 的训练值。

| 文件 | 改动（相对 `g1_29dof.xml`） |
|---|---|
| `g1_29dof_bm_armature_no_damping_no_frictionloss.xml` | 29 个关节的 armature 改成上表的 BeyondMimic 值，damping 和 frictionloss 设为 0；浮动基座三项也设为 0。Hydra 中 `robot=g1_29dof_bm` 使用的就是这个文件 |
| `g1_29dof_floor_mu0.6.xml` | 地面 `friction="0.6 0.005 0.0001" priority="1"` |
| `g1_29dof_floor_mu0.5.xml` | 地面 `friction="0.5 0.005 0.0001" priority="1"` |
| `g1_29dof_floor_mu0.4.xml` | 地面 `friction="0.4 0.005 0.0001" priority="1"` |
| `g1_29dof_floor_mu1.4.xml` | 地面 `friction="1.4 0.005 0.0001"`（没有 priority，但 max(1.4, 1.0) = 1.4，所以生效） |
| `g1_29dof_floor_mu0.6_NO_EFFECT.xml` | 地面 `friction="0.6 ..."`，**没有 priority，实际不起作用**：两个几何体优先级相同时 MuJoCo 取较大的摩擦系数，机器人几何体是 1.0，所以实际摩擦仍是 1.0，和原模型完全一样。保留只是为了对照旧记录，请改用 `g1_29dof_floor_mu0.6.xml` |
| `g1_29dof_contact_stiff.xml` | `<option o_solref="0.005 1" o_solimp="0.95 0.99 0.001">` + `override` 开启：所有接触（含脚–地、自碰撞）变硬 |
| `g1_29dof_contact_soft.xml` | `<option o_solref="0.05 1">` + `override` 开启：所有接触变软 |
| `g1_29dof_contact_elliptic_cone.xml` | `<option cone="elliptic" impratio="10" noslip_iterations="5"/>`：椭圆摩擦锥、减少打滑 |
| `g1_29dof_no_self_collision.xml` | 机器人的 36 个碰撞几何体加 `contype="1" conaffinity="0"`：保留与地面的接触，关闭自碰撞 |
| `g1_29dof_integrator_implicitfast.xml` | `<option integrator="implicitfast"/>`（原模型是 Euler） |
| `g1_29dof_position_actuators_implicit.xml` | 29 个 `<motor>` 换成 `<position kp="1" kv="0">`，并设 `integrator="implicit"`。运行时由 `simulator/mujoco_bm.py` 从 ONNX 元数据写入 Kp/Kd、按 `torque_clip_value` 限力矩，用来模拟 PhysX 的隐式 PD。必须配合 `sim=mujoco_bm sim.config.pd_mode=actuator` 使用 |

## 使用

```bash
cd deploy
# BeyondMimic 训练关节参数
bash scripts/eval_beyondmimic.sh <policy.onnx> <motion.npz> <out_dir> g1_29dof_bm
# 原模型 + 某个变体
bash scripts/eval_beyondmimic.sh <policy.onnx> <motion.npz> <out_dir> g1_29dof robot.asset.asset_file=g1_29dof_floor_mu0.4.xml
# 位置执行器变体
bash scripts/eval_beyondmimic.sh <policy.onnx> <motion.npz> <out_dir> g1_29dof sim=mujoco_bm sim.config.pd_mode=actuator robot.asset.asset_file=g1_29dof_position_actuators_implicit.xml
```

## 生成记录与旧文件名

这些文件由 Claude Code 会话用 Python / sed 文本替换生成，仓库里没有对应的生成脚本。2026-11-15 统一改名；`deploy/logs/bm_eval/` 和 `deploy/outputs/` 下的旧记录仍使用旧名。

| 旧名 | 新名 | 生成时间 |
|---|---|---|
| `g1_29dof_bm.xml` | `g1_29dof_bm_armature_no_damping_no_frictionloss.xml` | 2026-11-11 14:57 |
| `g1_29dof_mu06.xml` | `g1_29dof_floor_mu0.6_NO_EFFECT.xml` | 2026-11-11 15:07 |
| `g1_29dof_mu14.xml` | `g1_29dof_floor_mu1.4.xml` | 2026-11-11 15:07 |
| `g1_29dof_stiff.xml` | `g1_29dof_contact_stiff.xml` | 2026-11-11 15:07 |
| `g1_29dof_soft.xml` | `g1_29dof_contact_soft.xml` | 2026-11-11 15:07 |
| `g1_29dof_ellip.xml` | `g1_29dof_contact_elliptic_cone.xml` | 2026-11-11 15:07 |
| `g1_29dof_noselfcol.xml` | `g1_29dof_no_self_collision.xml` | 2026-11-11 15:09 |
| `g1_29dof_implicit.xml` | `g1_29dof_integrator_implicitfast.xml` | 2026-11-11 15:09 |
| `g1_29dof_posact.xml` | `g1_29dof_position_actuators_implicit.xml` | 2026-11-11 15:14 |
| `g1_29dof_floorprio_mu06.xml` | `g1_29dof_floor_mu0.6.xml` | 2026-11-15 04:49 |
| `g1_29dof_floorprio_mu04.xml` | `g1_29dof_floor_mu0.4.xml` | 2026-11-15 04:49 |
| `g1_29dof_floorprio_mu05.xml` | `g1_29dof_floor_mu0.5.xml` | 2026-11-15 10:50 |

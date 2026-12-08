"""BeyondMimic tracking environment for RobotBridge (MuJoCo sim2sim).

Differences from :class:`envs.mosaic.MosaicEnv`:

* the observation layout is read from the ONNX metadata written by BeyondMimic's exporter
  (``observation_names`` / ``observation_history_lengths``), so the full-observation policy
  (160 = command 58, motion_anchor_pos_b 3, motion_anchor_ori_b 6, base_lin_vel 3,
  base_ang_vel 3, joint_pos 29, joint_vel 29, actions 29) and the no-state-estimation
  variant (154) both run without code changes;
* after each physics step the reference frame index is advanced *before* the observation is
  built (Isaac Lab order: command update, then observation), instead of after it;
* the robot can be initialised exactly at the yaw/xy-aligned reference frame 0 state
  (``policy.init_from_motion``), like the Isaac evaluation, instead of interpolating from
  the default standing pose;
* BeyondMimic's training terminations (anchor z, anchor orientation via projected gravity,
  end-effector z after re-anchoring) are evaluated every step. The episode is flagged
  (``terminated`` / ``termination_reason``) instead of reset, and per-step tracking metrics
  are accumulated for the summary written by the agent.
"""
import collections
import re
from typing import Dict, List, Optional, Sequence

import mujoco
import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation as sRot

from envs.base_env import BaseEnv
from envs.mosaic import MosaicEnv
from utils.dataset import EEF_INDICES
from utils.transformation import matrix_from_quat, subtract_frame_transforms

GRAVITY_W = np.array([0.0, 0.0, -1.0], dtype=np.float64)

OBS_DIMS: Dict[str, int] = {
    "command": 58,
    "motion_anchor_pos_b": 3,
    "motion_anchor_ori_b": 6,
    "base_lin_vel": 3,
    "base_ang_vel": 3,
    "joint_pos": 29,
    "joint_vel": 29,
    "actions": 29,
}
FULL_OBS: List[str] = list(OBS_DIMS.keys())
NO_STATE_EST_OBS: List[str] = ["command", "motion_anchor_ori_b", "base_ang_vel", "joint_pos", "joint_vel", "actions"]

# Isaac Lab velocity_limit_sim of BeyondMimic's G1 config (rad/s), by joint-name pattern
ISAAC_JOINT_VEL_LIMIT = [
    (r"_hip_yaw_joint|_hip_pitch_joint|waist_yaw_joint", 32.0),
    (r"_hip_roll_joint|_knee_joint", 20.0),
    (r"_ankle_|waist_roll_joint|waist_pitch_joint|_shoulder_|_elbow_joint|_wrist_roll_joint", 37.0),
    (r"_wrist_pitch_joint|_wrist_yaw_joint", 22.0),
]


def _yaw_only(rot: sRot) -> sRot:
    euler = rot.as_euler("xyz")
    euler[0] = 0.0
    euler[1] = 0.0
    return sRot.from_euler("xyz", euler)


class BeyondMimicSimEnv(MosaicEnv):
    def __init__(self, config):
        super().__init__(config)
        self.init_from_motion = bool(self.policy_cfg.get("init_from_motion", True))
        self.terminate_like_training = bool(self.policy_cfg.get("terminate_like_training", True))
        self.term_anchor_z = float(self.policy_cfg.get("term_anchor_z", 0.25))
        self.term_anchor_ori = float(self.policy_cfg.get("term_anchor_ori", 0.8))
        self.term_ee_z = float(self.policy_cfg.get("term_ee_z", 0.25))
        # RobotBridge's own fall check (|pelvis roll| or |pitch| > 1.2 rad) is not part of BeyondMimic's
        # training terminations and misfires on motions whose reference pelvis tilts that far.
        self.sim_fall_check = bool(self.policy_cfg.get("sim_fall_check", False))
        # Isaac Lab's root_lin_vel_b is the velocity of the root *centre of mass* (rotated into the link frame);
        # RobotBridge's base_lin_vel is the velocity of the pelvis link origin. Optionally use the COM velocity.
        self.base_lin_vel_at_com = bool(self.policy_cfg.get("base_lin_vel_at_com", False))
        self.start_frame = int(self.policy_cfg.get("start_frame", 0) or 0)  # reference frame to start from (0 = clip start)
        self._pelvis_body_id = mujoco.mj_name2id(self.simulator.mujoco_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        default_names = NO_STATE_EST_OBS if self.without_state_estimator else FULL_OBS
        self.configure_obs_layout(default_names, [self.history_length] * len(default_names))

        self.terminated = False
        self.termination_reason: Optional[str] = None
        self.last_metrics: Dict[str, float] = {}
        self.step_metrics: Dict[str, List[float]] = collections.defaultdict(list)

    # ------------------------------------------------------------------ #
    # configuration from the ONNX metadata
    # ------------------------------------------------------------------ #
    def configure_from_modelmeta(self, model_meta) -> None:
        super().configure_from_modelmeta(model_meta)
        lim = []
        for name in self.policy_joint_names:
            v = next((l for pat, l in ISAAC_JOINT_VEL_LIMIT if re.search(pat, name)), None)
            if v is None:
                raise KeyError(f"no Isaac velocity limit for joint {name}")
            lim.append(v)
        self.isaac_vel_limit = np.asarray(lim, dtype=np.float64)
        self.max_abs_joint_vel = np.zeros(self._policy_dim, dtype=np.float64)
        self.joint_vel_over_limit_steps = np.zeros(self._policy_dim, dtype=np.int64)

    def configure_obs_layout(self, names: Sequence[str], history_lengths: Sequence[float]) -> None:
        unknown = [n for n in names if n not in OBS_DIMS]
        if unknown:
            raise ValueError(f"Unsupported observation terms {unknown}; supported: {FULL_OBS}")
        self.obs_names = list(names)
        self.obs_hist = {n: max(1, int(round(float(h)))) for n, h in zip(self.obs_names, history_lengths)}
        self.obs_buffers = {
            n: collections.deque([np.zeros(OBS_DIMS[n], dtype=np.float32) for _ in range(self.obs_hist[n])], maxlen=self.obs_hist[n])
            for n in self.obs_names
        }
        self.obs_dim = int(sum(OBS_DIMS[n] * self.obs_hist[n] for n in self.obs_names))
        logger.info("BeyondMimic observation layout: {} (dim {})", {n: OBS_DIMS[n] * self.obs_hist[n] for n in self.obs_names}, self.obs_dim)

    def _clear_obs_buffers(self) -> None:
        for n, buf in self.obs_buffers.items():
            buf.clear()
            for _ in range(self.obs_hist[n]):
                buf.append(np.zeros(OBS_DIMS[n], dtype=np.float32))

    # ------------------------------------------------------------------ #
    # reset
    # ------------------------------------------------------------------ #
    def reset(self):
        if self.policy_model_meta is None:
            raise RuntimeError("BeyondMimicSimEnv.reset() called before policy metadata was configured.")
        self.motion_loader.reset()
        if self.start_frame > 0:
            self.motion_loader.timestep = min(self.start_frame, self.motion_loader.motion.time_step_total - 1)
        self.motion_finished = False
        self.playback_speed = 1.0
        self.prev_policy_action = np.zeros(self._policy_dim, dtype=np.float32)
        self.terminated = False
        self.termination_reason = None
        self.last_metrics = {}
        self.step_metrics = collections.defaultdict(list)
        self.max_abs_joint_vel[:] = 0.0
        self.joint_vel_over_limit_steps[:] = 0
        self._clear_obs_buffers()

        BaseEnv._reset_envs(self, refresh=True)  # default MJCF root pose + default joint angles, zero velocity
        if self.init_from_motion:
            self._init_state_from_motion()
        else:
            self._interpolate_to_motion_start()
        self.compute_observation()
        return self.obs_buf_dict

    def _init_state_from_motion(self) -> None:
        """Place the robot at the (yaw/xy-aligned) reference frame 0 state, as the Isaac evaluation does."""
        ml = self.motion_loader
        sim = self.simulator
        align = ml.motion_init_align
        pelvis = list(ml.motion_cfg["body_names"]).index("pelvis")
        f = int(ml.timestep)

        pos_w = align.align_pos(ml.motion.body_pos_w[f, pelvis])
        quat_xyzw = align.align_quat(ml.motion.body_quat_w[f, pelvis][[1, 2, 3, 0]])
        lin_vel_w = align.align_vec_batch(ml.motion.body_lin_vel_w[f, pelvis])
        ang_vel_w = align.align_vec_batch(ml.motion.body_ang_vel_w[f, pelvis])
        q_sim = self._policy_vector_to_sim(ml.motion.joint_pos[f])
        qd_sim = self._policy_vector_to_sim(ml.motion.joint_vel[f])

        data = sim.mujoco_data
        data.qpos[0:3] = pos_w
        data.qpos[3:7] = np.asarray(quat_xyzw)[[3, 0, 1, 2]]  # xyzw -> wxyz
        data.qpos[7:] = q_sim
        data.qvel[0:3] = lin_vel_w  # MuJoCo free joint: linear velocity in the world frame
        data.qvel[3:6] = sRot.from_quat(quat_xyzw).inv().apply(ang_vel_w)  # angular velocity in the body frame
        data.qvel[6:] = qd_sim
        data.ctrl[:] = 0.0
        mujoco.mj_forward(sim.mujoco_model, data)
        sim.get_state()
        logger.info("Initialised robot at reference frame {}: root pos {} , |v| {:.2f} m/s", f, np.round(pos_w, 3), float(np.linalg.norm(lin_vel_w)))

    # ------------------------------------------------------------------ #
    # observation
    # ------------------------------------------------------------------ #
    def compute_observation(self):
        BaseEnv._update_obs(self)
        command, robot_anchor_pos_w, robot_anchor_quat_w, anchor_pos_w, anchor_quat_w = self._get_command()

        pos_b, ori_b = subtract_frame_transforms(
            np.asarray(robot_anchor_pos_w, dtype=np.float32),
            np.asarray(robot_anchor_quat_w, dtype=np.float32),
            np.asarray(anchor_pos_w, dtype=np.float32),
            np.asarray(anchor_quat_w, dtype=np.float32),
        )
        mat = matrix_from_quat(ori_b)

        base_lin_vel = np.asarray(self.base_lin_vel, dtype=np.float32).reshape(-1)
        if self.base_lin_vel_at_com:
            base_lin_vel = self._pelvis_com_lin_vel_b()

        terms = {
            "command": np.asarray(command, dtype=np.float32),
            "motion_anchor_pos_b": pos_b.astype(np.float32),
            "motion_anchor_ori_b": mat[:, :2].flatten().astype(np.float32),
            "base_lin_vel": base_lin_vel.astype(np.float32),
            "base_ang_vel": np.asarray(self.base_ang_vel, dtype=np.float32).reshape(-1),
            "joint_pos": self._sim_vector_to_policy(self.dof_pos.squeeze()) - self.policy_default_joint_pos,
            "joint_vel": self._sim_vector_to_policy(self.dof_vel.squeeze()),
            "actions": np.asarray(self.prev_policy_action, dtype=np.float32),
        }
        for n in self.obs_names:
            self.obs_buffers[n].append(terms[n].astype(np.float32))
        obs = np.concatenate([np.asarray(self.obs_buffers[n], dtype=np.float32).reshape(-1) for n in self.obs_names])
        self.obs_buf_dict = {"obs": obs.reshape(1, -1).astype(np.float32)}

        self._update_tracking_metrics(robot_anchor_pos_w, robot_anchor_quat_w, anchor_pos_w, anchor_quat_w)

    def _pelvis_com_lin_vel_b(self) -> np.ndarray:
        """Linear velocity of the pelvis centre of mass, expressed in the pelvis link frame (Isaac root_lin_vel_b)."""
        sim = self.simulator
        vel = np.zeros(6, dtype=np.float64)
        # mjOBJ_BODY -> velocity at the body's inertial (COM) frame, world orientation; [rot(3), lin(3)]
        mujoco.mj_objectVelocity(sim.mujoco_model, sim.mujoco_data, mujoco.mjtObj.mjOBJ_BODY, self._pelvis_body_id, vel, 0)
        quat_wxyz = sim.mujoco_data.qpos[3:7]
        return sRot.from_quat(quat_wxyz[[1, 2, 3, 0]]).inv().apply(vel[3:6]).astype(np.float32)

    # ------------------------------------------------------------------ #
    # metrics / termination (same definitions as whole_body_tracking.mdp)
    # ------------------------------------------------------------------ #
    def _update_tracking_metrics(self, robot_anchor_pos_w, robot_anchor_quat_w, anchor_pos_w, anchor_quat_w) -> None:
        ml = self.motion_loader
        rap = np.asarray(robot_anchor_pos_w, dtype=np.float64).reshape(3)
        ap = np.asarray(anchor_pos_w, dtype=np.float64).reshape(3)
        r_robot = sRot.from_quat(np.asarray(robot_anchor_quat_w, dtype=np.float64).reshape(4))
        r_ref = sRot.from_quat(np.asarray(anchor_quat_w, dtype=np.float64).reshape(4))

        robot_body_pos_w = np.asarray(ml.robot_body_pos_w, dtype=np.float64)  # (14, 3)
        robot_body_quat_w = np.asarray(ml.robot_body_quat_w, dtype=np.float64)  # (14, 4) xyzw
        body_pos_w = np.asarray(ml.body_pos_w_aligned, dtype=np.float64)
        body_quat_w = np.asarray(ml.body_quat_w_aligned, dtype=np.float64)

        # re-anchor the reference to the robot anchor xy + yaw (MotionCommand.body_pos_relative_w)
        delta_rot = _yaw_only(r_robot * r_ref.inv())
        delta_pos = rap.copy()
        delta_pos[2] = ap[2]
        body_pos_rel = delta_pos + delta_rot.apply(body_pos_w - ap)
        body_rot_rel = delta_rot * sRot.from_quat(body_quat_w)

        g_ref = r_ref.inv().apply(GRAVITY_W)
        g_robot = r_robot.inv().apply(GRAVITY_W)
        ee_z_err = np.abs(body_pos_rel[EEF_INDICES, 2] - robot_body_pos_w[EEF_INDICES, 2])

        joint_pos_policy = self._sim_vector_to_policy(self.dof_pos.squeeze())
        joint_vel_policy = np.abs(self._sim_vector_to_policy(self.dof_vel.squeeze())).astype(np.float64)
        self.max_abs_joint_vel = np.maximum(self.max_abs_joint_vel, joint_vel_policy)
        self.joint_vel_over_limit_steps += (joint_vel_policy > self.isaac_vel_limit)
        self.last_metrics = {
            "t": int(ml.timestep),
            "error_anchor_pos": float(np.linalg.norm(ap - rap)),
            "error_anchor_rot": float((r_ref * r_robot.inv()).magnitude()),
            "error_body_pos": float(np.linalg.norm(body_pos_rel - robot_body_pos_w, axis=-1).mean()),
            "error_body_rot": float((body_rot_rel * sRot.from_quat(robot_body_quat_w).inv()).magnitude().mean()),
            "error_joint_pos": float(np.abs(ml.joint_pos - joint_pos_policy).mean()),
            "anchor_z_err": float(abs(ap[2] - rap[2])),
            "anchor_ori_err": float(abs(g_ref[2] - g_robot[2])),
            "ee_z_err": float(ee_z_err.max()),
        }
        for k, v in self.last_metrics.items():
            self.step_metrics[k].append(v)

    def _check_termination(self):
        m = self.last_metrics
        reasons = []
        if self.terminate_like_training and m:
            if m["anchor_z_err"] > self.term_anchor_z:
                reasons.append("anchor_pos")
            if m["anchor_ori_err"] > self.term_anchor_ori:
                reasons.append("anchor_ori")
            if m["ee_z_err"] > self.term_ee_z:
                reasons.append("ee_body_pos")
        if self.sim_fall_check and self.simulator.check_termination():
            reasons.append("fall")
        if reasons and not self.terminated:
            self.terminated = True
            self.termination_reason = "+".join(reasons)
            logger.warning("Terminated at reference frame {} ({:.2f} s): {}", m.get("t"), m.get("t", 0) * self.simulator.high_dt, self.termination_reason)

    def _post_physics_step(self):
        self.episode_length_buf += 1
        self.motion_loader.post_step_callback()  # advance the reference first (Isaac Lab order)
        self.time_step += 1 * self.playback_speed
        self.compute_observation()
        self._check_termination()

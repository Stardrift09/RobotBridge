"""MuJoCo simulator with an emulated joint velocity limit.

Isaac Lab's ``velocity_limit_sim`` becomes a PhysX joint max-velocity, i.e. joint velocities are clamped
in the solver. MuJoCo has no such constraint; here the joint velocities are clamped to ``joint_vel_limit``
(sim joint order, rad/s) after every physics substep, which approximates the effect on the policy.
"""
import time

import mujoco
import numpy as np
from loguru import logger

from simulator.mujoco import Mujoco


class MujocoBM(Mujoco):
    def _load_asset(self):
        super()._load_asset()
        lim = self.cfg.get("joint_vel_limit", None)
        self.joint_vel_limit = np.asarray(list(lim), dtype=np.float64) if lim else None
        if self.joint_vel_limit is not None:
            assert self.joint_vel_limit.shape[0] == self.num_dof, "joint_vel_limit must have num_dof entries (sim joint order)"
            logger.info("Joint velocity limit emulation enabled: {}", self.joint_vel_limit.tolist())
        self.vel_clip_events = 0
        self.pd_mode = str(self.cfg.get("pd_mode", "torque"))
        if self.pd_mode == "actuator":
            assert self.mujoco_model.nu == self.num_dof and (self.mujoco_model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE).all(), \
                "pd_mode=actuator needs one <position> actuator per joint (use g1_29dof_position_actuators_implicit.xml)"
            logger.info("PD mode: MuJoCo position actuators (gains applied from policy metadata, implicit integrator)")
        self._gains_applied = False

    def _apply_actuator_gains(self):
        m = self.mujoco_model
        m.actuator_gainprm[:, 0] = self.kps
        m.actuator_biasprm[:, 0] = 0.0
        m.actuator_biasprm[:, 1] = -self.kps
        m.actuator_biasprm[:, 2] = -self.kds
        lim = np.array(self.cfg.control.torque_clip_value, dtype=np.float64)
        m.actuator_forcerange[:, 0] = -lim
        m.actuator_forcerange[:, 1] = lim
        m.actuator_forcelimited[:] = 1
        self._gains_applied = True
        logger.info("Applied kp {} / kd {} to position actuators", np.round(self.kps, 1).tolist(), np.round(self.kds, 2).tolist())

    def apply_action(self, action):
        if self.pd_mode == "actuator":
            return self._apply_action_actuator(action)
        if self.joint_vel_limit is None:
            return super().apply_action(action)
        if self.real_start_time is None:
            self.real_start_time = time.perf_counter()
            self.sim_start_time = self.mujoco_data.time
        self.act = action.copy()
        tgt_dof_pos = action  # action_is_absolute: the action is the PD target (sim joint order)
        torque_limit = np.array(self.cfg.control.torque_clip_value, dtype=np.float32)
        for _ in range(self.decimation):
            all_dof_pos = self.mujoco_data.qpos[7:].astype(np.float32)
            all_dof_vel = self.mujoco_data.qvel[6:].astype(np.float32)
            torque = (tgt_dof_pos - all_dof_pos[self.active_dof_idx]) * self.kps[self.active_dof_idx] \
                     - all_dof_vel[self.active_dof_idx] * self.kds[self.active_dof_idx]
            self.mujoco_data.ctrl[:] = np.clip(torque, -torque_limit, torque_limit)
            mujoco.mj_step(self.mujoco_model, self.mujoco_data)
            qd = self.mujoco_data.qvel[6:]
            over = np.abs(qd) > self.joint_vel_limit
            if over.any():
                self.vel_clip_events += int(over.sum())
                self.mujoco_data.qvel[6:] = np.clip(qd, -self.joint_vel_limit, self.joint_vel_limit)
        if self.cfg.control.viewer:
            self.render()
        if getattr(self.cfg.control, "real_time", False):
            sim_elapsed = self.mujoco_data.time - self.sim_start_time
            real_elapsed = time.perf_counter() - self.real_start_time
            if sim_elapsed > real_elapsed + 0.0005:
                time.sleep(sim_elapsed - real_elapsed)

    def _apply_action_actuator(self, action):
        if not self._gains_applied:
            self._apply_actuator_gains()
        if self.real_start_time is None:
            self.real_start_time = time.perf_counter()
            self.sim_start_time = self.mujoco_data.time
        self.act = action.copy()
        self.mujoco_data.ctrl[:] = np.asarray(action, dtype=np.float64).reshape(-1)  # PD target, sim joint order
        for _ in range(self.decimation):
            mujoco.mj_step(self.mujoco_model, self.mujoco_data)
        if self.cfg.control.viewer:
            self.render()

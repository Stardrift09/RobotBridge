"""Agent for BeyondMimic ONNX policies (sim2sim evaluation).

Extends :class:`agents.mosaic_agent.MosaicAgent`:

* reads ``observation_names`` / ``observation_history_lengths`` from the ONNX metadata and
  configures the environment's observation layout from them;
* feeds the extra ``time_step`` input that BeyondMimic's exporter adds (the embedded
  reference outputs are ignored; the reference comes from the motion file via the env);
* runs exactly one pass over the motion (or ``max_steps``) and writes a JSON summary with
  success / failure step and the mean tracking errors.
"""
import json
import os
import time
from typing import Dict

import numpy as np
from loguru import logger

from agents.mosaic_agent import MosaicAgent
from utils.dataset import _parse_float_array, _parse_str_list


class BeyondMimicSimAgent(MosaicAgent):
    def load_onnx_policy(self):
        super().load_onnx_policy()  # ONNX session + joint metadata -> env.configure_from_modelmeta
        meta_map = self.policy.get_modelmeta().custom_metadata_map or {}
        names = _parse_str_list(meta_map.get("observation_names"))
        hist = _parse_float_array(meta_map.get("observation_history_lengths"))
        if names:
            if hist.size != len(names):
                hist = np.ones(len(names), dtype=np.float32)
            self.env.configure_obs_layout(names, hist.tolist())
        else:
            logger.warning("ONNX metadata has no `observation_names`; using the layout from the config.")

        inputs = {i.name: i for i in self.policy.get_inputs()}
        self.has_time_step = "time_step" in inputs
        obs_dim = inputs["obs"].shape[-1]
        if int(obs_dim) != int(self.env.obs_dim):
            raise RuntimeError(f"ONNX expects obs of dim {obs_dim}, environment builds {self.env.obs_dim}.")
        logger.info("ONNX inputs: {} (time_step fed by the agent: {})", list(inputs.keys()), self.has_time_step)
        logger.info("Run path in metadata: {}", meta_map.get("run_path"))

    def run(self):
        obs_buf_dict = self.env.reset()
        max_steps = int(self.config.get("max_steps", -1) or -1)
        log_every = int(self.config.get("log_every", 500) or 500)
        n_steps = 0
        t0 = time.time()
        while True:
            inputs = {"obs": obs_buf_dict["obs"].astype(np.float32)}
            if self.has_time_step:
                inputs["time_step"] = np.array([[self.env.motion_loader.timestep]], dtype=np.float32)
            action = self.policy.run(None, inputs)[0]
            obs_buf_dict = self.env.step(action)
            n_steps += 1
            if n_steps % log_every == 0:
                m = self.env.last_metrics
                logger.info(
                    "step {} ({:.1f} s): E_AP {:.3f} m  E_AR {:.3f} rad  E_BP {:.4f} m  E_JP {:.3f} rad",
                    n_steps, n_steps * self.env.simulator.high_dt, m["error_anchor_pos"], m["error_anchor_rot"], m["error_body_pos"], m["error_joint_pos"],
                )
            if self.env.terminated or self.env.motion_loader.cur_motion_end or (0 < max_steps <= n_steps):
                break
        self.env.save_video()  # finalise the mp4 if mimic.policy.save_video=true
        if getattr(self.env.simulator, "viewer", None) is not None:
            self.env.simulator.viewer.close()  # otherwise the passive viewer segfaults at interpreter exit

        summary = self._summarize(n_steps, time.time() - t0)
        out = self.config.get("out", None)
        if out:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out, "w") as f:
                json.dump(summary, f, indent=2)
            logger.info("Summary written to {}", os.path.abspath(out))
        logger.info("RESULT success={} fail_step={} reason={} E_AP={:.3f} E_AR={:.3f} E_BP={:.4f} E_BR={:.3f} E_JP={:.3f}",
                    summary["success"], summary["fail_step"], summary["fail_reason"], summary["mean"]["error_anchor_pos"],
                    summary["mean"]["error_anchor_rot"], summary["mean"]["error_body_pos"], summary["mean"]["error_body_rot"], summary["mean"]["error_joint_pos"])
        return summary

    def _summarize(self, n_steps: int, wall_time: float) -> Dict:
        env = self.env
        dt = float(env.simulator.high_dt)
        sm = {k: np.asarray(v, dtype=np.float64) for k, v in env.step_metrics.items()}
        # step_metrics[0] is the reset observation; drop it so the statistics cover the n_steps policy steps
        for k in sm:
            sm[k] = sm[k][1:]
        keys = ["error_anchor_pos", "error_anchor_rot", "error_body_pos", "error_body_rot", "error_joint_pos",
                "anchor_z_err", "anchor_ori_err", "ee_z_err"]
        window = int(round(10.0 / dt))
        e_ap = sm["error_anchor_pos"]
        windows = [float(e_ap[i:i + window].mean()) for i in range(0, len(e_ap), window)] if len(e_ap) else []
        success = (not env.terminated) and bool(env.motion_loader.cur_motion_end)
        fail_step = int(env.last_metrics.get("t", n_steps)) if env.terminated else -1
        return {
            "checkpoint": str(self.config.checkpoint),
            "motion": str(env.motion_cfg.get("motion_path")),
            "asset": str(env.simulator.cfg.asset.asset_file),
            "torque_clip": [float(x) for x in env.simulator.cfg.control.torque_clip_value],
            "observation_names": list(env.obs_names),
            "obs_dim": int(env.obs_dim),
            "init_from_motion": bool(env.init_from_motion),
            "start_frame": int(env.start_frame),
            "base_lin_vel_at_com": bool(env.base_lin_vel_at_com),
            "steps": int(n_steps),
            "motion_steps_total": int(env.motion_loader.motion.time_step_total),
            "success": bool(success),
            "fail_step": fail_step,
            "fail_time_s": (fail_step * dt) if fail_step >= 0 else None,
            "fail_reason": env.termination_reason,
            "mean": {k: float(sm[k].mean()) if len(sm.get(k, [])) else None for k in keys},
            "max": {k: float(sm[k].max()) if len(sm.get(k, [])) else None for k in keys},
            "error_anchor_pos_per_10s": windows,
            "final_error_anchor_pos": float(e_ap[-1]) if len(e_ap) else None,
            "wall_time_s": float(wall_time),
            "joint_vel": {
                "isaac_limit": env.isaac_vel_limit.tolist(),
                "max_abs": [round(float(x), 2) for x in env.max_abs_joint_vel],
                "steps_over_isaac_limit": env.joint_vel_over_limit_steps.tolist(),
                "sim_clip_events": int(getattr(env.simulator, "vel_clip_events", 0)),
            },
            "per_step": {k: [round(float(x), 5) for x in sm[k]] for k in keys},
        }

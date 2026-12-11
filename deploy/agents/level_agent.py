import numpy as np
import torch
from loguru import logger


class LevelAgent:
    """
    Simplified Agent using TorchScript LEVEL policy.
    """

    def __init__(self, config, env):
        self.config = config
        self.env = env
        self.device = self.config.get("device", "cpu")

        self.policy = torch.jit.load(self.config.checkpoint).to(self.device)
        self.policy.eval()
        logger.info(f"Loading LEVEL TorchScript policy from {self.config.checkpoint}")


    def run(self):
        obs_buf_dict = self.env.reset()

        while True:
            actor_obs = torch.from_numpy(obs_buf_dict["actor_obs"]).float().to(self.device)
            with torch.no_grad():
                action = self.policy(actor_obs).cpu().numpy()

            obs_buf_dict = self.env.step(action)



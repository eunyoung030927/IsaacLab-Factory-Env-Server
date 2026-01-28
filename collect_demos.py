# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to collect demonstration data from a trained RL-Games agent for BC training."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Collect demonstrations from a trained RL-Games agent.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rl_games_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_last_checkpoint",
    action="store_true",
    help="When no checkpoint provided, use the last saved model. Otherwise use the best saved model.",
)
# Data collection arguments
parser.add_argument("--num_demos", type=int, default=100, help="Number of successful demonstrations to collect.")
parser.add_argument("--max_episode_length", type=int, default=500, help="Maximum steps per episode.")
parser.add_argument(
    "--dataset_dir", type=str, default="./datasets/rl_demos", help="Output directory for the numpy dataset."
)
parser.add_argument(
    "--success_only", action="store_true", default=True, help="Only save successful episodes."
)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import math
import numpy as np
import os
import random
import torch

from rl_games.common import env_configurations, vecenv
from rl_games.common.player import BasePlayer
from rl_games.torch_runner import Runner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config


class DemoCollector:
    """Collects demonstration data from a trained agent and saves as numpy arrays."""

    def __init__(self, dataset_dir: str, env_name: str):
        """Initialize the demo collector.
        
        Args:
            dataset_dir: Directory to save the numpy dataset files.
            env_name: Name of the environment.
        """
        self.dataset_dir = dataset_dir
        self.env_name = env_name
        
        # Create output directory if it doesn't exist
        os.makedirs(dataset_dir, exist_ok=True)
        
        # Global data buffers (all transitions across all episodes)
        self.all_states = []
        self.all_next_states = []
        self.all_actions = []
        self.all_rewards = []
        self.all_dones = []
        
        # Episode buffers for each environment
        self.episode_obs = {}
        self.episode_actions = {}
        self.episode_rewards = {}
        self.episode_dones = {}
        
        # Statistics
        self.total_demos = 0
        self.total_success = 0
        self.total_failures = 0
        self.total_transitions = 0
        
    def reset_episode_buffer(self, env_id: int):
        """Reset the episode buffer for a specific environment."""
        self.episode_obs[env_id] = []
        self.episode_actions[env_id] = []
        self.episode_rewards[env_id] = []
        self.episode_dones[env_id] = []
        
    def add_step(self, env_id: int, obs: np.ndarray, action: np.ndarray, reward: float, done: bool):
        """Add a step to the episode buffer."""
        if env_id not in self.episode_obs:
            self.reset_episode_buffer(env_id)
            
        self.episode_obs[env_id].append(obs)
        self.episode_actions[env_id].append(action)
        self.episode_rewards[env_id].append(reward)
        self.episode_dones[env_id].append(done)
        
    def save_episode(self, env_id: int, success: bool = True):
        """Add episode data to the global buffers."""
        if env_id not in self.episode_obs or len(self.episode_obs[env_id]) < 2:
            return False
        
        obs_array = np.array(self.episode_obs[env_id])
        actions_array = np.array(self.episode_actions[env_id])
        rewards_array = np.array(self.episode_rewards[env_id])
        dones_array = np.array(self.episode_dones[env_id])
        
        # Add transitions to global buffers (excluding last step for proper alignment)
        num_transitions = len(obs_array) - 1
        for i in range(num_transitions):
            self.all_states.append(obs_array[i])
            self.all_next_states.append(obs_array[i + 1])
            self.all_actions.append(actions_array[i])
            self.all_rewards.append(rewards_array[i])
            # Mark last transition of episode as done
            self.all_dones.append(1.0 if i == num_transitions - 1 else 0.0)
        
        self.total_transitions += num_transitions
        self.total_demos += 1
        if success:
            self.total_success += 1
        else:
            self.total_failures += 1
            
        # Reset buffer
        self.reset_episode_buffer(env_id)
        return True
    
    def save_to_numpy(self):
        """Save all collected data to numpy files."""
        if len(self.all_states) == 0:
            print("[WARNING] No data to save!")
            return
        
        # Convert lists to numpy arrays
        states = np.array(self.all_states, dtype=np.float32)
        next_states = np.array(self.all_next_states, dtype=np.float32)
        actions = np.array(self.all_actions, dtype=np.float32)
        rewards = np.array(self.all_rewards, dtype=np.float32)
        dones = np.array(self.all_dones, dtype=np.float32)
        
        # Save to files
        np.save(os.path.join(self.dataset_dir, "states.npy"), states)
        np.save(os.path.join(self.dataset_dir, "next_states.npy"), next_states)
        np.save(os.path.join(self.dataset_dir, "actions.npy"), actions)
        np.save(os.path.join(self.dataset_dir, "rewards.npy"), rewards)
        np.save(os.path.join(self.dataset_dir, "dones.npy"), dones)
        
        print(f"\n[INFO] Saved numpy files to: {self.dataset_dir}")
        print(f"  - states.npy: {states.shape}")
        print(f"  - next_states.npy: {next_states.shape}")
        print(f"  - actions.npy: {actions.shape}")
        print(f"  - rewards.npy: {rewards.shape}")
        print(f"  - dones.npy: {dones.shape}")
        
    def get_stats(self):
        """Get collection statistics."""
        return {
            "total_demos": self.total_demos,
            "total_success": self.total_success,
            "total_failures": self.total_failures,
            "total_transitions": self.total_transitions,
        }


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: dict):
    """Collect demonstrations from a trained RL-Games agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    
    # update agent device to match simulation device
    if args_cli.device is not None:
        agent_cfg["params"]["config"]["device"] = args_cli.device
        agent_cfg["params"]["config"]["device_name"] = args_cli.device

    # randomly sample a seed if seed = -1
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)

    agent_cfg["params"]["seed"] = args_cli.seed if args_cli.seed is not None else agent_cfg["params"]["seed"]
    env_cfg.seed = agent_cfg["params"]["seed"]

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rl_games", agent_cfg["params"]["config"]["name"])
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    
    # find checkpoint
    if args_cli.checkpoint is None:
        run_dir = agent_cfg["params"]["config"].get("full_experiment_name", ".*")
        if args_cli.use_last_checkpoint:
            checkpoint_file = ".*"
        else:
            checkpoint_file = f"{agent_cfg['params']['config']['name']}.pth"
        resume_path = get_checkpoint_path(log_root_path, run_dir, checkpoint_file, other_dirs=["nn"])
    else:
        resume_path = retrieve_file_path(args_cli.checkpoint)

    # wrap around environment for rl-games
    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)
    obs_groups = agent_cfg["params"]["env"].get("obs_groups")
    concate_obs_groups = agent_cfg["params"]["env"].get("concate_obs_groups", True)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rl-games
    env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions, obs_groups, concate_obs_groups)

    # register the environment to rl-games registry
    vecenv.register(
        "IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs)
    )
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

    # load previously trained model
    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = resume_path
    print(f"[INFO]: Loading model checkpoint from: {agent_cfg['params']['load_path']}")

    # set number of actors into agent config
    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs
    
    # create runner from rl-games
    runner = Runner()
    runner.load(agent_cfg)
    
    # obtain the agent from the runner
    agent: BasePlayer = runner.create_player()
    agent.restore(resume_path)
    agent.reset()

    # Initialize demo collector
    collector = DemoCollector(args_cli.dataset_dir, task_name)
    
    # Initialize episode buffers for all environments
    num_envs = env.unwrapped.num_envs
    for env_id in range(num_envs):
        collector.reset_episode_buffer(env_id)
    
    # Track episode steps
    episode_steps = {env_id: 0 for env_id in range(num_envs)}
    
    # reset environment
    obs = env.reset()
    if isinstance(obs, dict):
        obs = obs["obs"]
        
    # required: enables the flag for batched observations
    _ = agent.get_batch_size(obs, 1)
    
    # initialize RNN states if used
    if agent.is_rnn:
        agent.init_rnn()

    print(f"[INFO] Starting data collection...")
    print(f"[INFO] Target: {args_cli.num_demos} demonstrations")
    print(f"[INFO] Max episode length: {args_cli.max_episode_length}")
    print(f"[INFO] Number of parallel environments: {num_envs}")
    print(f"[INFO] Output directory: {args_cli.dataset_dir}")
    
    # Helper function to extract obs tensor
    def get_obs_tensor(obs_data):
        if isinstance(obs_data, dict):
            return obs_data["obs"]
        return obs_data
    
    # Collect demonstrations
    while collector.total_demos < args_cli.num_demos and simulation_app.is_running():
        with torch.inference_mode():
            # Get obs tensor for agent
            obs_tensor = get_obs_tensor(obs)
            
            # convert obs to agent format
            obs_torch = agent.obs_to_torch(obs_tensor)
            
            # agent stepping (deterministic for demo collection)
            actions = agent.get_action(obs_torch, is_deterministic=True)
            
            # Store current obs and actions for all envs
            obs_np = obs_tensor.cpu().numpy() if isinstance(obs_tensor, torch.Tensor) else np.array(obs_tensor)
            actions_np = actions.cpu().numpy() if isinstance(actions, torch.Tensor) else np.array(actions)
            
            for env_id in range(num_envs):
                collector.add_step(
                    env_id,
                    obs_np[env_id].copy(),
                    actions_np[env_id].copy(),
                    0.0,  # reward will be updated
                    False
                )
                episode_steps[env_id] += 1
            
            # env stepping
            obs, rewards, dones, infos = env.step(actions)
            
            # Update rewards
            rewards_np = rewards.cpu().numpy() if isinstance(rewards, torch.Tensor) else np.array(rewards)
            for env_id in range(num_envs):
                if len(collector.episode_rewards[env_id]) > 0:
                    collector.episode_rewards[env_id][-1] = float(rewards_np[env_id])
            
            # Handle terminated episodes
            dones_np = dones.cpu().numpy() if isinstance(dones, torch.Tensor) else np.array(dones)
            
            for env_id in range(num_envs):
                is_done = dones_np[env_id] if len(dones_np.shape) == 1 else dones_np[env_id].any()
                is_timeout = episode_steps[env_id] >= args_cli.max_episode_length
                
                if is_done or is_timeout:
                    # Check if episode was successful (you may need to adjust this based on your environment)
                    # For Factory tasks, success is typically when the task is completed
                    success = is_done and not is_timeout
                    
                    # Save episode
                    if not args_cli.success_only or success:
                        collector.save_episode(env_id, success)
                        stats = collector.get_stats()
                        print(f"[INFO] Demos: {stats['total_demos']}/{args_cli.num_demos} | "
                              f"Success: {stats['total_success']} | Failures: {stats['total_failures']} | "
                              f"Transitions: {stats['total_transitions']}")
                    else:
                        collector.reset_episode_buffer(env_id)
                    
                    episode_steps[env_id] = 0
                    
                    # Check if we have enough demos
                    if collector.total_demos >= args_cli.num_demos:
                        break
            
            # reset rnn state for terminated episodes
            if agent.is_rnn and agent.states is not None:
                for s in agent.states:
                    s[:, dones, :] = 0.0

    # Save all collected data to numpy files
    collector.save_to_numpy()
    
    # Print final statistics
    stats = collector.get_stats()
    print(f"\n[INFO] Data collection complete!")
    print(f"[INFO] Total demonstrations: {stats['total_demos']}")
    print(f"[INFO] Successful: {stats['total_success']}")
    print(f"[INFO] Failures: {stats['total_failures']}")
    print(f"[INFO] Total transitions: {stats['total_transitions']}")
    print(f"[INFO] Dataset saved to: {args_cli.dataset_dir}")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()

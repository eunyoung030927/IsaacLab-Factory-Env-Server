# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""
ZMQ Server for Isaac Lab Factory Environment (Isaac-Factory-PegInsert-Direct-v0)

This script runs an Isaac Lab environment and exposes it via ZMQ for remote evaluation.
The client (e.g., bc.py) can send actions and receive observations/rewards.

Usage:
    # Run from IsaacLab root directory with Isaac Sim Python
    ./isaaclab.sh -p scripts/server/factory_server.py --task Isaac-Factory-PegInsert-Direct-v0 --num_envs 1

Or if using isaaclab directly:
    python factory_server.py --task Isaac-Factory-PegInsert-Direct-v0 --num_envs 1
"""

"""Launch Isaac Sim Simulator first."""
import argparse
import sys

from isaaclab.app import AppLauncher

# Add argparse arguments
parser = argparse.ArgumentParser(description="ZMQ Server for Isaac Lab Factory Environment")
parser.add_argument("--task", type=str, default="Isaac-Factory-PegInsert-Direct-v0", 
                    help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=1, 
                    help="Number of environments to simulate.")
parser.add_argument("--port", type=int, default=5556, 
                    help="ZMQ server port.")
parser.add_argument("--seed", type=int, default=42, 
                    help="Seed for the environment.")

# Append AppLauncher CLI args
AppLauncher.add_app_launcher_args(parser)

# Parse arguments
args_cli = parser.parse_args()

# Launch Omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import gymnasium as gym
import numpy as np
import pickle
import zmq
import torch

# Import Isaac Lab tasks to register environments
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


class FactoryZMQServer:
    """
    ZMQ Server that wraps an Isaac Lab environment.
    Receives commands from clients and returns environment responses.
    """
    
    def __init__(self, task_name: str, num_envs: int = 1, port: int = 5556, seed: int = 42):
        self.task_name = task_name
        self.num_envs = num_envs
        self.port = port
        self.seed = seed
        
        # Create Isaac Lab environment
        print(f"[Server] Creating environment: {task_name}")
        
        # Parse environment configuration
        env_cfg = parse_env_cfg(
            task_name,
            device=args_cli.device if hasattr(args_cli, 'device') else "cuda:0",
            num_envs=num_envs,
            use_fabric=not args_cli.disable_fabric if hasattr(args_cli, 'disable_fabric') else True,
        )
        
        # Create environment with config
        self.env = gym.make(task_name, cfg=env_cfg)
        
        # Get observation and action dimensions
        self.obs_dim = self.env.observation_space.shape[-1] if hasattr(self.env.observation_space, 'shape') else None
        self.act_dim = self.env.action_space.shape[-1] if hasattr(self.env.action_space, 'shape') else None
        
        print(f"[Server] Environment created successfully!")
        print(f"[Server] Observation dim: {self.obs_dim}")
        print(f"[Server] Action dim: {self.act_dim}")
        
        # Setup ZMQ server
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind(f"tcp://*:{port}")
        print(f"[Server] ZMQ Server listening on port {port}...")
        
    def _to_numpy(self, data):
        """Convert torch tensor to numpy array."""
        if isinstance(data, torch.Tensor):
            return data.cpu().numpy()
        elif isinstance(data, dict):
            return {k: self._to_numpy(v) for k, v in data.items()}
        return data
    
    def _process_obs(self, obs):
        """Process observation to numpy format."""
        obs = self._to_numpy(obs)
        # If dict observation, extract the 'policy' or main observation
        if isinstance(obs, dict):
            if 'policy' in obs:
                obs = obs['policy']
            elif 'obs' in obs:
                obs = obs['obs']
        # Squeeze if single env
        if isinstance(obs, np.ndarray) and obs.ndim > 1 and obs.shape[0] == 1:
            obs = obs.squeeze(0)
        return obs.astype(np.float32)
    
    def handle_reset(self):
        """Handle reset command."""
        try:
            obs, info = self.env.reset(seed=self.seed)
            obs = self._process_obs(obs)
            return ("ok", obs)
        except Exception as e:
            print(f"[Server] Reset error: {e}")
            return ("error", str(e))
    
    def handle_step(self, action):
        """Handle step command."""
        try:
            # Convert action to tensor if needed
            if isinstance(action, np.ndarray):
                action = torch.tensor(action, dtype=torch.float32, device=self.env.unwrapped.device)
                if action.ndim == 1:
                    action = action.unsqueeze(0)  # Add batch dimension
            
            # Step environment
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Convert to numpy
            obs = self._process_obs(obs)
            reward = self._to_numpy(reward)
            terminated = self._to_numpy(terminated)
            truncated = self._to_numpy(truncated)
            
            # Squeeze for single env
            if isinstance(reward, np.ndarray) and reward.ndim > 0:
                reward = float(reward.squeeze())
            if isinstance(terminated, np.ndarray) and terminated.ndim > 0:
                terminated = bool(terminated.squeeze())
            if isinstance(truncated, np.ndarray) and truncated.ndim > 0:
                truncated = bool(truncated.squeeze())
            
            # Process info (remove non-serializable items)
            info_clean = {}
            for k, v in info.items():
                try:
                    v_np = self._to_numpy(v)
                    if isinstance(v_np, np.ndarray):
                        info_clean[k] = v_np.tolist() if v_np.size < 100 else "large_array"
                    else:
                        info_clean[k] = v_np
                except:
                    pass
            
            return ("ok", (obs, reward, terminated, truncated, info_clean))
        except Exception as e:
            print(f"[Server] Step error: {e}")
            import traceback
            traceback.print_exc()
            return ("error", str(e))
    
    def handle_close(self):
        """Handle close command."""
        return ("ok", "closed")
    
    def run(self):
        """Main server loop."""
        print("[Server] Server is running. Waiting for connections...")
        print("[Server] Press Ctrl+C to stop.")
        
        step_count = 0
        
        try:
            while simulation_app.is_running():
                # Wait for request with timeout to allow checking simulation status
                if self.socket.poll(timeout=100):  # 100ms timeout
                    # Receive request
                    message = self.socket.recv()
                    cmd, data = pickle.loads(message)
                    
                    # Only log non-step commands or every 100 steps
                    if cmd == "step":
                        step_count += 1
                        if step_count % 100 == 0:
                            print(f"[Server] Step count: {step_count}")
                    else:
                        print(f"[Server] Received command: {cmd}")
                        if cmd == "reset":
                            step_count = 0
                    
                    # Process command
                    if cmd == "reset":
                        response = self.handle_reset()
                    elif cmd == "step":
                        response = self.handle_step(data)
                    elif cmd == "close":
                        response = self.handle_close()
                        self.socket.send(pickle.dumps(response))
                        break
                    elif cmd == "info":
                        response = ("ok", {
                            "obs_dim": self.obs_dim,
                            "act_dim": self.act_dim,
                            "task": self.task_name,
                        })
                    else:
                        response = ("error", f"Unknown command: {cmd}")
                    
                    # Send response
                    self.socket.send(pickle.dumps(response))
                    
        except KeyboardInterrupt:
            print("\n[Server] Shutting down...")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        print("[Server] Cleaning up...")
        try:
            self.env.close()
        except:
            pass
        self.socket.close()
        self.context.term()
        print("[Server] Server stopped.")


def main():
    """Main entry point."""
    print("=" * 60)
    print("  Isaac Lab Factory ZMQ Server")
    print("=" * 60)
    print(f"  Task: {args_cli.task}")
    print(f"  Num Envs: {args_cli.num_envs}")
    print(f"  Port: {args_cli.port}")
    print(f"  Seed: {args_cli.seed}")
    print("=" * 60)
    
    server = FactoryZMQServer(
        task_name=args_cli.task,
        num_envs=args_cli.num_envs,
        port=args_cli.port,
        seed=args_cli.seed,
    )
    
    server.run()


if __name__ == "__main__":
    main()
    # Close sim app
    simulation_app.close()

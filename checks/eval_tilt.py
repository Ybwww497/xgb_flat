"""Tilt test under fixed commands: in vs out of the trained command range.

Training stayed in curriculum stage 0 (vx -1..1, wz +-0.5) for all 3000
iterations; play samples vx up to 2.0 and wz up to 0.7. This script holds
each command fixed for 10 s (16 trials each) and reports body tilt.
Usage: python checks/eval_tilt.py <model.pt>
"""

import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xgb_cc  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

# name, (vx, vy, wz) first 5 s, (vx, vy, wz) last 5 s, in trained range?
CASES = [
  ("stand", (0, 0, 0), (0, 0, 0), True),
  ("fwd 0.5", (0.5, 0, 0), (0.5, 0, 0), True),
  ("fwd 1.0", (1.0, 0, 0), (1.0, 0, 0), True),
  ("back 1.0", (-1.0, 0, 0), (-1.0, 0, 0), True),
  ("side 0.8", (0, 0.8, 0), (0, 0.8, 0), True),
  ("turn 0.5", (0, 0, 0.5), (0, 0, 0.5), True),
  ("fwd1.0+turn0.5", (1.0, 0, 0.5), (1.0, 0, 0.5), True),
  ("switch +1 -> -1", (1.0, 0, 0), (-1.0, 0, 0), True),
  ("switch 1 -> stop", (1.0, 0, 0), (0, 0, 0), True),
  ("fwd 1.5 (out)", (1.5, 0, 0), (1.5, 0, 0), False),
  ("fwd 2.0 (out)", (2.0, 0, 0), (2.0, 0, 0), False),
  ("back 1.5 (out)", (-1.5, 0, 0), (-1.5, 0, 0), False),
  ("turn 0.7 (out)", (0, 0, 0.7), (0, 0, 0.7), False),
]
TRIALS, STEPS, SWITCH = 16, 500, 250
TASK = "Mjlab-Velocity-Flat-XGB"


def main(ckpt: str) -> None:
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env_cfg = load_env_cfg(TASK, play=True)  # play: no push, no obs noise
  env_cfg.scene.num_envs = len(CASES) * TRIALS
  twist = env_cfg.commands["twist"]
  twist.resampling_time_range = (1e9, 1e9)
  twist.rel_standing_envs = twist.rel_heading_envs = twist.rel_forward_envs = 0.0
  twist.heading_command = False
  twist.ranges.heading = None
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
  agent_cfg = load_rl_cfg(TASK)
  runner = (load_runner_cls(TASK))(env, asdict(agent_cfg), device=device)
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  base = env.unwrapped
  term = base.command_manager.get_term("twist")
  robot = base.scene["robot"]
  first = torch.tensor([c[1] for c in CASES], device=device, dtype=torch.float)
  second = torch.tensor([c[2] for c in CASES], device=device, dtype=torch.float)
  first = first.repeat_interleave(TRIALS, 0)
  second = second.repeat_interleave(TRIALS, 0)
  n = env_cfg.scene.num_envs
  max_tilt = torch.zeros(n, device=device)
  tilt_sum = torch.zeros(n, device=device)
  over20 = torch.zeros(n, device=device)
  falls = torch.zeros(n, device=device)
  vel_err = torch.zeros(n, device=device)

  def force(cmd: torch.Tensor) -> None:
    term.vel_command_b[:] = cmd
    term.is_standing_env[:] = False

  force(first)
  obs = env.get_observations()
  with torch.inference_mode():
    for step in range(STEPS):
      cmd = first if step < SWITCH else second
      force(cmd)
      obs, _, dones, _ = env.step(policy(obs))
      force(cmd)
      g = robot.data.projected_gravity_b
      tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
      max_tilt = torch.maximum(max_tilt, tilt)
      tilt_sum += tilt
      over20 += (tilt > 20).float()
      falls += dones.float()
      v = robot.data.root_link_lin_vel_b
      vel_err += (v[:, :2] - cmd[:, :2]).norm(dim=-1)

  print(f"{'case':20s} {'range':5s} {'maxtilt':>8s} {'p95max':>7s} "
        f"{'mean':>6s} {'>20deg%':>8s} {'falls':>6s} {'v_err':>6s}")
  for i, (name, _, _, inside) in enumerate(CASES):
    s = slice(i * TRIALS, (i + 1) * TRIALS)
    mt = max_tilt[s]
    print(f"{name:20s} {'in' if inside else 'OUT':5s} {mt.max():8.1f} "
          f"{mt.quantile(0.95):7.1f} {tilt_sum[s].mean() / STEPS:6.2f} "
          f"{100 * over20[s].mean() / STEPS:8.2f} {int(falls[s].sum()):6d} "
          f"{vel_err[s].mean() / STEPS:6.3f}")
  env.close()


if __name__ == "__main__":
  main(sys.argv[1])

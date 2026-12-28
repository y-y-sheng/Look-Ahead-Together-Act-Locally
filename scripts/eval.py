"""Closed-loop evaluation in RoboFactory: Brain + per-arm Action Experts.

Every decision step:
  1. the Brain reads all agents' current camera views and returns, for each
     arm's view slot, the latent tokens of blocks 8/13/18/23;
  2. each arm's Action Expert samples a 16-step action chunk (DDPM, 100 steps)
     from its own camera/proprioception history, with the Brain latents
     entering only through its guidance adapters;
  3. the 8 actions ``action_pred[2:10]`` are executed directly (joint position
     control; no TOPP or other smoothing), then the loop repeats.

Arms are sampled independently, one after another, from the same seeded RNG.

    python scripts/eval.py --task LiftBarrier --brain_ckpt models/brain/epoch_050.pt \
        --dp_dir models/experts --num_episodes 100 --seed 3000
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections import deque

# SAPIEN's renderer needs the NVIDIA Vulkan ICD; its manifest filename varies by distro.
_icd = os.environ.get("VK_ICD_FILENAMES")
if not _icd or not os.path.isfile(_icd):
    _found = sorted(glob.glob("/usr/share/vulkan/icd.d/nvidia_icd*.json"))
    os.environ["VK_ICD_FILENAMES"] = _found[0] if _found else "/usr/share/vulkan/icd.d/nvidia_icd.json"

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brainpolicy import third_party  # noqa: F401,E402
from brainpolicy import tasks as task_table  # noqa: E402
from brainpolicy.brain.predictor import BrainPredictor  # noqa: E402
from brainpolicy.policy import guidance  # noqa: E402
from brainpolicy.policy.action_expert import ActionExpert  # noqa: E402
from brainpolicy.policy.language import TASK_INSTRUCTIONS  # noqa: E402
import robofactory.tasks  # noqa: F401,E402  (registers the -rf environments)

# Architecture values every released expert was trained with; a checkpoint
# whose saved args disagree is rejected rather than silently rebuilt wrong.
EXPERT_DEFAULTS = {"state_dim": 9, "action_dim": 8, "horizon": 16, "n_obs_steps": 3,
                   "n_action_steps": 8, "cond_slot_dim": 128, "cond_obs_steps": 2}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=sorted(task_table.TASKS))
    p.add_argument("--brain_ckpt", required=True)
    p.add_argument("--dp_dir", required=True, help="directory with dp_<task>_arm<i>.pt")
    p.add_argument("--config", default=None, help="override the task's scene yaml")
    p.add_argument("--num_episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=3000, help="episode i uses seed + i")
    p.add_argument("--max_steps", type=int, default=None, help="env-step budget (default: per task)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no_warmup", action="store_true",
                   help="Skip the throw-away reset before episode 1. Without it the "
                        "first episode's first frame renders slightly differently and "
                        "that episode is not reproducible.")
    p.add_argument("--action_trace", action="store_true",
                   help="Print a hash of every arm's action chunk (determinism checks).")
    p.add_argument("--record_dir", default=None, help="save rollout videos here")
    p.add_argument("--results_json", default=None)
    return p.parse_args()


# -- experts -----------------------------------------------------------------

def load_expert(path: str, device: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    trained = ckpt.get("args") or {}
    for key, value in EXPERT_DEFAULTS.items():
        if key in trained and trained[key] is not None and int(trained[key]) != value:
            raise ValueError(f"{path}: {key}={trained[key]} but this release supports {value}")
    state = ckpt["dp_ema"] if "dp_ema" in ckpt else ckpt["dp"]
    policy = ActionExpert(lang_dim=int(state["lang_proj.weight"].shape[1]))
    policy.load_state_dict(state)
    policy.normalizer.load_state_dict(ckpt["normalizer"])
    policy = policy.to(device).eval()

    adapters = guidance.GuidanceAdapters.from_config(ckpt["gadapt_config"])
    adapters.load_state_dict(ckpt.get("gadapt_ema") or ckpt["gadapt"])
    adapters = adapters.to(device).eval()
    for param in adapters.parameters():
        param.requires_grad_(False)
    guidance.attach(policy, adapters)
    return policy, adapters, [int(l) for l in ckpt["gadapt_config"]["cache_layers"]]


class ArmRunner:
    """Observation history and chunk prediction for one arm."""

    def __init__(self, policy: ActionExpert, adapters, device: str):
        self.policy, self.adapters = policy, adapters
        self.device = torch.device(device)
        self.history = deque(maxlen=policy.n_obs_steps + 1)

    def reset(self):
        self.history.clear()

    def append(self, image: np.ndarray, qpos: np.ndarray):
        head_cam = np.moveaxis(image.astype(np.float32), -1, 0) / 255.0
        agent_pos = np.zeros((self.policy.state_dim,), dtype=np.float32)
        q = np.asarray(qpos, dtype=np.float32)
        agent_pos[: min(len(q), len(agent_pos))] = q[: len(agent_pos)]
        self.history.append({"head_cam": head_cam, "agent_pos": agent_pos})

    def _stacked(self, key: str) -> np.ndarray:
        """Last ``n_obs_steps`` entries, left-padded by repeating the oldest."""
        frames = [obs[key] for obs in self.history]
        n = self.policy.n_obs_steps
        out = np.zeros((n,) + frames[-1].shape, dtype=frames[-1].dtype)
        start = -min(n, len(frames))
        out[start:] = np.asarray(frames[start:])
        if n > len(frames):
            out[:start] = out[start]
        return out

    def predict_chunk(self, image, qpos, latent_layers: np.ndarray):
        """``latent_layers``: this arm's ``[L, k, D]`` Brain latents for the current frame."""
        self.append(image, qpos)
        dtype = self.policy.dtype
        obs = {key: torch.from_numpy(self._stacked(key)).unsqueeze(0).to(self.device, dtype=dtype)
               for key in ("head_cam", "agent_pos")}
        guidance_tokens = torch.from_numpy(np.asarray(latent_layers, dtype=np.float32))
        self.adapters.set_guidance(guidance_tokens.unsqueeze(0).to(self.device, dtype=dtype))
        actions = self.policy.predict_action(obs)["action"].squeeze(0).cpu().numpy()
        return [a.astype(np.float32) for a in actions]


# -- environment -------------------------------------------------------------

def make_env(config_path: str, record_dir=None):
    with open(config_path) as handle:
        env_id = yaml.safe_load(handle)["task_name"] + "-rf"
    env = gym.make(
        env_id, config=config_path, obs_mode="rgb", control_mode="pd_joint_pos",
        render_mode="rgb_array", sensor_configs=dict(shader_pack="default"),
        human_render_camera_configs=dict(shader_pack="default"),
        viewer_camera_configs=dict(shader_pack="default"),
        num_envs=1, sim_backend="cpu", enable_shadow=False,
    )
    if record_dir:
        from robofactory.utils.wrappers.record import RecordEpisodeMA
        env = RecordEpisodeMA(env, record_dir, info_on_video=False, save_trajectory=False,
                              max_steps_per_video=30000)
    return env


def camera_image(obs, arm: int) -> np.ndarray:
    return obs["sensor_data"][f"head_camera_agent{arm}"]["rgb"].squeeze(0).numpy().astype(np.uint8)


def joint_positions(obs, arm: int) -> np.ndarray:
    return obs["agent"][f"panda-{arm}"]["qpos"].squeeze(0).numpy()


def warmup(env, num_arms: int, seed: int = 987654, hold_steps: int = 8):
    env.reset(seed=seed)
    obs = env.get_obs()
    for _ in range(hold_steps):
        hold = {f"panda-{i}": np.concatenate([joint_positions(obs, i)[:7], [1.0]]).astype(np.float32)
                for i in range(num_arms)}
        obs, *_ = env.step(hold)
    env.get_obs()


def run_episode(env, brain: BrainPredictor, arms, max_steps: int, action_trace: bool = False) -> bool:
    obs = env.get_obs()
    n = len(arms)
    for arm in arms:
        arm.reset()
    steps, decision, t0 = 0, 0, time.time()
    while steps < max_steps:
        decision += 1
        images = [camera_image(obs, i) for i in range(n)]
        latents = brain.predict(images)                     # [L, num_images, k, D]
        chunks = [arms[i].predict_chunk(images[i], joint_positions(obs, i), latents[:, i])
                  for i in range(n)]
        if action_trace:
            digest = ",".join(f"a{i}:" + hashlib.sha1(np.ascontiguousarray(np.stack(c), dtype=np.float32)
                                                      .tobytes()).hexdigest()[:12]
                              for i, c in enumerate(chunks))
            print(f"  [trace] iter={decision} step={steps} sha={digest}")

        executed = []
        for j in range(max(len(c) for c in chunks)):
            if steps >= max_steps:
                break
            action = {f"panda-{i}": chunks[i][min(j, len(chunks[i]) - 1)] for i in range(n)}
            executed.append(obs)
            obs, _reward, _terminated, _truncated, info = env.step(action)
            steps += 1
            if info.get("success", False):
                print(f"  success at decision {decision}, step {steps} ({time.time() - t0:.1f}s)")
                return True
        # The next decision sees frames t-2, t-1 (executed) and t (current).
        for past in executed[-(arms[0].policy.n_obs_steps - 1):]:
            for i in range(n):
                arms[i].append(camera_image(past, i), joint_positions(past, i))
    print(f"  failed after {steps} steps ({time.time() - t0:.1f}s)")
    return False


def main():
    args = parse_args()
    np.set_printoptions(suppress=True, precision=5)
    num_arms = task_table.num_arms(args.task)
    config = args.config or task_table.config_path(args.task)
    max_steps = args.max_steps or task_table.max_steps(args.task)

    arms, layers = [], None
    for i in range(num_arms):
        path = os.path.join(args.dp_dir, f"dp_{args.task}_arm{i}.pt")
        policy, adapters, cache_layers = load_expert(path, args.device)
        if layers is not None and cache_layers != layers:
            raise ValueError("arms disagree on the Brain layers they read")
        layers = cache_layers
        arms.append(ArmRunner(policy, adapters, args.device))
        print(f"[arm{i}] {path}")
    brain = BrainPredictor(args.brain_ckpt, layers=layers, device=args.device,
                           task_text=TASK_INSTRUCTIONS[args.task])
    print(f"[brain] {args.brain_ckpt} layers={layers}")

    print(f"[env] {config}")
    env = make_env(config, record_dir=args.record_dir)
    if not args.no_warmup:
        warmup(env, num_arms)

    outcomes = []
    for ep in range(args.num_episodes):
        seed = args.seed + ep
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        print(f"Episode {ep + 1}/{args.num_episodes} (seed={seed})")
        env.reset(seed=seed)
        success = run_episode(env, brain, arms, max_steps, action_trace=args.action_trace)
        outcomes.append({"seed": seed, "success": bool(success)})
        wins = sum(o["success"] for o in outcomes)
        print(f"  {'SUCCESS' if success else 'FAIL'}  [running: {wins}/{ep + 1} = {100 * wins / (ep + 1):.1f}%]")
    env.close()

    wins = sum(o["success"] for o in outcomes)
    print(f"\nResults: {wins}/{len(outcomes)} = {100 * wins / len(outcomes):.1f}% success rate")
    if args.results_json:
        with open(args.results_json, "w") as handle:
            json.dump({"task": args.task, "successes": wins, "episodes": len(outcomes),
                       "outcomes": outcomes}, handle, indent=2)


if __name__ == "__main__":
    main()

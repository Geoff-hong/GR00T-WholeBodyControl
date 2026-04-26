#!/usr/bin/env python3
"""Run a single-motion SONIC eval and dump termination diagnostics."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
if _SCRIPT_DIR in sys.path:
    sys.path.remove(_SCRIPT_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import isaaclab  # noqa: F401
except ImportError:
    print("Isaac Lab is required for this script.", file=sys.stderr)
    raise

import filelock
import numpy as np
import omegaconf
import torch
import yaml

from gear_sonic import train_agent_trl
from gear_sonic.trl.trainer import ppo_trainer
from gear_sonic.trl.utils import common as trl_utils_common
from gear_sonic.utils import config_utils, obs_utils

config_utils.register_rl_resolvers()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(_REPO_ROOT))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion-file", type=Path, required=True)
    parser.add_argument("--smpl-motion-file", type=Path, required=True)
    parser.add_argument("--motion-key", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--use-encoder", type=str, default="smpl")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument(
        "--termination-config",
        type=str,
        default="tracking/eval",
        help="Tracking termination preset name under manager_env/terminations",
    )
    parser.add_argument("--start-from-first-frame", action="store_true", default=False)
    return parser.parse_args()


def load_eval_config(checkpoint_path: Path) -> omegaconf.DictConfig:
    config_path = checkpoint_path.parent / "config.yaml"
    if not config_path.exists():
        config_path = checkpoint_path.parent.parent / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Could not find config.yaml for checkpoint {checkpoint_path}")

    raw = config_path.read_text(encoding="utf-8")
    raw = raw.replace("groot.rl.trl.", "gear_sonic.trl.")
    raw = raw.replace("groot.rl.envs.", "gear_sonic.envs.")
    raw = raw.replace("groot.rl.utils.", "gear_sonic.utils.")
    raw = raw.replace("groot.rl.agents.modules.modules.", "gear_sonic.trl.modules.base_module.")
    raw = raw.replace("groot.rl.agents.", "gear_sonic.trl.")
    raw = raw.replace("groot/rl/data/", "gear_sonic/data/")
    raw = raw.replace("assets/bm/unitree_description/", "assets/robot_description/")
    raw = raw.replace("1215_bones_seed_filtered", "bones_seed_smpl")

    train_config = omegaconf.OmegaConf.load(io.StringIO(raw))
    if train_config.get("eval_overrides") is not None:
        train_config = omegaconf.OmegaConf.merge(train_config, train_config.eval_overrides)
    return train_config


def setup_app(headless: bool, num_envs: int, env_spacing: float, device: str, output_dir: Path):
    try:
        with open("./rl/simulator/isaacsim/.isaacsim_version", encoding="utf-8") as f:
            isaacsim_version = f.read().strip()
    except FileNotFoundError:
        isaacsim_version = "4.5"

    if isaacsim_version == "4.5":
        from isaaclab.app import AppLauncher
    else:
        from omni.isaac.lab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args([])
    args_cli.num_envs = num_envs
    args_cli.seed = 0
    args_cli.env_spacing = env_spacing
    args_cli.output_dir = str(output_dir)
    args_cli.enable_cameras = False
    args_cli.headless = headless
    args_cli.multi_gpu = False
    args_cli.distributed = False
    args_cli.device = device
    args_cli.kit_args = (
        "--/log/level=error --/log/fileLogLevel=error --/log/outputStreamLevel=error --no-window"
    )

    with filelock.FileLock("/tmp/isaaclab_app_launcher.lock"):  # noqa: S108
        app_launcher = AppLauncher(args_cli)
    return app_launcher.app, args_cli


def prepare_config(args: argparse.Namespace) -> omegaconf.DictConfig:
    config = load_eval_config(args.checkpoint)
    with omegaconf.open_dict(config):
        config.checkpoint = str(args.checkpoint)
        config.experiment_dir = str(args.checkpoint.parent)
        config.output_dir = str(args.output_dir)
        config.num_envs = args.num_envs
        config.headless = args.headless
        config.multi_gpu = False
        config.global_rank = 0
        config.seed = int(config.get("seed", 0))
        config.manager_env.config.experiment_dir = str(args.checkpoint.parent)
        config.manager_env.config.save_rendering_dir = str(args.output_dir / "renderings")
        config.manager_env.config.render_results = False
        config.manager_env.config.enable_cameras = False
        config.manager_env.config.env_spacing = float(
            config.manager_env.config.get("env_spacing", 5.0)
        )

        if args.termination_config == "tracking/eval":
            eval_terms = omegaconf.OmegaConf.create(
                {
                    "_target_": config.manager_env.terminations["_target_"],
                    "anchor_pos": config.manager_env.terminations.anchor_pos,
                    "anchor_ori_full": config.manager_env.terminations.anchor_ori_full,
                    "ee_body_pos": config.manager_env.terminations.ee_body_pos,
                    "time_out": config.manager_env.terminations.time_out,
                }
            )
            eval_terms.anchor_pos.params.threshold = 0.25
            eval_terms.anchor_pos.params.threshold_adaptive = False
            eval_terms.anchor_pos.params.down_threshold = 0.25
            eval_terms.anchor_ori_full.params.threshold = 1.0
            eval_terms.ee_body_pos.params.threshold = 0.25
            eval_terms.ee_body_pos.params.threshold_adaptive = False
            eval_terms.ee_body_pos.params.down_threshold = 0.25
            config.manager_env.terminations = eval_terms

        motion_cfg = config.manager_env.commands.motion
        motion_cfg.filter_motion_keys = [args.motion_key]
        motion_cfg.start_from_first_frame = bool(args.start_from_first_frame)
        motion_cfg.motion_lib_cfg.motion_file = str(args.motion_file)
        motion_cfg.motion_lib_cfg.smpl_motion_file = str(args.smpl_motion_file)
        motion_cfg.motion_lib_cfg.multi_thread = False
        motion_cfg.motion_lib_cfg.filter_motion_keys = [args.motion_key]

        if config.get("use_encoder", None) is not None:
            config.use_encoder = args.use_encoder
        else:
            config.use_encoder = args.use_encoder

    encoder_probs = config.manager_env.commands.motion.encoder_sample_probs
    if encoder_probs is not None:
        with omegaconf.open_dict(encoder_probs):
            for encoder in list(encoder_probs.keys()):
                encoder_probs[encoder] = 1.0 if encoder == args.use_encoder else 0.0
    return config


def build_env_and_model(
    config: omegaconf.DictConfig, device: str, args_cli: argparse.Namespace
):
    env = train_agent_trl.create_manager_env(config, device, args_cli)

    module_dim_dict = getattr(config.algo.config, "module_dim", {})
    env.config["obs"]["obs_dims"]["actor_obs"] = env.env.observation_space["policy"].shape[-1]
    env.config["obs"]["obs_dims"]["critic_obs"] = env.env.observation_space["critic"].shape[-1]
    env.config["robot"]["algo_obs_dim_dict"]["actor_obs"] = env.env.observation_space[
        "policy"
    ].shape[-1]
    env.config["robot"]["algo_obs_dim_dict"]["critic_obs"] = env.env.observation_space[
        "critic"
    ].shape[-1]

    example_obs = env.reset(flatten_dict_obs=False)
    for key in env.env.observation_space:
        if key in ["policy", "critic"]:
            continue
        group_dims, group_names, group_total_dim = obs_utils.get_group_term_obs_shape(
            example_obs, key
        )
        env.config["obs"]["group_obs_dims"][key] = group_dims
        env.config["obs"]["group_obs_names"][key] = group_names
        env.config["obs"]["obs_dims"][key] = group_total_dim
        env.config["robot"]["algo_obs_dim_dict"][key] = group_total_dim

    meta_action_dim = env.config.get("meta_action_dim", None)
    if meta_action_dim is not None and meta_action_dim > 0:
        env.config["robot"]["actions_dim"] = meta_action_dim
    else:
        env.config["robot"]["actions_dim"] = env.env.action_space.shape[-1]

    policy = trl_utils_common.custom_instantiate(
        config.algo.config.actor,
        env_config=env.config,
        algo_config=config.algo.config,
        module_dim_dict=module_dim_dict,
        backbone_kwargs={},
        _resolve=False,
    ).to(device)
    value_model = trl_utils_common.custom_instantiate(
        config.algo.config.critic,
        env_config=env.config,
        algo_config=config.algo.config,
        module_dim_dict=module_dim_dict,
        backbone_kwargs={},
        _resolve=False,
    ).to(device)
    model = ppo_trainer.PolicyAndValueWrapper(policy, value_model)

    checkpoint = torch.load(config.checkpoint, map_location=device, weights_only=False)
    if "actor_model_state_dict" in checkpoint:
        state_dict = checkpoint["actor_model_state_dict"]
    elif "policy_state_dict" in checkpoint:
        state_dict = checkpoint["policy_state_dict"]
    else:
        raise KeyError("Checkpoint is missing actor/policy state dict")

    model_uses_std = "std" in model.policy.state_dict()
    checkpoint_has_std = "std" in state_dict
    checkpoint_has_log_std = "log_std" in state_dict
    if model_uses_std and checkpoint_has_log_std and not checkpoint_has_std:
        state_dict["std"] = torch.exp(state_dict.pop("log_std"))
    elif (not model_uses_std) and checkpoint_has_std and not checkpoint_has_log_std:
        state_dict["log_std"] = torch.log(state_dict.pop("std"))
    model.policy.load_state_dict(state_dict)
    model.eval()
    env.reinit_dr()
    return env, model, checkpoint


def tensor_scalar(value):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.item())
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def quat_error_magnitude_local(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    q1 = q1 / torch.linalg.norm(q1, dim=-1, keepdim=True).clamp_min(1e-8)
    q2 = q2 / torch.linalg.norm(q2, dim=-1, keepdim=True).clamp_min(1e-8)
    dot = torch.sum(q1 * q2, dim=-1).abs().clamp_max(1.0)
    return 2.0 * torch.arccos(dot)


def find_raw_env(wrapper_env):
    raw_env = wrapper_env.env
    while hasattr(raw_env, "env") and not hasattr(raw_env, "termination_manager"):
        raw_env = raw_env.env
    return raw_env


def capture_state(env, ee_body_names: list[str]) -> dict:
    motion = env.motion_command
    body_names = list(motion.cfg.body_names)
    ee_indices = [body_names.index(name) for name in ee_body_names if name in body_names]

    anchor_height_error = (
        motion.anchor_pos_w[:, 2] - motion.robot_anchor_pos_w[:, 2]
    ).abs()[0].item()
    anchor_pos_error = torch.norm(motion.anchor_pos_w - motion.robot_anchor_pos_w, dim=-1)[0].item()
    anchor_rot_error = quat_error_magnitude_local(
        motion.anchor_quat_w, motion.robot_anchor_quat_w
    )[0].item()
    body_height_errors = (
        motion.body_pos_relative_w[:, :, 2] - motion.robot_body_pos_w[:, :, 2]
    ).abs()[0]
    ee_height_errors = {
        body_names[i]: float(body_height_errors[i].item()) for i in ee_indices
    }
    return {
        "anchor_height_error": float(anchor_height_error),
        "anchor_pos_error": float(anchor_pos_error),
        "anchor_rot_error": float(anchor_rot_error),
        "body_height_error_max": float(body_height_errors.max().item()),
        "body_pos_error_mean": float(
            torch.norm(motion.body_pos_relative_w - motion.robot_body_pos_w, dim=-1).mean(dim=-1)[
                0
            ].item()
        ),
        "ee_height_errors": ee_height_errors,
        "robot_anchor_pos_w": motion.robot_anchor_pos_w[0].detach().cpu().tolist(),
        "ref_anchor_pos_w": motion.anchor_pos_w[0].detach().cpu().tolist(),
        "episode_length_buf": int(find_raw_env(env).episode_length_buf[0].item()),
        "motion_time_step": int(motion.time_steps[0].item()),
        "motion_start_time_step": int(motion.motion_start_time_steps[0].item()),
    }


def main() -> None:
    args = parse_args()
    os.chdir(args.repo_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(int(args.device.split(":")[-1]))

    config = prepare_config(args)
    simulation_app, args_cli = setup_app(
        headless=args.headless,
        num_envs=args.num_envs,
        env_spacing=float(config.manager_env.config.env_spacing),
        device=args.device,
        output_dir=args.output_dir,
    )
    env, model, checkpoint = build_env_and_model(config, args.device, args_cli)
    raw_env = find_raw_env(env)
    active_terms = list(raw_env.termination_manager.active_terms)
    ee_body_names = list(config.manager_env.terminations.ee_body_pos.params.body_names)

    env.set_is_evaluating(True, global_rank=0)
    obs_dict = env.reset_all(global_rank=0)
    model.policy.init_rollout()
    infer_policy = model.policy.act_inference
    dones = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    records = []
    actual_positions = []
    reference_positions = []
    rewards_trace = []
    first_done_step = None

    for step in range(args.max_steps):
        current_motion_id = int(env.motion_ids[0].item())
        current_motion_key = str(env._motion_lib.curr_motion_keys[current_motion_id])
        pre_state = capture_state(env, ee_body_names)
        actual_positions.append(env.motion_command.robot_body_pos_w[0].detach().cpu().numpy())
        reference_positions.append(env.motion_command.body_pos_w[0].detach().cpu().numpy())

        actions = infer_policy(obs_dict=obs_dict, cur_dones=dones, skip_episode_attnmask=True)
        action_stats = {
            "l2": float(actions[0].norm().item()),
            "max_abs": float(actions[0].abs().max().item()),
            "mean_abs": float(actions[0].abs().mean().item()),
        }

        obs_dict, rewards, dones, extras = env.step({"actions": actions})
        rewards_trace.append(float(rewards[0].item()))
        time_out = bool(extras["time_outs"][0].item())
        terminated = bool(dones[0].item()) and not time_out

        term_now = {
            name: bool(raw_env.termination_manager.get_term(name)[0].item()) for name in active_terms
        }
        log_subset = {}
        for key, value in extras["log"].items():
            if key.startswith("Episode_Termination/") or key.startswith("Metrics/motion/"):
                log_subset[key] = tensor_scalar(value)

        record = {
            "step": step,
            "motion_key": current_motion_key,
            "action_stats": action_stats,
            "reward": float(rewards[0].item()),
            "done": bool(dones[0].item()),
            "time_out": time_out,
            "terminated": terminated,
            "pre_state": pre_state,
            "termination_terms_current_step": term_now,
            "extras_log": log_subset,
            "post_episode_length_buf": int(raw_env.episode_length_buf[0].item()),
            "post_motion_time_step": int(env.motion_command.time_steps[0].item()),
        }
        records.append(record)

        if bool(dones[0].item()):
            first_done_step = step
            break

    motion_num_steps = int(env._motion_lib.get_motion_num_steps(env.motion_ids)[0].item())
    progress_ratio = 0.0
    if first_done_step is None:
        progress_ratio = min(len(records), motion_num_steps) / max(motion_num_steps, 1)
    else:
        progress_ratio = first_done_step / max(motion_num_steps, 1)

    body_names = list(env.motion_command.cfg.body_names)
    payload = {
        "body_names": body_names,
        "motion_keys": [args.motion_key],
        "terminated": [bool(records[-1]["terminated"]) if records else False],
        "progress": [float(progress_ratio)],
        "pred_pos_all": [np.asarray(actual_positions)],
        "gt_pos_all": [np.asarray(reference_positions)],
        "fps": 1.0 / float(raw_env.step_dt),
    }
    payload_path = args.output_dir / "render_debug.pkl"
    with payload_path.open("wb") as f:
        import pickle

        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    summary = {
        "checkpoint": str(args.checkpoint),
        "global_step": int(checkpoint["state"].global_step),
        "motion_key": args.motion_key,
        "dataset_motion_file": str(args.motion_file),
        "dataset_smpl_motion_file": str(args.smpl_motion_file),
        "use_encoder": args.use_encoder,
        "num_envs": args.num_envs,
        "termination_terms": active_terms,
        "motion_num_steps": motion_num_steps,
        "steps_recorded": len(records),
        "first_done_step": first_done_step,
        "progress_ratio": float(progress_ratio),
        "records": records,
        "render_debug": str(payload_path),
        "notes": [
            "pred_pos_all stores actual robot positions.",
            "gt_pos_all stores reference motion positions.",
            "If done=True on step 0, the returned env state is already post-reset.",
        ],
    }
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"summary": str(summary_path), "payload": str(payload_path)}, indent=2))

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

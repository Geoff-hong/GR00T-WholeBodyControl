# SONIC Finetuned Teleop ONNX Export - 2026-04-30

## Summary

Exported three blanket-finetuned SONIC checkpoint choices for the existing
`gear_sonic_deploy` PICO whole-body teleop path. The deployable artifact for
each choice is the universal token `model_encoder.onnx` plus `model_decoder.onnx`.
No C++ deployment code change is required.

## Exported Choices

| Profile | Choice | Source checkpoint | Why |
| --- | --- | --- | --- |
| conservative | `conservative_A_000500` | `logs_rl/TRL_G1_Track/manager/universal_token/all_modes/sonic_release_blanket20_full80_long-20260426204541/model_step_000500.pt` | Preserves original-data retention at release level while improving blanket arm lift. |
| aggressive | `aggressive_B_002000` | `logs_rl/TRL_G1_Track/manager/universal_token/all_modes/sonic_release_blanket20_hardret20_long-20260426205438/model_step_002000.pt` | Best blanket arm-lift/velocity candidate, with weaker original-data retention. |
| optimal | `optimal_B_003500` | `logs_rl/TRL_G1_Track/manager/universal_token/all_modes/sonic_release_blanket20_hardret20_long-20260426205438/model_step_003500.pt` | Best all-around checkpoint from the grid eval: perfect blanket success and best retention balance. |

Metrics basis: `reports/blanket20_checkpoint_grid_eval_20260427.md`.

## Local Export Paths

Deployable bundles:

- `gear_sonic_deploy/policy/finetuned/conservative_A_000500/`
- `gear_sonic_deploy/policy/finetuned/aggressive_B_002000/`
- `gear_sonic_deploy/policy/finetuned/optimal_B_003500/`

Each bundle contains:

- `model_encoder.onnx`
- `model_decoder.onnx`
- `observation_config.yaml`
- `manifest.json`
- `onnx_check_summary.json`

Important deploy compatibility note: these finetuned encoder ONNX files have
encoder input dimension 1751. Their bundle-local `observation_config.yaml`
therefore disables `motion_root_z_position_10frame_step5` and
`motion_root_z_position`. The official release encoder is 1762-D and keeps
those two root-z observations enabled, so do not pair finetuned ONNX files with
`policy/release/observation_config.yaml`.

Local diagnostic exports also exist in each bundle:

- `model_g1.onnx`
- `model_teleop.onnx`
- `model_smpl.onnx`

The diagnostic ONNX files are useful for isolated mode testing, but deployment
uses the universal encoder/decoder pair.

## ONNX Verification

Export command ran in tmux session `sonic_export_finetuned_onnx_20260430` with
`CUDA_VISIBLE_DEVICES=2` and conda env
`/home/chuye_hong/anaconda3/envs/sonic`.

All exported ONNX files were loaded with Python `onnx`, checked with
`onnx.checker.check_model`, and wrote per-file SHA-256 summaries to each
bundle's `onnx_check_summary.json`.

Required deploy hashes:

| Bundle | Encoder SHA-256 | Decoder SHA-256 |
| --- | --- | --- |
| `conservative_A_000500` | `c6ef256f93c91fcaf4ac22428dbe46a63e221a3acc9fa10958b01dcc1a388945` | `2e781c88dc1b0cfd9e3bf1778c1cc64b0f7101efb31af27fb925f15c03148dc1` |
| `aggressive_B_002000` | `9842c8009e5c71c8ba822c504a5f9c196ef390705676922d0cf0a64c41528c90` | `062bc8911e9f7f3c7d75f4a1bf5cf7fddd832c34ca217c09655e9cf0ac167ad7` |
| `optimal_B_003500` | `5dc8885140b0bd96dc830508a2e1963b1e9fca5689d103d126777563dd23fe52` | `5ddaf542072a97a4fef7c1f099df52418f86f333ab2e61106cf6832c3d12bf81` |

## Deployment Mapping

The PICO docs use:

```bash
./deploy.sh --input-type zmq_manager sim
```

For a finetuned policy, add `--cp` and point `--obs-config` to the same bundle:

```bash
cd gear_sonic_deploy
source scripts/setup_env.sh
./deploy.sh \
  --cp policy/finetuned/optimal_B_003500/model \
  --obs-config policy/finetuned/optimal_B_003500/observation_config.yaml \
  --input-type zmq_manager \
  sim
```

Use `real` or the Unitree network interface instead of `sim` for hardware.

The policy file prefix matters: `deploy.sh` appends `_encoder.onnx` and
`_decoder.onnx`, so `--cp policy/finetuned/optimal_B_003500/model` resolves to:

- `policy/finetuned/optimal_B_003500/model_encoder.onnx`
- `policy/finetuned/optimal_B_003500/model_decoder.onnx`

## Why This Covers PICO Whole-Body Teleop

The deployed observation config has `encoder_mode_4` and three encoder modes:

- `g1`, used by planner locomotion.
- `teleop`, used by `VR_3PT`.
- `smpl`, used by `POSE` full-body teleop.

The exported `model_encoder.onnx` is the universal multi-encoder export, and
`model_decoder.onnx` is the shared `g1_dyn` decoder. Therefore the exported
files cover planner mode, VR 3-point mode, and full-body SMPL POSE mode.

## Fresh Deployment Checklist

On a fresh machine:

1. Pull the branch/artifacts with Git LFS enabled.
2. Ensure these bundle files are present under `gear_sonic_deploy/policy/finetuned/`.
3. Ensure the official planner is present:

```bash
python download_from_hf.py --output-dir gear_sonic_deploy
```

This downloads:

- `gear_sonic_deploy/policy/release/model_encoder.onnx`
- `gear_sonic_deploy/policy/release/model_decoder.onnx`
- `gear_sonic_deploy/policy/release/observation_config.yaml`
- `gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx`

The finetuned policy replaces only the policy encoder/decoder pair. The planner
stays the official release planner.

4. Run sim first with `--input-type zmq_manager`.
5. Only after sim looks sane, switch the last deploy argument from `sim` to
`real` or the real network interface.

## Artifact Note

The local checkout also has the official release deployment ONNX and planner
downloaded under `gear_sonic_deploy/` for testing. The custom deploy artifacts
that need to be uploaded are the finetuned bundle files, not the official planner.

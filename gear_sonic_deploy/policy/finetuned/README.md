# Finetuned SONIC Policies for PICO Whole-Body Teleop

These policy bundles are exported from blanket-shaking finetuned PyTorch checkpoints.
They are laid out to match `gear_sonic_deploy/deploy.sh`: pass the bundle prefix
without `_encoder.onnx` or `_decoder.onnx`.

## Bundles

| Bundle | Role | Deploy prefix | Source checkpoint |
| --- | --- | --- | --- |
| `conservative_A_000500` | conservative fallback; preserves original-data retention best | `policy/finetuned/conservative_A_000500/model` | `logs_rl/TRL_G1_Track/manager/universal_token/all_modes/sonic_release_blanket20_full80_long-20260426204541/model_step_000500.pt` |
| `aggressive_B_002000` | strongest blanket arm-lift/velocity candidate | `policy/finetuned/aggressive_B_002000/model` | `logs_rl/TRL_G1_Track/manager/universal_token/all_modes/sonic_release_blanket20_hardret20_long-20260426205438/model_step_002000.pt` |
| `optimal_B_003500` | best all-around current choice | `policy/finetuned/optimal_B_003500/model` | `logs_rl/TRL_G1_Track/manager/universal_token/all_modes/sonic_release_blanket20_hardret20_long-20260426205438/model_step_003500.pt` |

Each deployable bundle contains:

- `model_encoder.onnx`
- `model_decoder.onnx`
- `observation_config.yaml`
- `manifest.json`
- `onnx_check_summary.json`

Important: these finetuned encoder ONNX files have encoder input dimension
1751, so their `observation_config.yaml` disables
`motion_root_z_position_10frame_step5` and `motion_root_z_position`. The
official release encoder is 1762-D and keeps those two root-z observations
enabled; do not copy `policy/release/observation_config.yaml` over a finetuned
bundle.

The universal encoder/decoder pair is what deployment uses. It supports the
PICO mode switch path through `encoder_mode_4` in `observation_config.yaml`:

- `PLANNER` uses the G1 encoder mode.
- `VR_3PT` uses the teleop encoder mode.
- `POSE` uses the SMPL encoder mode.

## Deploy

First make sure the official planner exists. On a fresh deployment checkout:

```bash
python download_from_hf.py --output-dir gear_sonic_deploy
```

Then start the normal three-terminal PICO flow.

Terminal 1, simulated robot:

```bash
source .venv_teleop/bin/activate
python gear_sonic/scripts/run_sim_loop.py
```

Terminal 2, C++ deployment with the optimal finetuned checkpoint:

```bash
cd gear_sonic_deploy
source scripts/setup_env.sh
./deploy.sh \
  --cp policy/finetuned/optimal_B_003500/model \
  --obs-config policy/finetuned/optimal_B_003500/observation_config.yaml \
  --input-type zmq_manager \
  sim
```

For the real robot, replace `sim` with `real` or the robot network interface.

Terminal 3, PICO streamer:

```bash
source .venv_teleop/bin/activate
python gear_sonic/scripts/pico_manager_thread_server.py --manager --vis_vr3pt --vis_smpl
```

To swap policies, only change `--cp` and `--obs-config` to one of the other
bundle directories.

## Safety

Test any new policy in simulation first. On hardware, start suspended or in a
safe support setup, keep a safety operator at the keyboard, and use `O` in the
C++ terminal or `A+B+X+Y` on PICO as the stop command.

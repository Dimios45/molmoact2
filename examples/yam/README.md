# Bimanual YAM — MolmoAct2 closed-loop eval

Run the [`allenai/MolmoAct2-BimanualYAM`](https://huggingface.co/allenai/MolmoAct2-BimanualYAM)
policy on a pair of real I2RT YAM arms, either fully autonomously or with a Meta
Quest operator able to pause, correct, and hand control back (DAgger-style).

Everything needed is in this repo: `vr-teleop-kit` is vendored at
`third_party/vr-teleop-kit/`. The only external pieces are the `i2rt` driver,
the checkpoint, and `adb`.

```
┌─────────────────┐        /act over HTTP        ┌──────────────────────┐
│  GPU box        │◀─────────────────────────────│  YAM NUC             │
│  host_server_   │   3 JPEG frames + 14-D state │  camera server (ZMQ) │
│  yam.py :8202   │─────────────────────────────▶│  policy loop         │
└─────────────────┘   30 actions + dt_ms         │  vr-teleop relay     │
                                                 └──────────┬───────────┘
                                          CAN ┌─────────────┴────┐ USB (adb reverse)
                                              ▼                  ▼
                                     ┌────────────────┐   ┌────────────┐
                                     │ 2× YAM arms    │   │ Meta Quest │
                                     │ 3× RealSense   │   │  (HITL)    │
                                     └────────────────┘   └────────────┘
```

## Quick start

Two commands. The GPU box first:

```bash
bash examples/yam/run/start_server.sh                      # on the GPU box
```

Then, from a **normal terminal** on the NUC (not tmux — see Troubleshooting):

```bash
EPISODES=5 EPISODE_TIME=300 examples/yam/run/run_inference.sh    # autonomous
EPISODES=3 EPISODE_TIME=180 examples/yam/run/run_hitl.sh         # with the Quest
```

Each client script starts everything it needs (camera server, and for HITL the
relay and USB tunnel) and tears it all down on exit.

## Setup, once per machine

**NUC (client).** Builds two venvs: the eval client, and a separate one for the
relay whose `[relay]` extras (aiortc, av, opencv-headless) would otherwise sit
next to `pyrealsense2` and `torch` for no benefit.

```bash
examples/yam/run/setup_client_env.sh
sudo apt install adb        # only for the Quest USB tunnel
```

Override `I2RT=` if the `i2rt` clone is not at `/home/yambox/i2rt`, or `VR_KIT=`
to build against an external vr-teleop-kit checkout instead of the vendored one.

**GPU box (server).** Needs the repo and an environment with `torch` and
`transformers`; see the top-level README. Point the NUC at it by setting
`MOLMOACT_SERVER` in `examples/yam/run/nuc.env`.

**Hardware.** Both arms powered and e-stop released, CAN up (`ip link show`),
3 RealSense cameras on USB 3.

## The two client scripts

Both take the same knobs as environment variables:

| variable | meaning |
|---|---|
| `EPISODES` | how many episodes in the session |
| `EPISODE_TIME` | seconds per episode; `0` = until you stop it |
| `TRANSPORT` | `jpeg` (default) or `raw` |
| `SIM=1` | i2rt MuJoCo sim, no hardware touched |

Anything after the script name is passed through to the launcher, e.g.
`--max-joint-step-rad 0.1`.

### `run_inference.sh` — autonomous

1. Camera server starts, the GPU box is pinged
2. **Type `GO`** to authorise motion. This is *not* the task prompt
3. Arms ramp to the training pose (~3 s)
4. **Type the task instruction**, e.g. `fold the towel`
5. The policy runs, with a live 3-pane camera window
6. End the episode: `y` success / `n` failure / `q` unlabeled, pressed **in the
   cv2 window**; or `Ctrl-C`; or let the time limit hit
7. Next episode re-prompts. `Enter` reuses the last instruction, `q` ends the
   session

Action chunks are prefetched, so inference for chunk N+1 overlaps execution of
chunk N and the arm does not stall between chunks.

### `run_hitl.sh` — with the Quest

Same loop, plus the relay and USB tunnel. **After the relay starts you must go
to the headset:**

1. Browser → `http://127.0.0.1:8443/`
2. Aim the controller laser at **"Start Teleop"** and pull the index trigger.
   Required every run: the relay is fresh each time, and until you click this
   the controllers stream nothing and no button works
3. Squeeze **both grips** once for wrist calibration

Back at the terminal, press **Space** to authorise motion (this launcher takes a
single keypress in cbreak mode, not the typed `GO` the autonomous one wants),
then type the task instruction. Then in VR:

| control | effect |
|---|---|
| **right-B** | pause the policy; the arm holds position |
| **hold grip** | drive that arm and correct it |
| **right-B** again | resume the policy from the corrected pose |

Watch the terminal for `[vr] PAUSED` / `[vr] RESUMING` to confirm each press.
`--episode-time-s` counts **autonomous policy time only**, so a long human
correction cannot time the episode out.

Two constraints:

- **Keep the headset on.** Taking it off suspends the session via the proximity
  sensor and the controllers stop streaming. Tape the sensor for solo testing.
- **Do not enable the in-VR camera panels.** The camera server owns the
  RealSense devices; the relay lazy-opens the same v4l2 devices on a WebRTC
  request and they cannot be shared.

## Configuration

`configs/yam_left.yaml` holds the shared session settings plus the left arm;
`yam_right.yaml` holds only the right arm. Values that are easy to get wrong:

| key | value here | why |
|---|---|---|
| `robot.channel` | left `can1`, right `can0` | **Verified physically on this rig, and the opposite of the i2rt defaults.** Re-confirm with `whoami_arm.py` after any rewiring |
| `sensors.cameras.*.device_id` | pyrealsense2 serials | These are **not** the numbers in `/dev/v4l/by-id`. Get them from `rs-enumerate-devices`, or map by USB bus position |
| `agent.start_joints` | training median | `state_stats.q50` from the checkpoint's `norm_stats.json`, per arm. All-zeros sits below the 1st percentile of the training distribution, and starting there made the policy command almost no motion |
| `agent.park_joints` | all zeros | The mechanical rest pose, used only at shutdown |
| `hz` | 30 | Control rate |
| `max_steps` | 8000 | Backstop only; `EPISODE_TIME` normally ends an episode |
| `eval.molmoact_server` | from `MOLMOACT_SERVER` | Set it in `run/nuc.env`, not here |

The `front_camera` entry plays the model's `top` role. Camera order matters and
must match training: `[top, left, right]`.

## Tools

All read-only unless stated. Stop the eval first — i2rt cannot share a CAN bus
between two processes.

| tool | use |
|---|---|
| `run/arm_health.py` | Per-motor error code, current and temperatures for both arms. Diagnoses a red-blinking arm from the motor's own fault code instead of guessing at the LED. `--watch` to poll |
| `run/whoami_arm.py --channel can0` | Cycles that channel's gripper once so you can see which physical arm it is. Commands the gripper only; the arm holds still |
| `run/bench_throughput.py` | Latency and duty cycle across transport and CUDA-graph settings |
| `run/bench_server.py` | Splits a call into GPU compute versus transport |
| `run/button_probe.py` | Prints the Quest controllers' raw button indices, for when a controller button appears dead |

## Safety

Layered, outermost first:

1. **Driver joint limits.** i2rt clips every command to the MJCF limits with a
   0.15 rad buffer. This sits below our code and cannot be bypassed. It does
   **not** cover the gripper: i2rt explicitly skips it
2. **`GO` gate.** On hardware the launcher blocks until you authorise motion.
   Aborting there de-energizes and exits without ever commanding a position
3. **Per-step clamp.** `--max-joint-step-rad` (default 0.3) caps how far a
   single action may move any joint from its measured position, so one outlier
   action cannot lunge the arm
4. **Sub-step interpolation.** Large moves are split into 0.01 rad increments,
   each on a control tick, bounding joint speed to roughly 0.3 rad/s. This is
   the effective speed governor — see Known issues
5. **Response validation.** NaN, wrong-shape and empty chunks are rejected
   before anything reaches the motors
6. **Shutdown.** Any exit path ramps both arms to `park_joints` and leaves the
   motors enabled and holding. `--power-off-on-exit` de-energizes instead, which
   zeroes all torques and lets the arms sag

There is **no workspace or contact-force limit**. The upstream docs recommend
both; only action, speed and joint limits are implemented here.

Validate in sim first. `SIM=1` uses i2rt MuJoCo robots and touches no hardware.

## Performance

Measured on this rig (NUC to GPU box over Wi-Fi, 360×640 × 3 cameras):

| configuration | round trip | GPU | transport | payload |
|---|---|---|---|---|
| raw frames, no CUDA graph | 0.61 s | 0.30 s | 0.30 s | 2.77 MB |
| **JPEG q95 + CUDA graph** | **0.22 s** | 0.18 s | 0.03 s | 0.08 MB |

Both are on by default. JPEG changes the policy's output by less than its own
run-to-run sampling noise, so the compression is free in accuracy terms.
`num_steps` above 10 buys nothing and costs latency. Concurrency buys nothing
either: the server serializes `predict_action` behind a lock.

## Rollout data

Under `{storage.base_dir}/data/{storage.task_directory}/`:

```
eval/<ts>/                     unlabeled (quit) rollouts
success/<YYYY-MM-DD>/<ts>/
failure/<YYYY-MM-DD>/<ts>/
eval_lerobot_v30/<session_ts>/ LeRobot dataset, if lerobot is installed
```

Each rollout has `episode.h5` (state, next_state, and a `source` tag of
`policy` or `human` so DAgger corrections stay distinguishable) plus one PNG per
camera per step, roughly 0.72 MB per step across all three cameras.

The LeRobot conversion is optional and **cannot run in the client venv**:
`lerobot` requires Python ≥3.12 and the client is pinned to 3.11. The session
reports this in one line and skips it. The raw rollouts are complete on their
own, and `lerobot_convert.py` has its own CLI, so convert later in a 3.12
environment.

## Troubleshooting

**Nothing happens when I press B in VR.** The page's *Start Teleop* button was
not clicked, or the headset came off and suspended the session. Confirm with
`grep xr_frame` on the relay log: no `xr_frame` messages means the controllers
are not streaming. `run/button_probe.py` shows raw button indices.

**`qt.qpa.xcb: could not connect to display`.** Run from a normal terminal, not
tmux, which does not carry `DISPLAY`. The launchers detect an unreachable
display and fall back to headless rather than aborting, but you lose the live
view.

**The live camera window never appears.** Check `eval.live_view_enabled` in the
config, and on the autonomous launcher that you are not passing
`--no-live-view` (that flag exists there only).

**Camera server will not start, "No device connected".** The serials in the
config are pyrealsense2 serials, which differ from the `/dev/v4l/by-id`
numbers. Compare against `rs-enumerate-devices`.

**Server fails with CUDA OOM during graph capture.** A second server is already
running and holding the weights. `pkill -f host_server_yam.py` first;
`start_server.sh` refuses to start a duplicate.

**One arm blinks red, the other is green.** Run `run/arm_health.py`. If all
motors read `normal` it is not a fault: most likely that arm is unloaded or has
lost its command stream. Over-current or over-temperature means it is straining.

**An arm is somewhere unexpected, or a wrist is offset.** `arm_health.py` prints
per-joint positions. A joint far from its commanded value with no fault code is
mechanical: check for cable wrap or an obstruction.

**Arms are mid-air and need to come down.** Do not de-energize, they will drop.
Use the park ramp, or support them by hand before releasing.

## Known issues

- **The policy barely conditions on its cameras.** Blacking out all three
  changes the mean commanded action by less than the measurement floor, and an
  empty instruction performs the same as a real one. Run-to-run sampling noise
  is comparable to the motion commanded. Everything on the client and transport
  side has been verified against the checkpoint's own `config.json` and
  `norm_stats.json`, so the remaining candidates are the server's vision
  preprocessing or the checkpoint itself.
- **Control cadence runs at ~0.7× of 30 Hz.** Sub-step interpolation spreads one
  action across several control ticks. Correcting it to exactly 30 Hz removes
  that interpolation, which raises the joint speed ceiling from ~0.3 rad/s to
  ~9 rad/s and is dangerous at the current clamp. Left as is deliberately; if
  revisited, pair it with a much smaller `--max-joint-step-rad` and validate in
  sim first.

## Layout

```
examples/yam/
├── run/                            entry points and tools
│   ├── start_server.sh             GPU box: serve the checkpoint
│   ├── run_inference.sh            NUC: autonomous session
│   ├── run_hitl.sh                 NUC: Quest human-in-the-loop session
│   ├── setup_client_env.sh         build both venvs
│   ├── nuc.env                     GPU box address and paths
│   ├── arm_health.py               per-motor faults, current, temperature
│   ├── whoami_arm.py               identify which arm is on a CAN channel
│   ├── bench_throughput.py         latency and duty cycle
│   ├── bench_server.py             GPU versus transport split
│   └── button_probe.py             raw Quest button indices
├── launch_molmoact_inference.py    autonomous launcher
├── launch_yaml_eval_molmoact_vr.py human-in-the-loop launcher
├── launch_yaml_eval_molmoact.py    original upstream launcher
├── host_server_yam.py              inference server (runs on the GPU box)
├── molmoact_client.py              /act client and in-process policy
├── camera_server.py / camera_client.py
├── eval_utils.py                   rollout saver, live view, labeling
├── lerobot_convert.py              rollouts to LeRobot v3.0
├── configs/                        yam_left.yaml, yam_right.yaml
└── gello_min/                      trimmed YAM runtime (robot, env, cameras)
```

The `gello_min` runtime is vendored and trimmed from
<https://github.com/williamtsai726/YAM>.

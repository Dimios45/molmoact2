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

**LeRobot conversion (optional, any machine).** A third venv on Python 3.12,
because `lerobot` requires ≥3.12 while the client venv is pinned to 3.11 for
`pyrealsense2` and `i2rt`. Nothing in it touches the robot, so it can live on a
different box entirely.

```bash
uv python install 3.12                       # if you don't have a 3.12 already
uv venv --python 3.12 examples/yam/.venv-lerobot
LR=examples/yam/.venv-lerobot/bin/python

uv pip install --no-config --python $LR \
    "lerobot[dataset] @ git+https://github.com/allenai/lerobot.git@molmoact2-policy" \
    h5py pillow numpy tqdm omegaconf huggingface_hub
```

Three things in that command are load-bearing:

- **`--no-config`** — this repo's `pyproject.toml` points uv at the CUDA-12.1
  PyTorch index for the server's pinned wheels. Inherited here, uv's
  first-index-wins policy refuses to look at PyPI for lerobot's newer `nvidia-*`
  and `cuda-bindings` requirements, and resolution dead-ends. This is the single
  most common way this install fails.
- **the `[dataset]` extra** — plain `lerobot` installs, but `import
  lerobot.datasets` then raises `'datasets' is required but not installed`, so
  conversion fails at the first call.
- **the `git+` spec** — the `molmoact2-policy` branch of the allenai fork, which
  is what the dataset schema in `lerobot_convert.py` targets.

Budget ~7 GB and 15 minutes: lerobot pins a CUDA build of torch and pulls the
whole CUDA runtime even on a box with no usable GPU. `uv pip install
--torch-backend cpu` does **not** avoid this — the pin wins.

Check it took:

```bash
examples/yam/.venv-lerobot/bin/python -c \
  "from lerobot.datasets.lerobot_dataset import LeRobotDataset as D; assert hasattr(D,'finalize'); print('v3.0 OK')"
```

`finalize()` is the v3.0-only call the converter depends on; if it is missing you
have a pre-v3.0 lerobot and the dataset would come out in the old layout. Run
that check from outside the repo root, or `import lerobot` resolves to the bare
`lerobot/` submodule directory instead of the installed package.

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

One line per chunk keeps the terminal readable at ~5 chunks/s:

```
  [  173s left] step   240/8000  chunk 30  rtt 0.23s (gpu 0.15 net 0.08)  0.71MB  clamped x4
```

`rtt` is the whole round trip, split into the server's own reported compute time
(`gpu`) and everything else (`net` — serialize, wire, deserialize), which is what
tells you whether a slow loop is the GPU or the Wi-Fi. `clamped` is a running
count of steps the per-step safety clamp had to limit; a number that climbs fast
means the policy is repeatedly asking for jumps larger than
`--max-joint-step-rad`. Set `MOLMOACT_VERBOSE=1` for the full per-call detail.

Each episode ends with a one-line summary (`ended: timeout | 612 steps in 3:24
(3.0 steps/s)`) and where the rollout was written.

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

Watch the terminal for `>> PAUSED` / `>> RESUMED` to confirm each press.
`--episode-time-s` counts **autonomous policy time only**, so a long human
correction cannot time the episode out — and the per-chunk readout's countdown
therefore only ticks down under policy control. Each rollout ends with the
policy/human step split (`ended: timeout | 391 policy + 1033 human steps in
7:12`), which is the number that says how much the operator had to intervene.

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
| `view_rollout.py` | Replay a rollout in the [Rerun](https://rerun.io/docs/overview/what-is-rerun) viewer — 3 camera streams, 14 joint traces, and policy/human handoffs on one timeline. Safe to run during an eval |
| `run/convert_session.sh` | Convert a finished session to a LeRobot v3.0 dataset |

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
6. **Fault stop.** An exception mid-episode always flushes the rollout and
   `err.md` first, so the trajectory survives. If the exception looks like a
   robot or CAN fault the session then *stops* rather than starting another
   episode into a broken bus, and points you at `arm_health.py`; a policy or
   network error just rolls on to the next episode. `--continue-on-error`
   (autonomous launcher) overrides the stop
7. **Shutdown.** Any exit path ramps both arms to `park_joints` and leaves the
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
eval/<ts>/                     unlabeled rollouts (quit, timeout, or a crash)
success/<YYYY-MM-DD>/<ts>/
failure/<YYYY-MM-DD>/<ts>/
eval_lerobot_v30/<session_ts>/ LeRobot v3.0 dataset
logs/session_<ts>.log          this launcher's terminal output, verbatim
logs/hitl_<ts>.log             same, for the HITL launcher
logs/run_<ts>/                 camera server, relay and viewer logs
```

Each rollout has `episode.h5` (`state`, `next_state`, and a `source` tag of
`policy` or `human` so DAgger corrections stay distinguishable) plus one PNG per
camera per step, roughly 0.72 MB per step across all three cameras. A rollout
that ended in an exception also has `err.md` naming the exception and the step
it died on.

Logs live here rather than in `/tmp` deliberately: the session you most want
logs from is the one that ended in a forced power-off, and a reboot clears
`/tmp`.

### Watching a rollout back — Rerun

`view_rollout.py` replays a rollout into the [Rerun](https://rerun.io/) viewer:
the three camera feeds, both arms' 14 joint traces (commanded overlaid on
measured), and a log line at every policy↔human handoff, all scrubbing on a
shared timeline. Two timelines are logged — `step` (control steps) and `elapsed`
(seconds, from `--fps`).

```bash
CLIENT=examples/yam/.venv/bin/python

# The newest rollout, in a viewer window (needs a display)
$CLIENT examples/yam/view_rollout.py

# A specific one
$CLIENT examples/yam/view_rollout.py \
    yam_eval_runs/data/session/success/2026-08-03/20260803_001949

# A whole session, written to files you can open anywhere
$CLIENT examples/yam/view_rollout.py yam_eval_runs/data/session --all --save session.rrd

# Headless NUC: host it and connect a viewer from your laptop
$CLIENT examples/yam/view_rollout.py --serve
```

`--save` writes a self-contained `.rrd` — copy it off the NUC and `rerun
file.rrd` plays it with no rollout data alongside. Frames are re-encoded to
JPEG q85 on the way in, since Rerun embeds image bytes verbatim and the original
PNGs would make a 5-minute rollout a ~2 GB file; `--image-quality 0` keeps them
lossless, and `--stride 4` thins a long rollout for a quick look.

### LeRobot v3.0 datasets

Conversion runs **out of process**, in `examples/yam/.venv-lerobot`. That is not
a stylistic choice: `lerobot` requires Python ≥3.12 and the client venv is
pinned to 3.11 for `pyrealsense2` and `i2rt`, so `pip install lerobot` there
fails no matter what (it installs as `UNKNOWN-0.0.0`). Build that venv once —
see [Setup](#setup-once-per-machine).

Once it exists, every session converts its labeled rollouts automatically when it
ends. If the venv is absent the session says so in one line and skips it — the
raw rollouts are complete on their own and can be converted at any time:

```bash
examples/yam/run/convert_session.sh                 # labeled rollouts of the default session
examples/yam/run/convert_session.sh --dry-run       # list what would be converted
INCLUDE_EVAL=1 examples/yam/run/convert_session.sh  # also unlabeled ones in eval/
VCODEC=h264 examples/yam/run/convert_session.sh     # if ffmpeg lacks libsvtav1
```

The output is a real [v3.0
dataset](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) — parquet
data shards, mp4 video shards, and `meta/info.json` carrying
`codebase_version: "v3.0"`. That last file is written by `finalize()`, so if it
is missing the dataset is incomplete no matter how much else is on disk; the
converter checks for it and says so. Train straight off the directory:

```bash
--dataset.repo_id=/abs/path/to/eval_lerobot_v30/<ts>
```

Conversion knobs come from the `lerobot:` block of the config the session ran
with (fps, codec, `action_mode`, writer parallelism), so a session converted
later matches one converted inline. `libsvtav1` is smaller but needs an ffmpeg
built with SVT-AV1, which **this NUC does not have** — check with `ffmpeg
-encoders | grep libsvtav1` before switching the config back to it.

### Publishing to the Hub

Same venv as the conversion — `lerobot` already depends on `huggingface_hub`, so
there is nothing extra to install and nothing to choose between.

```bash
examples/yam/.venv-lerobot/bin/hf auth login                      # once

REPO_ID=you/yam-eval examples/yam/run/push_dataset.sh --dry-run   # check first
REPO_ID=you/yam-eval examples/yam/run/push_dataset.sh             # push
```

`push_dataset.py` imports no `lerobot` itself, so the wrapper falls back to the
client venv if the conversion venv is absent — useful for pushing a dataset that
was converted on another machine, but not a decision you have to make.

With no `DATASET=`, the newest dataset under `eval_lerobot_v30/` is used.
Repos are created **private** by default — eval rollouts contain footage of your
workspace — and `PUBLIC=1` overrides that. The `v3.0` tag is created so
lerobot's loaders resolve the dataset by revision.

The uploader refuses to push a dataset whose `meta/info.json` is missing, is not
`v3.x`, or reports zero episodes. That file is written last by `finalize()`, so
its absence means the conversion never completed, and a truncated dataset on the
Hub looks valid right up until someone tries to train on it.

Conversion can push in one shot with `--push-to-hub you/yam-eval`; if the upload
fails the local dataset is kept and you are given the retry command.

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

**A session died and I have no idea why.** `logs/session_<ts>.log` next to the
rollouts holds that run's terminal output including the traceback, and the
rollout's own `err.md` names the exception and the step. `logs/run_<ts>/` has the
camera server and relay logs from the same run. These survive a reboot, which is
the whole reason they are not in `/tmp`.

**The session hangs at "Converting ... to LeRobot v3.0".** It is not hung, but it
used to look that way. Conversion is a subprocess now and its ffmpeg progress
prints live; a multi-camera session genuinely takes minutes. If it exits
non-zero the raw rollouts are untouched — retry with
`examples/yam/run/convert_session.sh`.

**`pip install lerobot` gives `UNKNOWN-0.0.0`.** Two separate causes, and both
bite. It has to be the *client venv's* pip, not a conda one on `PATH`; and even
then it cannot work, because lerobot needs Python ≥3.12 and that venv is 3.11.
Build a 3.12 venv for it instead — see [Setup](#setup-once-per-machine).

**`view_rollout.py` exits with "No DISPLAY".** The Rerun viewer is a native
window. Use `--save out.rrd` and open the file on a machine with a screen, or
`--serve` and connect a viewer over the network.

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
- **`--exec-steps-per-chunk` makes this checkpoint worse.** Re-planning before
  the 30-action chunk finishes leaves the arm repeating the start of a reach and
  never completing it. Hardware A/B, cloth fold, all else equal: full chunks
  gave path/net 15.5 and 6.43 rad of net travel over 11 episodes, versus 26.2
  and 2.72 rad with `--exec-steps-per-chunk 8`. Leave it at 0. Observation
  freshness is already handled by `--adaptive-prefetch` (0.45 s obs age on
  ethernet); the flag improved that only to 0.39 s.
- **Gripper positions can read far outside 0..1.** After the session that ended
  in a motor "error 7", `arm_health.py` reported `j7` at -5.0 (left) and -6.3
  (right) where the convention is 0 closed / 1 open — consistent with the
  gripper motors having lost their zero. Re-home the grippers before trusting
  either the recorded gripper channel or a gripper command. Check with
  `run/arm_health.py` at the start of a session, not after.
- **The USB-CAN adapter enumerates unreliably.** `gs_usb ... Required endpoints
  not found` repeats on boot. If a channel is missing from `ip link show`,
  re-seat the adapter rather than assuming the arm is at fault.
- **Right wrist `j6` sits mechanically offset** by roughly 40°, and the elbows
  draw 6–7 A holding the all-zeros park pose. Neither is a fault code; both are
  load or calibration, and `park_joints` being a high-current pose is worth
  keeping in mind before leaving the arms energized for a long time.

## Layout

```
examples/yam/
├── run/                            entry points and tools
│   ├── start_server.sh             GPU box: serve the checkpoint
│   ├── run_inference.sh            NUC: autonomous session
│   ├── run_hitl.sh                 NUC: Quest human-in-the-loop session
│   ├── setup_client_env.sh         build both venvs
│   ├── convert_session.sh          session -> LeRobot v3.0 dataset
│   ├── push_dataset.sh             dataset -> Hugging Face Hub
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
├── session_log.py                  terminal readout, session log, fault classify
├── view_rollout.py                 replay a rollout in Rerun
├── convert_rollouts.py             conversion CLI (runs in .venv-lerobot)
├── push_dataset.py                 publish a dataset (huggingface_hub only)
├── lerobot_convert.py              rollouts to LeRobot v3.0
├── configs/                        yam_left.yaml, yam_right.yaml
└── gello_min/                      trimmed YAM runtime (robot, env, cameras)
```

The `gello_min` runtime is vendored and trimmed from
<https://github.com/williamtsai726/YAM>.

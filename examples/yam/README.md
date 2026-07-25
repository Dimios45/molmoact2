# Bimanual YAM — MolmoAct2 closed-loop eval

This directory holds the **robot/client side** of MolmoAct2 on a bimanual YAM
setup. The inference **server** (`host_server_yam.py`) loads the
[`allenai/MolmoAct2-BimanualYAM`](https://huggingface.co/allenai/MolmoAct2-BimanualYAM)
checkpoint and serves actions over HTTP; the eval launcher here drives the two
YAM arms, captures the 3-camera observation, queries a policy, executes the
returned action chunk, records each rollout, and (optionally) converts a
labeled session into a LeRobot v3.0 dataset.

It is vendored and trimmed from the reference YAM implementation at
<https://github.com/williamtsai726/YAM> — only the eval-relevant pieces are
kept (teleop, data collection, and the Gello leader-arm code are omitted).

> Hardware-coupled example: it talks to real YAM arms over CAN (via `i2rt`) and
> Intel RealSense cameras. It is meant to run on the workstation wired to the
> robot, not in the dependency-light server environment.

## Layout

```
examples/yam/
├── host_server_yam.py            # inference server (separate; see top-level README §5)
├── launch_yaml_eval_molmoact.py  # eval launcher — main entry point
├── molmoact_client.py            # MolmoAct (HTTP) + MolmoActLocal (in-process) policies
├── camera_server.py              # long-lived ZMQ server owning the 3 RealSense cams
├── camera_client.py              # ZMQ client + standalone live viewer
├── eval_utils.py                 # per-rollout saver, cv2 viewer, labeling, conversion
├── lerobot_convert.py            # raw rollouts -> LeRobot v3.0 dataset
├── start_camera_server.sh        # convenience launcher for camera_server.py
├── requirements.txt
├── configs/
│   ├── yam_left.yaml             # cameras, storage, eval, lerobot + left arm
│   └── yam_right.yaml            # right arm only
└── gello_min/                    # trimmed YAM runtime (robot/env/camera drivers)
```

## Install

```bash
pip install -r examples/yam/requirements.txt
# Plus the two non-PyPI deps (see requirements.txt):
#   i2rt    — YAM CAN/motor driver (required)
#   lerobot — only for the optional dataset conversion
```

Run every command below **from the molmoact2 repo root** (the scripts add
`examples/yam/` to `sys.path`, so `gello_min` and the sibling modules resolve).

## Inference modes

Set `eval.mode` in `configs/yam_left.yaml`:

- **`server`** (default) — POST observations to a running `host_server_yam.py`
  using the `json_numpy` wire protocol. Point `eval.molmoact_server` at the
  server (`host:port`, full URL, or ngrok hostname; `/act` is appended).
  Start the server per the top-level README §5, e.g.
  `uv run python examples/yam/host_server_yam.py --port 8202`.
- **`local`** — load the checkpoint in-process via `transformers` (no server).
  Configure under `eval.local`. bf16 needs ~10–14 GB VRAM, fp32 ~26 GB.

The two policies are interchangeable; the launcher picks one from the config.

## Hardware setup

1. Both YAM arms powered, e-stop released.
2. The 3 RealSense cameras plugged into USB 3; put their serials in
   `configs/yam_left.yaml` under `sensors.cameras`. **Order matters** — the
   model was trained on `[top, left, right]`; here `front_camera` plays the
   `top` role.
3. Bring up CAN and set the camera/CAN interface names in the configs
   (`channel:` — find them with `ip link show`). Disable the motor watchdog so
   the arms don't collapse during long sessions (see the `i2rt` docs / your
   YAM bring-up scripts).

## Run a session

Two terminals when the camera server is enabled (the default).

**Terminal A — camera server (long-lived):**

```bash
bash examples/yam/start_camera_server.sh
# or: python examples/yam/camera_server.py --config examples/yam/configs/yam_left.yaml
```

Wait for `REP bound on tcp://127.0.0.1:5555` / `PUB bound on tcp://127.0.0.1:5556`.
It holds the cameras warm across sessions and feeds the live viewer's PUB
stream so the cv2 window keeps repainting during inference.

**Terminal B — eval:**

```bash
python examples/yam/launch_yaml_eval_molmoact.py \
    --left_config_path  examples/yam/configs/yam_left.yaml \
    --right_config_path examples/yam/configs/yam_right.yaml \
    -n 10
```

`-n 10` runs 10 rollouts. Set `eval.camera_server.enabled: false` to open the
cameras in-process instead (one fewer terminal, but the viewer freezes during
inference).

## What happens per rollout

1. Arms interpolate to `agent.start_joints` — your cue to reset the workspace.
2. Stdin prompts for the task instruction (Enter reuses the previous one).
3. The rollout runs; a 3-pane cv2 window (`YAM Eval`) shows LEFT / FRONT / RIGHT.
4. End it by pressing a key **in the cv2 window**:
   - `y` → success, `n` → failure, `q` → quit (kept unlabeled under `eval/`)
   - or let it hit `max_steps` → you're prompted on stdin afterwards.

`Ctrl-C` is handled: the in-progress rollout is flushed with an `err.md`
marker and any rollouts already labeled this session are still converted.

## Where files land

Under `{storage.base_dir}/data/{storage.task_directory}/`:

```
eval/<ts>/                       # quit / unlabeled rollouts
success/<YYYY-MM-DD>/<ts>/
failure/<YYYY-MM-DD>/<ts>/
eval_lerobot_v30/<session_ts>/   # LeRobot v3.0 dataset (labeled rollouts, end of session)
```

Each rollout has `episode.h5` (joint trajectory + instruction) and one PNG per
camera per frame under `left_rgb/`, `front_rgb/`, `right_rgb/`.

## Key config knobs (`configs/yam_left.yaml`)

| Key | Meaning |
|---|---|
| `eval.mode` | `server` (HTTP) or `local` (in-process). |
| `eval.molmoact_server` | Server address for `mode: server`. |
| `eval.local.*` | Checkpoint / device / dtype for `mode: local`. |
| `eval.camera_server.enabled` | `true` uses the ZMQ camera server; `false` opens cameras in-process. |
| `eval.live_view_enabled` | `false` disables the cv2 window (headless runs). |
| `max_steps` | Per-rollout timeout in control steps. |
| `storage.*` | Output location, instruction, PNG save settings. |
| `lerobot.*` | End-of-session dataset conversion knobs. |

## Camera server, standalone

Sanity-check the cameras independently of the eval loop:

```bash
python examples/yam/camera_client.py --mode sub      # subscribe to the PUB stream
```

## VR (Meta Quest) human-in-the-loop handoff

`launch_yaml_eval_molmoact_vr.py` is a sibling entry point (not a flag on the
launcher above) that adds a DAgger-style pause / teleoperate / resume loop on
top of the same eval session, using the `vr-teleop-kit` WebXR stack (see
`../../vr-teleop-kit/README.md`) for the Quest side.

On the Quest controller: right-**B** pauses the policy (the robot holds its
current position); hold **grip** on either hand to drive that arm directly via
VR teleop/IK; release grip to freeze in place again; right-**B** again resumes
the policy from wherever the arm ended up (a fresh policy inference call is
issued — no stale action chunk is replayed).

### Install (once, on the YAM NUC)

A dedicated client venv (kept separate from the server's uv `.venv` and from
vr-teleop-kit's relay venv, whose `[relay]` extras clash):

```bash
examples/yam/run/setup_client_env.sh
```

This creates `examples/yam/.venv` and installs `requirements.txt` (torch CPU
wheels — the NUC has no GPU), bare `vr-teleop-kit`, and `i2rt`. Override the
checkout locations with `VR_KIT=` / `I2RT=` if they aren't at
`/home/yambox/{vr-teleop-kit,i2rt}`. The relay itself lives in the
vr-teleop-kit venv (`pip install -e "/path/to/vr-teleop-kit[relay]"`).

### Topology

- **4090 GPU box** — `host_server_yam.py` (`examples/yam/run/start_server.sh`).
- **YAM NUC** — camera server, the `vr-teleop-relay`, and
  `launch_yaml_eval_molmoact_vr.py`, all brought up together by
  `examples/yam/run/start_nuc.sh`.
- **Meta Quest** — browser loads the relay's WebXR page over LAN.

> **Camera ownership:** the molmoact2 camera server owns the 3 RealSense
> cameras and both the policy and the on-NUC cv2 viewer read from it. The
> relay lazy-opens cameras only on an in-VR WebRTC request, so leave the
> in-VR camera panels off — otherwise it collides with the camera server for
> the same USB devices. The operator watches the scene via the `YAM Eval`
> cv2 window (and Quest passthrough / direct line of sight).

### Safety + sim-first (do this before ever powering the arms)

`launch_yaml_eval_molmoact_vr.py` has guards so you validate everything
without hardware first:

- `--sim` runs against i2rt MuJoCo sim robots — **no CAN, no hardware
  touched**. Watch the sim arm in `vr-teleop-kit/tools/viewer_client.py`.
- `--no-policy` is a teleop-only sanity loop (no policy, no camera server, no
  4090): the arm holds until you grip to move it. The smallest first test that
  VR control maps sanely to the arm.
- On hardware (no `--sim`) the launcher **blocks and asks you to type `GO`**
  before any motion, and nothing is commanded if you abort. Disable only with
  `--no-require-confirm`.
- `--max-joint-step-rad` (default `0.3`) clamps each policy step so a single
  bad action can't lunge the arm.

**Stage 1 — teleop-only sim** (terminals; needs only the relay + Quest):

```bash
# T1 relay
cd vr-teleop-kit && .venv/bin/vr-teleop-relay
# T2 Quest over USB
adb reverse tcp:8443 tcp:8443
# T3 + T4 watch the sim arms
cd vr-teleop-kit && .venv/bin/python tools/viewer_client.py --arm right --from-id molmoact-vr-eval
cd vr-teleop-kit && .venv/bin/python tools/viewer_client.py --arm left  --from-id molmoact-vr-eval
# T5 the launcher (from molmoact2 root)
export YAM_XML=/home/yambox/i2rt/i2rt/robot_models/arm/yam/yam.xml
examples/yam/.venv/bin/python examples/yam/launch_yaml_eval_molmoact_vr.py \
    --left_config_path examples/yam/configs/yam_left.yaml \
    --right_config_path examples/yam/configs/yam_right.yaml \
    --ws-url ws://127.0.0.1:8443/ws --sim --no-policy -n 1
# Quest browser -> http://127.0.0.1:8443/ -> enter VR -> calibrate -> grip to move.
```

**Stage 2 — full sim** (adds the policy + cameras; still no arm hardware). Also
start the camera server (T0) and the 4090 server, then drop `--no-policy`:

```bash
# T0 camera server
examples/yam/.venv/bin/python examples/yam/camera_server.py --config examples/yam/configs/yam_left.yaml
# T5 launcher (policy drives the SIM arm; right-B/grip to intervene)
examples/yam/.venv/bin/python examples/yam/launch_yaml_eval_molmoact_vr.py \
    --left_config_path examples/yam/configs/yam_left.yaml \
    --right_config_path examples/yam/configs/yam_right.yaml \
    --ws-url ws://127.0.0.1:8443/ws --sim -n 1
```

**Stage 3 — hardware.** Same as Stage 2 **without** `--sim`. The launcher will
prompt for `GO` before the arms move. Keep a hand on the e-stop.

### One-command bring-up (tmux)

Edit `examples/yam/run/nuc.env` once — set `MOLMOACT_SERVER` to the 4090
box's LAN address (the rest is prefilled for this NUC) — then:

```bash
# On the 4090 GPU box:
examples/yam/run/start_server.sh                 # MolmoAct2-BimanualYAM on :8202

# On the YAM NUC (camera server + relay + eval launcher, in one tmux session):
examples/yam/run/start_nuc.sh                    # add -d to start detached
```

`start_nuc.sh` starts the camera server and relay first, waits until both are
listening (ZMQ :5555 and HTTPS :8443), then launches the VR eval. Tear it all
down (arms parked first) with `examples/yam/run/stop_nuc.sh`.

On the **Quest headset:** browser → `https://192.168.0.180:8443/`, accept the
self-signed-cert warning, enter VR, run the wrist-calibration ritual, then
operate as described above.

### Manual bring-up (three panes)

Equivalent to `start_nuc.sh`, if you prefer separate panes. Three
terminals/tmux panes on the NUC:

**Pane A — camera server** (unchanged):

```bash
bash examples/yam/start_camera_server.sh
```

**Pane B — vr-teleop relay** (new). Quest and NUC share Wi-Fi here, so use the
LAN HTTPS transport (not USB `adb reverse`):

```bash
cd /path/to/vr-teleop-kit
mkdir -p certs   # first time only
openssl req -x509 -newkey rsa:4096 -nodes -days 825 \
    -keyout certs/key.pem -out certs/cert.pem \
    -subj "/CN=$(hostname)" \
    -addext "subjectAltName=DNS:$(hostname),DNS:localhost,IP:127.0.0.1,IP:<nuc-lan-ip>"
vr-teleop-relay --host 0.0.0.0 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem
```

**Pane C — the VR-aware eval launcher** (from the molmoact2 repo root):

```bash
export YAM_XML=/path/to/i2rt/i2rt/robot_models/arm/yam/yam.xml   # or an ./i2rt clone
export LEFT_REST_POSE="0,0,0,0,0,0,1.0"    # optional; falls back to configs' start_joints
export RIGHT_REST_POSE="0,0,0,0,0,0,0.0"   # optional
python examples/yam/launch_yaml_eval_molmoact_vr.py \
    --left_config_path  examples/yam/configs/yam_left.yaml \
    --right_config_path examples/yam/configs/yam_right.yaml \
    --ws-url wss://127.0.0.1:8443/ws \
    -n 10
```

(`wss://127.0.0.1` connects locally to the relay in Pane B; the teleop client
skips TLS validation specifically for `localhost`/`127.0.0.1`, so the
self-signed cert doesn't need to be trusted on the NUC itself.)

**Quest headset:** browser → `https://<nuc-lan-ip>:8443/`, accept the
self-signed-cert warning, enter VR, run the one-time wrist-calibration ritual,
then operate as described above.

Rollouts recorded with this launcher tag each step's `source` (`"policy"` or
`"human"`) in `episode.h5`, so DAgger-corrected segments stay distinguishable
from policy-driven ones.

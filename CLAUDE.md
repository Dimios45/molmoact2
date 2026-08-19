# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repo scope

This is a fork of the MolmoAct2 release repo. Upstream provides the inference servers; this fork adds a complete robot-side client for the bimanual YAM.

**Servers** (upstream, run on the GPU box):

- `examples/droid/host_server_droid.py` — FastAPI server for `allenai/MolmoAct2-DROID` (2 cams, 8-D state, `norm_tag="franka_droid"`, port 8000).
- `examples/yam/host_server_yam.py` — same shape for `allenai/MolmoAct2-BimanualYAM` (3 cams `[top, left, right]`, 14-D state, `norm_tag="yam_dual_molmoact2"`, port 8202).

**YAM client** (this fork's work, runs on the NUC wired to the arms). `examples/yam/README.md` is the operational doc and is kept current; read it before changing anything here.

- `examples/yam/launch_molmoact_inference.py` — autonomous rollouts with action-chunk prefetch.
- `examples/yam/launch_yaml_eval_molmoact_vr.py` — the same loop with Meta Quest pause/teleoperate/resume.
- `examples/yam/launch_yaml_eval_molmoact.py` — the original upstream launcher, kept because both of the above import `_build_env` from it.
- `examples/yam/view_rollout.py` — replay a saved rollout in the Rerun viewer (3 camera streams, 14 joint traces, policy/human handoffs).
- `examples/yam/convert_rollouts.py` — LeRobot v3.0 conversion CLI. Runs in `examples/yam/.venv-lerobot` (Python 3.12), not the client venv.
- `examples/yam/push_dataset.py` — publish a converted dataset to the HF Hub. Depends only on `huggingface_hub`, so it runs in the client venv; keep it free of `lerobot` imports.
- `examples/yam/session_log.py` — shared terminal readout, persistent session log, and hardware-fault classification for both launchers.
- `examples/yam/run/` — entry-point scripts (`start_server.sh`, `run_inference.sh`, `run_hitl.sh`, `setup_client_env.sh`, `convert_session.sh`, `push_dataset.sh`) and hardware tools (`arm_health.py`, `whoami_arm.py`, `bench_*.py`, `button_probe.py`).
- `third_party/vr-teleop-kit/` — vendored verbatim from vovw/vr-teleop-kit, Apache 2.0. **Do not edit in place**; fix upstream and re-vendor per its `VENDORED.md`.

Untracked but kept locally:

- `logs/inference_script.py` — DROID Polymetis client bridge; the reference wire-format consumer for DROID.

The `lerobot/` directory is a submodule (`allenai/lerobot-molmoact2`). Note it also shadows the real `lerobot` package as a namespace package, so `importlib.util.find_spec("lerobot")` reports it present even when it is not installed — catch `ImportError` instead.

## Environment

- Python is pinned to 3.11 via `.python-version`; `uv` manages everything.
- Torch wheels come from the CUDA-12.1 PyTorch index (configured in `pyproject.toml` under `[tool.uv.sources]`). Don't relax these pins casually — the model loading code path was validated against torch 2.5.1 / transformers 4.57.x.
- After pulling new commits: `uv sync`. After cloning: also `git submodule update --init --recursive`.

## Common commands

```bash
uv sync                                                                    # install/refresh .venv
uv run python examples/droid/host_server_droid.py --host 0.0.0.0           # DROID server, default port 8000 (bf16)
uv run python examples/yam/host_server_yam.py --host 0.0.0.0               # YAM   server, default port 8202 (bf16)
uv run python examples/droid/host_server_droid.py --dtype float32 --cuda-graph  # full precision + CUDA graphs
uv run hf download allenai/MolmoAct2-DROID                                 # pre-cache DROID (~22 GB)
uv run hf download allenai/MolmoAct2-BimanualYAM                           # pre-cache YAM   (~21 GB)
curl http://<host>:8000/act                                                # DROID health
curl http://<host>:8202/act                                                # YAM   health
```

Useful server flags: `--dtype {bfloat16,float16,float32}` (default bf16; fp32 needs ~96 GB VRAM), `--device cuda:0`, `--cuda-graph` (~2× faster action expert, +~2 GB VRAM, not safe under concurrent calls), `--no-warmup`.

YAM client (its own venv at `examples/yam/.venv`, **not** the repo's `uv` env — it needs `pyrealsense2`, `i2rt` and CPU torch):

```bash
examples/yam/run/setup_client_env.sh                                   # build both venvs (client + relay)
SIM=1 examples/yam/run/run_inference.sh                                # sim: no CAN, no arms
EPISODES=5 EPISODE_TIME=300 examples/yam/run/run_inference.sh          # autonomous on hardware
EPISODES=3 EPISODE_TIME=180 examples/yam/run/run_hitl.sh               # Quest human-in-the-loop
examples/yam/.venv/bin/python examples/yam/run/arm_health.py           # per-motor faults/current/temps
examples/yam/.venv/bin/python examples/yam/run/whoami_arm.py --channel can0   # which arm is on a channel
examples/yam/.venv/bin/python examples/yam/view_rollout.py --save out.rrd      # replay a rollout in Rerun
```

LeRobot conversion has its own venv (`examples/yam/.venv-lerobot`, Python 3.12):

```bash
# Build the venv once (~7 GB). --no-config escapes this repo's CUDA-12.1 torch
# index, without which lerobot's deps are unresolvable; the [dataset] extra is
# required or `import lerobot.datasets` raises at the first conversion call.
uv venv --python 3.12 examples/yam/.venv-lerobot
uv pip install --no-config --python examples/yam/.venv-lerobot/bin/python \
    "lerobot[dataset] @ git+https://github.com/allenai/lerobot.git@molmoact2-policy" \
    h5py pillow numpy tqdm omegaconf huggingface_hub

examples/yam/run/convert_session.sh --dry-run          # what would be converted
examples/yam/run/convert_session.sh                    # write the v3.0 dataset
```

Publishing runs in the same venv (lerobot already pulls `huggingface_hub`):

```bash
REPO_ID=you/yam-eval examples/yam/run/push_dataset.sh --dry-run
REPO_ID=you/yam-eval examples/yam/run/push_dataset.sh
```

There is no test suite or linter wired up in this repo. Validate changes to the YAM client in sim (`SIM=1`) before hardware; the i2rt MuJoCo backend needs no CAN and no arms.

## Wire protocol (`/act`)

Both directions are `json_numpy`-encoded (each server calls `json_numpy.patch()` at import, which monkey-patches the stdlib `json` module so ndarrays round-trip). Each server has its own schema — the endpoint path is the same but the payload shape differs by embodiment.

DROID (`examples/droid/host_server_droid.py`):

- Request: `external_cam` (H,W,3 uint8 RGB), `wrist_cam` (H,W,3 uint8 RGB), `instruction` (str), `state` (8,) float32 = `[q1..q7, gripper]`. Optional: `num_steps` (default 10), `enable_cuda_graph`, `timestamp`.
- Response: `actions` (N, 8) float32 absolute joint positions + gripper, `dt_ms` float.

YAM (`examples/yam/host_server_yam.py`):

- Request: `top_cam`, `left_cam`, `right_cam` (each H,W,3 uint8 RGB — order matters and must match training), `instruction` (str), `state` (14,) float32, plus the same optional fields.
- Response: `actions` (N, D) float32, `dt_ms` float. Action shape is driven by `norm_stats.json`; don't hardcode it.

`logs/inference_script.py` is the DROID reference client (untracked). There's no YAM bridge in this repo; if you write one, mirror the YAM schema above. The bridge is hand-rolled HTTP (`requests.post`), not auto-generated, so server-schema changes need matching client edits.

## Server architecture — non-obvious bits

The MolmoAct2 checkpoints were not released with `bfloat16` or local-snapshot loading in mind. Both `examples/droid/host_server_droid.py` and `examples/yam/host_server_yam.py` apply the same set of upstream workarounds; future changes need to preserve these or a server will silently break:

1. **Snapshot-dir loading.** The model's `predict_action` reads `norm_stats.json` from `config._name_or_path`. Loading by repo id leaves that as a non-path string and crashes at inference time. The server always resolves `snapshot_download(repo_id)` and loads from the local directory.

2. **bf16 patches to upstream `modeling_molmoact2.py`.** `_patch_modeling_for_bf16` rewrites the cached `modeling_molmoact2.py` (both in the snapshot dir and in `~/.cache/huggingface/modules/transformers_modules/*/`, which is the copy `trust_remote_code` actually imports) at startup. Two edits, both idempotent and marked with `# patched_bf16_*` comments:
   - Flow-matching trajectory dtype: hardcoded `torch.float32` → `source_tensor.dtype`.
   - `_to_array`: cast to fp32 before `.numpy()` because numpy has no bf16 dtype.

   These re-apply on every server start, so re-downloading the checkpoint won't permanently break things — but if you bump `transformers` or the upstream repo restructures `modeling_molmoact2.py`, the textual needles can stop matching and you'll see "needle not found" warnings.

3. **`tokenizer_config.json` ships `extra_special_tokens` as a list.** transformers ≥4.46 expects a dict and crashes with `'list' object has no attribute 'keys'`. `AutoProcessor.from_pretrained(..., extra_special_tokens={})` overrides it; the model code only looks these up via `convert_tokens_to_ids` so the empty dict is safe.

4. **Per-instance `_move_inputs_to_device` override.** Upstream moves tensors to the device but doesn't cast floats to the model dtype. With bf16 weights the processor's fp32 `pixel_values` then trips `mat1 and mat2 must have the same dtype`. `Policy.__init__` replaces the bound method with a version that casts floating-point tensors to the model dtype after the device move.

5. **Coarse lock around `predict_action`.** Robot clients poll at ~5 Hz and the action-expert CUDA graphs are not safe under concurrent calls — keep the `threading.Lock()` even if it looks unnecessary.

## Conventions for changes

- Each `examples/<embodiment>/host_server_*.py` is the source of truth for its embodiment's `/act` schema, `NORM_TAG`, and state/camera count. New deployments (SO-100/101, LIBERO) should clone the same template into a new sibling directory and override those constants — don't try to multiplex embodiments behind one server.
- `predict_action`'s mode kwarg differs across checkpoints: the DROID revision uses `action_mode="continuous"` (defaulted), the YAM revision uses `inference_action_mode="continuous"` (required, no default). Each server must use its checkpoint's name — copying the call site verbatim between embodiments will TypeError at warmup.
- Don't edit the cached `modeling_molmoact2.py` directly — extend `_patch_modeling_for_bf16` so the change survives a cache rebuild. The two textual needles only match the DROID snapshot revision: on DROID, `patched_bf16_dtype` no longer matches but `patched_bf16_to_array` still applies; on YAM, both are already fixed upstream and warn "needle not found" — bf16 inference works regardless. Keep the patch code in place so re-downloads of older snapshots still work.
- `logs/inference_script.py` is the DROID Polymetis client bridge (untracked in this branch). It depends on `pyzed.sl`, `cv2`, `requests`, `json_numpy`, and optionally `pandas` for Excel logging — don't introduce server-only deps into it, and don't assume future contributors will have the file.

### YAM client

- **Never change arm motion behaviour as a silent default.** Speed and safety are coupled in non-obvious ways: the sub-step interpolation in `_clamped_step` is what bounds joint speed to ~0.3 rad/s, so "fixing" the control rate to a true 30 Hz raises the ceiling to ~9 rad/s. That was tried, was dangerous on hardware, and was reverted (see the README's Known issues). Anything of that kind belongs behind an opt-in flag, validated in sim.
- **Hardware truth beats config labels.** `can0` is the physical *right* arm on this rig, the opposite of i2rt's defaults, and the mismatch mirrored every state and action for a long time before it was found. Confirm with `run/whoami_arm.py` rather than trusting a name.
- **`agent.start_joints` is the checkpoint's `state_stats.q50`**, not a pose someone liked. All-zeros is below the 1st percentile of the training distribution and the policy goes nearly inert there. `agent.park_joints` (all zeros) is the separate shutdown pose.
- **cv2 here is a Qt5 build that calls `abort()` when it cannot reach a display**, killing the process mid-rollout and leaving the arms wherever they were. Guard any new window with `_display_available()`.
- **i2rt's control thread is non-daemon and only stops inside `close()`.** `threading._shutdown()` joins it *before* `atexit` runs, so cleanup must happen explicitly at the end of `main()`, and the leave-energized path exits via `os._exit(0)`.
- The launchers must keep working headless and in sim: `SIM=1` is the only pre-hardware test available.
- **`lerobot` can never be imported by the launchers.** It requires Python ≥3.12 and the client venv is pinned to 3.11 for `pyrealsense2`/`i2rt`. Conversion goes through `eval_utils.convert_session_subprocess`, which shells out to `examples/yam/.venv-lerobot`. `convert_session_to_lerobot` (in-process) is kept for callers that already have a 3.12 environment — don't wire it back into a launcher.
- **A mid-episode exception must flush the rollout before anything else.** A CAN fault once unwound past the handler and took a 3278-step trajectory with it. `session_log.is_hardware_fault` then decides whether to stop the session (robot/CAN) or continue (policy/network); the markers list is deliberately broad, since a false stop is cheap and a false continue drives a broken bus.
- **Per-call client logging is off by default** (`MOLMOACT_VERBOSE=1` restores it). `MolmoAct.last_latency` carries the numbers instead, and `session_log.log_chunk` renders one line per chunk. If you add logging to the client, route it through `self.log`, not `self.logger`, and add it to **both** `MolmoAct` and `MolmoActLocal`.
- **`lerobot_convert.py` is pinned to no single lerobot version.** The codec argument moved between releases: older `LeRobotDataset.create()` took `vcodec=`, 0.5.x wants `camera_encoder=VideoEncoderConfig(vcodec=...)`. The call site inspects the signature and raises if neither exists, rather than silently encoding with the wrong codec. Verified against lerobot 0.5.2.
- **Publishing lives in the conversion venv**, since `lerobot` already depends on `huggingface_hub`. `push_dataset.py` nonetheless imports no `lerobot` — keep it that way, so `run/push_dataset.sh` can fall back to the client venv for a dataset converted elsewhere. It validates `meta/info.json` before uploading, because `finalize()` writes it last and a truncated dataset on the Hub looks valid until training fails.
- Session logs and helper logs go to `{storage.base_dir}/data/{task_directory}/logs/`, never `/tmp` — a reboot wipes `/tmp`, and the session worth diagnosing is the one that ended in a forced power-off. The tee in `session_log` wraps `sys.stdout` rather than piping through shell `tee`, because the instruction prompt and the HITL launcher's cbreak keypress both need a real tty.

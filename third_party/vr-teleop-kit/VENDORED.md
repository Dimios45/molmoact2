# Vendored: vr-teleop-kit

Copied verbatim from <https://github.com/vovw/vr-teleop-kit> at commit
`2c6b707` (`2c6b707430d341f61fc0bb671371a1e946911fe6`), so this repo can run the Meta Quest
human-in-the-loop stack without a second checkout.

Licensed under Apache 2.0; `LICENSE` is retained unmodified. **No source
changes have been made.** Keep it that way: fix things upstream and re-vendor,
otherwise the next re-vendor silently reverts local edits.

## What is used from here

- `src/vr_teleop_kit/` — the importable package. `lerobot/bi_quest_teleop.py`
  provides `BiQuestTeleoperator`, which `launch_yaml_eval_molmoact_vr.py`
  drives; `relay/` serves the WebXR page and the pose WebSocket.
- `tools/viewer_client.py` — MuJoCo viewer for watching a sim arm.
- `examples/` — upstream's own teleop and recording entry points, kept for
  reference and because `record_bi_yam.py` imports helpers from
  `teleop_bi_yam.py`.

## Two environments, deliberately

The bare package (numpy, mujoco, websockets) installs into the eval client's
venv. The relay extra (fastapi, uvicorn, aiortc, av, opencv-python-headless)
installs into its own venv under this directory, because mixing aiortc/av with
pyrealsense2 and torch risks a dependency clash for no benefit: the launcher
never imports the relay. `examples/yam/run/setup_client_env.sh` sets up both.

## Re-vendoring

    rsync -a --exclude='__pycache__' --exclude='*.pyc' \
        <checkout>/{src,tools,examples,pyproject.toml,LICENSE,README.md,i2rt-build-constraints.txt} \
        third_party/vr-teleop-kit/

then update the commit recorded above.

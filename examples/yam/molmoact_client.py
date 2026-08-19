"""MolmoAct2-BimanualYAM policy clients for the eval launcher.

Two interchangeable policies, both producing an ``{"actions": ndarray}`` dict
from an observation:

* :class:`MolmoAct` — HTTP client that POSTs observations to a running
  ``host_server_yam.py`` (see the sibling file) using the ``json_numpy`` wire
  protocol. This is the lightweight default.
* :class:`MolmoActLocal` — loads the checkpoint in-process via ``transformers``
  (no server). The local-policy internals are kept in sync with
  ``host_server_yam.py``; if the bf16 patch needles or the ``predict_action``
  signature change there, mirror the change here.
"""

from __future__ import annotations

import logging
import io
import os
import threading
import time
from abc import ABC
from typing import Any, Dict, List, Optional

import hf_transfer  # noqa: F401
import json_numpy
import numpy as np
import requests
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from gello_min.logging_utils import get_molmoact_logger

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


class PolicyBase(ABC):
    """Minimal policy interface: ``prepare_input`` -> ``inference`` -> actions."""

    def get_action_horizon(self) -> int:
        raise NotImplementedError

    def prepare_input(self, obs: Dict[str, Any], instruction: str) -> Dict[str, Any]:
        raise NotImplementedError

    def inference(self, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


# Default to a server running on this host (host_server_yam.py default port).
DEFAULT_SERVER = "http://127.0.0.1:8202"

REPO_ID = "allenai/MolmoAct2-BimanualYAM"
NORM_TAG = "yam_dual_molmoact2"
STATE_DIM = 14
DEFAULT_NUM_STEPS = 10


ACTION_HORIZON = 30


def _noop(*_args: Any, **_kwargs: Any) -> None:
    """Swallow a log call. Used for per-inference detail when not verbose."""


def _maybe_jpeg(arr: Any, quality: int) -> Any:
    """Return ``arr`` JPEG-encoded as a 1-D uint8 array, or unchanged if
    ``quality <= 0``.

    json_numpy base64s ndarrays natively, so a 1-D uint8 array of JPEG bytes
    rides the existing wire format with no new payload keys. The server's
    ``_to_pil`` treats 1-D uint8 as an encoded image. Anything that isn't a
    plain HxWx3 frame is passed through untouched.
    """
    if quality <= 0:
        return arr
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] != 3:
        return arr
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a, mode="RGB").save(buf, format="JPEG", quality=quality)
    return np.frombuffer(buf.getvalue(), dtype=np.uint8)


def _swap_arm_halves(v: Any) -> np.ndarray:
    """Exchange the two 7-DOF halves of a 14-D state vector or (N, 14) chunk.

    Kept as an escape hatch, off by default. It was added when mirrored motion
    looked like the checkpoint ordering its 14-D vector [right, left]. The real
    cause was the CAN channels being mapped to the wrong arms in the configs, so
    our own state was [right, left] before it ever reached the model; that is
    fixed at the source now. Applied on the way in and again on the way out, so
    the rest of the pipeline keeps working in [left, right].
    """
    a = np.asarray(v)
    return np.concatenate([a[..., 7:], a[..., :7]], axis=-1)


def _validate_actions(actions: Any, expected_dim: int = 14) -> np.ndarray:
    """Reject malformed action chunks before they can reach the arm.

    Guards the failure mode where a server error or numerical blow-up returns
    NaNs/garbage that would otherwise be commanded straight to the motors.
    """
    a = np.asarray(actions, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != expected_dim:
        raise ValueError(f"/act returned actions of shape {a.shape}; expected (N, {expected_dim})")
    if a.shape[0] == 0:
        raise ValueError("/act returned an empty action chunk")
    if not np.isfinite(a).all():
        raise ValueError("/act returned non-finite actions (NaN/Inf)")
    return a


def _normalize_server_url(server: Optional[str]) -> str:
    """Accept ngrok URLs (``https://...``), bare IPs (``10.0.0.5``), or
    ``host:port`` strings, and return a full ``http(s)://host[:port]/act`` URL.

    - If empty/None, falls back to ``DEFAULT_SERVER``.
    - If no scheme is provided, ``http://`` is prepended (suitable for LAN IPs).
    - Trailing ``/act`` is appended unless the input already ends in ``/act``.
    """
    s = (server or DEFAULT_SERVER).strip().rstrip("/")
    if "://" not in s:
        s = "http://" + s
    if not s.endswith("/act"):
        s = s + "/act"
    return s


class MolmoAct(PolicyBase):
    """HTTP client for ``host_server_yam.py``'s ``/act`` endpoint.

    Two transport optimizations matter on a Wi-Fi link, where 3 raw 360x640
    frames are ~2.8 MB of base64 per request:

    * ``jpeg_quality`` (default 85, ``0`` disables) encodes each frame as JPEG
      and ships it as a 1-D uint8 array, which the server's ``_to_pil``
      decodes. ~25x less payload. Requires a server new enough to decode 1-D
      arrays; set ``MOLMOACT_JPEG=0`` to fall back to raw frames.
    * A persistent :class:`requests.Session` keeps one TCP connection alive
      across calls instead of paying a handshake per inference (costly when
      RTT is tens of ms).

    Overridable from the environment so the transport can be A/B'd without
    editing configs: ``MOLMOACT_JPEG`` (quality, 0=raw).
    """

    def __init__(
        self,
        server: Optional[str] = None,
        jpeg_quality: Optional[int] = None,
        cuda_graph: Optional[bool] = None,
        swap_arms: Optional[bool] = None,
    ):
        self.logger = get_molmoact_logger()
        # Per-call detail is off by default: a chatty client emitted ~15 lines
        # per inference, which buried the episode's own progress. MOLMOACT_VERBOSE=1
        # restores it for debugging a single call.
        self.verbose = os.environ.get("MOLMOACT_VERBOSE", "0") not in ("0", "false", "False")
        self.log = self.logger.info if self.verbose else _noop
        self.url = _normalize_server_url(server)
        self.multi_views = True
        # 30 = the checkpoint's max_action_horizon (config.json), and what the
        # reference deployment runs (--actions_per_chunk 30). The server returns
        # 30 actions per call; executing only 25 silently discarded 17% of every
        # inference.
        self.action_horizon = ACTION_HORIZON

        # Request CUDA-graph capture per call. Measured 0.31s -> 0.18s of GPU
        # time, and the payload flag works even when the server was started
        # without --cuda-graph, so the fast path does not depend on how the
        # operator launched it. Safe because the server serializes
        # predict_action behind a lock (graphs are not concurrency-safe).
        # MOLMOACT_CUDA_GRAPH=0 disables.
        if cuda_graph is None:
            cuda_graph = os.environ.get("MOLMOACT_CUDA_GRAPH", "1") not in ("0", "false", "False")
        self.cuda_graph = bool(cuda_graph)

        if jpeg_quality is None:
            # q95 measured the same wall-clock as q85 (0.215s vs 0.205s, within
            # jitter) while keeping more image fidelity, so default high: the
            # transport is no longer the bottleneck, and compression artifacts
            # are a policy-accuracy risk not worth taking for ~10 ms.
            jpeg_quality = int(os.environ.get("MOLMOACT_JPEG", "95"))
        self.jpeg_quality = int(jpeg_quality)
        # Off by default: the mirroring this compensated for came from the CAN
        # channels being assigned to the wrong arms, which is fixed in the
        # configs. MOLMOACT_SWAP_ARMS=1 re-enables it for A/B comparison.
        if swap_arms is None:
            swap_arms = os.environ.get("MOLMOACT_SWAP_ARMS", "0") not in ("0", "false", "False")
        self.swap_arms = bool(swap_arms)
        # Keep-alive: one connection reused for every /act call.
        self.session = requests.Session()

        # Log configuration
        self.logger.info(f"MolmoAct initialized with URL: {self.url}")
        self.logger.info(f"Multi-views enabled: {self.multi_views}")
        self.logger.info(f"Action horizon: {self.action_horizon}")
        self.logger.info(
            "Transport: keep-alive session, "
            + (f"JPEG q={self.jpeg_quality}" if self.jpeg_quality > 0 else "raw frames")
            + f", cuda_graph={self.cuda_graph}"
            + (", ARM HALVES SWAPPED ([right, left])" if self.swap_arms else "")
        )

    def get_action_horizon(self):
        return self.action_horizon

    def prepare_input(self, obs, instruction):
        self.log("Preparing input for MolmoAct inference")
        self.log(f"Instruction: '{instruction}'")
        # self.log(f"Camera keys - {obs['left_camera_rgb']}, {obs['front_camera_rgb']}, {obs['right_camera_rgb']}")
        self.log(f"State: {obs['joint_positions']}")

        try:
            # Log image information
            if hasattr(obs['left_camera_rgb'], 'shape'):
                self.log(f"Left image shape: {obs['left_camera_rgb'].shape}")
            if hasattr(obs['front_camera_rgb'], 'shape'):
                self.log(f"Front image shape: {obs['front_camera_rgb'].shape}")
            if hasattr(obs['right_camera_rgb'], 'shape'):
                self.log(f"Right image shape: {obs['right_camera_rgb'].shape}")

            input_dict = {
                "left_camera_rgb": obs["left_camera_rgb"],
                "front_camera_rgb": obs["front_camera_rgb"],
                "right_camera_rgb": obs["right_camera_rgb"],
                "instruction": instruction,
                "state": obs["joint_positions"]
            }

            self.log("Input preparation completed successfully")
            return input_dict

        except KeyError as e:
            self.logger.error(f"Missing camera key in observation: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Error preparing input: {e}")
            raise

    def inference(self, input_dict):
        self.log("Starting MolmoAct inference")

        try:
            images = [input_dict["left_camera_rgb"], input_dict["front_camera_rgb"], input_dict["right_camera_rgb"]]
            lang = input_dict["instruction"]
            state = input_dict["state"]

            self.log(f"Processing instruction: '{lang}'")
            self.log(f"Number of images: {len(images)}")
            self.log(f"Number of joints: {len(state)}")

            start_time = time.time()
            response = self.send_request(images, lang, state, self.url)
            request_time = time.time() - start_time

            self.log(f"Server request completed in {request_time:.3f}s")
            self.log(f"Raw actions received: {len(response['actions'])} actions")

            # processed_actions = self.prepare_output(actions)
            # self.log(f"Processed {len(processed_actions)} actions")

            return response

        except Exception as e:
            self.logger.error(f"Error during inference: {e}")
            raise

    # def prepare_output(self, raw_actions):
    #     self.log("Preparing output actions")

    #     try:
    #         result_actions = raw_actions.copy()

    #         if self.invert_gripper:
    #             self.log("Applying gripper inversion")
    #             for i in range(len(raw_actions)):
    #                 action = raw_actions[i]
    #                 result_actions[i] = invert_gripper(action)
    #                 self.logger.debug(f"Action {i}: gripper value inverted")
    #         else:
    #             self.log("No gripper inversion applied")

    #         self.log(f"Output preparation completed: {len(result_actions)} actions")
    #         return result_actions

    #     except Exception as e:
    #         self.logger.error(f"Error preparing output: {e}")
    #         raise

    def send_request(self, images: List[np.ndarray], instruction: str, state: list, server_url: str):
        """
        Send the captured image and instruction to the inference server using json_numpy.
        Returns the action output as received from the server.
        """
        self.log(f"Sending request to server: {server_url}")

        try:
            if not self.multi_views:
                self.log("Using single view mode")
                # Convert PIL image to a NumPy array
                image_np = np.array(images[0])
                self.log(f"Single image shape: {image_np.shape}")

                # Prepare the payload with the image and instruction from the script
                payload = {
                    "image": image_np, # scene cam
                    "instruction": instruction,
                    "state" : state
                }
            else:
                self.log("Using multi-view mode")
                # Convert PIL image to a NumPy array
                left_img_np = np.array(images[0])
                front_img_np = np.array(images[1])
                right_img_np = np.array(images[2])

                self.log(f"Left image shape: {left_img_np.shape}")
                self.log(f"Front image shape: {front_img_np.shape}")
                self.log(f"Right image shape: {right_img_np.shape}")

                # Prepare the payload with the image and instruction from the script.
                # Frames are JPEG-encoded when self.jpeg_quality > 0 (see
                # _maybe_jpeg): ~25x less payload, which dominates latency on Wi-Fi.
                q = self.jpeg_quality
                payload = {
                    "left_cam": _maybe_jpeg(left_img_np, q),
                    "top_cam": _maybe_jpeg(front_img_np, q),
                    "right_cam": _maybe_jpeg(right_img_np, q),
                    "timestamp": time.time(), # add timestamp for debugging
                    "instruction": instruction,
                    "state": _swap_arm_halves(state) if self.swap_arms else state,
                    "normalization_tag": "yam_dual_molmoact2",
                    "enable_cuda_graph": self.cuda_graph,
                }

            self.log("Preparing HTTP request")
            headers = {"Content-Type": "application/json"}

            # Serialize payload
            start_time = time.time()
            serialized_payload = json_numpy.dumps(payload)
            serialize_time = time.time() - start_time
            self.log(f"Payload serialized in {serialize_time:.3f}s")

            # Send request
            start_time = time.time()
            response = self.session.post(server_url, headers=headers, data=serialized_payload)
            request_time = time.time() - start_time

            self.log(f"HTTP request completed in {request_time:.3f}s")
            self.log(f"Response status code: {response.status_code}")

            if response.status_code != 200:
                error_msg = f"Server error: {response.text}"
                self.logger.error(error_msg)
                raise Exception(error_msg)

            # Parse response. Use json_numpy.loads explicitly so ndarrays
            # round-trip, instead of relying on a global json.loads patch.
            start_time = time.time()
            response_data = json_numpy.loads(response.text)
            parse_time = time.time() - start_time
            self.log(f"Response parsed in {parse_time:.3f}s")

            # Validate before anything can be commanded to the arm: a server
            # error or numerical blow-up must not reach the motors as NaNs.
            if isinstance(response_data, dict) and "actions" in response_data:
                acts = _validate_actions(response_data["actions"])
                # Unswap so the launcher still applies [left, right] to the arms.
                response_data["actions"] = _swap_arm_halves(acts) if self.swap_arms else acts
                # One line per inference, so a long episode stays readable. The
                # GPU/transport split is the number that actually diagnoses a
                # slow call, so it is on the summary rather than behind verbose.
                gpu_s = float(response_data.get("dt_ms") or 0.0) / 1000.0
                self.last_latency = {
                    "round_trip_s": request_time,
                    "gpu_s": gpu_s,
                    "transport_s": max(0.0, request_time - gpu_s),
                    "payload_mb": len(serialized_payload) / 1e6,
                    "n_actions": int(acts.shape[0]),
                }

            self.log("Server request completed successfully")
            return response_data

        except requests.exceptions.ConnectionError as e:
            self.logger.error(f"Connection error to server {server_url}: {e}")
            raise
        except requests.exceptions.Timeout as e:
            self.logger.error(f"Request timeout to server {server_url}: {e}")
            raise
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Request error to server {server_url}: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Unexpected error during server request: {e}")
            raise


# ---------------------------------------------------------------------------
# Local in-process MolmoAct (no HTTP server)
# ---------------------------------------------------------------------------
#
# The `_LocalPolicy`, `_patch_modeling_for_bf16`, and `_to_pil` definitions
# below are inlined from the sibling `host_server_yam.py` with the FastAPI
# server bits stripped. Keep this block in sync with that file if the patch
# needles or the `predict_action` signature change.

_local_log = logging.getLogger("molmoact.local")


def _patch_modeling_for_bf16(local_dir: str) -> None:
    """Idempotently rewrite the cached ``modeling_molmoact2.py`` so bf16 works.

    Most current YAM snapshots already ship with these fixes applied
    upstream — in that case both patches will warn "needle not found" and
    bf16 inference works regardless. Keep the function around so a redownload
    of an older snapshot still loads cleanly.
    """
    patches = [
        (
            "device=device,\n            dtype=torch.float32,\n            generator=generator,",
            "device=device,\n"
            "            dtype=source_tensor.dtype,  # patched_bf16_dtype\n"
            "            generator=generator,",
            "patched_bf16_dtype",
        ),
        (
            "return value.detach().cpu().numpy().astype(np.float32, copy=False)",
            "return value.detach().cpu().float().numpy().astype(np.float32, copy=False)  # patched_bf16_to_array",
            "patched_bf16_to_array",
        ),
    ]
    candidates = [os.path.join(local_dir, "modeling_molmoact2.py")]
    modules_root = os.path.expanduser(
        "~/.cache/huggingface/modules/transformers_modules"
    )
    if os.path.isdir(modules_root):
        for sub in os.listdir(modules_root):
            p = os.path.join(modules_root, sub, "modeling_molmoact2.py")
            if os.path.isfile(p):
                candidates.append(p)
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as f:
                src = f.read()
        except OSError:
            continue
        new_src = src
        applied: List[str] = []
        for needle, replacement, marker in patches:
            if marker in new_src:
                continue
            if needle not in new_src:
                _local_log.warning("patch %s: needle not found in %s", marker, path)
                continue
            new_src = new_src.replace(needle, replacement, 1)
            applied.append(marker)
        if new_src != src:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new_src)
            _local_log.info("Applied patches %s in %s", applied, path)


def _to_pil(arr: Any):
    if isinstance(arr, Image.Image):
        return arr.convert("RGB")
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"image must be HxWx3, got shape {a.shape}")
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(a, mode="RGB")


class _LocalPolicy:
    """Holds the loaded MolmoAct model + processor; serializes inference calls."""

    def __init__(
        self,
        repo_id: str,
        device: str,
        dtype: torch.dtype,
        enable_cuda_graph: bool = False,
    ) -> None:
        self.default_cuda_graph = enable_cuda_graph

        local_dir = snapshot_download(repo_id=repo_id)
        _local_log.info("Resolved snapshot dir: %s", local_dir)
        _patch_modeling_for_bf16(local_dir)

        _local_log.info("Loading processor")
        self.processor = AutoProcessor.from_pretrained(
            local_dir, trust_remote_code=True, extra_special_tokens={}
        )

        _local_log.info("Loading model (dtype=%s, device=%s)", dtype, device)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(
                local_dir,
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            .to(device)
            .eval()
        )
        self.device = device

        target_dtype = next(self.model.parameters()).dtype

        def _move_and_cast(
            inputs: Any, dev: Any, _target: torch.dtype = target_dtype
        ) -> dict:
            out: dict = {}
            for key, value in inputs.items():
                if torch.is_tensor(value):
                    value = value.to(dev)
                    if value.is_floating_point() and value.dtype != _target:
                        value = value.to(_target)
                out[key] = value
            return out

        self.model._move_inputs_to_device = _move_and_cast
        self._lock = threading.Lock()

    @torch.inference_mode()
    def predict(
        self,
        top_cam: Any,
        left_cam: Any,
        right_cam: Any,
        instruction: str,
        state: Any,
        num_steps: int = DEFAULT_NUM_STEPS,
        enable_cuda_graph: bool = False,
    ) -> np.ndarray:
        images = [_to_pil(top_cam), _to_pil(left_cam), _to_pil(right_cam)]
        state_f32 = np.asarray(state, dtype=np.float32).reshape(-1)
        if state_f32.shape != (STATE_DIM,):
            raise ValueError(
                f"state must be shape ({STATE_DIM},), got {state_f32.shape}"
            )

        with self._lock:
            out = self.model.predict_action(
                processor=self.processor,
                images=images,
                task=instruction,
                state=state_f32,
                norm_tag=NORM_TAG,
                inference_action_mode="continuous",
                enable_depth_reasoning=False,
                num_steps=num_steps,
                normalize_language=True,
                enable_cuda_graph=enable_cuda_graph,
            )
        raw = out.actions
        if torch.is_tensor(raw):
            raw = raw.detach().to(dtype=torch.float32, device="cpu").numpy()
        actions = np.asarray(raw, dtype=np.float32)
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        return actions


class MolmoActLocal(PolicyBase):
    """In-process MolmoAct policy. Drop-in replacement for :class:`MolmoAct` (HTTP)."""

    def __init__(
        self,
        repo_id: str = REPO_ID,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        num_steps: int = DEFAULT_NUM_STEPS,
        enable_cuda_graph: bool = False,
        warmup: bool = True,
    ) -> None:
        self.logger = get_molmoact_logger()
        # Same quiet-by-default detail logging as MolmoAct; MOLMOACT_VERBOSE=1
        # restores the per-call chatter.
        self.verbose = os.environ.get("MOLMOACT_VERBOSE", "0") not in ("0", "false", "False")
        self.log = self.logger.info if self.verbose else _noop
        self.multi_views = True
        # 30 = the checkpoint's max_action_horizon (config.json), and what the
        # reference deployment runs (--actions_per_chunk 30). The server returns
        # 30 actions per call; executing only 25 silently discarded 17% of every
        # inference.
        self.action_horizon = ACTION_HORIZON
        self.num_steps = int(num_steps)
        self.enable_cuda_graph = bool(enable_cuda_graph)

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if dtype not in dtype_map:
            raise ValueError(
                f"dtype must be one of {sorted(dtype_map)}, got {dtype!r}"
            )

        self.log(
            f"MolmoActLocal: loading {repo_id} (device={device}, dtype={dtype})"
        )
        self.policy = _LocalPolicy(
            repo_id=repo_id,
            device=device,
            dtype=dtype_map[dtype],
            enable_cuda_graph=self.enable_cuda_graph,
        )
        self.log(
            f"MolmoActLocal ready. action_horizon={self.action_horizon}, "
            f"num_steps={self.num_steps}, enable_cuda_graph={self.enable_cuda_graph}"
        )

        if warmup:
            self._warmup()

    def _warmup(self) -> None:
        self.log("MolmoActLocal warmup ...")
        t0 = time.time()
        dummy = np.zeros((180, 320, 3), dtype=np.uint8)
        try:
            self.policy.predict(
                top_cam=dummy,
                left_cam=dummy,
                right_cam=dummy,
                instruction="warmup",
                state=np.zeros(STATE_DIM, dtype=np.float32),
                num_steps=self.num_steps,
                enable_cuda_graph=self.enable_cuda_graph,
            )
        except Exception:
            self.logger.exception("MolmoActLocal warmup failed (continuing)")
            return
        self.log(f"MolmoActLocal warmup OK ({time.time() - t0:.1f}s)")

    def get_action_horizon(self) -> int:
        return self.action_horizon

    def prepare_input(self, obs: dict, instruction: str) -> dict:
        self.log(
            f"Preparing input for MolmoActLocal (instruction: '{instruction}')"
        )
        try:
            return {
                "left_camera_rgb": obs["left_camera_rgb"],
                "front_camera_rgb": obs["front_camera_rgb"],
                "right_camera_rgb": obs["right_camera_rgb"],
                "instruction": instruction,
                "state": obs["joint_positions"],
            }
        except KeyError as e:
            self.logger.error(f"Missing key in observation: {e}")
            raise

    def inference(self, input_dict: dict) -> dict:
        t0 = time.time()
        actions = self.policy.predict(
            top_cam=input_dict["front_camera_rgb"],
            left_cam=input_dict["left_camera_rgb"],
            right_cam=input_dict["right_camera_rgb"],
            instruction=input_dict["instruction"],
            state=input_dict["state"],
            num_steps=self.num_steps,
            enable_cuda_graph=self.enable_cuda_graph,
        )
        self.log(
            f"Local inference completed in {time.time() - t0:.3f}s "
            f"({len(actions)} actions)"
        )
        return {"actions": actions}
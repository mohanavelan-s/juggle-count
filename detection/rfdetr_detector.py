"""RF-DETR object detector wrapper for single-class juggling ball detection with safe TorchScript caching."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import ColorRange, DEFAULT_BALL_COLORS, DetectionConfig, resolve_cache_dir, resolve_resource_path
from detection.ball_detector import (
    BallDetection,
    BaseBallDetector,
    DetectionResult,
    RejectedCandidate,
    _compute_skin_mask,
    _deduplicate_detections,
    classify_patch_color,
)
from detection.hand_detector import HandDetection
from utils.logging import setup_logging


logger = setup_logging("jugglecount.rfdetr")

_CACHE_SCHEMA_VERSION = 1
_SESSION_LOCK = threading.Lock()
# Maps compatibility key -> (RFDETRInference model, class_names, is_custom_model, predict_lock)
_SESSION_PREDICTORS: Dict[str, Tuple[Any, Dict[int, str], bool, threading.Lock]] = {}


def _rfdetr_pkg_signature() -> str:
    try:
        ver = importlib.metadata.version("rfdetr")
    except Exception:
        ver = "unknown"
    try:
        import rfdetr.detr as detr_mod

        st = Path(detr_mod.__file__).stat()
        return f"{ver}:{st.st_size}:{st.st_mtime_ns}"
    except Exception:
        return ver


def _file_fingerprint(path: Path) -> Dict[str, Any]:
    st = path.stat()
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            hasher.update(chunk)
    return {
        "resolved_path": str(path.resolve()),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "sha256": hasher.hexdigest(),
    }


def _cuda_index(device: str) -> int:
    if device.startswith("cuda:"):
        try:
            return int(device.split(":", 1)[1])
        except Exception:
            return 0
    return 0


def _torch_env_signature(device: str) -> Dict[str, Any]:
    import torch

    cuda_cap = None
    gpu_name = None
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = _cuda_index(device)
        try:
            cuda_cap = list(torch.cuda.get_device_capability(idx))
            gpu_name = torch.cuda.get_device_name(idx)
        except Exception:
            cuda_cap = None
    return {
        "platform": platform.machine(),
        "torch_version": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "rfdetr_pkg": _rfdetr_pkg_signature(),
        "device": device,
        "gpu_name": gpu_name,
        "cuda_capability": cuda_cap,
    }


def clear_rfdetr_session_cache() -> None:
    """Clear in-process cached RF-DETR predictors (useful for tests/reloading)."""
    with _SESSION_LOCK:
        _SESSION_PREDICTORS.clear()


class RFDETRBallDetector(BaseBallDetector):
    """RF-DETR detector supporting fine-tuned single-class 'ball' checkpoints and COCO baseline audit."""

    name = "rfdetr"

    def __init__(
        self,
        config: DetectionConfig,
        device: str = "cpu",
        color_profiles: Optional[Dict[str, ColorRange]] = None,
        allow_coco_audit: bool = False,
        auto_warmup: Optional[bool] = None,
    ) -> None:
        self.config = config
        self.device = device
        self.color_profiles = color_profiles or DEFAULT_BALL_COLORS
        self.allow_coco_audit = allow_coco_audit
        self._model = None
        self._predict_lock = threading.Lock()
        self._is_custom_model = False
        self._class_names: Dict[int, str] = {}
        self._warmed_up = False
        self.startup_profile: Dict[str, Any] = {
            "cache_mode": "none",
            "cache_hit_session": False,
            "cache_hit_disk": False,
            "cache_fallback_reason": None,
            "ckpt_load_ms": 0.0,
            "trace_ms": 0.0,
            "jit_load_ms": 0.0,
            "warmup_ms": 0.0,
            "total_init_ms": 0.0,
        }
        self._load_model()
        do_warmup = config.warmup_inference if auto_warmup is None else auto_warmup
        if do_warmup and self.is_ready:
            self.warmup()

    @property
    def is_ready(self) -> bool:
        return (self._is_custom_model or self.allow_coco_audit) and self._model is not None

    @property
    def is_custom_model(self) -> bool:
        return self._is_custom_model

    def _compat_spec(self, path: Optional[Path]) -> Tuple[str, Dict[str, Any]]:
        variant = (self.config.rfdetr_variant or "nano").lower().strip()
        file_fp = _file_fingerprint(path) if (path is not None and path.exists()) else {"resolved_path": "coco"}
        env_sig = _torch_env_signature(self.device)
        spec = {
            "schema_version": _CACHE_SCHEMA_VERSION,
            "checkpoint": file_fp,
            "variant": variant,
            "allow_coco_audit": bool(self.allow_coco_audit),
            "env": env_sig,
        }
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:20]
        return digest, spec

    def _try_load_disk_cache(self, cache_key: str, spec: Dict[str, Any]) -> Optional[Any]:
        cache_dir = resolve_cache_dir(self.config.model_cache_dir)
        ts_path = cache_dir / f"rfdetr_{cache_key}.ts.pt"
        meta_path = cache_dir / f"rfdetr_{cache_key}.meta.json"
        if not ts_path.exists() or not meta_path.exists():
            return None

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.startup_profile["cache_fallback_reason"] = f"corrupt_meta:{exc}"
            return None

        if meta.get("compat_spec") != spec:
            self.startup_profile["cache_fallback_reason"] = "compat_mismatch"
            return None

        try:
            import torch
            from rfdetr.detr import RFDETR, RFDETRInference
            from rfdetr.models import PostProcess

            t0 = time.perf_counter()
            loaded_ts = torch.jit.load(str(ts_path), map_location=self.device)
            loaded_ts.eval()
            jit_ms = (time.perf_counter() - t0) * 1000.0
            self.startup_profile["jit_load_ms"] = round(jit_ms, 1)

            variant = (self.config.rfdetr_variant or "nano").lower().strip()
            import rfdetr  # type: ignore

            cls_map = {
                "nano": rfdetr.RFDETRNano,
                "small": rfdetr.RFDETRSmall,
                "base": rfdetr.RFDETRBase,
            }
            model_cls = cls_map.get(variant, rfdetr.RFDETRNano)
            config_cls = getattr(model_cls, "model_config_cls", None)
            if config_cls is None:
                # Retrieve Pydantic config class cleanly from rfdetr.config
                from rfdetr.config import RFDETRBaseConfig, RFDETRNanoConfig, RFDETRSmallConfig

                cfg_map = {"nano": RFDETRNanoConfig, "small": RFDETRSmallConfig, "base": RFDETRBaseConfig}
                config_cls = cfg_map.get(variant, RFDETRNanoConfig)

            mc = config_cls(**meta["model_config"])
            res = int(meta["resolution"])
            cnames = list(meta["class_names"])

            snap = object.__new__(RFDETR)
            snap.model_config = mc
            snap.means = list(meta["means"])
            snap.stds = list(meta["stds"])

            mh = type("_CachedModelHolder", (), {})()
            mh.device = torch.device(self.device)
            mh.resolution = res
            mh.class_names = cnames
            mh.args = type("_Args", (), {"num_classes": mc.num_classes})()
            mh.postprocess = PostProcess(num_select=int(meta.get("num_select", 300)))
            mh.model = None
            mh.inference_model = loaded_ts

            snap.model = mh
            snap._is_optimized_for_inference = True
            snap._has_warned_about_not_being_optimized_for_inference = False
            snap._optimized_has_been_compiled = True
            snap._optimized_batch_size = 1
            snap._optimized_resolution = res
            snap._optimized_dtype = torch.float32
            snap._optimized_inplace = False

            pred = RFDETRInference._from_owned_model(snap)
            self._class_names = {i: str(v).lower() for i, v in enumerate(cnames)}
            self._is_custom_model = bool(meta.get("is_custom_model", True))

            if not isinstance(loaded_ts, torch.jit.ScriptModule):
                raise RuntimeError("Cached artifact is not a valid TorchScript ScriptModule")

            self.startup_profile["cache_hit_disk"] = True
            self.startup_profile["cache_mode"] = "disk_torchscript"
            logger.info("Loaded validated RF-DETR TorchScript cache (%s) in %.1fms", ts_path.name, jit_ms)
            return pred
        except Exception as exc:
            self.startup_profile["cache_fallback_reason"] = f"cache_load_failed:{exc}"
            logger.warning("RF-DETR TorchScript cache invalid (%s); falling back to fresh load.", exc)
            try:
                ts_path.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    def _save_disk_cache(self, cache_key: str, spec: Dict[str, Any], pred: Any) -> None:
        try:
            import torch

            native = getattr(pred, "_native_model", None)
            if native is None or getattr(native, "model", None) is None:
                return
            inf_mod = getattr(native.model, "inference_model", None)
            if not isinstance(inf_mod, torch.jit.ScriptModule):
                return

            cache_dir = resolve_cache_dir(self.config.model_cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            ts_path = cache_dir / f"rfdetr_{cache_key}.ts.pt"
            meta_path = cache_dir / f"rfdetr_{cache_key}.meta.json"
            tmp_ts = cache_dir / f"rfdetr_{cache_key}.ts.tmp"
            tmp_meta = cache_dir / f"rfdetr_{cache_key}.meta.tmp"

            frozen = torch.jit.freeze(inf_mod.eval())
            torch.jit.save(frozen, str(tmp_ts))
            meta = {
                "compat_spec": spec,
                "resolution": int(native.model.resolution),
                "means": list(native.means),
                "stds": list(native.stds),
                "class_names": list(getattr(native.model, "class_names", ["ball"])),
                "is_custom_model": bool(self._is_custom_model),
                "num_select": int(getattr(native.model.postprocess, "num_select", 300)),
                "model_config": native.model_config.model_dump(mode="json"),
            }
            tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            os.replace(tmp_ts, ts_path)
            os.replace(tmp_meta, meta_path)
            logger.info("Saved RF-DETR TorchScript cache artifact: %s", ts_path.name)
        except Exception as exc:
            logger.warning("Could not persist RF-DETR TorchScript cache: %s", exc)

    def _load_model(self) -> None:
        t_start = time.perf_counter()
        model_path_str = self.config.rfdetr_model_path
        if not model_path_str and not self.allow_coco_audit:
            return

        path = resolve_resource_path(model_path_str)
        if path is not None and not path.exists() and not self.allow_coco_audit:
            return
        resolved_model_arg = str(path) if (path is not None and path.exists()) else model_path_str

        try:
            cache_key, spec = self._compat_spec(path)

            # 1. In-process session cache (avoids reloading/retracing across restarts in same session)
            if self.config.enable_model_cache:
                with _SESSION_LOCK:
                    cached = _SESSION_PREDICTORS.get(cache_key)
                if cached is not None:
                    self._model, self._class_names, self._is_custom_model, self._predict_lock = cached
                    self._warmed_up = True
                    self.startup_profile["cache_hit_session"] = True
                    self.startup_profile["cache_mode"] = "session_memory"
                    self.startup_profile["total_init_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
                    return

            # 2. Persistent disk TorchScript cache
            if self.config.enable_model_cache and path is not None and path.exists():
                cached_pred = self._try_load_disk_cache(cache_key, spec)
                if cached_pred is not None:
                    self._model = cached_pred
                    with _SESSION_LOCK:
                        _SESSION_PREDICTORS[cache_key] = (
                            self._model,
                            dict(self._class_names),
                            self._is_custom_model,
                            self._predict_lock,
                        )
                    self.startup_profile["total_init_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
                    return

            # 3. Cold build + TorchScript compile/save fallback
            import rfdetr  # type: ignore

            variant = (self.config.rfdetr_variant or "nano").lower().strip()
            cls_map = {
                "nano": rfdetr.RFDETRNano,
                "small": rfdetr.RFDETRSmall,
                "base": rfdetr.RFDETRBase,
            }
            model_cls = cls_map.get(variant, rfdetr.RFDETRNano)
            kwargs: Dict[str, object] = {"device": self.device}
            if resolved_model_arg:
                kwargs["pretrain_weights"] = resolved_model_arg
                kwargs["num_classes"] = 1
                self._is_custom_model = True
            else:
                self._is_custom_model = False

            t_ckpt0 = time.perf_counter()
            base_model = None
            if resolved_model_arg and hasattr(rfdetr, "RFDETR") and hasattr(rfdetr.RFDETR, "from_checkpoint"):
                try:
                    base_model = rfdetr.RFDETR.from_checkpoint(resolved_model_arg, device=self.device)
                except Exception:
                    base_model = None
            if base_model is None:
                try:
                    base_model = model_cls(**kwargs)
                except Exception:
                    if self.device != "cpu":
                        logger.warning("RF-DETR load failed on %s; retrying on CPU.", self.device)
                        self.device = "cpu"
                        kwargs["device"] = "cpu"
                        base_model = model_cls(**kwargs)
                    else:
                        raise
            self.startup_profile["ckpt_load_ms"] = round((time.perf_counter() - t_ckpt0) * 1000.0, 1)

            names = getattr(base_model, "class_names", None)
            if isinstance(names, dict):
                self._class_names = {int(k): str(v).lower() for k, v in names.items()}
            elif isinstance(names, (list, tuple)):
                self._class_names = {i: str(v).lower() for i, v in enumerate(names)}

            t_tr0 = time.perf_counter()
            if hasattr(base_model, "inference"):
                try:
                    if self.config.enable_model_cache and path is not None and path.exists():
                        # Build serializable TorchScript snapshot once so subsequent launches skip tracing completely
                        pred = base_model.inference(compile=True, compile_backend="torchscript")
                        self._save_disk_cache(cache_key, spec, pred)
                        self._model = pred
                    else:
                        self._model = base_model.inference()
                    self.startup_profile["cache_mode"] = "cold_traced_torchscript"
                except Exception:
                    self._model = base_model
                    self.startup_profile["cache_mode"] = "cold_eager_fallback"
            else:
                self._model = base_model
                self.startup_profile["cache_mode"] = "cold_eager"
            self.startup_profile["trace_ms"] = round((time.perf_counter() - t_tr0) * 1000.0, 1)

            if self.config.enable_model_cache and self._model is not None:
                with _SESSION_LOCK:
                    _SESSION_PREDICTORS[cache_key] = (
                        self._model,
                        dict(self._class_names),
                        self._is_custom_model,
                        self._predict_lock,
                    )
        except Exception as exc:
            logger.error("Failed to initialize RF-DETR detector: %s", exc)
            self._model = None
            self._is_custom_model = False
        finally:
            self.startup_profile["total_init_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)

    def _fallback_to_cpu(self, reason: str) -> bool:
        if self.device == "cpu":
            return False
        logger.warning("RF-DETR GPU execution failed on %s (%s); switching safely to CPU.", self.device, reason)
        self.startup_profile["cache_fallback_reason"] = f"gpu_runtime_fallback:{reason}"
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        self.device = "cpu"
        self._model = None
        self._warmed_up = False
        self._load_model()
        return self.is_ready

    def warmup(self, frame_shape: Tuple[int, int, int] = (720, 1280, 3)) -> float:
        """Execute warm-up inference passes so JIT/CUDA kernels are ready before live frames arrive."""
        if not self.is_ready or self._model is None:
            return 0.0
        if self._warmed_up:
            return float(self.startup_profile.get("warmup_ms", 0.0))

        t0 = time.perf_counter()
        dummy_rgb = np.zeros(frame_shape, dtype=np.uint8)
        with self._predict_lock:
            try:
                passes = 2 if self.device.startswith("cuda") else 1
                for _ in range(passes):
                    _ = self._model.predict(dummy_rgb, threshold=0.5)
                if self.device.startswith("cuda"):
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.synchronize(_cuda_index(self.device))
            except Exception as exc:
                if self._fallback_to_cpu(str(exc)):
                    _ = self._model.predict(dummy_rgb, threshold=0.5)
                else:
                    raise
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._warmed_up = True
        self.startup_profile["warmup_ms"] = round(elapsed_ms, 1)
        return elapsed_ms

    def detect_with_debug(
        self,
        frame: np.ndarray,
        hands: Optional[Dict[str, HandDetection]] = None,
        known_centers: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> DetectionResult:
        if not self.is_ready or self._model is None:
            return DetectionResult()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        thresh = min(self.config.rfdetr_confidence, self.config.min_candidate_confidence)
        with self._predict_lock:
            try:
                sv_dets = self._model.predict(rgb, threshold=thresh)
            except Exception as exc:
                if self._fallback_to_cpu(str(exc)):
                    sv_dets = self._model.predict(rgb, threshold=thresh)
                else:
                    raise

        fh, fw = frame.shape[:2]
        accepted: List[BallDetection] = []
        rejected: List[RejectedCandidate] = []

        if sv_dets is None or len(sv_dets) == 0:
            return DetectionResult()

        xyxy = sv_dets.xyxy
        confs = sv_dets.confidence
        class_ids = sv_dets.class_id

        for idx in range(len(xyxy)):
            conf = float(confs[idx]) if confs is not None else 0.5
            cls_id = int(class_ids[idx]) if class_ids is not None else 0
            cls_name = self._class_names.get(cls_id, "ball" if self._is_custom_model else "")

            if not self._is_custom_model:
                # COCO audit mode: RF-DETR uses COCO 1-indexed/0-indexed names ("sports ball")
                if cls_name and "ball" not in cls_name:
                    continue
                if not cls_name and cls_id not in (32, 37):
                    continue

            x1, y1, x2, y2 = [float(v) for v in xyxy[idx]]
            ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
            ix2, iy2 = min(fw, int(round(x2))), min(fh, int(round(y2)))
            w, h = max(1, ix2 - ix1), max(1, iy2 - iy1)
            cx, cy = ix1 + 0.5 * w, iy1 + 0.5 * h
            radius = 0.25 * (w + h)
            aspect = max(w, h) / max(1.0, float(min(w, h)))

            if radius < self.config.min_ball_radius_px or radius > self.config.max_ball_radius_px:
                rejected.append(RejectedCandidate((ix1, iy1, w, h), (cx, cy), radius, "ball", f"size(r={radius:.1f})"))
                continue
            if aspect > self.config.max_blur_aspect_ratio:
                rejected.append(RejectedCandidate((ix1, iy1, w, h), (cx, cy), radius, "ball", f"aspect({aspect:.2f})"))
                continue

            patch = frame[iy1:iy2, ix1:ix2]
            color_label, color_ratio = classify_patch_color(frame, (cx, cy), radius, self.color_profiles)
            # Only apply skin heuristic on weak low-conf detections so blurred/pale balls in hands aren't dropped
            if (not self._is_custom_model) or (conf < 0.32):
                hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                skin_mask = _compute_skin_mask(patch, hsv_patch)
                skin_ratio = float(np.count_nonzero(skin_mask)) / max(1.0, float(patch.shape[0] * patch.shape[1]))
                if skin_ratio > 0.78 and color_ratio < 0.16:
                    rejected.append(RejectedCandidate((ix1, iy1, w, h), (cx, cy), radius, "ball", f"skin({skin_ratio:.2f})"))
                    continue

            mean_bgr_arr = patch.mean(axis=(0, 1)) if patch.size > 0 else np.array([255, 255, 255])
            accepted.append(
                BallDetection(
                    bbox=(ix1, iy1, w, h),
                    center=(cx, cy),
                    radius=radius,
                    confidence=conf,
                    color_label=color_label if color_label != "unknown" else "ball",
                    detector_source="rfdetr" if self._is_custom_model else "rfdetr_coco_audit",
                    area=float(w * h),
                    mean_bgr=(int(mean_bgr_arr[0]), int(mean_bgr_arr[1]), int(mean_bgr_arr[2])),
                )
            )

        return DetectionResult(accepted=_deduplicate_detections(accepted), rejected=rejected)

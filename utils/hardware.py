"""Automatic hardware detection (Multi-GPU CUDA / MPS / CPU fallback) for JuggleCount AI."""

from __future__ import annotations

from dataclasses import dataclass
import platform
from typing import Optional, Tuple

import cv2


@dataclass(frozen=True)
class HardwareProfile:
    """Detected compute capabilities and selected execution backend."""

    device: str  # "cuda" | "cuda:N" | "mps" | "cpu"
    backend_label: str
    gpu_name: Optional[str]
    vram_gb: Optional[float]
    torch_available: bool
    torch_cuda_available: bool
    onnx_cuda_available: bool
    opencv_cuda_available: bool
    cpu_info: str
    cv_threads: int
    cuda_device_index: int = 0
    compute_capability: Optional[Tuple[int, int]] = None
    mps_available: bool = False
    fallback_reason: Optional[str] = None


def _select_best_cuda_device(torch_mod) -> Tuple[int, Optional[str], Optional[float], Optional[Tuple[int, int]], Optional[str]]:
    """Select the healthiest CUDA GPU with highest free VRAM and verify kernel execution."""
    count = torch_mod.cuda.device_count()
    best_idx = 0
    best_free = -1
    for idx in range(count):
        try:
            free_bytes, _ = torch_mod.cuda.mem_get_info(idx)
            if free_bytes > best_free:
                best_free = free_bytes
                best_idx = idx
        except Exception:
            continue

    try:
        dev_str = f"cuda:{best_idx}"
        props = torch_mod.cuda.get_device_properties(best_idx)
        name = torch_mod.cuda.get_device_name(best_idx)
        vram_gb = round(props.total_memory / (1024**3), 2)
        cap = (int(props.major), int(props.minor))
        # Smoke test actual CUDA kernel execution to catch unsupported GPU arch / driver mismatches early
        probe = (torch_mod.ones(1, device=dev_str, dtype=torch_mod.float32) + 1.0).item()
        torch_mod.cuda.synchronize(best_idx)
        if abs(probe - 2.0) > 1e-3:
            return 0, name, vram_gb, cap, "cuda_smoke_check_failed"
        return best_idx, name, vram_gb, cap, None
    except Exception as exc:
        return 0, None, None, None, f"cuda_unavailable_at_runtime:{exc}"


def detect_hardware(preference: str = "auto") -> HardwareProfile:
    """Detect GPU acceleration (CUDA / MPS) with verified kernel smoke test and safe CPU fallback.

    Args:
        preference: One of ``"auto"``, ``"cuda"``, ``"mps"``, or ``"cpu"``.
    """
    pref = (preference or "auto").lower().strip()
    torch_available = False
    torch_cuda = False
    mps_avail = False
    cuda_idx = 0
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    compute_cap: Optional[Tuple[int, int]] = None
    fallback_reason: Optional[str] = None

    cv_threads = min(8, max(2, cv2.getNumberOfCPUs()))
    try:
        cv2.setNumThreads(cv_threads)
    except Exception:
        pass

    try:
        import torch  # type: ignore

        torch_available = True
        if pref != "cpu" and pref != "mps" and torch.cuda.is_available():
            cuda_idx, gpu_name, vram_gb, compute_cap, err = _select_best_cuda_device(torch)
            if err is None:
                torch_cuda = True
                try:
                    torch.backends.cudnn.benchmark = True
                except Exception:
                    pass
                if compute_cap is not None and compute_cap[0] >= 8:
                    try:
                        torch.set_float32_matmul_precision("high")
                    except Exception:
                        pass
            else:
                fallback_reason = err
        elif pref != "cpu" and pref != "cuda" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                _ = (torch.ones(1, device="mps") + 1.0).item()
                mps_avail = True
            except Exception as exc:
                fallback_reason = f"mps_unavailable:{exc}"

        if not torch_cuda and not mps_avail:
            try:
                torch.set_num_threads(cv_threads)
            except Exception:
                pass
    except Exception:
        pass

    onnx_cuda = False
    try:
        import onnxruntime as ort  # type: ignore

        providers = ort.get_available_providers()
        if pref != "cpu" and any(p in providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
            onnx_cuda = "CUDAExecutionProvider" in providers
    except Exception:
        pass

    opencv_cuda = False
    try:
        if pref != "cpu" and hasattr(cv2, "cuda"):
            opencv_cuda = cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        pass

    if pref != "cpu" and torch_cuda:
        device = "cuda" if cuda_idx == 0 else f"cuda:{cuda_idx}"
        label = f"CUDA ({gpu_name or 'NVIDIA GPU'})"
    elif pref in ("auto", "mps") and mps_avail:
        device = "mps"
        label = "Apple MPS (Metal GPU)"
    else:
        device = "cpu"
        if onnx_cuda and not torch_cuda:
            label = "CPU (ONNX CUDA Available)"
        else:
            label = "CPU (Optimized OpenCV)"

    cpu_info = platform.processor() or platform.machine() or "x86_64"

    return HardwareProfile(
        device=device,
        backend_label=label,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        torch_available=torch_available,
        torch_cuda_available=torch_cuda,
        onnx_cuda_available=onnx_cuda,
        opencv_cuda_available=opencv_cuda,
        cpu_info=cpu_info,
        cv_threads=cv_threads,
        cuda_device_index=cuda_idx,
        compute_capability=compute_cap,
        mps_available=mps_avail,
        fallback_reason=fallback_reason,
    )

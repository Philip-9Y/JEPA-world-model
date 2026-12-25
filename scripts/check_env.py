"""M0 environment check for JEPA-Grasp.

Verifies that PyTorch can see the NVIDIA GPU and can run both a real
matrix multiplication and an autograd backward pass on it.

Usage:
    .venv\\Scripts\\python.exe scripts\\check_env.py
    .venv\\Scripts\\python.exe scripts\\check_env.py --json reports\\m0_check_result.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the M0 PyTorch CUDA environment.")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to save the result as JSON.")
    args = parser.parse_args()

    report: dict[str, object] = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "result": "FAIL",
    }

    print("=== JEPA-Grasp M0 environment check ===")
    print(f"Python       : {platform.python_version()} ({platform.architecture()[0]})")
    print(f"OS           : {platform.platform()}")

    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on the local environment
        print(f"FAIL: could not import torch: {type(exc).__name__}: {exc}")
        report["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(args.json, report)
        return 1

    report["torch_version"] = torch.__version__
    report["torch_cuda_build"] = torch.version.cuda
    print(f"PyTorch      : {torch.__version__}")
    print(f"CUDA build   : {torch.version.cuda}")
    print(f"cudnn version: {torch.backends.cudnn.version()}")

    cuda_available = torch.cuda.is_available()
    report["cuda_available"] = cuda_available
    print(f"torch.cuda.is_available(): {cuda_available}")
    if not cuda_available:
        print("FAIL: PyTorch cannot see a usable CUDA GPU.")
        _write_json(args.json, report)
        return 1

    try:
        device_count = torch.cuda.device_count()
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        gpu_name = props.name
        capability = f"{props.major}.{props.minor}"
        report.update(
            {
                "cuda_device_count": device_count,
                "gpu_name": gpu_name,
                "compute_capability": capability,
                "total_vram_gib": round(total_bytes / 1024**3, 2),
                "free_vram_at_start_gib": round(free_bytes / 1024**3, 2),
            }
        )
        print(f"CUDA devices : {device_count}")
        print(f"GPU          : {gpu_name}")
        print(f"Compute cap. : {capability}")
        print(f"VRAM total   : {total_bytes / 1024**3:.2f} GiB (free at start: {free_bytes / 1024**3:.2f} GiB)")

        # 1) Real GPU computation, compared with the same computation on the CPU.
        torch.manual_seed(0)
        size = 1024
        a = torch.randn(size, size, device="cuda", dtype=torch.float32)
        b = torch.randn(size, size, device="cuda", dtype=torch.float32)
        _ = a @ b  # warm-up so CUDA kernel initialization is not in the timing
        torch.cuda.synchronize()
        start = time.perf_counter()
        c = a @ b
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        reference = a.cpu() @ b.cpu()
        max_abs_error = (c.cpu() - reference).abs().max().item()
        matmul_ok = bool(torch.allclose(c.cpu(), reference, rtol=1e-3, atol=1e-3))

        # 2) GPU autograd: a small scalar objective must produce finite gradients.
        x = torch.randn(256, 256, device="cuda", requires_grad=True)
        loss = (x @ x.T).pow(2).mean()
        loss.backward()
        gradients_finite = bool(torch.isfinite(x.grad).all().item())
        torch.cuda.synchronize()

        peak_allocated_gib = torch.cuda.max_memory_allocated(0) / 1024**3
        report.update(
            {
                "matmul_size": size,
                "matmul_ms_after_warmup": round(elapsed_ms, 3),
                "matmul_max_abs_error_vs_cpu": max_abs_error,
                "matmul_matches_cpu": matmul_ok,
                "autograd_gradients_finite": gradients_finite,
                "peak_allocated_gib": round(peak_allocated_gib, 3),
            }
        )
        print(f"GPU matmul   : {size}x{size} in {elapsed_ms:.2f} ms")
        print(f"CPU ref diff : max abs error {max_abs_error:.3e} -> {'OK' if matmul_ok else 'MISMATCH'}")
        print(f"GPU autograd : gradients finite = {gradients_finite}")
        print(f"Peak alloc   : {peak_allocated_gib:.3f} GiB in this check")

        if not (matmul_ok and gradients_finite):
            print("FAIL: a GPU numerical check did not pass.")
            report["error"] = "GPU numerical check failed"
            _write_json(args.json, report)
            return 1
    except Exception as exc:  # pragma: no cover - depends on the local environment
        print(f"FAIL: GPU check raised {type(exc).__name__}: {exc}")
        report["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(args.json, report)
        return 1

    report["result"] = "PASS"
    print("RESULT: PASS - PyTorch can run real computations on the CUDA GPU.")
    _write_json(args.json, report)
    return 0


def _write_json(path: Path | None, report: dict[str, object]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"JSON result saved to: {path}")


if __name__ == "__main__":
    raise SystemExit(main())

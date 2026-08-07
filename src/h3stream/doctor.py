"""Read-only host diagnostics for the experimental H3 macOS runner."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .manifest import format_bytes, total_download_size
from .storage import DEFAULT_RESERVE_BYTES, check_free_space


GIB = 1024**3
MINIMUM_MEMORY_BYTES = 16 * GIB
RECOMMENDED_MEMORY_BYTES = 32 * GIB

PASS = "pass"
WARN = "warning"
FAIL = "fail"
INFO = "info"


@dataclass(frozen=True, slots=True)
class DoctorCheck:
    name: str
    status: str
    summary: str
    details: dict[str, object]

    @property
    def passed(self) -> bool:
        return self.status != FAIL


@dataclass(frozen=True, slots=True)
class DoctorReport:
    checks: tuple[DoctorCheck, ...]

    @property
    def ready(self) -> bool:
        return all(item.passed for item in self.checks)

    @property
    def warnings(self) -> int:
        return sum(item.status == WARN for item in self.checks)

    def as_dict(self) -> dict[str, object]:
        return {
            "ready": self.ready,
            "warnings": self.warnings,
            "checks": [asdict(item) for item in self.checks],
        }

    def render_text(self) -> str:
        labels = {PASS: "PASS", WARN: "WARN", FAIL: "FAIL", INFO: "INFO"}
        lines = [f"H3 Stream Doctor: {'READY' if self.ready else 'NOT READY'}"]
        for item in self.checks:
            lines.append(f"[{labels.get(item.status, item.status.upper())}] {item.name}: {item.summary}")
        return "\n".join(lines)


def _run_text(command: list[str]) -> str | None:
    try:
        result = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return value or None


def _apple_chip_name() -> str | None:
    value = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
    if value:
        return value
    profile = _run_text(["system_profiler", "SPHardwareDataType", "-detailLevel", "mini"])
    if profile:
        for line in profile.splitlines():
            if line.strip().startswith("Chip:"):
                return line.split(":", 1)[1].strip()
    return None


def _physical_memory_bytes() -> int | None:
    value = _run_text(["sysctl", "-n", "hw.memsize"])
    if value:
        try:
            return int(value)
        except ValueError:
            pass
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def check_platform() -> DoctorCheck:
    system = platform.system()
    machine = platform.machine().lower()
    chip = _apple_chip_name() if system == "Darwin" else None
    details: dict[str, object] = {
        "system": system,
        "release": platform.release(),
        "machine": machine,
        "chip": chip or "unknown",
    }
    if system != "Darwin":
        return DoctorCheck("platform", FAIL, "the Metal runner requires macOS", details)
    if machine not in ("arm64", "aarch64"):
        return DoctorCheck("platform", FAIL, "Apple Silicon (arm64) is required", details)
    if chip and "Apple" not in chip:
        return DoctorCheck("platform", WARN, f"arm64 Mac detected, but chip is reported as {chip}", details)
    return DoctorCheck("platform", PASS, f"Apple Silicon macOS detected ({chip or machine})", details)


def check_memory() -> DoctorCheck:
    total = _physical_memory_bytes()
    details: dict[str, object] = {
        "total_bytes": total or 0,
        "minimum_bytes": MINIMUM_MEMORY_BYTES,
        "recommended_bytes": RECOMMENDED_MEMORY_BYTES,
    }
    if total is None:
        return DoctorCheck("memory", WARN, "physical memory size could not be determined", details)
    if total < MINIMUM_MEMORY_BYTES:
        return DoctorCheck(
            "memory",
            FAIL,
            f"{format_bytes(total)} is below the experimental {format_bytes(MINIMUM_MEMORY_BYTES)} floor",
            details,
        )
    if total < RECOMMENDED_MEMORY_BYTES:
        return DoctorCheck(
            "memory",
            WARN,
            f"{format_bytes(total)} is the low-memory path; close other apps before generation",
            details,
        )
    return DoctorCheck("memory", PASS, f"{format_bytes(total)} physical memory", details)


def check_disk(
    model_dir: str | os.PathLike[str],
    *,
    required_bytes: int | None = None,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
) -> DoctorCheck:
    needed = total_download_size() if required_bytes is None else required_bytes
    result = check_free_space(model_dir, needed, reserve_bytes=reserve_bytes)
    details: dict[str, object] = {
        "path": str(Path(model_dir).expanduser()),
        "free_bytes": result.free_bytes,
        "required_bytes": needed,
        "reserve_bytes": reserve_bytes,
        "shortfall_bytes": result.shortfall_bytes,
    }
    if not result.ok:
        return DoctorCheck(
            "disk",
            FAIL,
            f"need {format_bytes(needed + reserve_bytes)}, have {format_bytes(result.free_bytes)} "
            f"(short {format_bytes(result.shortfall_bytes)})",
            details,
        )
    remaining = result.free_bytes - needed
    status = WARN if remaining < reserve_bytes * 2 else PASS
    return DoctorCheck(
        "disk",
        status,
        f"{format_bytes(result.free_bytes)} free; full pinned manifest needs {format_bytes(needed)}",
        details,
    )


def check_mps(*, exercise_bfloat16: bool = True) -> tuple[DoctorCheck, ...]:
    details: dict[str, object] = {}
    try:
        torch = importlib.import_module("torch")
    except (ImportError, OSError) as exc:
        return (
            DoctorCheck(
                "pytorch",
                WARN,
                f"optional PyTorch MPS probe unavailable: {exc}",
                {"error": type(exc).__name__},
            ),
        )

    details["torch_version"] = getattr(torch, "__version__", "unknown")
    backend = getattr(getattr(torch, "backends", None), "mps", None)
    built = bool(backend and backend.is_built())
    available = bool(backend and backend.is_available())
    details.update({"mps_built": built, "mps_available": available})
    if not built or not available:
        return (
            DoctorCheck(
                "mps",
                WARN,
                "optional PyTorch MPS probe is not built or is unavailable",
                details,
            ),
        )

    checks = [DoctorCheck("mps", PASS, f"MPS is available in PyTorch {details['torch_version']}", details)]
    if not exercise_bfloat16:
        return tuple(checks)

    lhs = rhs = output = None
    try:
        lhs = torch.ones((8, 8), dtype=torch.bfloat16, device="mps")
        rhs = torch.ones((8, 8), dtype=torch.bfloat16, device="mps")
        output = lhs @ rhs
        torch.mps.synchronize()
        value = float(output[0, 0].cpu())
        if value != 8.0:
            raise RuntimeError(f"unexpected BF16 matmul result {value}")
    except Exception as exc:  # Backend errors are not represented by one stable exception type.
        checks.append(
            DoctorCheck(
                "mps_bfloat16",
                WARN,
                f"optional PyTorch BF16 probe failed: {type(exc).__name__}: {exc}",
                {"error": type(exc).__name__},
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "mps_bfloat16",
                PASS,
                "BF16 matrix multiplication completed on MPS",
                {"test_shape": [8, 8]},
            )
        )
    finally:
        del lhs, rhs, output
        gc.collect()
        try:
            torch.mps.empty_cache()
        except (AttributeError, RuntimeError):
            pass
    return tuple(checks)


def check_mlx(*, exercise_bfloat16: bool = True) -> tuple[DoctorCheck, ...]:
    """Check the primary Apple-Silicon backend without retaining allocations."""

    try:
        mx = importlib.import_module("mlx.core")
    except (ImportError, OSError) as exc:
        return (
            DoctorCheck(
                "mlx",
                FAIL,
                f"MLX could not be imported: {exc}; run scripts/install.command",
                {"error": type(exc).__name__},
            ),
        )
    version = None
    try:
        mlx_package = importlib.import_module("mlx")
        version = getattr(mlx_package, "__version__", None)
    except (ImportError, OSError):
        pass
    checks = [DoctorCheck("mlx", PASS, f"MLX {version or 'available'} is importable", {"version": version or "unknown"})]
    if not exercise_bfloat16:
        return tuple(checks)
    try:
        lhs = mx.ones((8, 8), dtype=mx.bfloat16)
        rhs = mx.ones((8, 8), dtype=mx.bfloat16)
        result = lhs @ rhs
        mx.eval(result)
        value = float(result[0, 0].item())
        if value != 8.0:
            raise RuntimeError(f"unexpected BF16 matmul result {value}")
    except Exception as exc:
        checks.append(
            DoctorCheck(
                "mlx_bfloat16",
                FAIL,
                f"MLX BF16 matrix multiplication failed: {type(exc).__name__}: {exc}",
                {"error": type(exc).__name__},
            )
        )
    else:
        checks.append(DoctorCheck("mlx_bfloat16", PASS, "BF16 matrix multiplication completed in MLX", {"test_shape": [8, 8]}))
    finally:
        try:
            del lhs, rhs, result
        except UnboundLocalError:
            pass
        try:
            mx.clear_cache()
        except (AttributeError, RuntimeError):
            pass
    return tuple(checks)


def check_tools() -> DoctorCheck:
    ffmpeg = shutil.which("ffmpeg")
    details = {"ffmpeg": ffmpeg or "not found"}
    if ffmpeg is None:
        return DoctorCheck(
            "ffmpeg",
            WARN,
            "ffmpeg was not found; latent generation can run, but MP4 assembly will be unavailable",
            details,
        )
    return DoctorCheck("ffmpeg", PASS, f"ffmpeg found at {ffmpeg}", details)


def run_doctor(
    model_dir: str | os.PathLike[str] = ".",
    *,
    required_bytes: int | None = None,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
    exercise_bfloat16: bool = True,
) -> DoctorReport:
    """Run all checks. This function performs no downloads or persistent writes."""

    checks: list[DoctorCheck] = [check_platform(), check_memory()]
    checks.extend(check_mlx(exercise_bfloat16=exercise_bfloat16))
    checks.extend(check_mps(exercise_bfloat16=exercise_bfloat16))
    checks.append(check_disk(model_dir, required_bytes=required_bytes, reserve_bytes=reserve_bytes))
    checks.append(check_tools())
    return DoctorReport(tuple(checks))


doctor = run_doctor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--required-bytes", type=int)
    parser.add_argument("--reserve-bytes", type=int, default=DEFAULT_RESERVE_BYTES)
    parser.add_argument("--no-mps-exercise", action="store_true", help="only query MPS availability")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_doctor(
        args.model_dir,
        required_bytes=args.required_bytes,
        reserve_bytes=args.reserve_bytes,
        exercise_bfloat16=not args.no_mps_exercise,
    )
    if args.as_json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.render_text())
    return 0 if report.ready else 2


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "DoctorCheck",
    "DoctorReport",
    "check_disk",
    "check_memory",
    "check_mps",
    "check_platform",
    "doctor",
    "main",
    "run_doctor",
]

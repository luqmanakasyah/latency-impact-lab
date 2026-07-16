import time

import psutil


def sample_host_telemetry(*, capture_id: str) -> dict[str, int | float | str]:
    return {
        "capture_id": capture_id,
        "wall_ts_ns": time.time_ns(),
        "mono_ts_ns": time.monotonic_ns(),
        "cpu_percent": float(psutil.cpu_percent(interval=None)),
        "memory_percent": float(psutil.virtual_memory().percent),
    }

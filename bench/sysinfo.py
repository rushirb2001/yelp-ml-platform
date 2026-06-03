"""
sysinfo.py - hardware + software provenance for the bench harness.

Every bench script imports `collect_sysinfo()` and embeds the result in its
JSON output so each measurement carries the exact machine + version context it
was produced on. Also hosts the shared percentile helper used by all scripts.

This module is intentionally cheap to import: it does NOT start a SparkSession.
It only reads `pyspark.__version__`, so embedding it everywhere is nearly free.

Run directly to print a provenance block:

    .venv/bin/python bench/sysinfo.py
"""
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- #
# Percentiles
# --------------------------------------------------------------------------- #
def percentile(sorted_values, pct):
    """
    Nearest-rank percentile on an ALREADY-SORTED ascending list.

    Method: nearest-rank (no interpolation). For a percentile p in [0, 100]
    and n samples, the rank is ceil(p/100 * n), clamped to [1, n], and we
    return the value at that 1-based rank. This is deterministic, easy to
    reason about, and avoids the exclusive-interpolation surprises that
    `statistics.quantiles` produces on small samples.

    Returns None for an empty list.
    """
    n = len(sorted_values)
    if n == 0:
        return None
    if pct <= 0:
        return sorted_values[0]
    if pct >= 100:
        return sorted_values[-1]
    import math

    rank = math.ceil((pct / 100.0) * n)
    rank = max(1, min(rank, n))
    return sorted_values[rank - 1]


def latency_stats_ms(latencies_s):
    """
    Given a list of latencies in SECONDS, return a dict of summary stats in
    MILLISECONDS: count, p50, p95, p99, max, mean. All None if the list is
    empty. Input is copied + sorted here so callers need not pre-sort.
    """
    if not latencies_s:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None, "mean_ms": None}
    s = sorted(latencies_s)
    n = len(s)
    return {
        "count": n,
        "p50_ms": percentile(s, 50) * 1000.0,
        "p95_ms": percentile(s, 95) * 1000.0,
        "p99_ms": percentile(s, 99) * 1000.0,
        "max_ms": s[-1] * 1000.0,
        "mean_ms": (sum(s) / n) * 1000.0,
    }


# --------------------------------------------------------------------------- #
# Provenance helpers
# --------------------------------------------------------------------------- #
def _total_ram_bytes():
    """Best-effort total physical RAM in bytes. None if undeterminable."""
    # POSIX (Linux + most Unix): sysconf pages * page size.
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names and "SC_PAGE_SIZE" in os.sysconf_names:
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        pass
    # Darwin (macOS) fallback: sysctl hw.memsize.
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if out.returncode == 0 and out.stdout.strip():
                return int(out.stdout.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def _java_version():
    """Parse `java -version` (which writes to STDERR). 'unknown' on failure."""
    try:
        # Honor JAVA_HOME (Spark uses it); fall back to PATH `java`.
        java_home = os.environ.get("JAVA_HOME")
        java_bin = os.path.join(java_home, "bin", "java") if java_home else "java"
        if java_home and not os.path.exists(java_bin):
            java_bin = "java"
        out = subprocess.run(
            [java_bin, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # `java -version` prints to stderr, not stdout.
        text = out.stderr or out.stdout or ""
        first = text.strip().splitlines()[0] if text.strip() else ""
        return first or "unknown"
    except FileNotFoundError:
        return "unknown (java not found on PATH)"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _pyspark_version():
    try:
        import pyspark

        return pyspark.__version__
    except Exception as exc:  # noqa: BLE001 - provenance must never crash the bench
        return f"unknown ({exc})"


def _git_commit():
    """Current git commit hash, run with cwd pinned to the project root."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=str(PROJECT_ROOT),
        )
        if out.returncode == 0:
            return out.stdout.strip()
        return "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def collect_sysinfo():
    """Return a dict of hardware + software provenance for embedding in JSON."""
    ram_bytes = _total_ram_bytes()
    return {
        "cpu_count": os.cpu_count(),
        "total_ram_bytes": ram_bytes,
        "total_ram_gb": round(ram_bytes / (1024**3), 2) if ram_bytes else None,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "pyspark_version": _pyspark_version(),
        "java_version": _java_version(),
        "git_commit": _git_commit(),
    }


def main():
    print(json.dumps(collect_sysinfo(), indent=2))


if __name__ == "__main__":
    main()

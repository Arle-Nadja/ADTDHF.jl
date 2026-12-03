#!/usr/bin/env python3
"""Launch a bounded GPU example on Linux."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
# Wall seconds and sampled host RSS GiB.
LIMITS = {"oxygen-hf": (1800, 16), "oxygen-collision": (28800, 32),
          "calcium-dipole": (21600, 16)}


def process_group_rss(group):
    """Sum resident pages of this Julia process group (may double-count shares)."""
    rss = 0
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            stat = (path / "stat").read_text()
            fields = stat[stat.rfind(")") + 2:].split()
            if int(fields[2]) != group:
                continue
            rss += int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return rss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=LIMITS)
    methods = ("ad", "manual", "compare", "A", "C")
    parser.add_argument("path", nargs="?", choices=methods, help="calculation method (positional alias)")
    parser.add_argument("--method", choices=methods, help="override the method in the TOML input")
    parser.add_argument("--config", type=Path, help="read physical inputs from this TOML file")
    parser.add_argument("--local-edf", type=Path, help="trusted Julia file defining an additional local EDF term")
    args = parser.parse_args()
    if args.method and args.path:
        parser.error("choose either the positional method or --method")
    config = args.config or ROOT / "configs" / ("calcium48.toml" if args.example == "calcium-dipole" else "oxygen16.toml")
    try:
        with config.open("rb") as stream:
            settings = tomllib.load(stream).get("calculation", {})
    except (OSError, ValueError) as error:
        parser.error(str(error))
    method = args.method or args.path or settings.get("method", "ad")
    if not isinstance(method,str) or method.lower() not in ("ad","a","manual","c","compare"):
        parser.error("invalid method in calculation settings")
    if not sys.platform.startswith("linux"):
        parser.error("run on a Linux GPU compute host")
    seconds, host_gib = LIMITS[args.example]
    if method.lower() == "compare":
        seconds *= 2
    env = dict(os.environ, JULIA_LOAD_PATH="@:@stdlib", JULIA_NUM_THREADS="1",
               JULIA_NUM_PRECOMPILE_TASKS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    command = [env.get("JULIA","julia"), "--startup-file=no", "--history-file=no",
               "--project=" + str(ROOT/"environments/linux"), str(ROOT/"examples/run.jl"), args.example]
    command.extend(["--method", method, "--config", str(config.resolve())])
    if args.local_edf:
        if not args.local_edf.is_file():
            parser.error(f"EDF source file does not exist: {args.local_edf}")
        command.extend(["--local-edf", str(args.local_edf.resolve())])
    print(f"{args.example}: wall limit {seconds}s, host RSS limit {host_gib} GiB", flush=True)
    deadline = time.monotonic() + seconds
    child = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        while child.poll() is None:
            rss = process_group_rss(child.pid)
            if rss > host_gib * 1024**3:
                raise RuntimeError("The example exceeded its host memory budget")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("The example exceeded its wall time")
            try:
                child.wait(timeout=min(5, remaining))
            except subprocess.TimeoutExpired:
                pass
        return child.returncode
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == "__main__":
    sys.exit(main())

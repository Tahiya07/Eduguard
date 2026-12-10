"""Out-of-process memory/CPU sampler for a benchmark worker or API server.

Sampling from a separate process keeps psutil calls off the measured process's GIL (in-process
USS reads were measured to slow concurrent Python code substantially). Prints one line per sample:
``<unix time> <rss bytes> <uss bytes or -> <system cpu %> <uss read seconds or ->``.
"""
from __future__ import annotations

import argparse
import sys
import time

import psutil


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--interval", type=float, default=0.1)
    ap.add_argument("--uss-interval", type=float, default=1.0)
    args = ap.parse_args()
    try:
        target = psutil.Process(args.pid)
    except psutil.Error:
        return 1
    psutil.cpu_percent(interval=None)
    last_uss = 0.0
    while True:
        try:
            now = time.time()
            rss = target.memory_info().rss
            uss, uss_s = "-", "-"
            if args.uss_interval > 0 and now - last_uss >= args.uss_interval:
                t0 = time.perf_counter()
                uss = str(target.memory_full_info().uss)
                uss_s = f"{time.perf_counter() - t0:.4f}"
                last_uss = now
            sys.stdout.write(f"{now:.4f} {rss} {uss} {psutil.cpu_percent(interval=None):.1f} {uss_s}\n")
            sys.stdout.flush()
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            return 0
        except (psutil.Error, BrokenPipeError, OSError):
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())

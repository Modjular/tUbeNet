"""
thread_sweep.py

Driver for the CPU thread-scaling investigation.

1. Prints CPU/NUMA topology so you can see physical-vs-logical core count
   and whether this is a multi-socket board (both change what "18 threads"
   actually means in hardware).
2. Runs thread_sweep_runner.py in a FRESH subprocess per thread count
   (fresh process = guaranteed clean TF thread-pool init every time).
3. Collects total_s + the inference/accumulation/patch-extraction
   breakdown for each thread count and prints a scaling-efficiency table.

Usage:
    python thread_sweep.py <zarr_group_path> <array_key> <weights_path> [batch_size]

Example (matches your bench_02.py setup):
    python thread_sweep.py /home/bpekarek/tubenet_gui/data/ac481_wb_a01/image.zarr 4 \\
        /home/bpekarek/tubenet_gui/models/foundation/foundation.h5 4

Place this file and thread_sweep_runner.py in the same directory (e.g.
alongside bench_02.py, wherever `routines` is importable from).
"""
import subprocess
import sys
import os
import json
import shutil


def print_system_info():
    print("=" * 70)
    print("SYSTEM TOPOLOGY")
    print("=" * 70)

    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
        print(out)
    except Exception as e:
        print(f"lscpu unavailable: {e}")

    if shutil.which("numactl"):
        try:
            out = subprocess.run(["numactl", "--hardware"], capture_output=True, text=True, check=True).stdout
            print(out)
        except Exception as e:
            print(f"numactl failed: {e}")
    else:
        print("numactl not installed -- skipping NUMA check. "
              "(`sudo apt install numactl` if this is a dual-socket board; "
              "cross-socket memory access is a common cause of exactly the "
              "50%-utilization-but-no-speedup symptom you saw in htop.)")

    print("=" * 70)
    print()


def run_one(threads, batch_size, group_path, array_key, weights_path, runner_path):
    cmd = [sys.executable, runner_path, str(threads), str(batch_size), group_path, array_key, weights_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
    if proc.returncode != 0:
        print(f"  [threads={threads}] FAILED:")
        print(proc.stderr[-3000:])
        return None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    print(f"  [threads={threads}] no RESULT_JSON in output. stderr tail:")
    print(proc.stderr[-2000:])
    return None


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(1)

    group_path, array_key, weights_path = sys.argv[1], sys.argv[2], sys.argv[3]
    batch_size = int(sys.argv[4]) if len(sys.argv) > 4 else 4

    print_system_info()

    logical_cores = os.cpu_count()
    candidates = sorted(set(
        t for t in [
            1,
            2,
            4,
            8,
            max(1, logical_cores // 2),
            logical_cores
        ]
        if 0 < t <= logical_cores
    ))

    print(f"Sweeping intra-op thread counts: {candidates}")
    print(f"(os.cpu_count() reports {logical_cores} -- check against "
          f"'Core(s) per socket' x 'Socket(s)' above to see whether this "
          f"already includes hyperthreads/SMT)\n")

    runner_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thread_sweep_runner.py")

    results = []
    for t in candidates:
        print(f"Running threads={t} ...")
        r = run_one(t, batch_size, group_path, array_key, weights_path, runner_path)
        if r:
            results.append(r)
            print(f"  total={r['total_s']:.1f}s  inference={r['inference_s']:.1f}s  "
                  f"accumulation={r['accumulation_s']:.1f}s  "
                  f"patch_extraction={r['patch_extraction_s']:.1f}s")

    if not results:
        print("No successful runs -- nothing to summarize.")
        return

    baseline = next((r for r in results if r["threads"] == 1), results[0])

    print()
    print("=" * 100)
    print(f"{'threads':>8} {'total_s':>10} {'inference_s':>12} {'accum_s':>10} "
          f"{'patch_s':>10} {'speedup_vs_1':>13} {'efficiency':>11}")
    print("=" * 100)
    for r in results:
        speedup = baseline["total_s"] / r["total_s"] if r["total_s"] > 0 else float("nan")
        efficiency = speedup / r["threads"] * 100
        print(f"{r['threads']:>8} {r['total_s']:>10.1f} {r['inference_s']:>12.1f} "
              f"{r['accumulation_s']:>10.1f} {r['patch_extraction_s']:>10.1f} "
              f"{speedup:>12.2f}x {efficiency:>10.1f}%")
    print("=" * 100)
    print()
    print("How to read it:")
    print("  - inference_s scaling ~linearly with threads   -> compute-bound; more cores keep helping")
    print("  - inference_s plateauing early                  -> bandwidth/overhead-bound; that's your ceiling")
    print("  - accumulation_s / patch_s barely moving         -> expected (single-threaded numpy, TF has no")
    print("    control over it). If these are a big % of total_s, that's a separate optimization target")
    print("    (vectorize the accumulation loop, or numba/cython it) independent of TF thread tuning.")


if __name__ == "__main__":
    main()

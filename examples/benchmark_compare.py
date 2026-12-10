#!/usr/bin/env python3
"""Run MsSpec GPU examples and compare side-by-side against the RTX A500 baseline.

Usage (from repository root):
    python3 examples/benchmark_compare.py --suite quick
    python3 examples/benchmark_compare.py --suite full --with-cpu
    python3 examples/benchmark_compare.py --suite large16g --include-cusolver
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BASELINE_PATH = REPO / "examples" / "rtx_a500_baseline.json"
RUN_CASE = REPO / "src" / "run" / "run_case.py"

PROOF_RE = re.compile(
    r"MSSPEC_V2_GPU\s+method=(\S+)\s+n=(\d+)\s+nrhs=(\d+)\s+"
    r"init_wait_s=([\d.eE+-]+)\s+build_s=([\d.eE+-]+)\s+lu_s=([\d.eE+-]+)\s+"
    r"refine_iters=(\d+)\s+refine_s=([\d.eE+-]+)"
)
LBLOCK_RE = re.compile(
    r"MSSPEC_V2_LBLOCK\s+n=(\d+)\s+nL=(\d+)\s+nH=(\d+)\s+alpha=([\d.eE+-]+)\s+"
    r"tau=([\d.eE+-]+).*?schur_s=([\d.eE+-]+)\s+luL_s=([\d.eE+-]+)\s+backsub_s=([\d.eE+-]+)"
)
FAIL_RE = re.compile(r"MSSPEC_V2_GPU_FAILED\s+(\S+)\s+method=(\S+)\s+n=(\d+)")


def detect_hardware() -> dict:
    """Collect local GPU, CUDA compiler, and CPU model metadata."""
    info = {"gpu": "unknown", "gpu_vram_mib": None, "driver": "unknown", "nvcc": "unknown", "cpu": "unknown"}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip().splitlines()
        if out:
            parts = [p.strip() for p in out[0].split(",")]
            if len(parts) >= 3:
                info["gpu"] = parts[0]
                try:
                    info["gpu_vram_mib"] = int(float(parts[1]))
                except ValueError:
                    pass
                info["driver"] = parts[2]
    except Exception:
        pass
    try:
        out = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        for line in out.splitlines():
            if "release" in line:
                info["nvcc"] = line.strip()
                break
    except Exception:
        pass
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        models = [ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines() if ln.startswith("model name")]
        if models:
            info["cpu"] = f"{models[0]} ({len(models)} logical CPUs)"
    except Exception:
        pass
    return info


class VramMonitor:
    """Poll GPU used memory (MiB) via nvidia-smi in a background thread."""

    def __init__(self, interval_s: float = 0.05):
        self.interval_s = interval_s
        self.peak_mib: float | None = None
        self.idle_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _sample() -> float | None:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip().splitlines()
            if out:
                return float(out[0].strip())
        except Exception:
            pass
        return None

    def __enter__(self):
        self.idle_mib = self._sample()
        self.peak_mib = self.idle_mib
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            val = self._sample()
            if val is not None and (self.peak_mib is None or val > self.peak_mib):
                self.peak_mib = val
            self._stop.wait(self.interval_s)

    def __exit__(self, *_exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def parse_stderr(stderr_text: str) -> dict:
    """Extract solver timings, partitioning metrics, or clean failure reason from stderr."""
    parsed = {}
    m = PROOF_RE.search(stderr_text)
    if m:
        parsed.update({
            "n": int(m.group(2)),
            "nrhs": int(m.group(3)),
            "init_wait_s": float(m.group(4)),
            "build_s": float(m.group(5)),
            "lu_s": float(m.group(6)),
            "refine_iters": int(m.group(7)),
            "refine_s": float(m.group(8)),
        })
    ml = LBLOCK_RE.search(stderr_text)
    if ml:
        parsed.update({
            "nL": int(ml.group(2)),
            "nH": int(ml.group(3)),
            "alpha": float(ml.group(4)),
            "tau": float(ml.group(5)),
            "schur_s": float(ml.group(6)),
            "luL_s": float(ml.group(7)),
            "backsub_s": float(ml.group(8)),
        })
    mf = FAIL_RE.search(stderr_text)
    if mf:
        parsed["fail_reason"] = mf.group(1)
        parsed["n"] = int(mf.group(3))
    return parsed


def run_once(case_path: Path, run_dir: Path, tmp_dir: Path, pythonpath: str, method: str) -> dict:
    """Invoke src/run/run_case.py for one (case, method) trial."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    env = os.environ.copy()
    env["PYTHONPATH"] = pythonpath
    env["MPLBACKEND"] = "Agg"
    env["TMPDIR"] = str(tmp_dir)
    if method == "stock":
        env.pop("MSSPEC_V2_GPU_METHOD", None)
    else:
        env["MSSPEC_V2_GPU_METHOD"] = method

    t0 = time.perf_counter()
    with VramMonitor() as mon:
        proc = subprocess.run(
            [sys.executable, "-B", str(RUN_CASE), str(case_path), str(run_dir)],
            env=env, capture_output=True, text=True, check=False,
        )
    wall_s = time.perf_counter() - t0
    metrics = parse_stderr(proc.stderr)
    meta_path = run_dir / "meta.json"
    in_proc_s = None
    atoms = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        in_proc_s = meta.get("in_process_seconds")
        atoms = meta.get("atoms")
        if "n" not in metrics and meta.get("matrix_order"):
            metrics["n"] = int(meta["matrix_order"][0])

    # Remove bulky MsSpec calc scratch while keeping result.npz and meta.json
    calc_dir = run_dir / "calc"
    if calc_dir.exists():
        shutil.rmtree(calc_dir, ignore_errors=True)

    status = "ok" if proc.returncode == 0 else ("oom" if proc.returncode == 3 else f"rc_{proc.returncode}")
    if proc.returncode != 0 and "fail_reason" not in metrics:
        lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
        metrics["fail_reason"] = lines[-1][:100] if lines else f"exit_{proc.returncode}"

    return {
        "rc": proc.returncode,
        "status": status,
        "wall_s": wall_s,
        "in_process_s": in_proc_s,
        "atoms": atoms,
        "peak_vram_mib": mon.peak_mib,
        "delta_vram_mib": (mon.peak_mib - mon.idle_mib) if (mon.peak_mib is not None and mon.idle_mib is not None) else None,
        "result_npz": str(run_dir / "result.npz") if (run_dir / "result.npz").exists() else None,
        **metrics,
    }


def max_rel_dev(npz_a: str, npz_ref: str) -> float:
    """Compute max|I - I_ref| / max|I_ref| on cross_section_0."""
    with np.load(npz_a) as za, np.load(npz_ref) as zr:
        ia = za["cross_section_0"]
        ir = zr["cross_section_0"]
    return float(np.max(np.abs(ia - ir)) / np.max(np.abs(ir)))


def fmt_val(v: float | None, digits: int = 3, suffix: str = "") -> str:
    return "—" if v is None else f"{v:.{digits}f}{suffix}"


def fmt_speed(base: float | None, local: float | None) -> str:
    if base is None or local is None or local <= 0:
        return "—"
    return f"{base / local:.2f}x"


def build_report(hw: dict, baseline: dict, records: list[dict], ref_kind: str) -> str:
    """Format a Markdown side-by-side comparison report vs Mohammed's RTX A500."""
    b_hw = baseline["machine"]
    lines = [
        "# MsSpec GPU Benchmark Comparison Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Local Machine:** {hw['gpu']} ({hw['gpu_vram_mib'] or '?'} MiB VRAM, driver {hw['driver']}) | {hw['cpu']} | {hw['nvcc']}",
        f"- **Baseline Reference Machine:** {b_hw['gpu']} | {b_hw['cpu']} | CUDA {b_hw['cuda']} ({b_hw['release']})",
        f"- **Accuracy Reference Used:** `{ref_kind}` (`d = max|I - I_ref| / max|I_ref|`, threshold `< 0.01` = `< 1%`)",
        "",
        "| Case | n | Method | Local Status | Your t_LU (s) | A500 t_LU (s) | LU Speedup | Your Wall (s) | A500 Wall (s) | Wall Speedup | Peak VRAM (MiB) | max|d| |",
        "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        b = r.get("baseline") or {}
        if r["status"] != "ok":
            st_txt = f"{r['status']} ({r.get('fail_reason', '')})".strip()
            a500_lu = fmt_val(b.get("lu_s")) if b.get("status") == "ok" else (b.get("status") or "—")
            a500_wall = fmt_val(b.get("wall_s")) if b.get("status") == "ok" else (b.get("status") or "—")
            lines.append(
                f"| {r['case_id']} | {r.get('n') or r['case_n_est']} | {r['method']} | {st_txt} | "
                f"— | {a500_lu} | — | — | {a500_wall} | — | "
                f"{fmt_val(r.get('peak_vram_mib'), 0)} | — |"
            )
            continue
        a_lu = b.get("lu_s") if b.get("status") == "ok" else None
        a_wall = b.get("wall_s") if b.get("status") == "ok" else None
        a_lu_str = fmt_val(a_lu) if b.get("status") in (None, "ok") else b.get("status")
        a_wall_str = fmt_val(a_wall) if b.get("status") in (None, "ok") else b.get("status")
        md_str = "ref" if r.get("is_ref") else ("—" if r.get("max_d") is None else f"{r['max_d']:.2e}")
        lines.append(
            f"| {r['case_id']} | {r['n']} | {r['method']} | ok | "
            f"{fmt_val(r.get('lu_s'))} | {a_lu_str} | {fmt_speed(a_lu, r.get('lu_s'))} | "
            f"{fmt_val(r.get('wall_s'))} | {a_wall_str} | {fmt_speed(a_wall, r.get('wall_s'))} | "
            f"{fmt_val(r.get('peak_vram_mib'), 0)} | {md_str} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MsSpec GPU examples and compare to RTX A500 baseline.")
    parser.add_argument("--suite", default="quick", help="Suite name (quick, full, large16g, all) or comma-separated case IDs")
    parser.add_argument("--methods", default="lblock_fp16_int8,fp16_lu,fp16_lu_refined",
                        help="Comma-separated GPU solver methods")
    parser.add_argument("--include-cusolver", action="store_true",
                        help="Append cusolver_unrefined,cusolver_refined to --methods")
    parser.add_argument("--with-cpu", action="store_true",
                        help="Also run unmodified FP64 CPU MsSpec (requires --stock-root or MSSPEC_STOCK_ROOT)")
    parser.add_argument("--repeats", type=int, default=1, help="Timed repeats per (case, method)")
    parser.add_argument("--gpu-root", default=os.environ.get("MSSPEC_GPU_ROOT", ""),
                        help="Path to GPU-built MsSpec root (default: $MSSPEC_GPU_ROOT or .msspec_gpu)")
    parser.add_argument("--stock-root", default=os.environ.get("MSSPEC_STOCK_ROOT", ""),
                        help="Path to unmodified CPU MsSpec root (for --with-cpu)")
    parser.add_argument("--out-dir", default=str(REPO / "examples" / "results"),
                        help="Directory for run outputs and benchmark_report.{md,json}")
    args = parser.parse_args()

    gpu_root = Path(args.gpu_root) if args.gpu_root else (REPO / ".msspec_gpu")
    gpu_src = gpu_root / "msspec_python3" / "src"
    if not gpu_src.is_dir():
        raise SystemExit(
            f"GPU MsSpec root not found: {gpu_src}\n"
            "Build it first (see examples/README.md) and pass --gpu-root or set MSSPEC_GPU_ROOT."
        )

    stock_src = None
    if args.with_cpu:
        if not args.stock_root:
            raise SystemExit("--with-cpu requires --stock-root or MSSPEC_STOCK_ROOT")
        stock_src = Path(args.stock_root) / "msspec_python3" / "src"
        if not stock_src.is_dir():
            raise SystemExit(f"CPU MsSpec root not found: {stock_src}")

    baseline = json.loads(BASELINE_PATH.read_text())
    all_cases = baseline["cases"]
    if args.suite == "all":
        selected = all_cases
    elif args.suite in ("quick", "full", "large16g"):
        selected = [c for c in all_cases if args.suite in c["suite"]]
    else:
        wanted = {s.strip() for s in args.suite.split(",") if s.strip()}
        selected = [c for c in all_cases if c["id"] in wanted]
        missing = wanted - {c["id"] for c in selected}
        if missing:
            raise SystemExit(f"Unknown case ID(s): {sorted(missing)}")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.include_cusolver:
        for m in ("cusolver_unrefined", "cusolver_refined"):
            if m not in methods:
                methods.append(m)
    if args.with_cpu and "stock" not in methods:
        methods = ["stock"] + methods

    out_dir = Path(args.out_dir).resolve()
    tmp_dir = out_dir / "work"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_hardware()

    print(f"Local machine : {hw['gpu']} ({hw['gpu_vram_mib'] or '?'} MiB), {hw['cpu']}, {hw['nvcc']}")
    print(f"Baseline      : {baseline['machine']['gpu']}, {baseline['machine']['cpu']}")
    print(f"Suite         : {args.suite} ({len(selected)} cases) | Methods: {', '.join(methods)} | Repeats: {args.repeats}\n")

    records = []
    for case in selected:
        cpath = REPO / case["case_path"]
        ref_npz = None
        case_recs = {}
        # Run reference method first if present so max|d| can be evaluated cleanly
        order = sorted(methods, key=lambda m: (0 if m == "stock" else (1 if m == "fp16_lu_refined" else 2)))
        for method in order:
            py_src = str(stock_src) if method == "stock" else str(gpu_src)
            trials = []
            for rep in range(1, args.repeats + 1):
                run_dir = out_dir / "runs" / f"{case['id']}__{method}__r{rep}"
                print(f"-> {case['id']} ({case['n']}) | {method} [repeat {rep}/{args.repeats}] ...", flush=True)
                res = run_once(cpath, run_dir, tmp_dir, py_src, method)
                trials.append(res)
                if res["status"] != "ok":
                    break

            ok_trials = [t for t in trials if t["status"] == "ok"]
            if ok_trials:
                rec = {
                    "case_id": case["id"],
                    "case_n_est": case["n"],
                    "n": ok_trials[0].get("n") or case["n"],
                    "atoms": ok_trials[0].get("atoms") or case["atoms"],
                    "method": method,
                    "status": "ok",
                    "repeats": len(ok_trials),
                    "wall_s": statistics.mean(t["wall_s"] for t in ok_trials),
                    "build_s": statistics.mean(t["build_s"] for t in ok_trials) if ok_trials[0].get("build_s") is not None else None,
                    "lu_s": statistics.mean(t["lu_s"] for t in ok_trials) if ok_trials[0].get("lu_s") is not None else None,
                    "refine_s": statistics.mean(t["refine_s"] for t in ok_trials) if ok_trials[0].get("refine_s") is not None else None,
                    "peak_vram_mib": max((t["peak_vram_mib"] for t in ok_trials if t["peak_vram_mib"] is not None), default=None),
                    "alpha": ok_trials[0].get("alpha"),
                    "result_npz": ok_trials[0]["result_npz"],
                    "baseline": case["methods"].get(method),
                }
                if method == "stock":
                    ref_npz = rec["result_npz"]
                    rec["is_ref"] = True
                elif method == "fp16_lu_refined" and ref_npz is None:
                    ref_npz = rec["result_npz"]
                    rec["is_ref"] = not args.with_cpu
            else:
                fail = trials[-1]
                rec = {
                    "case_id": case["id"],
                    "case_n_est": case["n"],
                    "n": fail.get("n") or case["n"],
                    "method": method,
                    "status": fail["status"],
                    "fail_reason": fail.get("fail_reason"),
                    "peak_vram_mib": fail.get("peak_vram_mib"),
                    "baseline": case["methods"].get(method),
                }
            case_recs[method] = rec

        for method in methods:
            rec = case_recs[method]
            if rec["status"] == "ok" and not rec.get("is_ref") and ref_npz and rec.get("result_npz"):
                rec["max_d"] = max_rel_dev(rec["result_npz"], ref_npz)
            records.append(rec)

    ref_kind = "stock (FP64 CPU)" if args.with_cpu else "fp16_lu_refined (FP64-refined GPU, <=3.1e-6 vs CPU)"
    report_md = build_report(hw, baseline, records, ref_kind)
    (out_dir / "benchmark_report.md").write_text(report_md)
    (out_dir / "benchmark_report.json").write_text(json.dumps({
        "local_hardware": hw,
        "baseline_hardware": baseline["machine"],
        "suite": args.suite,
        "methods": methods,
        "accuracy_reference": ref_kind,
        "records": [{k: v for k, v in r.items() if k != "baseline"} for r in records],
    }, indent=2) + "\n")
    print("\n" + report_md)
    print(f"Saved: {out_dir / 'benchmark_report.md'}")
    print(f"Saved: {out_dir / 'benchmark_report.json'}")


if __name__ == "__main__":
    main()

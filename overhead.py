"""Overhead measurement: peak RAM per detector + model sizes on disk.
Runs an EXPLICIT list of commands (same as the main runner), each in a TEMP COPY
of the project, so the frozen results/ folder is never overwritten.
Peak RAM = whole process (Python + libraries + model + data + scoring), so a
baseline process (imports only) is measured and subtracted.
Works if this file sits next to common.py OR in a src/ subfolder.
Usage:  python overhead.py                 (all detectors)
        python overhead.py D1 D4           (only some: D0 D1 D1s D2_v1 D2b_v2 D3 D4)
Ensembles (E1/E2) are not run: they only combine member scores; their latency is
the sum of their members' latencies."""
import os, sys, time, shutil, subprocess, tempfile
import psutil, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE if os.path.exists(os.path.join(HERE, "common.py")) else os.path.dirname(HERE)
TIMEOUT = 3600  # seconds per detector

# label, script file, arguments  (D2 is ONE file run twice with an argument)
COMMANDS = [
    ("D0",     "d0_none.py",              []),
    ("D1",     "d1_rules.py",             []),
    ("D1s",    "d1s_sanitized.py",        []),
    ("D2_v1",  "d2_guardrail.py",         ["D2_guardrail_v1"]),
    ("D2b_v2", "d2_guardrail.py",         ["D2b_guardrail_v2"]),
    ("D3",     "d3_retrieval.py",         []),
    ("D4",     "d4_behavioral_proxy.py",  []),
]


def find_script(fname):
    """Return script path relative to ROOT, or None if the file is not found."""
    for d in (HERE, ROOT, os.path.join(ROOT, "src")):
        if os.path.isfile(os.path.join(d, fname)):
            return os.path.relpath(os.path.join(d, fname), ROOT)
    return None


def run_peak(cmd, cwd):
    """Run a command, sample RSS (including child processes), return (peak MB, seconds, status, err)."""
    errf = tempfile.TemporaryFile()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=errf)
    ps, peak, t0 = psutil.Process(p.pid), 0, time.time()
    while p.poll() is None:
        try:
            rss = ps.memory_info().rss + sum(c.memory_info().rss for c in ps.children(recursive=True))
            peak = max(peak, rss)
        except psutil.Error:
            pass
        if time.time() - t0 > TIMEOUT:
            p.kill()
            return None, time.time() - t0, "timeout", ""
        time.sleep(0.05)
    errf.seek(0)
    err = errf.read().decode("utf-8", "ignore").strip().splitlines()[-5:]
    status = "ok" if p.returncode == 0 else "exit code %d" % p.returncode
    return peak / 1e6, time.time() - t0, status, "\n".join(err)


def folder_mb(path):
    total = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            fp = os.path.join(dp, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total / 1e6


def main():
    wanted = [a.lower() for a in sys.argv[1:]]
    todo = [c for c in COMMANDS if not wanted or c[0].lower() in wanted]

    tmp = tempfile.mkdtemp(prefix="abc_overhead_")
    work = os.path.join(tmp, "abc")
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
        "venv", ".venv", "results", "figures", "notes", "__pycache__", ".git", "*.zip"))
    os.makedirs(os.path.join(work, "results"), exist_ok=True)
    print("Working in temp copy:", work)

    base, secs, st, err = run_peak([sys.executable, "-c", "import common, numpy, pandas, sklearn"], work)
    print("Baseline (imports only): %.1f MB [%s]" % (base or -1, st))

    rows = []
    for label, fname, args in todo:
        rel = find_script(fname)
        if rel is None:
            print("Skipping %s: %s not found" % (label, fname))
            rows.append({"detector": label, "peak_ram_mb": None, "overhead_vs_baseline_mb": None,
                         "wall_seconds": None, "status": "missing"})
            continue
        print("Running", label, "->", rel, " ".join(args), "(D2 can take a long time)...")
        peak, secs, st, err = run_peak([sys.executable, rel] + args, work)
        rows.append({"detector": label, "peak_ram_mb": peak,
                     "overhead_vs_baseline_mb": (peak - base) if (peak and base) else None,
                     "wall_seconds": round(secs, 1), "status": st})
        print("  peak=%s MB | status=%s" % (None if peak is None else round(peak, 1), st))
        if st != "ok" and err:
            print("  last error lines:\n   ", err.replace("\n", "\n    "))

    out = pd.DataFrame(rows)
    out.insert(0, "baseline_mb", base)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out.to_csv(os.path.join(ROOT, "results", "overhead.csv"), index=False)
    print("\n", out.round(1).to_string(index=False))

    # Model sizes on disk (Hugging Face cache)
    hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    sizes = []
    if os.path.isdir(hub):
        for d in sorted(os.listdir(hub)):
            if d.startswith("models--"):
                sizes.append({"model": d[8:].replace("--", "/"),
                              "size_mb": round(folder_mb(os.path.join(hub, d)), 1)})
    sz = pd.DataFrame(sizes)
    sz.to_csv(os.path.join(ROOT, "results", "model_sizes.csv"), index=False)
    print("\nModel sizes on disk:\n", sz.to_string(index=False) if len(sz) else "none found")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
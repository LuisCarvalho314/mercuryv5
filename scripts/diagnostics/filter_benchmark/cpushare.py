"""Training workers' CPU seconds per wall second: 90 s with no evaluation, then 90 s with a back-to-back E8 evaluation loop."""
import os, re, signal, subprocess, sys, time
D = "/Users/lcarv/.claude/jobs/0f72fa63/tmp/filter"; W = "/Users/lcarv/PycharmProjects/mercuryv5/.claude/worktrees/em-prob-space"
def sec(s):
    p = re.split("[:-]", s); v = [float(x) for x in p]; return sum(x * m for x, m in zip(v[::-1], (1, 60, 3600, 86400)))
def workers():
    out = subprocess.run(["ps", "-axo", "pid=,time=,command="], capture_output=True, text=True).stdout.splitlines(); r = {}
    for l in out:
        pid, t, cmd = l.split(None, 2)
        if ".venv-jax/bin/python" in cmd and "filter_bench" not in cmd and "time -l" not in cmd:
            r[int(pid)] = sec(t)
    return r
def window(sec_):
    a, t0 = workers(), time.time(); time.sleep(sec_); b, t1 = workers(), time.time()
    common = set(a) & set(b); return {p: (b[p] - a[p]) / (t1 - t0) for p in common}
idle = window(90)
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
loop = subprocess.Popen(["bash", "-c", f"cd {W}; while true; do nice -n 15 ../../../.venv/bin/python {D}/filter_bench.py run '7x7 GT2 hl080' E8 {D}/runs/loop.json >/dev/null 2>&1; done"],
                        env=env, start_new_session=True)
time.sleep(5); busy = window(90); os.killpg(loop.pid, signal.SIGTERM)
c = sorted(set(idle) & set(busy))
print("workers", len(c)); print("idle CPU share per worker", [round(idle[p], 3) for p in c]); print("busy CPU share per worker", [round(busy[p], 3) for p in c])
print("mean idle", round(sum(idle[p] for p in c) / len(c), 4), "mean busy", round(sum(busy[p] for p in c) / len(c), 4))

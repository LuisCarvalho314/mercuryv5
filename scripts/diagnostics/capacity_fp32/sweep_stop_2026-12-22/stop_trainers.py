"""Graceful stop: resume each paused trainer (SIGCONT) and stop it (SIGTERM) right after its next atomic latest.npz save,
or let it finish if its next save is the final iteration. Logs JSON lines to trainer_stop.log."""
import json, os, signal, sys, time; from pathlib import Path
import numpy as np
ST = Path(sys.argv[1]); LOG = ST / "trainer_stop.log"
def log(**r):
    with open(LOG, "a") as f: f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), **r)) + "\n")
def alive(p):
    try: os.kill(p, 0); return True
    except ProcessLookupError: return False
def latest(d):
    try: return int(np.load(d / "latest.npz")["iteration"])
    except Exception: return None
T = {}
for pid, run in json.loads(sys.argv[2]).items():
    d = Path(run); T[int(pid)] = dict(dir=d, start=latest(d)); log(event="resume_until_checkpoint", pid=int(pid), run=str(d), latest_at_stop=T[int(pid)]["start"])
    os.kill(int(pid), signal.SIGCONT)
while T:
    for pid, t in list(T.items()):
        d = t["dir"]; k = latest(d); fin = (d / "iteration=20000.npz").exists()
        if not alive(pid):
            log(event="exited", pid=pid, run=str(d), finished=fin, final_checkpoint=fin, latest=k); del T[pid]; continue
        if k is not None and t["start"] is not None and k > t["start"] and not fin:
            time.sleep(0.5); os.kill(pid, signal.SIGTERM); log(event="stopped_after_checkpoint", pid=pid, run=str(d), latest=latest(d)); t["start"] = 10**9
    time.sleep(2)
log(event="all_trainers_stopped")

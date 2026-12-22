"""python3 -m unittest discover -s dashboard/tests   (standard library only; builds a throwaway results tree)"""
import http.client
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server as sv  # noqa: E402


def row(step, s, valid=True):
    cf = {b: s - .1 for b in sv.BASE}
    return dict(step=step, valid=valid, canonical_filtering=cf, fallback_rows=2., fallback_mass_filter=.01, openloop={str(h): s for h in sv.HORIZONS}, **{b: s for b in sv.BASE}) if valid else dict(step=step, valid=False, S_TV_A=None)


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp()); self.root = self.t / "results/pilot"; self.st = sv.Store(self.t, self.t / "cache/c.sqlite")
        for i in range(2):
            self.run_(0, i, "nll", [row(0, .2), row(100, .6 + .2 * i)])

    def tearDown(self):
        self.st.db().close(); shutil.rmtree(self.t)

    def pd(self, w, i, n=1000):
        d = self.root / f"problems/N7_GT1.5_n{n}/walk={w}_init={i}"; d.mkdir(parents=True, exist_ok=True)
        (d / "problem.json").write_text(json.dumps(dict(clones_per_symbol=[1, 8], clones=9))); return d

    def run_(self, w, i, arm, rows, n=1000):
        d = self.pd(w, i, n); (d / "runs" / arm).mkdir(parents=True, exist_ok=True); (d / "runs" / arm / "done.json").write_text(json.dumps(dict(iterations=100)))
        if rows:
            (d / "eval_strict" / arm).mkdir(parents=True, exist_ok=True); (d / "eval_strict" / arm / "metrics.json").write_text(json.dumps(dict(rows=rows, coverage=dict(empty_rows=2, rows=36, evaluation_transitions=100, evaluation_transitions_empty_row=1, evaluation_transitions_impossible=0))))
        return d

    def rows(self, **q):
        d = self.st.data({k: [str(v)] for k, v in q.items()}); return [dict(zip(d["cols"], r)) for r in d["rows"]]

    def test_aggregation_filters_and_decoders(self):
        self.st.scan(); r = [x for x in self.rows() if x["step"] == 100][0]
        self.assertAlmostEqual(r["S_TV_A_full"], .7); self.assertAlmostEqual(r["S_TV_A_causal"], .6); self.assertEqual((r["alloc"], r["n"], r["total"]), ("GT1.5", 1000, 2)); self.assertAlmostEqual(r["ol64"], .7)
        self.assertAlmostEqual([x for x in self.rows(init=1) if x["step"] == 100][0]["S_TV_A_full"], .8); self.assertEqual(self.rows(env="L23"), []); self.assertEqual(self.rows(walk=5), [])
        self.assertEqual(self.st.data({"step": ["0"]})["step"], 0)

    def test_new_results_appear_and_unchanged_files_are_not_reread(self):
        self.st.scan(); v = self.st.version; self.assertEqual(self.st.scan(), 0); self.assertEqual(self.st.version, v)
        self.run_(3, 0, "hl005", [row(100, .9)]); self.assertGreater(self.st.scan(), 0); self.assertGreater(self.st.version, v); self.assertIn(3, self.st.meta()["walks"]); self.assertEqual(len(self.rows(walk=3)), 1)
        self.assertEqual(sv.Store(self.t, self.t / "cache/c.sqlite").scan(), 0)                       # a restart uses the cache

    def test_invalid_checkpoints_are_counted_not_averaged(self):
        self.run_(0, 1, "nll", [row(100, 0, valid=False)]); self.st.scan(); r = [x for x in self.rows() if x["step"] == 100][0]
        self.assertEqual((r["valid"], r["total"]), (1, 2)); self.assertAlmostEqual(r["S_TV_A_full"], .6)

    def test_legacy_is_separate(self):
        d = self.pd(0, 0) / "eval/nll"; (d / "cross_decoder=lag1").mkdir(parents=True)
        (d / "canonical.json").write_text(json.dumps(dict(decoder="full", rows=[dict(step=100, S_TV_A=.11)]))); (d / "cross_decoder=lag1/canonical.json").write_text(json.dumps(dict(decoder="lag1", rows=[dict(step=100, S_TV_A=.22)])))
        self.st.scan(); r = self.rows(src="legacy"); self.assertEqual(len(r), 1); self.assertEqual((r[0]["S_TV_A_full"], r[0]["S_TV_A_causal"], r[0]["ol0"]), (.11, .22, None))
        self.assertAlmostEqual([x for x in self.rows() if x["step"] == 100][0]["S_TV_A_full"], .7); self.assertRaises(ValueError, self.st.data, {"src": ["x"]})

    def test_partial_file_is_retried_and_removed_file_is_dropped(self):
        f = self.pd(0, 0) / "eval_strict/nll/metrics.json"; good = f.read_text(); f.write_text(good[:50]); self.st.scan(); self.assertEqual(len(self.st.errors), 1)
        f.write_text(good); self.st.scan(); self.assertEqual(len(self.st.errors), 0); self.assertEqual([x for x in self.rows() if x["step"] == 100][0]["total"], 2)
        f.unlink(); self.st.scan(); self.assertEqual([x for x in self.rows() if x["step"] == 100][0]["total"], 1)

    def sweep(self, events, status=None, age=0):
        tag = self.root / "sweep/x"; tag.mkdir(parents=True, exist_ok=True); (tag / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        if status:
            (tag / "status.json").write_text(json.dumps(status)); t = time.time() - age; os.utime(tag / "status.json", (t, t))
        self.st.scan(); return sv.sweep_status(self.st, self.root, tag)

    def test_progress_and_estimate(self):
        for w in range(4):
            self.pd(w, 0, 5000)
        now = time.time(); a = dict(envs="['N7']", allocations="['GT1.5']", sizes="[5000]", walk_seeds="[0, 1, 2, 3]", init_seeds="[0]", arms="['nll']", iterations="100", eval="False", dry_run="False")
        ev = [dict(time=now - 100, kind="info", msg="4 jobs", args=a), dict(time=now, kind="end", worker="gpu", seconds=99, n_jobs=1, jobs=["N7_GT1.5_n5000/walk=0_init=0/nll"])]
        s = self.sweep(ev, dict(pending_eval=0, running=[dict(kind="gpu", n=1, since_s=1)])); self.assertEqual((s["state"], s["trained"], s["total"]), ("running", 1, 4)); self.assertAlmostEqual(s["eta_s"], 300, delta=2)   # 100 s per job, 3 left
        self.assertIsNone(self.sweep(ev[:1], dict(pending_eval=0, running=[]))["eta_s"]); s = self.sweep(ev, dict(pending_eval=0, running=[]), age=600); self.assertEqual((s["state"], s["eta_s"]), ("stopped", None))
        self.assertEqual(self.sweep(ev + [dict(time=now, kind="info", msg="sweep complete", elapsed_s=1)], dict(pending_eval=0, running=[]))["state"], "complete"); a["dry_run"] = "True"; self.assertIsNone(self.sweep(ev))

    def test_http_is_read_only_and_contained(self):
        self.st.scan(); ex = self.t / "existing"; H = type("H", (sv.Handler,), dict(store=self.st, res=sv.Resources(self.t), existing=ex)); srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()

        def get(path, host="localhost:1", method="GET"):
            c = http.client.HTTPConnection("127.0.0.1", srv.server_port); c.request(method, path, headers=dict(Host=host)); r = c.getresponse(); b = r.read(); c.close(); return r.status, b
        (self.t / "secret").write_text("s"); self.assertEqual(get("/")[0], 200); self.assertEqual(get("/api/meta", "evil.example")[0], 403)
        for p in ("/../secret", "/existing/../secret", "/%2e%2e/secret", "/api/monitor?name=../secret", "/server.py", "/../server.py"):
            self.assertIn(get(p)[0], (400, 404), p)
        self.assertEqual(get("/api/meta", method="POST")[0], 501); self.assertEqual(get("/existing/")[0], 404)
        ex.mkdir(); (ex / "index.html").write_text("old"); (ex / "data.json").write_text("{}"); self.assertEqual(get("/existing/"), (200, b"old")); self.assertEqual(get("/data.json"), (200, b"{}")); self.assertTrue(json.loads(get("/api/meta")[1])["existing"]); srv.shutdown(); srv.server_close()


if __name__ == "__main__":
    unittest.main()

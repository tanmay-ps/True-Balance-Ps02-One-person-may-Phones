"""app.py backend parity with run.py, Ring View, and a live UI call.  python tests/test_app.py"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import app

checks = []
with tempfile.TemporaryDirectory() as folder:
    for scoring, extra in (("batch_diffused", []), ("causal_only", ["--causal-only"])):
        target = os.path.join(folder, scoring + ".csv")
        subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), "--output", target] + extra,
                       check=True, capture_output=True)
        out = app.score_and_report(app.HOLDOUT[0], app.HOLDOUT[1], "backfill",
                                   app.TAUS[scoring], scoring)
        with open(out[1], "rb") as a, open(target, "rb") as b:
            checks.append(("scores.csv byte-identical to run.py (%s)" % scoring, a.read() == b.read()))
    rings = list(out[3]["ring_id"])
    good = all("<svg" in graph and why.count("\n- ") == 3
               for graph, why in (app.show_ring(out[7], r) for r in rings))
    checks.append(("Ring View: graph and 3 reasons for all %d rings" % len(rings), good))
    with open(app.HOLDOUT[0]) as handle:
        lines = handle.read().splitlines()[:200]
    broken = os.path.join(folder, "broken.csv")
    with open(broken, "w") as handle:       # no ts column, a repeated row
        handle.write("\n".join(",".join(v for i, v in enumerate(l.split(",")) if i != 1)
                               for l in lines + [lines[1]]))
    out = app.score_and_report(broken, None, "strict", app.SAVED_TAU)
    checks.append(("malformed upload handled with notes", "missing column" in out[0]))
demo = app.build_ui()
demo.launch(prevent_thread_lock=True, quiet=True)
from gradio_client import Client
result = Client(demo.local_url, verbose=False).predict(
    "backfill", app.SAVED_TAU, "batch_diffused", api_name="/holdout")
checks.append(("live UI holdout endpoint responds", len(result) >= 7))
demo.close()
for label, ok in checks:
    print("  [%s] %s" % ("PASS" if ok else "FAIL", label))
print("app checks: %d passed, %d failed" % (sum(o for _, o in checks), sum(not o for _, o in checks)))
sys.exit(0 if all(o for _, o in checks) else 1)

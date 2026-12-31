"""25 malformed-input cases run through the real CLI.  python tests/test_malformed.py [run.py]"""
import csv
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 300


def load():
    with open(os.path.join(ROOT, "data", "applications.csv"), newline="") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:N + 1]


HEAD, ROWS = load()


def text(head=HEAD, rows=ROWS, newline="\n"):
    return newline.join(",".join(r) for r in [head] + rows) + newline


def put(column, value, which=(0,)):
    rows = [list(r) for r in ROWS]
    for i in which:
        rows[i][HEAD.index(column)] = value
    return text(rows=rows)


def drop(*columns):
    keep = [i for i, c in enumerate(HEAD) if c not in columns]
    return text([HEAD[i] for i in keep], [[r[i] for i in keep] for r in ROWS])


ALL = range(N)
CASES = [
    ("blank ts", put("ts", ""), N),
    ("all ts blank", put("ts", "", ALL), N),
    ("garbage ts", put("ts", "not-a-date", (0, 5, 9)), N),
    ("non-ISO ts", put("ts", "05-10-2026 14:22", (0, 1)), N),
    ("out-of-range ts", put("ts", "9999-99-99T99:99:99"), N),
    ("duplicate application_id", put("application_id", ROWS[1][0]), N),
    ("every application_id equal", put("application_id", "A1", ALL), N),
    ("blank application_id", put("application_id", "", (0, 1)), N),
    ("missing ts column", drop("ts"), N),
    ("missing application_id column", drop("application_id"), N),
    ("missing amount column", drop("amount"), N),
    ("missing three ID columns", drop("device_id", "sim_hash", "payout_account_hash"), N),
    ("missing name and dob", drop("name", "dob"), N),
    ("rows of empty fields", text(rows=ROWS + [[""] * len(HEAD)] * 3), N + 3),
    ("NaN amount", put("amount", "NaN", (0, 1)), N),
    ("Inf and negative amount", put("amount", "-inf", (0, 1)), N),
    ("huge amount", put("amount", "1e308", (0, 1)), N),
    ("garbage dob", put("dob", "31-02-20xx", (0, 1)), N),
    ("Unicode names", put("name", "\u0930\u093e\u0939\u0941\u0932 \u015a", (0, 1)), N),
    ("reordered and extra columns", text(HEAD[::-1] + ["extra"],
                                         [r[::-1] + ["x"] for r in ROWS]), N),
    ("cp1252 bytes", put("name", "Jos\u00e9 Dsouza").encode("cp1252"), N),
    ("BOM, CRLF, spaced headers", ("\ufeff" + text([" %s " % c.upper() for c in HEAD],
                                                    newline="\r\n")), N),
    ("unterminated quote", put("name", '"Amit Das'), N),
    ("extra fields on a row", text(rows=[ROWS[0] + ["x", "y"]] + ROWS[1:]), N),
    ("UTF-16 with NUL-safe decode", text().encode("utf-16"), N),
]


def main():
    runner = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "run.py")
    failed = 0
    with tempfile.TemporaryDirectory() as folder:
        for number, (label, content, expected) in enumerate(CASES, start=1):
            source = os.path.join(folder, "in.csv")
            target = os.path.join(folder, "out%d.csv" % number)
            with open(source, "wb") as handle:
                handle.write(content if isinstance(content, bytes) else content.encode("utf-8"))
            done = subprocess.run([sys.executable, runner, "--input", source, "--output",
                                   target], capture_output=True, timeout=60)
            problem = ""
            if done.returncode:
                problem = "crash: " + done.stderr.decode(errors="replace").strip().split("\n")[-1][:90]
            else:
                with open(target, newline="", encoding="utf-8") as handle:
                    out = list(csv.reader(handle))
                if out[0] != ["application_id", "fraud_score", "ring_id"]:
                    problem = "bad header"
                elif len(out) - 1 != expected:
                    problem = "rows %d, expected %d" % (len(out) - 1, expected)
                elif not all(0.0 <= float(r[1]) <= 1.0 for r in out[1:]):
                    problem = "score outside [0, 1]"
            failed += bool(problem)
            print("  [%s] %2d %s %s" % ("FAIL" if problem else "PASS", number, label, problem))
    print("malformed input: %d/%d passed, %d failed" % (len(CASES) - failed, len(CASES), failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

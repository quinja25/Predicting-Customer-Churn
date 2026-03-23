"""
Lightweight watcher: polls predicting_churn.ipynb every 30s.
Ignores stale errors from previous kernel sessions.
Only alerts on NEW errors in cells with exec_count > BASELINE_EXEC.
"""
import json
import os
import re
import time
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).parent / "predicting_churn.ipynb"
SUBMISSION_PATH = Path(__file__).parent / "submission.csv"
POLL_INTERVAL = 30
LOG_FILE = Path(__file__).parent / "watch.log"

# Cells that had errors in the OLD kernel session — ignore these
KNOWN_STALE_ERROR_CELLS = {40}   # cell 40 had exec=1 NameError from prev session
# Any newly completed cell must have exec_count > this to be "from current session"
BASELINE_EXEC = 26


def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def check_notebook():
    nb = json.load(open(NOTEBOOK_PATH, encoding="utf-8"))
    max_exec = 0
    new_errors = []
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        ec = cell.get("execution_count") or 0
        if ec > max_exec:
            max_exec = ec
        # Only flag errors from cells that ran in the CURRENT session
        if ec > BASELINE_EXEC and i not in KNOWN_STALE_ERROR_CELLS:
            for out in cell.get("outputs", []):
                if out.get("output_type") == "error":
                    ename = out.get("ename", "")
                    evalue = out.get("evalue", "")
                    new_errors.append((i, ec, ename, evalue))
    done = SUBMISSION_PATH.exists()
    return max_exec, new_errors, done


last_mtime = 0
last_exec = BASELINE_EXEC
log("=" * 50)
log("Watcher restarted (stale-error-aware). Baseline exec=26.")
log("Waiting for Jupyter kernel to complete cell 39 (XGB)...")

while True:
    time.sleep(POLL_INTERVAL)
    try:
        mtime = os.path.getmtime(NOTEBOOK_PATH)
    except OSError:
        continue

    if mtime == last_mtime:
        continue

    last_mtime = mtime

    try:
        max_exec, new_errors, done = check_notebook()
    except Exception as e:
        log(f"Parse error: {e}")
        continue

    if done:
        log("✓ submission.csv EXISTS — pipeline complete!")
        break

    if max_exec > last_exec:
        log(f"Cell completed! exec_count advanced to {max_exec}")
        last_exec = max_exec

    if new_errors:
        for cell_idx, ec, ename, evalue in new_errors:
            log(f"NEW ERROR cell {cell_idx} (exec={ec}): {ename}: {evalue[:120]}")
        log("*** NEW ERROR — needs fix ***")
    elif max_exec > BASELINE_EXEC:
        log(f"Notebook saved cleanly (max_exec={max_exec}, no new errors)")

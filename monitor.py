"""
Monitors predicting_churn.ipynb while it runs in Jupyter.
When an error is detected, it fixes the source, saves the notebook,
then reruns the whole notebook via nbclient to get submission.csv.
"""
import json
import os
import re
import sys
import time
import subprocess
import traceback
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

NOTEBOOK_PATH = Path(__file__).parent / "predicting_churn.ipynb"
SUBMISSION_PATH = Path(__file__).parent / "submission.csv"
POLL_INTERVAL = 20  # seconds
LOG_FILE = Path(__file__).parent / "monitor.log"

# ── Logging ──────────────────────────────────────────────────────────────────

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def strip_ansi(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


# ── Error detection ───────────────────────────────────────────────────────────

def get_cell_errors(nb):
    """Returns list of (cell_idx, ename, evalue, tb) for cells with errors."""
    errors = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                ename = out.get("ename", "")
                evalue = out.get("evalue", "")
                tb = "\n".join(strip_ansi(l) for l in out.get("traceback", []))
                errors.append((i, ename, evalue, tb))
                break
    return errors


def all_done(nb):
    """Returns True if submission cell (45) has run successfully."""
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if "submission.csv" in src and "to_csv" in src:
            if cell.get("execution_count") is not None:
                outputs = cell.get("outputs", [])
                has_error = any(o.get("output_type") == "error" for o in outputs)
                if not has_error:
                    return True
    return False


# ── Error fixing ──────────────────────────────────────────────────────────────

def try_fix_cell(cell, ename, evalue, tb):
    """
    Attempt in-place fix of known errors.
    Returns True if source was patched, False otherwise.
    """
    src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
    original = src

    # GPU not available — CatBoost
    if "task_type='GPU'" in src and ("CatBoostError" in ename or "GPU" in evalue):
        src = src.replace("task_type='GPU'", "task_type='CPU'")
        log("  FIX: CatBoost GPU → CPU")

    # GPU not available — XGBoost
    if "device='cuda'" in src and ("XGBoostError" in ename or "cuda" in evalue.lower()):
        src = src.replace("device='cuda'", "device='cpu'")
        log("  FIX: XGBoost cuda → cpu")

    # GPU not available — LightGBM
    if "device='gpu'" in src and ("LightGBMError" in ename or "gpu" in evalue.lower()):
        src = src.replace("device='gpu'", "device='cpu'")
        log("  FIX: LightGBM gpu → cpu")

    # LightGBM early_stopping API change
    if "AttributeError" in ename and "lgb.early_stopping" in tb:
        src = re.sub(
            r"lgb\.early_stopping\((\d+)\)",
            r"lgb.early_stopping(stopping_rounds=\1)",
            src
        )
        src = re.sub(
            r"lgb\.log_evaluation\((\d+)\)",
            r"lgb.log_evaluation(period=\1)",
            src
        )
        log("  FIX: LightGBM early_stopping/log_evaluation API")

    if src != original:
        cell["source"] = src
        return True
    return False


# ── Notebook execution via nbclient ──────────────────────────────────────────

def execute_notebook():
    """Run the full notebook via nbclient. Returns 'success' or 'error'."""
    log("Loading notebook for execution...")
    nb = nbformat.read(str(NOTEBOOK_PATH), as_version=4)

    # Clear all outputs for a clean run
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    client = NotebookClient(
        nb,
        timeout=60 * 60 * 8,       # 8h per cell
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}},
    )

    any_fix = False
    MAX_EXEC_RETRIES = 3

    for attempt in range(1, MAX_EXEC_RETRIES + 1):
        log(f"nbclient execution attempt {attempt}/{MAX_EXEC_RETRIES}")
        success = False
        try:
            with client.setup_kernel():
                cell_errored = False
                for cell_idx, cell in enumerate(nb.cells):
                    if cell.cell_type != "code":
                        continue
                    src_preview = ("".join(cell["source"])[:60]).replace("\n", " ")
                    log(f"  → Cell {cell_idx:2d}: {src_preview}...")
                    try:
                        client.execute_cell(cell, cell_idx)
                    except CellExecutionError as exc:
                        ename, evalue, tb = "", str(exc), ""
                        for out in cell.get("outputs", []):
                            if out.get("output_type") == "error":
                                ename = out.get("ename", "")
                                evalue = out.get("evalue", "")
                                tb = "\n".join(strip_ansi(l) for l in out.get("traceback", []))
                                break
                        log(f"  ✗ Cell {cell_idx}: {ename}: {evalue[:120]}")
                        fixed = try_fix_cell(cell, ename, evalue, tb)
                        nbformat.write(nb, str(NOTEBOOK_PATH))
                        if fixed:
                            log("  Patch applied — restarting full execution.")
                        else:
                            log("  No auto-fix. Retrying from scratch anyway.")
                        cell_errored = True
                        break
                if not cell_errored:
                    success = True
        except Exception as exc:
            log(f"Unexpected error during execution: {exc}")
            traceback.print_exc()

        if success:
            nbformat.write(nb, str(NOTEBOOK_PATH))
            log("All cells completed.")
            return "success"

        # Reset for retry
        for cell in nb.cells:
            if cell.cell_type == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        time.sleep(5)

    nbformat.write(nb, str(NOTEBOOK_PATH))
    return "error"


# ── Main monitor loop ─────────────────────────────────────────────────────────

def monitor():
    log("=" * 60)
    log("Monitor started.")
    log(f"Notebook: {NOTEBOOK_PATH}")
    log(f"Polling every {POLL_INTERVAL}s ...")

    last_mtime = 0
    last_exec_counts = {}
    no_change_cycles = 0

    while True:
        time.sleep(POLL_INTERVAL)

        try:
            mtime = os.path.getmtime(NOTEBOOK_PATH)
        except OSError:
            log("Cannot stat notebook. Retrying...")
            continue

        if mtime == last_mtime:
            no_change_cycles += 1
            # After ~10 min with no change, check if submission already exists
            if no_change_cycles % 30 == 0:
                if SUBMISSION_PATH.exists():
                    log("submission.csv exists and notebook is stable. Done!")
                    return
                log(f"No notebook change for {no_change_cycles * POLL_INTERVAL}s ...")
            continue

        # File changed — reload
        last_mtime = mtime
        no_change_cycles = 0

        try:
            nb = nbformat.read(str(NOTEBOOK_PATH), as_version=4)
        except Exception as e:
            log(f"Failed to parse notebook: {e}")
            continue

        errors = get_cell_errors(nb)
        done = all_done(nb)

        # Summarise cell state
        run_cells = sum(
            1 for c in nb.cells
            if c.cell_type == "code" and c.get("execution_count") is not None
        )
        log(f"Notebook updated — {run_cells} code cells run, {len(errors)} error(s), done={done}")

        if done and SUBMISSION_PATH.exists():
            log("✓ submission.csv found. Monitoring complete.")
            return

        if errors:
            for cell_idx, ename, evalue, tb in errors:
                log(f"  ERROR cell {cell_idx}: {ename}: {evalue[:120]}")

            # Try to patch known errors
            patched = False
            nb2 = nbformat.read(str(NOTEBOOK_PATH), as_version=4)
            for cell_idx, ename, evalue, tb in errors:
                cell = nb2.cells[cell_idx]
                if try_fix_cell(cell, ename, evalue, tb):
                    patched = True
            if patched:
                nbformat.write(nb2, str(NOTEBOOK_PATH))
                log("Patches saved. Waiting 3s then launching nbclient...")
            else:
                log("No patches available. Launching nbclient from scratch...")

            time.sleep(3)
            status = execute_notebook()
            if status == "success":
                if SUBMISSION_PATH.exists():
                    log("✓ submission.csv created successfully!")
                    return
                else:
                    log("⚠ Execution finished but submission.csv missing. Check cell 45.")
                    return
            else:
                log("Execution via nbclient failed after retries. Manual fix needed.")
                return


if __name__ == "__main__":
    try:
        monitor()
    except KeyboardInterrupt:
        log("Monitor stopped by user.")

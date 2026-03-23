"""
Notebook runner with auto-error-fix loop.
Usage: python run_notebook.py
Runs predicting_churn.ipynb, fixes errors, restarts kernel, reruns until submission.csv is produced.
"""
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

NOTEBOOK_PATH = Path(__file__).parent / "predicting_churn.ipynb"
SUBMISSION_PATH = Path(__file__).parent / "submission.csv"
MAX_RETRIES = 5
TIMEOUT = 60 * 60 * 6  # 6 hours per cell (for long training)

LOG_FILE = Path(__file__).parent / "run_notebook.log"


def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def strip_ansi(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def get_error_info(error_output):
    ename = error_output.get("ename", "")
    evalue = error_output.get("evalue", "")
    tb = "\n".join(strip_ansi(l) for l in error_output.get("traceback", []))
    return ename, evalue, tb


def try_fix_error(nb, cell_idx, ename, evalue, tb):
    """
    Attempt to fix known errors in the notebook source.
    Returns True if a fix was applied (notebook modified in place).
    """
    cell = nb.cells[cell_idx]
    src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]

    # ── Fix 1: NameError for standard imports ────────────────────────────
    # If np/pd/etc not defined and it's not the import cell, it means kernel
    # was fresh and ran from wrong cell. We can't fix this by patching — we
    # need a full restart from cell 0. Signal with None.
    if ename == "NameError" and re.search(r"name '(np|pd|plt|sns|os|sys|re)' is not defined", evalue):
        log(f"  → Standard import not found ('{evalue}'). Will restart from cell 0.")
        return "restart"

    # ── Fix 2: LightGBM early stopping API change ────────────────────────
    if "lgb.early_stopping" in tb and "AttributeError" in ename:
        log("  → LightGBM early_stopping API issue. Patching callbacks.")
        new_src = src.replace(
            "callbacks=[lgb.early_stopping(200), lgb.log_evaluation(500)]",
            "callbacks=[lgb.early_stopping(stopping_rounds=200), lgb.log_evaluation(period=500)]",
        )
        if new_src != src:
            cell["source"] = new_src
            return True

    # ── Fix 3: CatBoost GPU not available ────────────────────────────────
    if "CatBoostError" in ename and "GPU" in evalue:
        log("  → CatBoost GPU unavailable. Switching to CPU.")
        new_src = src.replace("task_type='GPU'", "task_type='CPU'")
        if new_src != src:
            cell["source"] = new_src
            return True

    # ── Fix 4: XGBoost device='cuda' not found ───────────────────────────
    if "XGBoostError" in ename and "cuda" in evalue.lower():
        log("  → XGBoost CUDA unavailable. Switching to cpu.")
        new_src = src.replace("device='cuda'", "device='cpu'")
        if new_src != src:
            cell["source"] = new_src
            return True

    # ── Fix 5: LightGBM device gpu not available ─────────────────────────
    if "LightGBMError" in ename and "gpu" in evalue.lower():
        log("  → LightGBM GPU unavailable. Switching to cpu.")
        new_src = src.replace("device='gpu'", "device='cpu'")
        if new_src != src:
            cell["source"] = new_src
            return True

    # ── Fix 6: KeyError on column names after get_dummies ────────────────
    if ename == "KeyError" and "X_test" in tb:
        log("  → Possible column mismatch in X_test. No auto-fix available — manual review needed.")
        return False

    # ── Fix 7: MemoryError ───────────────────────────────────────────────
    if ename == "MemoryError":
        log("  → MemoryError detected. No auto-fix. Try reducing n_estimators or n_splits.")
        return False

    log(f"  → No auto-fix for {ename}: {evalue}")
    return False


def run_notebook(attempt: int):
    log(f"\n{'='*60}")
    log(f"ATTEMPT {attempt}: Loading notebook...")
    nb = nbformat.read(str(NOTEBOOK_PATH), as_version=4)

    # Clear all outputs so we get a clean run
    for cell in nb.cells:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    client = NotebookClient(
        nb,
        timeout=TIMEOUT,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}},
    )

    try:
        log("Starting kernel and executing notebook...")
        with client.setup_kernel():
            for cell_idx, cell in enumerate(nb.cells):
                if cell["cell_type"] != "code":
                    continue
                src_preview = ("".join(cell["source"])[:60]).replace("\n", " ")
                log(f"  Cell {cell_idx:2d}: {src_preview}...")
                try:
                    client.execute_cell(cell, cell_idx)
                    log(f"  Cell {cell_idx:2d}: OK")
                except CellExecutionError as exc:
                    # Find error output
                    ename, evalue, tb = "", str(exc), ""
                    for out in cell.get("outputs", []):
                        if out.get("output_type") == "error":
                            ename, evalue, tb = get_error_info(out)
                            break
                    log(f"  Cell {cell_idx:2d}: ERROR — {ename}: {evalue}")
                    fix_result = try_fix_error(nb, cell_idx, ename, evalue, tb)
                    # Save the (possibly patched) notebook so it persists
                    nbformat.write(nb, str(NOTEBOOK_PATH))
                    return ("retry_full", nb)  # always restart from scratch
        # Save notebook with outputs
        nbformat.write(nb, str(NOTEBOOK_PATH))
        log("All cells executed successfully.")
        return ("success", nb)
    except Exception as exc:
        log(f"Unexpected error: {exc}")
        traceback.print_exc()
        nbformat.write(nb, str(NOTEBOOK_PATH))
        return ("error", nb)


def main():
    log(f"Notebook runner started. Notebook: {NOTEBOOK_PATH}")
    log(f"Submission target: {SUBMISSION_PATH}")

    for attempt in range(1, MAX_RETRIES + 1):
        status, nb = run_notebook(attempt)

        if status == "success":
            if SUBMISSION_PATH.exists():
                log(f"\n✓ submission.csv created at {SUBMISSION_PATH}")
            else:
                log("\n⚠ Notebook finished but submission.csv not found — check cell 45.")
            break
        elif status in ("retry_full", "error"):
            if attempt < MAX_RETRIES:
                log(f"Retrying in 5 seconds... (attempt {attempt}/{MAX_RETRIES})")
                time.sleep(5)
            else:
                log(f"Max retries ({MAX_RETRIES}) reached. Manual intervention needed.")
                sys.exit(1)

    log("Runner finished.")


if __name__ == "__main__":
    main()

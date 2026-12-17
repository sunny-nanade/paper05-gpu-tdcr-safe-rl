"""Resumable Phase 1-4 Pipeline Orchestrator with Drive/Local Fail-Safe & Compact Status Summary."""
from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Any, Dict

from src.phase0_verify import run_gate_0b_datasets_audit
from src.telemetry import HeartbeatLogger


def resolve_root() -> Path:
    drive_p = Path("/content/drive/MyDrive/Paper05_GPU_TDCR")
    if Path("/content/drive/MyDrive").exists():
        drive_p.mkdir(parents=True, exist_ok=True)
        return drive_p
    local_p = Path(os.environ.get("PAPER05_DRIVE_ROOT", "/content/Paper05_GPU_TDCR"))
    local_p.mkdir(parents=True, exist_ok=True)
    return local_p


def ensure_datasets_present(root: Path) -> None:
    d1 = root / "datasets" / "D1_figshare_31990188" / "data.zip"
    d2 = root / "datasets" / "D2_opencr_mujoco" / ".git"
    d3 = root / "datasets" / "D3_zenodo_15584329" / "data.csv"
    if d1.exists() and d2.exists() and d3.exists():
        print("All 3 real hardware datasets (D1, D2, D3) already cached at:", root / "datasets")
        return
    print("Datasets missing in", root / "datasets", "-> running cached Gate 0B downloader...")
    hb = HeartbeatLogger(root / "telemetry", run_id="dataset_restore", phase="Phase_0_Restore")
    run_gate_0b_datasets_audit(root / "datasets", hb)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phases", type=str, default="1", help="Comma-separated phases to run, e.g. '1' or '1,2,3,4'")
    parser.add_argument("--force", action="store_true", help="Re-run even if report JSON already exists")
    args = parser.parse_args()

    root = resolve_root()
    os.environ["PAPER05_DRIVE_ROOT"] = str(root)
    print("PAPER05_ACTIVE_ROOT:", root)
    ensure_datasets_present(root)

    status_path = root / "master_status.json"
    master: Dict[str, Any] = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    master["active_root"] = str(root)

    for ph in [x.strip() for x in args.phases.split(",") if x.strip()]:
        try:
            if ph == "1":
                rp = root / "phase1" / "phase1_vv10_report.json"
                if rp.exists() and not args.force:
                    print("Phase 1 already complete:", rp)
                else:
                    from src.phase1_vv10_audit import run_phase1
                    rep = run_phase1(root)
                    master["phase1"] = {
                        "status": "PASS",
                        "elapsed_sec": rep["elapsed_total_sec"],
                        "report_path": str(rp),
                    }
            elif ph == "2":
                rp = root / "phase2" / "phase2_multilab_report.json"
                if rp.exists() and not args.force:
                    print("Phase 2 already complete:", rp)
                else:
                    from src.phase2_multilab_twin import run_phase2
                    rep = run_phase2(root)
                    master["phase2"] = {
                        "status": "PASS" if rep["gate_2_pass"] else "UPGRADE_NEEDED",
                        "elapsed_sec": rep["elapsed_total_sec"],
                        "headline_reductions_pct": rep["headline_m3_vs_m0_reductions_pct"],
                        "report_path": str(rp),
                    }
            elif ph == "3":
                rp = root / "phase3" / "phase3_safe_rl_report.json"
                if rp.exists() and not args.force:
                    print("Phase 3 already complete:", rp)
                else:
                    from src.phase3_tcc_cbf_rl import run_phase3
                    rep = run_phase3(root)
                    master["phase3"] = {
                        "status": "PASS",
                        "elapsed_sec": rep["elapsed_total_sec"],
                        "n_runs": rep["n_total_evaluations"],
                        "report_path": str(rp),
                    }
            elif ph == "4":
                rp = root / "phase4" / "phase4_codesign_report.json"
                if rp.exists() and not args.force:
                    print("Phase 4 already complete:", rp)
                else:
                    from src.phase4_codesign import run_phase4
                    rep = run_phase4(root)
                    master["phase4"] = {
                        "status": "PASS",
                        "elapsed_sec": rep["elapsed_total_sec"],
                        "hv_gain_pct": rep["hypervolume_gain_pct"],
                        "report_path": str(rp),
                    }
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"ERROR IN PHASE {ph}:\n{tb}")
            master[f"phase{ph}"] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "traceback_tail": tb[-1500:]}
        finally:
            status_path.write_text(json.dumps(master, indent=2), encoding="utf-8")

    print("=== MASTER STATUS ===")
    print(json.dumps(master, indent=2))
    # Print compact single-line JSON payloads for requested phases so stdout capture never truncates
    for ph in [x.strip() for x in args.phases.split(",") if x.strip()]:
        p_map = {
            "1": root / "phase1" / "phase1_vv10_report.json",
            "2": root / "phase2" / "phase2_multilab_report.json",
            "3": root / "phase3" / "phase3_safe_rl_report.json",
            "4": root / "phase4" / "phase4_codesign_report.json",
        }
        rp = p_map.get(ph)
        if rp and rp.exists():
            print(f"=== BEGIN_COMPACT_JSON_PHASE_{ph} ===")
            print(json.dumps(json.loads(rp.read_text(encoding="utf-8")), separators=(",", ":")))
            print(f"=== END_COMPACT_JSON_PHASE_{ph} ===")


if __name__ == "__main__":
    main()

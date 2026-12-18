"""Hardening Module H1 — Extract Real-Hardware vs. Digital-Twin Waveforms & Hysteresis Loops.

Directly loads the 3 real physical laboratory datasets (D1 Gotelli 2026, D2 OpenCR ftdcr_v4,
D3 Zenodo 240k soft pneumatic hysteresis) on strict held-out test splits, evaluates M0 (Physics Nominal),
M2 (Vanilla GRU), and M3 (PI-ResTDCR v2), and exports compact real-vs-predicted physical waveforms
and hysteresis loops for publication Figure 3B (visual proof of real-hardware fidelity).
"""
from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from src.phase2_multilab_twin import _make_model, _slice_windows
from src.hysteresis_models import compute_physics_regularized_loss


def _fit_and_predict_first_test(
    model_name: str,
    X_tr: List[np.ndarray],
    Y_tr: List[np.ndarray],
    X_va: List[np.ndarray],
    Y_va: List[np.ndarray],
    X_te_0: np.ndarray,
    Y_te_0: np.ndarray,
    win: int,
    stride: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_all = np.vstack(X_tr)
    Y_all = np.vstack(Y_tr)
    x_mu = X_all.mean(axis=0, keepdims=True)
    x_sd = np.maximum(X_all.std(axis=0, keepdims=True), 1e-6)
    y_mu = Y_all.mean(axis=0, keepdims=True)
    y_sd = np.maximum(Y_all.std(axis=0, keepdims=True), 1e-6)

    Xtr_w, Ytr_w = _slice_windows([((a - x_mu) / x_sd).astype(np.float32) for a in X_tr],
                                  [((a - y_mu) / y_sd).astype(np.float32) for a in Y_tr], win=win, stride=stride)
    Xva_w, Yva_w = _slice_windows([((a - x_mu) / x_sd).astype(np.float32) for a in X_va],
                                  [((a - y_mu) / y_sd).astype(np.float32) for a in Y_va], win=win, stride=max(win // 2, 1))

    model = _make_model(model_name, X_all.shape[1], Y_all.shape[1], device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xtr_w), torch.from_numpy(Ytr_w)),
        batch_size=batch_size, shuffle=True,
    )
    xva_t = torch.from_numpy(Xva_w).to(device)
    yva_t = torch.from_numpy(Yva_w).to(device)
    best_v, best_st = float("inf"), None
    lam_d = 0.025 if model_name == "M3_PI_ResTDCR" else 0.0
    lam_r = 2e-4 if model_name == "M3_PI_ResTDCR" else 0.0

    for _ in range(epochs):
        model.train()
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = compute_physics_regularized_loss(model, bx, by, lambda_deriv=lam_d, lambda_res=lam_r)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(torch.mean((model(xva_t) - yva_t) ** 2).item())
            if vl < best_v:
                best_v = vl
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        xn = torch.from_numpy(((X_te_0 - x_mu) / x_sd).astype(np.float32)).unsqueeze(0).to(device)
        yp = model(xn).squeeze(0).cpu().numpy() * y_sd + y_mu
    return yp


def run_h1_waveforms(drive_root: str | Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    root = Path(drive_root)
    out_dir = root / "hardening"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load D1 Gotelli 2026 physical trials (exact same deterministic split seed=2026)
    d1_zip = root / "datasets" / "D1_figshare_31990188" / "data.zip"
    trials = []
    with zipfile.ZipFile(d1_zip, "r") as zf:
        for af in sorted([n for n in zf.namelist() if n.endswith("processed/angles.csv")]):
            prefix = af[: -len("angles.csv")]
            tf = prefix + "tendon_tensions.csv"
            ff = prefix + "fbgs_strains.csv"
            if tf not in zf.namelist():
                continue
            with zf.open(af) as fh:
                ang = pd.read_csv(fh, header=None).to_numpy(dtype=np.float32)
            with zf.open(tf) as fh:
                ten = pd.read_csv(fh, header=None).to_numpy(dtype=np.float32)
            n_min = min(len(ang), len(ten))
            sl = slice(0, n_min, 4)
            rec = {"trial_id": prefix.strip("/"), "angles": ang[sl, 1:5], "tensions": ten[sl, 1:5]}
            if ff in zf.namelist():
                with zf.open(ff) as fh:
                    fbg = pd.read_csv(fh, header=None).to_numpy(dtype=np.float32)
                n_m = min(n_min, len(fbg))
                kappas = fbg[:n_m:4, 1:27]
                rec["curvatures"] = np.stack([
                    np.max(kappas, axis=1), np.mean(kappas, axis=1),
                    kappas[:, kappas.shape[1] // 2], kappas[:, -1],
                ], axis=1).astype(np.float32)
            trials.append(rec)

    clean = [tr for tr in trials if not np.isnan(tr["angles"]).any() and not np.isnan(tr["tensions"]).any() and len(tr["angles"]) >= 100]
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(clean))
    n_tr = max(1, int(round(0.70 * len(clean))))
    n_va = max(1, int(round(0.15 * len(clean))))
    tr_i, va_i, te_i = perm[:n_tr], perm[n_tr : n_tr + n_va], perm[n_tr + n_va :]

    # Pick richest unseen D1 test trial (highest dynamic tension range)
    te_trial = max([clean[i] for i in te_i], key=lambda r: float(np.ptp(r["tensions"])))
    ch_t = int(np.argmax(np.ptp(te_trial["tensions"], axis=0)))
    n_show_d1 = min(360, len(te_trial["tensions"]))  # 14.4 s @ 25 Hz

    d1_t_preds = {}
    for m in ("M0_PhysicsNominal", "M2_VanillaGRU", "M3_PI_ResTDCR"):
        yp = _fit_and_predict_first_test(
            m, [clean[i]["angles"] for i in tr_i], [clean[i]["tensions"] for i in tr_i],
            [clean[i]["angles"] for i in va_i], [clean[i]["tensions"] for i in va_i],
            te_trial["angles"], te_trial["tensions"], win=128, stride=32, epochs=45, batch_size=64, device=device,
        )
        d1_t_preds[m] = [round(float(v), 4) for v in yp[:n_show_d1, ch_t]]

    # D1 FBG Curvature waveform on unseen test trial with FBG
    clean_k = [tr for tr in clean if "curvatures" in tr and not np.isnan(tr["curvatures"]).any()]
    rng_k = np.random.default_rng(2026)
    pk = rng_k.permutation(len(clean_k))
    nk_tr, nk_va = max(1, int(round(0.70 * len(clean_k)))), max(1, int(round(0.15 * len(clean_k))))
    ktr, kva, kte = pk[:nk_tr], pk[nk_tr : nk_tr + nk_va], pk[nk_tr + nk_va :]
    te_k = max([clean_k[i] for i in kte], key=lambda r: float(np.ptp(r["curvatures"][:, 0])))
    n_show_k = min(360, len(te_k["curvatures"]))
    d1_k_preds = {}
    for m in ("M0_PhysicsNominal", "M2_VanillaGRU", "M3_PI_ResTDCR"):
        yp = _fit_and_predict_first_test(
            m, [clean_k[i]["angles"] for i in ktr], [clean_k[i]["curvatures"] for i in ktr],
            [clean_k[i]["angles"] for i in kva], [clean_k[i]["curvatures"] for i in kva],
            te_k["angles"], te_k["curvatures"], win=128, stride=32, epochs=45, batch_size=64, device=device,
        )
        d1_k_preds[m] = [round(float(v), 4) for v in yp[:n_show_k, 0]]

    # 2. D2 OpenCR ftdcr_v4 physical 3D OptiTrack trajectory (official val set)
    rdir = root / "datasets" / "D2_opencr_mujoco" / "data" / "sysid" / "ftdcr_v4"
    df_tr = pd.read_csv(sorted(rdir.rglob("*_train.csv"))[0])
    df_va = pd.read_csv(sorted(rdir.rglob("*_val.csv"))[0])
    scols = [c for c in df_tr.columns if c.startswith("servo_")]
    tcols = ["tip_x", "tip_y", "tip_z"]
    sc = 1000.0 if float(df_tr[tcols].abs().max().max()) < 2.0 else 1.0
    X2tr, Y2tr = df_tr[scols].to_numpy(np.float32), df_tr[tcols].to_numpy(np.float32) * sc
    X2te, Y2te = df_va[scols].to_numpy(np.float32), df_va[tcols].to_numpy(np.float32) * sc
    sp = int(round(0.85 * len(X2tr)))
    d2_preds = {}
    for m in ("M0_PhysicsNominal", "M2_VanillaGRU", "M3_PI_ResTDCR"):
        yp = _fit_and_predict_first_test(
            m, [X2tr[:sp]], [Y2tr[:sp]], [X2tr[sp:]], [Y2tr[sp:]], X2te, Y2te,
            win=64, stride=8, epochs=60, batch_size=32, device=device,
        )
        d2_preds[m] = {
            "x_mm": [round(float(v), 3) for v in yp[:220, 0]],
            "y_mm": [round(float(v), 3) for v in yp[:220, 1]],
            "euc_err_mm": [round(float(v), 3) for v in np.linalg.norm(yp - Y2te, axis=1)[:220]],
        }

    # 3. D3 Zenodo 240k Soft Pneumatic Hysteresis Loop (contiguous unseen block)
    df3 = pd.read_csv(root / "datasets" / "D3_zenodo_15584329" / "data.csv")
    X3 = df3[["Input"]].to_numpy(np.float32)[::10]
    Y3 = df3[["Output"]].to_numpy(np.float32)[::10]
    i1, i2 = int(0.70 * len(X3)), int(0.85 * len(X3))
    d3_preds = {}
    for m in ("M0_PhysicsNominal", "M2_VanillaGRU", "M3_PI_ResTDCR"):
        yp = _fit_and_predict_first_test(
            m, [X3[:i1]], [Y3[:i1]], [X3[i1:i2]], [Y3[i1:i2]], X3[i2:], Y3[i2:],
            win=160, stride=32, epochs=45, batch_size=64, device=device,
        )
        d3_preds[m] = [round(float(v), 6) for v in yp[:600, 0]]

    out = {
        "module": "H1_RealHardware_vs_DigitalTwin_Waveforms",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "D1_tension": {
            "trial_id": te_trial["trial_id"],
            "channel": ch_t + 1,
            "t_s": [round(i * 0.04, 3) for i in range(n_show_d1)],
            "u_angle": [round(float(v), 4) for v in te_trial["angles"][:n_show_d1, ch_t]],
            "y_real_N": [round(float(v), 4) for v in te_trial["tensions"][:n_show_d1, ch_t]],
            "preds_N": d1_t_preds,
        },
        "D1_curvature": {
            "trial_id": te_k["trial_id"],
            "t_s": [round(i * 0.04, 3) for i in range(n_show_k)],
            "y_real_inv_m": [round(float(v), 4) for v in te_k["curvatures"][:n_show_k, 0]],
            "preds_inv_m": d1_k_preds,
        },
        "D2_ftdcr_v4": {
            "idx": list(range(220)),
            "x_real_mm": [round(float(v), 3) for v in Y2te[:220, 0]],
            "y_real_mm": [round(float(v), 3) for v in Y2te[:220, 1]],
            "preds": d2_preds,
        },
        "D3_pneumatic_hysteresis": {
            "u_in": [round(float(v), 5) for v in X3[i2 : i2 + 600, 0]],
            "y_real": [round(float(v), 6) for v in Y3[i2 : i2 + 600, 0]],
            "preds": d3_preds,
        },
    }
    p = out_dir / "h1_real_vs_twin_waveforms.json"
    p.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"H1 COMPLETE ({out['elapsed_sec']}s) -> {p} ({p.stat().st_size} bytes)")
    return out


if __name__ == "__main__":
    run_h1_waveforms(os.environ.get("PAPER05_DRIVE_ROOT", "/content/Paper05_GPU_TDCR"))

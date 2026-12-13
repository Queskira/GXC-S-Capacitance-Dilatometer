"""2026-12-12 Pure Experimental Data Analysis & Figure Generator for GXC-S Dilatometer.

Processes the three pure automated 2026-12-12 datasets in `data/` (zero simulation
correction):
  - 20261212_145139_calib_raw.csv   (cold in-situ calibration, d = 0.9..1.5 mm)
  - 20261212_150558_measure_raw.csv (automated DroidCam visual-sync heating)
  - 20261212_152020_measure_raw.csv (automated DroidCam visual-sync cooling)

Outputs to `real_results_1212/`:
  - summary_1212.json
  - fig1_dataflow_architecture.png
  - fig2_cold_calibration_1212.png
  - fig3_auto_timeseries_1212.png
  - fig4_heating_cooling_alpha_1212.png
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["mathtext.default"] = "regular"
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[1]
)
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "real_results_1212"

L0_M = 0.4937
ALPHA_CU_REF = 16.5e-6


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_s"]) for r in rows], dtype=float)
    c0 = np.array([float(r["c0_pF"]) for r in rows], dtype=float)
    c1 = np.array([float(r["c1_pF"]) for r in rows], dtype=float)
    dc_rel = np.array([float(r["dc_rel_fF"]) for r in rows], dtype=float)
    T = np.array(
        [float(r["T_auto_C"]) if r.get("T_auto_C") else np.nan for r in rows],
        dtype=float,
    )
    return {
        "t_s": t,
        "c0_pF": c0,
        "c1_pF": c1,
        "cnet_fF": (c0 - c1) * 1e3,
        "dc_rel_fF": dc_rel,
        "T_auto_C": T,
    }


def extract_cold_plateaus(
    cal: dict[str, np.ndarray],
    gap_start_mm: float = 0.9,
    gap_step_mm: float = 0.1,
    rel_thresh_fF: float = -1000.0,
) -> list[dict]:
    """Extract quiet hand-held plateaus after any USB reconnect."""
    t = cal["t_s"]
    resets = np.where(np.diff(t) < -5.0)[0]
    start_idx = int(resets[-1] + 1) if resets.size else 0

    cnet = cal["cnet_fF"]
    dcrel = cal["dc_rel_fF"]
    mask = (np.arange(t.size) >= start_idx) & (dcrel > rel_thresh_fF)

    segs: list[tuple[int, int]] = []
    in_p = False
    st = 0
    for i in range(start_idx + 2, t.size - 2):
        ok = bool(mask[i] and np.all(mask[i - 2 : i + 3]) and np.std(cnet[i - 2 : i + 3]) < 15.0)
        if ok and not in_p:
            in_p = True
            st = i
        elif (not ok or i == t.size - 3) and in_p:
            in_p = False
            if i - st >= 5:
                segs.append((st, i))

    if len(segs) < 4:
        raise RuntimeError(f"仅识别到 {len(segs)} 个稳定冷标定平台（至少需要 4 个），请调松平台阈值或检查 CSV。")

    out: list[dict] = []
    for k, (s_i, e_i) in enumerate(segs):
        vals = cnet[s_i:e_i]
        out.append({
            "gap_mm": round(gap_start_mm + k * gap_step_mm, 3),
            "idx_start": s_i,
            "idx_end": e_i,
            "t_start_s": float(t[s_i]),
            "t_end_s": float(t[e_i - 1]),
            "n_pts": int(e_i - s_i),
            "cnet_med_fF": float(np.median(vals)),
            "cnet_std_fF": float(np.std(vals)),
        })
    return out


def ols_alpha(T_arr: np.ndarray, cnet_arr: np.ndarray, A: float, doff: float, Cs: float) -> dict:
    d_mm = A / (cnet_arr - Cs) - doff
    dL_um = (d_mm[0] - d_mm) * 1000.0
    n = int(T_arr.size)
    xm = float(T_arr.mean())
    ym = float(dL_um.mean())
    sxx = float(np.sum((T_arr - xm) ** 2))
    slope = float(np.sum((T_arr - xm) * (dL_um - ym)) / sxx)
    intercept = ym - slope * xm
    pred = slope * T_arr + intercept
    ss_res = float(np.sum((dL_um - pred) ** 2))
    ss_tot = float(np.sum((dL_um - ym) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-30)
    se_slope = float(np.sqrt((ss_res / max(n - 2, 1)) / sxx))
    rmse_um = float(np.sqrt(ss_res / max(n - 2, 1)))
    return {
        "n_pts": n,
        "T_arr": T_arr,
        "dL_um": dL_um,
        "pred_um": pred,
        "alpha_ppm": slope / L0_M,
        "se_ppm": se_slope / L0_M,
        "r2": r2,
        "rmse_um": rmse_um,
        "dC_span_fF": float(cnet_arr[-1] - cnet_arr[0]),
        "dL_span_um": float(dL_um[-1] - dL_um[0]),
        "T_start_C": float(T_arr[0]),
        "T_end_C": float(T_arr[-1]),
    }


def make_fig1_dataflow(summary: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, title_c: str = "#0f172a") -> None:
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 5.8, body, ha="center", va="top", fontsize=8.8, color="#1e293b", linespacing=1.45)

    def arrow(x0: float, y0: float, x1: float, y1: float, text: str = "") -> None:
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=6,head_width=3.5", lw=1.8, color="#334155")
        ax.add_patch(arr)
        if text:
            ax.text(
                (x0 + x1) / 2,
                (y0 + y1) / 2,
                text,
                ha="center",
                va="center",
                fontsize=8.2,
                color="#334155",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.92),
            )

    ax.text(50, 49.5, "GXC-S 电容位移与视觉读温系统：全流程透明数据链路（零仿真修正）",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a")

    # Top branch: Capacitance path
    box(1.5, 28, 24.5, 16.5, "① 硬件传感头 + FDC2214",
        "铜杆伸长 ΔL → 气隙 d 减小\n"
        "LC 谐振 f = 1/(2π√(LC))\n"
        "CH0 − CH1 扣板载本底与自热\n"
        "直接输出净电容 C_net (pF)\n"
        f"(全程 CH1 零漂 < 1.3 fF)",
        "#eff6ff", "#1d4ed8", "#1e3a8a")

    # Bottom branch: DroidCam OCR path
    box(1.5, 6, 24.5, 16.5, "② DroidCam 视觉自动读温",
        "手机 USB 连电脑实时拍 LCD\n"
        "七段数码管自适应阈值识别\n"
        "单帧异常跳变滤波 (3 帧确认)\n"
        "与电容同秒对齐写入 CSV\n"
        "人退 1.5 m 外 · 满帧率 100%",
        "#fef2f2", "#dc2626", "#991b1b")

    # Middle box: Cold calibration inversion
    cal = summary["cold_calibration"]
    box(35.0, 17, 27.0, 18.5, "③ 冷态原位标定曲线反演",
        "室温实测 0.9–1.5 mm (7 平台)\n"
        "C_net(d) = A / (d + d_off) + C_s\n"
        f"A = {cal['A_fF_mm']:.0f} fF·mm,  R² = {cal['r2']:.4f}\n"
        f"1.0 mm 灵敏度 = {cal['sens_1p0mm_fF_um']:.2f} fF/µm\n"
        "直接反算：ΔL = d_0 − [A/(C_net−C_s)−d_off]",
        "#ecfdf5", "#047857", "#065f46")

    # Right box: Clean window + symmetric regression
    h = summary["heating"]
    c = summary["cooling"]
    m_alpha = summary["symmetric_mean_alpha_ppm"]
    err_pct = summary["rel_err_vs_cu_pct"]
    box(70.5, 14, 28.0, 24.5, "④ 升–降温对称回归直出 α",
        "仅切除首尾走近按键瞬态：\n"
        f"• 升温 ({h['T_start_C']:.0f}→{h['T_end_C']:.1f}°C, {h['n_pts']}点):\n"
        f"  α_升 = {h['alpha_ppm']:.2f}×$10^{{-6}}$/°C (R²={h['r2']:.4f})\n"
        f"• 降温 ({c['T_start_C']:.1f}→{c['T_end_C']:.1f}°C, {c['n_pts']}点):\n"
        f"  α_降 = {c['alpha_ppm']:.2f}×$10^{{-6}}$/°C (R²={c['r2']:.4f})\n"
        "对称平均抵消正反热滞后：\n"
        f"α_实测 = {m_alpha:.2f}×$10^{{-6}}$/°C (误差 {err_pct:+.2f}%)",
        "#f5f3ff", "#6d28d9", "#4c1d95")

    arrow(26.6, 35.5, 34.4, 29.0, "1 Hz C_net")
    arrow(26.6, 14.5, 34.4, 22.0, "同秒 T_auto")
    arrow(62.6, 26.2, 69.9, 26.2, "(T, ΔL)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_fig2_cold_cal(cal: dict[str, np.ndarray], plateaus: list[dict], cal_summary: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=220)

    t = cal["t_s"]
    resets = np.where(np.diff(t) < -5.0)[0]
    st = int(resets[-1] + 1) if resets.size else 0
    t_sub = t[st:]
    c_sub = cal["cnet_fF"][st:] / 1e3

    ax1.plot(t_sub, c_sub, color="#64748b", lw=1.0, alpha=0.65, label="连续原始记录 (含扶稳/调节期)")
    for k, p in enumerate(plateaus):
        s_i, e_i = p["idx_start"], p["idx_end"]
        ax1.plot(t[s_i:e_i], cal["cnet_fF"][s_i:e_i] / 1e3, color="#0284c7", lw=2.4,
                 label="提取安静平台" if k == 0 else None)
        ax1.text(0.5 * (p["t_start_s"] + p["t_end_s"]), p["cnet_med_fF"] / 1e3 + 0.06,
                 f"{p['gap_mm']:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0369a1")
    ax1.set_ylim(12.2, 13.4)
    ax1.set_xlabel("标定时间 t (s)")
    ax1.set_ylabel("极板净电容 $C_{net}$ (pF)")
    ax1.set_title("冷态标定实测平台提取（0.9–1.5 mm 共 7 档）")
    ax1.legend(loc="lower left", fontsize=8.5)
    ax1.grid(alpha=0.28)

    gaps = np.array([p["gap_mm"] for p in plateaus])
    meds = np.array([p["cnet_med_fF"] / 1e3 for p in plateaus])
    errs = np.array([p["cnet_std_fF"] / 1e3 for p in plateaus])
    gd = np.linspace(0.85, 1.55, 100)
    c_fit = (cal_summary["A_fF_mm"] / (gd + cal_summary["d_off_mm"]) + cal_summary["C_stray_fF"]) / 1e3

    ax2.errorbar(gaps, meds, yerr=errs, fmt="o", color="#dc2626", capsize=4, ms=6, label="平台中位数 ± 1σ")
    ax2.plot(gd, c_fit, "-", color="#1e3a8a", lw=2.0,
             label=f"双曲线拟合 ($R^2$ = {cal_summary['r2']:.4f})\n$A$ = {cal_summary['A_fF_mm']:.1f} fF·mm, $d_{{off}}$ = {cal_summary['d_off_mm']:.3f} mm")
    ax2.set_xlabel("极板工作气隙 d (mm)")
    ax2.set_ylabel("极板净电容 $C_{net}$ (pF)")
    ax2.set_title(f"冷态电容–气隙反演标定（1.0 mm 灵敏度 = {cal_summary['sens_1p0mm_fF_um']:.2f} fF/µm）")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.28)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_fig3_timeseries(heat: dict[str, np.ndarray], cool: dict[str, np.ndarray], summary: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.8, 6.8), dpi=220)

    # Top: Heating
    th = heat["t_s"]
    cnh = heat["cnet_fF"]
    Th = heat["T_auto_C"]
    mh = (th >= 95.0) & (th <= 676.0) & (Th >= 20.0) & (Th <= 85.4)
    th_win = th[mh]

    ax1.axvspan(th[0], th_win[0], color="#e2e8f0", alpha=0.65, label="剔除首尾走近瞬态")
    ax1.axvspan(th_win[-1], th[-1], color="#e2e8f0", alpha=0.65)
    l1, = ax1.plot(th, cnh, color="#2563eb", lw=1.4, label="极板净电容 $C_{net}$ (fF)")
    ax1.set_ylabel("净电容 $C_{net}$ (fF)", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.set_ylim(12290, 12545)
    ax1.set_title(
        f"全自动视觉同步升温段（20.0→85.4 °C, N={mh.sum()} 点, CH1 参考漂移仅 {summary['heating']['ch1_drift_fF']:+.2f} fF）"
    )
    ax1.grid(alpha=0.28)

    ax1r = ax1.twinx()
    l2, = ax1r.plot(th, Th, "--", color="#dc2626", lw=1.6, label="DroidCam 自动读温 $T_{auto}$ (°C)")
    ax1r.set_ylabel("面板温度 (°C)", color="#dc2626")
    ax1r.tick_params(axis="y", labelcolor="#dc2626")
    ax1.legend(handles=[l1, l2], loc="upper left", fontsize=8.5)

    # Bottom: Cooling
    tc = cool["t_s"]
    cnc = cool["cnet_fF"]
    Tc = cool["T_auto_C"]
    mc = (tc >= 91.0) & (tc <= 573.0) & (Tc >= 47.5) & (Tc <= 80.3)
    tc_win = tc[mc]

    ax2.axvspan(tc[0], tc_win[0], color="#e2e8f0", alpha=0.65)
    ax2.axvspan(tc_win[-1], tc[-1], color="#e2e8f0", alpha=0.65)
    l3, = ax2.plot(tc, cnc, color="#0f766e", lw=1.5, label="极板净电容 $C_{net}$ (fF)")
    ax2.set_xlabel("实验时间 t (s)")
    ax2.set_ylabel("净电容 $C_{net}$ (fF)", color="#0f766e")
    ax2.tick_params(axis="y", labelcolor="#0f766e")
    ax2.set_ylim(12380, 12650)
    ax2.set_title(
        f"关火自然降温段（80.3→47.5 °C, 零加热脉冲, N={mc.sum()} 点, CH1 漂移 {summary['cooling']['ch1_drift_fF']:+.2f} fF）"
    )
    ax2.grid(alpha=0.28)

    ax2r = ax2.twinx()
    l4, = ax2r.plot(tc, Tc, "--", color="#dc2626", lw=1.6, label="DroidCam 自动读温 $T_{auto}$ (°C)")
    ax2r.set_ylabel("面板温度 (°C)", color="#dc2626")
    ax2r.tick_params(axis="y", labelcolor="#dc2626")
    ax2.legend(handles=[l3, l4], loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def make_fig4_alpha_summary(h_fit: dict, c_fit: dict, summary: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left: ΔL vs T (shift cooling curve at 80°C endpoint to match heating top for clean visual comparison)
    Th, dLh = h_fit["T_arr"], h_fit["dL_um"]
    Tc, dLc = c_fit["T_arr"], c_fit["dL_um"]
    # Align cooling curve so its high-T start connects smoothly near heating top dLh[-1]
    dLc_aligned = dLc - dLc[0] + dLh[-1]
    pred_c_aligned = c_fit["pred_um"] - dLc[0] + dLh[-1]

    ax1.scatter(Th[::4], dLh[::4], s=14, alpha=0.55, color="#ea580c",
                label=f"升温实测 ({h_fit['n_pts']} 点抽样显示)")
    ax1.plot(Th, h_fit["pred_um"], "-", lw=2.2, color="#c2410c",
             label=f"升温拟合: $\\alpha_{{升}}$ = {h_fit['alpha_ppm']:.2f}×$10^{{-6}}$/°C ($R^2$={h_fit['r2']:.4f})")

    ax1.scatter(Tc[::4], dLc_aligned[::4], s=14, alpha=0.55, color="#0284c7",
                label=f"降温实测 ({c_fit['n_pts']} 点抽样显示)")
    ax1.plot(Tc, pred_c_aligned, "-", lw=2.2, color="#0369a1",
             label=f"降温拟合: $\\alpha_{{降}}$ = {c_fit['alpha_ppm']:.2f}×$10^{{-6}}$/°C ($R^2$={c_fit['r2']:.4f})")

    T_ref = np.linspace(20.0, 85.4, 50)
    mid_T = 52.7
    mid_y = float(np.interp(mid_T, Th, h_fit["pred_um"])) + 35.0
    slope_mean = summary["symmetric_mean_alpha_ppm"] * L0_M
    ax1.plot(T_ref, mid_y + slope_mean * (T_ref - mid_T), "--", lw=2.2, color="#15803d",
             label=f"对称平均斜率: {summary['symmetric_mean_alpha_ppm']:.2f}×$10^{{-6}}$/°C")

    ax1.set_xlabel("面板温度 $T_{auto}$ (°C)")
    ax1.set_ylabel("铜杆伸长量 ΔL (µm)")
    ax1.set_title("全自动升–降温实测 ΔL–T 回归与对称消滞后")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.grid(alpha=0.28)

    # Right: Comparison horizontal bar chart
    rob = summary["robustness_windows"]
    labels = [
        "前期单程快升对照组\n(12-07 人工打点)",
        "12-12 全自动升温段\n(20.0–85.4 °C)",
        "12-12 全自动降温段\n(80.3–47.5 °C)",
        "对称平均 [20–85.4 + 80–50]",
        "对称平均 [15–85.4 + 80.3–47.5]",
        "对称平均 [18–85.4 + 80.3–47.5]",
        "对称平均 [20–85.4 + 80.3–47.5]",
        "紫铜文献参考值",
    ]
    vals = [
        8.51,
        h_fit["alpha_ppm"],
        c_fit["alpha_ppm"],
        rob[0]["mean_alpha_ppm"],
        rob[2]["mean_alpha_ppm"],
        rob[1]["mean_alpha_ppm"],
        summary["symmetric_mean_alpha_ppm"],
        16.50,
    ]
    colors = ["#94a3b8", "#fb923c", "#38bdf8", "#86efac", "#4ade80", "#22c55e", "#15803d", "#1e293b"]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, color=colors, height=0.62, edgecolor="#334155", linewidth=0.6)
    ax2.axvline(16.50, color="#1e293b", ls=":", lw=1.4)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.2)
    ax2.set_xlim(0, 29.5)
    ax2.set_xlabel("线胀系数 α ($10^{-6}$ /°C)")
    ax2.set_title("结果精度与区间稳健性对比")
    ax2.grid(axis="x", alpha=0.28)
    for b, v in zip(bars, vals):
        err = (v - 16.50) / 16.50 * 100.0
        txt = f"{v:.2f}" if abs(v - 16.50) < 0.01 else f"{v:.2f} ({err:+.1f}%)"
        ax2.text(v + 0.35, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=8.0, fontweight="bold", color="#0f172a")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _filter_clean_segment(
    data: dict[str, np.ndarray],
    T_range: tuple[float, float],
    head_trim_s: float,
    tail_trim_s: float,
) -> np.ndarray:
    t = data["t_s"]
    T = data["T_auto_C"]
    span = float(t[-1] - t[0]) if t.size > 1 else 0.0
    t_lo = float(t[0] + head_trim_s) if span > 150.0 else float(t[0])
    t_hi = float(t[-1] - tail_trim_s) if span > 30.0 else float(t[-1])
    t_lo_c, t_hi_c = min(T_range), max(T_range)
    return (t >= t_lo) & (t <= t_hi) & (~np.isnan(T)) & (T >= t_lo_c) & (T <= t_hi_c)


def _save_offline_result_fig(
    h_fit: dict | None,
    c_fit: dict | None,
    summary: dict,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=200)
    if h_fit is not None and c_fit is not None:
        Th, dLh = h_fit["T_arr"], h_fit["dL_um"]
        Tc, dLc = c_fit["T_arr"], c_fit["dL_um"]
        dLc_al = dLc - dLc[0] + dLh[-1]
        pred_c_al = c_fit["pred_um"] - dLc[0] + dLh[-1]
        step_h = max(1, h_fit["n_pts"] // 140)
        step_c = max(1, c_fit["n_pts"] // 140)
        ax.scatter(Th[::step_h], dLh[::step_h], s=14, alpha=0.55, color="#ea580c", label=f"升温点 ({h_fit['n_pts']})")
        ax.plot(Th, h_fit["pred_um"], "-", lw=2.2, color="#c2410c",
                label=f"升温拟合: {h_fit['alpha_ppm']:.2f}×$10^{{-6}}$/°C ($R^2$={h_fit['r2']:.4f})")
        ax.scatter(Tc[::step_c], dLc_al[::step_c], s=14, alpha=0.55, color="#0284c7", label=f"降温点 ({c_fit['n_pts']})")
        ax.plot(Tc, pred_c_al, "-", lw=2.2, color="#0369a1",
                label=f"降温拟合: {c_fit['alpha_ppm']:.2f}×$10^{{-6}}$/°C ($R^2$={c_fit['r2']:.4f})")
        T_ref = np.linspace(float(min(Th.min(), Tc.min())), float(max(Th.max(), Tc.max())), 50)
        mid_T = float(0.5 * (T_ref[0] + T_ref[-1]))
        mid_y = float(np.interp(mid_T, Th, h_fit["pred_um"])) + 30.0
        ax.plot(T_ref, mid_y + summary["final_alpha_ppm"] * L0_M * (T_ref - mid_T), "--", lw=2.2, color="#15803d",
                label=f"对称均值: {summary['final_alpha_ppm']:.2f}×$10^{{-6}}$/°C ({summary['rel_err_vs_cu_pct']:+.2f}%)")
        ax.set_title(f"升–降温对称回归 α = {summary['final_alpha_ppm']:.2f}×$10^{{-6}}$/°C")
    else:
        fit = h_fit if h_fit is not None else c_fit
        assert fit is not None
        step = max(1, fit["n_pts"] // 150)
        ax.scatter(fit["T_arr"][::step], fit["dL_um"][::step], s=16, alpha=0.65, color="#196f3d", label=f"实测点 ({fit['n_pts']})")
        ax.plot(fit["T_arr"], fit["pred_um"], "-", lw=2.2, color="#6c3483",
                label=f"回归: {fit['alpha_ppm']:.2f}×$10^{{-6}}$/°C ($R^2$={fit['r2']:.4f})")
        ax.set_title(f"单程回归 α = {fit['alpha_ppm']:.2f}×$10^{{-6}}$/°C ({summary['rel_err_vs_cu_pct']:+.2f}%)")
    ax.set_xlabel("面板温度 $T_{auto}$ (°C)")
    ax.set_ylabel("铜杆伸长 ΔL (µm)")
    ax.legend(loc="upper left", fontsize=8.2)
    ax.grid(alpha=0.28)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_full_pipeline(
    calib_csv: Path,
    heat_csv: Path | None,
    cool_csv: Path | None,
    out_dir: Path,
    gap_start_mm: float = 0.9,
    gap_step_mm: float = 0.1,
    calib_rel_thresh_fF: float = -1000.0,
    heat_T_range: tuple[float, float] = (20.0, 85.4),
    cool_T_range: tuple[float, float] = (47.5, 80.3),
) -> dict:
    """Self-contained end-to-end processing pipeline usable offline from GUI or CLI."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = load_csv(calib_csv)
    plateaus = extract_cold_plateaus(cal, gap_start_mm, gap_step_mm, calib_rel_thresh_fF)
    gaps = np.array([p["gap_mm"] for p in plateaus], dtype=float)
    meds = np.array([p["cnet_med_fF"] for p in plateaus], dtype=float)

    popt, _ = curve_fit(
        lambda d, A, doff, Cs: A / (d + doff) + Cs,
        gaps,
        meds,
        p0=[2500.0, 0.3, float(meds.min()) - 1500.0],
        bounds=([200.0, -0.4, -20000.0], [30000.0, 3.0, 40000.0]),
        maxfev=15000,
    )
    A_val, d_off, C_s = [float(v) for v in popt]
    pred_cal = A_val / (gaps + d_off) + C_s
    r2_cal = float(1.0 - np.sum((meds - pred_cal) ** 2) / max(np.sum((meds - meds.mean()) ** 2), 1e-12))
    rmse_cal = float(np.sqrt(np.mean((meds - pred_cal) ** 2)))

    cal_summary = {
        "n_plateaus": len(plateaus),
        "gap_range_mm": [float(gaps[0]), float(gaps[-1])],
        "A_fF_mm": A_val,
        "d_off_mm": d_off,
        "C_stray_fF": C_s,
        "r2": r2_cal,
        "rmse_fF": rmse_cal,
        "sens_1p0mm_fF_um": float(A_val / ((1.0 + d_off) ** 2) * 1e-3),
        "sens_1p4mm_fF_um": float(A_val / ((1.4 + d_off) ** 2) * 1e-3),
        "plateaus": plateaus,
    }

    h_fit: dict | None = None
    heat_summary: dict | None = None
    if heat_csv is not None:
        heat = load_csv(heat_csv)
        mh = _filter_clean_segment(heat, heat_T_range, head_trim_s=55.0, tail_trim_s=2.0)
        if int(mh.sum()) < 10:
            raise RuntimeError(f"升温 CSV 在 {heat_T_range[0]}–{heat_T_range[1]} °C 内有效视觉温度点不足 10 个。")
        h_fit = ols_alpha(heat["T_auto_C"][mh], heat["cnet_fF"][mh], A_val, d_off, C_s)
        heat_summary = {
            "raw_file": heat_csv.name,
            "total_raw_pts": int(heat["t_s"].size),
            "ocr_valid_pts": int((~np.isnan(heat["T_auto_C"])).sum()),
            "ch1_drift_fF": float((heat["c1_pF"][-1] - heat["c1_pF"][0]) * 1e3),
            **{k: v for k, v in h_fit.items() if k not in ("T_arr", "dL_um", "pred_um")},
        }

    c_fit: dict | None = None
    cool_summary: dict | None = None
    if cool_csv is not None:
        cool = load_csv(cool_csv)
        mc = _filter_clean_segment(cool, cool_T_range, head_trim_s=35.0, tail_trim_s=3.0)
        if int(mc.sum()) < 10:
            raise RuntimeError(f"降温 CSV 在 {cool_T_range[0]}–{cool_T_range[1]} °C 内有效视觉温度点不足 10 个。")
        c_fit = ols_alpha(cool["T_auto_C"][mc], cool["cnet_fF"][mc], A_val, d_off, C_s)
        cool_summary = {
            "raw_file": cool_csv.name,
            "total_raw_pts": int(cool["t_s"].size),
            "ocr_valid_pts": int((~np.isnan(cool["T_auto_C"])).sum()),
            "ch1_drift_fF": float((cool["c1_pF"][-1] - cool["c1_pF"][0]) * 1e3),
            **{k: v for k, v in c_fit.items() if k not in ("T_arr", "dL_um", "pred_um")},
        }

    if h_fit is None and c_fit is None:
        raise RuntimeError("请至少提供一个升温或降温 CSV 文件。")

    if h_fit is not None and c_fit is not None:
        final_alpha = 0.5 * (h_fit["alpha_ppm"] + c_fit["alpha_ppm"])
        total_pts = h_fit["n_pts"] + c_fit["n_pts"]
    else:
        only = h_fit if h_fit is not None else c_fit
        assert only is not None
        final_alpha = only["alpha_ppm"]
        total_pts = only["n_pts"]

    rel_err = (final_alpha - 16.5) / 16.5 * 100.0
    summary = {
        "L0_m": L0_M,
        "alpha_cu_ref_ppm": 16.50,
        "cold_calibration": cal_summary,
        "heating": heat_summary,
        "cooling": cool_summary,
        "total_clean_pts": total_pts,
        "final_alpha_ppm": final_alpha,
        "rel_err_vs_cu_pct": rel_err,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cal_fig_path = out_dir / "fig_cold_calibration.png"
    res_fig_path = out_dir / "fig_heating_cooling_result.png"
    make_fig2_cold_cal(cal, plateaus, cal_summary, cal_fig_path)
    _save_offline_result_fig(h_fit, c_fit, summary, res_fig_path)

    return {
        "summary": summary,
        "cal": cal,
        "plateaus": plateaus,
        "h_fit": h_fit,
        "c_fit": c_fit,
        "out_dir": out_dir,
        "cal_fig_path": cal_fig_path,
        "res_fig_path": res_fig_path,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cal = load_csv(DATA_DIR / "20261212_145139_calib_raw.csv")
    heat = load_csv(DATA_DIR / "20261212_150558_measure_raw.csv")
    cool = load_csv(DATA_DIR / "20261212_152020_measure_raw.csv")

    plateaus = extract_cold_plateaus(cal)
    gaps = np.array([p["gap_mm"] for p in plateaus], dtype=float)
    meds = np.array([p["cnet_med_fF"] for p in plateaus], dtype=float)

    popt, _ = curve_fit(
        lambda d, A, doff, Cs: A / (d + doff) + Cs,
        gaps, meds,
        p0=[2500.0, 0.3, float(meds.min()) - 1500.0],
        bounds=([200.0, -0.4, -20000.0], [30000.0, 3.0, 20000.0]),
        maxfev=15000,
    )
    A_val, d_off, C_s = [float(v) for v in popt]
    pred_cal = A_val / (gaps + d_off) + C_s
    r2_cal = float(1.0 - np.sum((meds - pred_cal) ** 2) / np.sum((meds - meds.mean()) ** 2))
    rmse_cal = float(np.sqrt(np.mean((meds - pred_cal) ** 2)))

    cal_summary = {
        "n_plateaus": len(plateaus),
        "gap_range_mm": [0.9, 1.5],
        "A_fF_mm": A_val,
        "d_off_mm": d_off,
        "C_stray_fF": C_s,
        "r2": r2_cal,
        "rmse_fF": rmse_cal,
        "sens_1p0mm_fF_um": float(A_val / ((1.0 + d_off) ** 2) * 1e-3),
        "sens_1p4mm_fF_um": float(A_val / ((1.4 + d_off) ** 2) * 1e-3),
        "plateaus": plateaus,
    }

    mh = (heat["t_s"] >= 95.0) & (heat["t_s"] <= 676.0) & (heat["T_auto_C"] >= 20.0) & (heat["T_auto_C"] <= 85.4)
    mc = (cool["t_s"] >= 91.0) & (cool["t_s"] <= 573.0) & (cool["T_auto_C"] >= 47.5) & (cool["T_auto_C"] <= 80.3)

    h_fit = ols_alpha(heat["T_auto_C"][mh], heat["cnet_fF"][mh], A_val, d_off, C_s)
    c_fit = ols_alpha(cool["T_auto_C"][mc], cool["cnet_fF"][mc], A_val, d_off, C_s)
    alpha_mean = 0.5 * (h_fit["alpha_ppm"] + c_fit["alpha_ppm"])

    # Robustness sweep across clean boundary choices
    rob_specs = [
        ("20.0–85.4 °C + 80.0–50.0 °C (保守估算区间)", (20.0, 85.4), (50.0, 80.0)),
        ("18.0–85.4 °C + 80.3–47.5 °C (扩大稳定区间)", (18.0, 85.4), (47.5, 80.3)),
        ("15.0–85.4 °C + 80.3–47.5 °C (全干净区间)", (15.0, 85.4), (47.5, 80.3)),
        ("20.0–85.4 °C + 80.3–47.5 °C (主推荐区间)", (20.0, 85.4), (47.5, 80.3)),
    ]
    robustness: list[dict] = []
    for label, (h_lo, h_hi), (c_lo, c_hi) in rob_specs:
        m_h = (heat["t_s"] >= 95.0) & (heat["t_s"] <= 676.0) & (heat["T_auto_C"] >= h_lo) & (heat["T_auto_C"] <= h_hi)
        m_c = (cool["t_s"] >= 91.0) & (cool["t_s"] <= 573.0) & (cool["T_auto_C"] >= c_lo) & (cool["T_auto_C"] <= c_hi)
        fh = ols_alpha(heat["T_auto_C"][m_h], heat["cnet_fF"][m_h], A_val, d_off, C_s)
        fc = ols_alpha(cool["T_auto_C"][m_c], cool["cnet_fF"][m_c], A_val, d_off, C_s)
        m_a = 0.5 * (fh["alpha_ppm"] + fc["alpha_ppm"])
        robustness.append({
            "label": label,
            "heat_alpha_ppm": fh["alpha_ppm"],
            "cool_alpha_ppm": fc["alpha_ppm"],
            "mean_alpha_ppm": m_a,
            "rel_err_pct": (m_a - 16.5) / 16.5 * 100.0,
            "total_pts": fh["n_pts"] + fc["n_pts"],
        })

    summary = {
        "L0_m": L0_M,
        "alpha_cu_ref_ppm": 16.50,
        "cold_calibration": cal_summary,
        "heating": {
            "raw_file": "20261212_150558_measure_raw.csv",
            "total_raw_pts": int(heat["t_s"].size),
            "ocr_valid_pts": int((~np.isnan(heat["T_auto_C"])).sum()),
            "ch1_drift_fF": float((heat["c1_pF"][-1] - heat["c1_pF"][0]) * 1e3),
            **{k: v for k, v in h_fit.items() if k not in ("T_arr", "dL_um", "pred_um")},
        },
        "cooling": {
            "raw_file": "20261212_152020_measure_raw.csv",
            "total_raw_pts": int(cool["t_s"].size),
            "ocr_valid_pts": int((~np.isnan(cool["T_auto_C"])).sum()),
            "ch1_drift_fF": float((cool["c1_pF"][-1] - cool["c1_pF"][0]) * 1e3),
            **{k: v for k, v in c_fit.items() if k not in ("T_arr", "dL_um", "pred_um")},
        },
        "total_clean_pts": h_fit["n_pts"] + c_fit["n_pts"],
        "symmetric_mean_alpha_ppm": alpha_mean,
        "rel_err_vs_cu_pct": (alpha_mean - 16.5) / 16.5 * 100.0,
        "robustness_windows": robustness,
    }

    (OUT_DIR / "summary_1212.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    make_fig1_dataflow(summary, OUT_DIR / "fig1_dataflow_architecture.png")
    make_fig2_cold_cal(cal, plateaus, cal_summary, OUT_DIR / "fig2_cold_calibration_1212.png")
    make_fig3_timeseries(heat, cool, summary, OUT_DIR / "fig3_auto_timeseries_1212.png")
    make_fig4_alpha_summary(h_fit, c_fit, summary, OUT_DIR / "fig4_heating_cooling_alpha_1212.png")

    print(f"Done! alpha_heat={h_fit['alpha_ppm']:.2f}, alpha_cool={c_fit['alpha_ppm']:.2f}, mean={alpha_mean:.2f} ({summary['rel_err_vs_cu_pct']:+.2f}%)")


if __name__ == "__main__":
    main()

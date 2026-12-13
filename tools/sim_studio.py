"""GXC-S 电容位移法线胀仪 — 传感头选型与实验规划仿真平台

双击根目录 `启动仿真平台.bat` 启动（无控制台黑框）。
包含 3 个紧扣实际硬件设计与实验闭环的交互仿真模块：
  1. 极板选型与静电场 (选购依据)：2D Laplace 求解电势、边缘电场 |E|、C(d) 与气隙灵敏度
  2. 装配公差与冷标定 (误差消除)：大动极板自屏蔽效果 + 定极板倾角 θ 仅产偏置 d_off
  3. 实测灵敏度与量程规划 (实验闭环)：联动前两页极板几何与倾角，计算防碰撞余量、ΔC 满量程、信噪比与分辨力（对比光杠杆）
"""

from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import curve_fit
import matplotlib

matplotlib.use("TkAgg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["mathtext.default"] = "regular"
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[1]
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    from shared.config_loader import load_config  # noqa: E402
except Exception:
    load_config = None  # type: ignore[assignment]

EPS0 = 8.8541878128e-12


# ==============================================================================
# Pure Physics Solvers
# ==============================================================================

def solve_electrostatic_2d(
    r_fixed_m: float,
    r_mov_m: float,
    gap_m: float,
    t_plate_m: float = 0.001,
    v0: float = 1.0,
) -> dict:
    """2D axisymmetric Laplace FD solver for parallel circular plates."""
    r_far = 0.055
    z_top = 0.045
    z_plate = 0.024

    nr = 111
    r = np.linspace(0.0, r_far, nr)
    dr = r_far / (nr - 1)

    z0, z1 = 0.0190, 0.0285
    dzf, dzc = 0.0001, 0.0008
    zb = np.linspace(0.0, z0, int(round(z0 / dzc)) + 1)
    zf = np.linspace(z0, z1, int(round((z1 - z0) / dzf)) + 1)
    zt = np.linspace(z1, z_top, int(round((z_top - z1) / dzc)) + 1)
    z = np.unique(np.concatenate([zb, zf, zt]))
    nz = z.size

    rr, zz = np.meshgrid(r, z, indexing="ij")
    fixed = (rr <= r_fixed_m + 1e-12) & (zz >= z_plate - 1e-12) & (zz <= z_plate + t_plate_m + 1e-12)
    zmt = z_plate - gap_m
    moving = (rr <= r_mov_m + 1e-12) & (zz >= zmt - t_plate_m - 1e-12) & (zz <= zmt + 1e-12)
    box = (np.abs(rr - r_far) < 1e-9) | (zz <= 1e-9) | (zz >= z_top - 1e-9)

    known = fixed | moving | box
    unknown = ~known
    v = np.zeros((nr, nz))
    v[fixed] = v0

    ce = np.zeros(nr)
    cw = np.zeros(nr)
    ce[1:] = 1.0 / dr**2 + 1.0 / (2.0 * r[1:] * dr)
    cw[1:] = 1.0 / dr**2 - 1.0 / (2.0 * r[1:] * dr)
    ce[0] = 4.0 / dr**2

    cn = np.zeros(nz)
    cs = np.zeros(nz)
    hn = z[2:] - z[1:-1]
    hs = z[1:-1] - z[:-2]
    s = hs + hn
    cn[1:-1] = 2.0 / (s * hn)
    cs[1:-1] = 2.0 / (s * hs)

    ce_m = np.broadcast_to(ce[:, None], (nr, nz))
    cw_m = np.broadcast_to(cw[:, None], (nr, nz))
    cn_m = np.broadcast_to(cn[None, :], (nr, nz))
    cs_m = np.broadcast_to(cs[None, :], (nr, nz))
    cc_m = -(ce_m + cw_m + cn_m + cs_m)

    uidx = np.full((nr, nz), -1, dtype=np.int64)
    nu = int(unknown.sum())
    uidx[unknown] = np.arange(nu)
    rhs = np.zeros(nu)
    rows, cols, vals = [], [], []

    def add(coef: np.ndarray, di: int, dj: int) -> None:
        i_s = slice(max(0, di), nr + min(0, di))
        i_n = slice(max(0, -di), nr + min(0, -di))
        j_s = slice(max(0, dj), nz + min(0, dj))
        j_n = slice(max(0, -dj), nz + min(0, -dj))
        c = coef[i_s, j_s]
        us = unknown[i_s, j_s]
        un = unknown[i_n, j_n]
        kn = known[i_n, j_n]
        sel = us & un
        rows.append(uidx[i_s, j_s][sel])
        cols.append(uidx[i_n, j_n][sel])
        vals.append(c[sel])
        sel2 = us & kn
        rhs[uidx[i_s, j_s][sel2]] -= c[sel2] * v[i_n, j_n][sel2]

    add(ce_m, +1, 0)
    add(cw_m, -1, 0)
    add(cn_m, 0, +1)
    add(cs_m, 0, -1)
    rows.append(uidx[unknown])
    cols.append(uidx[unknown])
    vals.append(cc_m[unknown])

    mat = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nu, nu)).tocsr()
    v[unknown] = spsolve(mat, rhs)

    j0 = int(np.argmin(np.abs(z - zmt)))
    dzf_local = z[j0 + 1] - z[j0]
    sel_r = r <= r_mov_m + 1e-12
    q_mov = EPS0 * np.sum((v[sel_r, j0 + 1] - v[sel_r, j0]) / dzf_local * 2.0 * np.pi * r[sel_r] * dr)
    c_mut_pf = abs(q_mov) / max(v0, 1e-12) * 1e12

    er = -np.gradient(v, dr, axis=0)
    ez = -np.gradient(v, z, axis=1)
    emag_kv_m = np.sqrt(er**2 + ez**2) * 1e-3  # V/m -> kV/m
    c_ideal_pf = EPS0 * np.pi * min(r_fixed_m, r_mov_m) ** 2 / gap_m * 1e12

    return {
        "r_mm": r * 1e3,
        "z_mm": z * 1e3,
        "V": v,
        "Er": er,
        "Ez": ez,
        "Emag_kV_m": emag_kv_m,
        "C_mut_pF": float(c_mut_pf),
        "C_ideal_pF": float(c_ideal_pf),
        "z_plate_mm": z_plate * 1e3,
        "z_mov_top_mm": zmt * 1e3,
        "t_plate_mm": t_plate_m * 1e3,
    }


def tilted_disk_capacitance_pf(r_fixed_m: float, r_mov_m: float, d_edge_m: float, theta_deg: float, fringe_ratio: float) -> float:
    """2D surface integration for a tilted disk where d_edge_m is the minimum gap at x = -R."""
    theta = np.deg2rad(theta_deg)
    r_eff = min(r_fixed_m, r_mov_m)
    n = 121
    xs = np.linspace(-r_eff, r_eff, n)
    ys = np.linspace(-r_eff, r_eff, n)
    dx = (2.0 * r_eff) / (n - 1)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    mask = (xx**2 + yy**2) <= r_eff**2
    local_gap = d_edge_m + (xx + r_eff) * np.tan(theta)
    local_gap = np.maximum(local_gap, 1e-5)
    c_ideal_tilt = EPS0 * np.sum(1.0 / local_gap[mask]) * (dx * dx) * 1e12
    return float(c_ideal_tilt * fringe_ratio)


# ==============================================================================
# GUI Application
# ==============================================================================

class SimStudioApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("GXC-S 电容位移法线胀仪 — 传感头选型与实验规划仿真平台")
        self.root.geometry("1280x800")
        self.root.minsize(1060, 680)

        self.cfg = load_config() if load_config is not None else {}
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(8, 4))

        self.status_var = tk.StringVar(value="就绪：调整左侧传感头与实验参数并求解，3 页参数实时联动。")
        ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w", padding=(8, 4)).pack(fill="x", side="bottom")

        self._tab_solved = {0: False, 1: False, 2: False}
        self._tab_sig: dict[int, tuple] = {}
        self._sens_cache: dict[tuple, tuple[float, float, float]] = {}

        # Cross-tab shared sensor geometry & gap parameters (Tabs 1 <-> 2 <-> 3)
        self.shared_dfix = tk.DoubleVar(value=30.0)
        self.shared_dmov = tk.DoubleVar(value=40.0)
        self.shared_gap = tk.DoubleVar(value=1.00)
        self.shared_thick = tk.DoubleVar(value=1.00)
        self.shared_tilt = tk.DoubleVar(value=0.80)

        self._build_tab1_electrostatic()
        self._build_tab2_geometry_tilt()
        self._build_tab3_planning()

        self.nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        self.run_tab1()
        self._tab_solved[0] = True
        self._tab_sig[0] = self._current_sig(0)

    def _current_sig(self, idx: int) -> tuple:
        if idx == 0:
            return (
                round(self.shared_dfix.get(), 4),
                round(self.shared_dmov.get(), 4),
                round(self.shared_gap.get(), 4),
                round(self.shared_thick.get(), 4),
            )
        if idx == 1:
            return (
                round(self.shared_dfix.get(), 4),
                round(self.shared_dmov.get(), 4),
                round(self.shared_tilt.get(), 4),
                round(self.shared_gap.get(), 4),
                round(self.shared_thick.get(), 4),
            )
        return (
            round(self.shared_dfix.get(), 4),
            round(self.shared_dmov.get(), 4),
            round(self.shared_gap.get(), 4),
            round(self.shared_thick.get(), 4),
            round(self.shared_tilt.get(), 4),
            round(self.t3_L0.get(), 4),
            round(self.t3_dT.get(), 4),
            round(self.t3_noise_fF.get(), 4),
        )

    def _on_tab_changed(self, _event=None) -> None:
        idx = self.nb.index(self.nb.select())
        sig = self._current_sig(idx)
        if (not self._tab_solved.get(idx, True)) or (self._tab_sig.get(idx) != sig):
            self._tab_solved[idx] = True
            if idx == 0:
                self.run_tab1()
            elif idx == 1:
                self.run_tab2()
            elif idx == 2:
                self.run_tab3()

    def _make_split_tab(self, title: str, fig_size=(8.5, 5.5)) -> tuple[ttk.Frame, ttk.Frame, Figure, FigureCanvasTkAgg]:
        tab = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab, text=title)
        pw = ttk.PanedWindow(tab, orient="horizontal")
        pw.pack(fill="both", expand=True)

        left = ttk.Frame(pw, width=340, padding=6)
        pw.add(left, weight=0)

        right = ttk.Frame(pw, padding=4)
        pw.add(right, weight=1)

        fig = Figure(figsize=fig_size, dpi=105)
        canvas = FigureCanvasTkAgg(fig, master=right)
        toolbar = NavigationToolbar2Tk(canvas, right)
        toolbar.update()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        return tab, left, fig, canvas

    def _add_slider(self, parent, label: str, var: tk.DoubleVar, frm: float, to: float, fmt: str = "{:.2f}") -> ttk.Label:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=4)
        hdr = ttk.Frame(row)
        hdr.pack(fill="x")
        ttk.Label(hdr, text=label).pack(side="left")
        val_lbl = ttk.Label(hdr, text=fmt.format(var.get()), foreground="#0b5394", font=("Consolas", 10, "bold"))
        val_lbl.pack(side="right")
        sc = ttk.Scale(row, from_=frm, to=to, variable=var, orient="horizontal")
        sc.pack(fill="x")
        var.trace_add("write", lambda *_a, l=val_lbl, vr=var, f=fmt: l.config(text=f.format(vr.get())))
        return val_lbl

    def _add_output_card(self, parent, title: str = "求解结果输出", font_size: int = 10) -> tk.Label:
        lf = ttk.LabelFrame(parent, text=title, padding=6)
        lf.pack(fill="x", pady=(8, 0))
        lbl = tk.Label(
            lf,
            text="等待求解...",
            justify="left",
            anchor="nw",
            wraplength=305,
            bg="#eef7f1",
            fg="#145a32",
            font=("Microsoft YaHei", font_size, "bold"),
            padx=8,
            pady=6,
            relief="groove",
            bd=1,
        )
        lbl.pack(fill="x")
        return lbl

    def _add_equation_box(self, parent, title: str, text: str) -> None:
        lf = ttk.LabelFrame(parent, text=title, padding=8)
        lf.pack(fill="both", expand=True, pady=(8, 0))
        lbl = tk.Label(lf, text=text, justify="left", anchor="nw", wraplength=305, font=("Microsoft YaHei", 9), fg="#334155")
        lbl.pack(fill="both", expand=True)

    # ------------------------------------------------------------------
    # TAB 1: Detailed 2D Electrostatics
    # ------------------------------------------------------------------
    def _build_tab1_electrostatic(self) -> None:
        _, left, self.fig1, self.can1 = self._make_split_tab("1. 极板选型与静电场 (选购依据)")
        ctrl = ttk.LabelFrame(left, text="传感头尺寸与气隙参数 (3 页全局联动)", padding=8)
        ctrl.pack(fill="x")

        self.t1_dfix = self.shared_dfix
        self.t1_dmov = self.shared_dmov
        self.t1_gap = self.shared_gap
        self.t1_thick = self.shared_thick

        self._add_slider(ctrl, "定极板直径 φ_fixed (mm)", self.t1_dfix, 20.0, 36.0, "{:.1f}")
        self._add_slider(ctrl, "动极板直径 φ_mov (mm)", self.t1_dmov, 30.0, 50.0, "{:.1f}")
        self._add_slider(ctrl, "工作气隙 d₀ (mm)", self.t1_gap, 0.60, 2.50, "{:.2f}")
        self._add_slider(ctrl, "紫铜板厚度 t (mm)", self.t1_thick, 0.50, 2.00, "{:.2f}")

        ttk.Button(ctrl, text="▶ 求解 2D 静电场 (电势 + 场强 + 灵敏度)", command=self.run_tab1).pack(fill="x", pady=(8, 4))
        p1 = ttk.Frame(ctrl)
        p1.pack(fill="x", pady=(0, 2))
        ttk.Button(p1, text="前期方案 2.0 mm", command=lambda: (self.t1_gap.set(2.0), self.run_tab1())).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(p1, text="改进高灵敏 1.0 mm", command=lambda: (self.t1_gap.set(1.0), self.run_tab1())).pack(side="left", fill="x", expand=True)

        self.t1_res_lbl = self._add_output_card(left, "求解结果输出", font_size=10)

        self._add_equation_box(
            left,
            "选型物理依据",
            "• 轴对称 Laplace 方程：∂²V/∂r² + (1/r)·∂V/∂r + ∂²V/∂z² = 0。\n"
            "• 选购指导：① 灵敏度 |dC/dd| 随气隙按 ~1/d² 飙升，将工作气隙从 2.0 压至 1.0 mm 可使灵敏度提升 3~4 倍；"
            "② φ40 动极板比 φ30 定极板大出一圈，使边缘电场对称约束。",
        )

    def run_tab1(self) -> None:
        r_fix = self.t1_dfix.get() * 0.5e-3
        r_mov = self.t1_dmov.get() * 0.5e-3
        gap = self.t1_gap.get() * 1e-3
        thick = self.t1_thick.get() * 1e-3
        v0 = 1.0

        res = solve_electrostatic_2d(r_fix, r_mov, gap, thick, v0)
        gaps_sweep = np.linspace(0.6, 2.8, 12)
        c_mut_s, c_id_s = [], []
        for g in gaps_sweep:
            if abs(g - self.t1_gap.get()) < 1e-4:
                c_mut_s.append(res["C_mut_pF"])
                c_id_s.append(res["C_ideal_pF"])
            else:
                r_g = solve_electrostatic_2d(r_fix, r_mov, g * 1e-3, thick, v0)
                c_mut_s.append(r_g["C_mut_pF"])
                c_id_s.append(r_g["C_ideal_pF"])
        c_mut_s = np.asarray(c_mut_s)
        c_id_s = np.asarray(c_id_s)
        sens_s = np.abs(np.gradient(c_mut_s, gaps_sweep))
        sens_cur = float(np.interp(self.t1_gap.get(), gaps_sweep, sens_s))
        sens_10 = float(np.interp(1.0, gaps_sweep, sens_s))

        self.fig1.clear()
        gs = self.fig1.add_gridspec(2, 2, width_ratios=[1.25, 1.0])
        ax_v = self.fig1.add_subplot(gs[0, 0])
        ax_e = self.fig1.add_subplot(gs[1, 0])
        ax_c = self.fig1.add_subplot(gs[0, 1])
        ax_s = self.fig1.add_subplot(gs[1, 1])

        r_mm = res["r_mm"]
        z_mm = res["z_mm"]
        r_full = np.concatenate([-r_mm[:0:-1], r_mm])
        v_full = np.concatenate([res["V"][:0:-1, :], res["V"]], axis=0)
        er_full = np.concatenate([-res["Er"][:0:-1, :], res["Er"]], axis=0)
        ez_full = np.concatenate([res["Ez"][:0:-1, :], res["Ez"]], axis=0)
        em_full = np.concatenate([res["Emag_kV_m"][:0:-1, :], res["Emag_kV_m"]], axis=0)

        cf1 = ax_v.contourf(r_full, z_mm, v_full.T, levels=24, cmap="jet")
        self.fig1.colorbar(cf1, ax=ax_v, label="电势 V (V)", fraction=0.046, pad=0.03)
        ru = np.linspace(-30, 30, 56)
        zu = np.linspace(18, 30, 56)
        eru = np.empty((zu.size, ru.size))
        ezu = np.empty((zu.size, ru.size))
        for j, zv in enumerate(zu):
            jz = int(np.argmin(np.abs(z_mm - zv)))
            eru[j, :] = np.interp(ru, r_full, er_full[:, jz])
            ezu[j, :] = np.interp(ru, r_full, ez_full[:, jz])
        ax_v.streamplot(ru, zu, eru, ezu, color=(1, 1, 1, 0.55), density=1.05, linewidth=0.75, arrowsize=0.75)

        rf_mm, rm_mm = r_fix * 1e3, r_mov * 1e3
        for axp in (ax_v, ax_e):
            axp.add_patch(Rectangle((-rf_mm, res["z_plate_mm"]), 2 * rf_mm, res["t_plate_mm"], fc="#d35400", ec="k", lw=0.9, zorder=6))
            axp.add_patch(Rectangle((-rm_mm, res["z_mov_top_mm"] - res["t_plate_mm"]), 2 * rm_mm, res["t_plate_mm"], fc="#e67e22", ec="k", lw=0.9, zorder=6))
            axp.set_xlim(-30, 30)
            axp.set_ylim(18.5, 29.5)
        ax_v.set_ylabel("轴向 z (mm)")
        ax_v.set_title(f"2D 电势分布 V(r,z) 与边缘电力线 (d={self.t1_gap.get():.2f} mm)")

        vmax_e = float(np.percentile(em_full, 98.5))
        cf2 = ax_e.contourf(r_full, z_mm, np.clip(em_full.T, 0, vmax_e), levels=24, cmap="plasma")
        self.fig1.colorbar(cf2, ax=ax_e, label="|E| (kV/m)", fraction=0.046, pad=0.03)
        ax_e.set_xlabel("径向 r (mm)")
        ax_e.set_ylabel("轴向 z (mm)")
        ax_e.set_title("电场强度模长 |E(r,z)| 云图（边缘集中效应）")

        ax_c.plot(gaps_sweep, c_mut_s, "o-", color="#d62728", lw=2.0, ms=4, label="FEM 互电容 (含边缘场)")
        ax_c.plot(gaps_sweep, c_id_s, "--", color="#7f8c8d", lw=1.6, label=r"理想平行板 $\epsilon_0 A/d$")
        ax_c.scatter([self.t1_gap.get()], [res["C_mut_pF"]], color="#27ae60", s=75, zorder=7, label=f"当前点: {res['C_mut_pF']:.3f} pF")
        ax_c.set_ylabel("电容 C (pF)")
        ax_c.set_title("电容-气隙非线性曲线")
        ax_c.legend(fontsize=8.0, loc="upper right")
        ax_c.grid(alpha=0.28)

        ax_s.plot(gaps_sweep, sens_s, "s-", color="#2980b9", lw=2.0, ms=4, label="位移灵敏度 |dC/dd|")
        ax_s.scatter([self.t1_gap.get()], [sens_cur], color="#e74c3c", s=70, zorder=6, label=f"当前 d={self.t1_gap.get():.2f} mm: {sens_cur:.2f} fF/µm")
        ax_s.scatter([1.0], [sens_10], color="#27ae60", s=60, zorder=6, label=f"1.00 mm 推荐: {sens_10:.2f} fF/µm")
        ax_s.set_xlabel("极板气隙 d (mm)")
        ax_s.set_ylabel("灵敏度 (fF/µm)")
        ax_s.set_title("气隙越小，灵敏度按 ~1/d² 提升")
        ax_s.legend(fontsize=7.8, loc="upper right")
        ax_s.grid(alpha=0.28)

        self.fig1.tight_layout()
        self.can1.draw()

        edge_pct = (res["C_mut_pF"] - res["C_ideal_pF"]) / res["C_ideal_pF"] * 100.0
        self.t1_res_lbl.config(
            text=(
                f"• 互电容 C_mut = {res['C_mut_pF']:.3f} pF（相对 ε₀A/d 偏高 +{edge_pct:.1f}%）\n"
                f"• 理想平行板 = {res['C_ideal_pF']:.3f} pF\n"
                f"• 当前灵敏度 |dC/dd| = {sens_cur:.2f} fF/µm"
            )
        )
        self._tab_solved[0] = True
        self._tab_sig[0] = self._current_sig(0)
        self.status_var.set("Tab 1 静电场求解完成（参数已同步至第 2/3 页）。")

    # ------------------------------------------------------------------
    # TAB 2: Plate Geometry, Guard-ring Effect & Tilt Simulation
    # ------------------------------------------------------------------
    def _build_tab2_geometry_tilt(self) -> None:
        _, left, self.fig2, self.can2 = self._make_split_tab("2. 装配公差与冷标定 (误差消除)")
        ctrl = ttk.LabelFrame(left, text="几何与装配公差参数 (3 页全局联动)", padding=8)
        ctrl.pack(fill="x")

        self.t2_dfix = self.shared_dfix
        self.t2_dmov = self.shared_dmov
        self.t2_tilt = self.shared_tilt
        self.t2_d0 = self.shared_gap

        self._add_slider(ctrl, "定极板直径 φ_fixed (mm)", self.t2_dfix, 20.0, 36.0, "{:.1f}")
        self._add_slider(ctrl, "动极板直径 φ_mov (mm)", self.t2_dmov, 30.0, 50.0, "{:.1f}")
        self._add_slider(ctrl, "定极板装配倾角 θ (°)", self.t2_tilt, 0.0, 2.50, "{:.2f}")
        self._add_slider(ctrl, "标称工作气隙 d₀ (mm)", self.t2_d0, 0.60, 2.50, "{:.2f}")

        ttk.Button(ctrl, text="▶ 运行几何保护环与倾角扫描", command=self.run_tab2).pack(fill="x", pady=(8, 4))
        p2 = ttk.Frame(ctrl)
        p2.pack(fill="x", pady=(0, 2))
        ttk.Button(p2, text="预设: 实测微倾 0.8°", command=lambda: (self.t2_tilt.set(0.8), self.run_tab2())).pack(side="left", fill="x", expand=True, padx=(0, 3))
        ttk.Button(p2, text="预设: 理想水平 0.0°", command=lambda: (self.t2_tilt.set(0.0), self.run_tab2())).pack(side="left", fill="x", expand=True)

        self.t2_res_lbl = self._add_output_card(left, "求解结果输出", font_size=10)

        self._add_equation_box(
            left,
            "装配误差消除原理",
            "• 大动极板保护环：φ_mov > φ_fixed 抑制横向错位敏感度。\n"
            "• 为什么 Δd_off 不是最终误差？定极板微倾 θ 后，电容-间距仍满足 A/(d + d_off) + C_s 双曲线。"
            "冷态标定时已把倾角等效偏置一并拟合进 d_off；升温反演伸长量 ΔL = d(T₀) − d(T) 时该固定偏置被 100% 自动吸收，不残留在最终 α 结果中！",
        )

    def run_tab2(self) -> None:
        r_fix = self.t2_dfix.get() * 0.5e-3
        r_mov = self.t2_dmov.get() * 0.5e-3
        theta_deg = self.t2_tilt.get()
        d0_mm = self.t2_d0.get()

        gaps = np.linspace(0.6, 2.5, 8)
        c_big, c_eq, c_id = [], [], []
        for g in gaps:
            gm = g * 1e-3
            r1 = solve_electrostatic_2d(r_fix, r_mov, gm)
            r2 = solve_electrostatic_2d(r_fix, r_fix, gm)
            c_big.append(r1["C_mut_pF"])
            c_eq.append(r2["C_mut_pF"])
            c_id.append(r1["C_ideal_pF"])
        c_big = np.asarray(c_big)
        c_eq = np.asarray(c_eq)
        c_id = np.asarray(c_id)
        fringe_ratios = c_big / c_id

        c_tilt = np.array([
            tilted_disk_capacitance_pf(r_fix, r_mov, g * 1e-3, theta_deg, float(fringe_ratios[i]))
            for i, g in enumerate(gaps)
        ])

        # Equivalent gap offset Δd_off where horizontal C_big(d + Δd_off) == C_tilt(d)
        try:
            popt_t, _ = curve_fit(lambda d, A, d_off: A / (d + d_off), gaps, c_tilt, p0=[7.5, 0.2], maxfev=8000)
            popt_b, _ = curve_fit(lambda d, A, d_off: A / (d + d_off), gaps, c_big, p0=[7.5, 0.0], maxfev=8000)
            d_off_mm = float(popt_t[1] - popt_b[1])
            gd = np.linspace(0.6, 2.5, 100)
            c_fit_dense = popt_t[0] / (gd + popt_t[1])
            fit_ok = True
        except Exception:
            d_off_mm = 0.0
            fit_ok = False

        self.fig2.clear()
        ax1 = self.fig2.add_subplot(1, 2, 1)
        ax2 = self.fig2.add_subplot(1, 2, 2)

        edge_big_pct = (c_big - c_id) / c_id * 100.0
        edge_eq_pct = (c_eq - c_id) / c_id * 100.0
        ax1.plot(gaps, c_big, "o-", color="#d62728", lw=2.0, label=f"大动极板 φ{self.t2_dmov.get():.0f}/φ{self.t2_dfix.get():.0f}")
        ax1.plot(gaps, c_eq, "s--", color="#2980b9", lw=1.8, label=f"等径对照 φ{self.t2_dfix.get():.0f}/φ{self.t2_dfix.get():.0f}")
        ax1.plot(gaps, c_id, ":", color="#7f8c8d", lw=1.5, label=r"理想公式 $\epsilon_0 A/d$")
        ax1.set_xlabel("气隙 d (mm)")
        ax1.set_ylabel("互电容 C (pF)")
        ax1.set_title("动极板尺寸“保护环”效应对比")
        ax1.legend(fontsize=8.2, loc="upper right")
        ax1.grid(alpha=0.28)

        ax1_r = ax1.twinx()
        ax1_r.plot(gaps, edge_big_pct, color="#e67e22", ls=":", lw=1.3, alpha=0.8)
        ax1_r.set_ylabel("边缘场增强比 (%)", color="#e67e22")
        ax1_r.tick_params(axis="y", labelcolor="#e67e22")

        ax2.plot(gaps, c_big, "o-", color="#2c3e50", lw=1.8, ms=4, label="水平极板 θ = 0.00°")
        ax2.plot(gaps, c_tilt, "s", color="#e74c3c", ms=6, label=f"倾斜极板 θ = {theta_deg:.2f}° (矮端间距 d)")
        if fit_ok:
            gd = np.linspace(0.6, 2.5, 100)
            ax2.plot(gd, c_fit_dense, "-", color="#e74c3c", lw=1.8, label=f"拟合 A/(d+d_off)\n冷标定已吸收 $\\Delta d_{{\\mathrm{{off}}}}$ = +{d_off_mm:.3f} mm")
        ax2.axvline(d0_mm, color="#27ae60", ls="--", lw=1.1, alpha=0.7)
        ax2.set_xlabel("矮端标称气隙 d (mm)")
        ax2.set_ylabel("互电容 C (pF)")
        ax2.set_title("倾角等效固定偏置 d_off（冷标已吸收，无 α 误差）", fontsize=10.5)
        ax2.legend(fontsize=8.0, loc="upper right")
        ax2.grid(alpha=0.28)

        self.fig2.tight_layout()
        self.can2.draw()

        c0_big = float(np.interp(d0_mm, gaps, c_big))
        c0_eq = float(np.interp(d0_mm, gaps, c_eq))
        c0_tilt = float(np.interp(d0_mm, gaps, c_tilt))
        self.t2_res_lbl.config(
            text=(
                f"• d₀ = {d0_mm:.2f} mm：大动极板 {c0_big:.3f} pF vs 等径 {c0_eq:.3f} pF\n"
                f"• 倾角 θ = {theta_deg:.2f}° → 电容 {c0_tilt:.3f} pF\n"
                f"• 等效气隙偏置 Δd_off = +{d_off_mm:.3f} mm → 已由冷标定参数 d_off 100% 吸收，不引入最终 α 误差（仅略降灵敏度；若不做冷标直接套公式才会出错）"
            )
        )
        self._tab_solved[1] = True
        self._tab_sig[1] = self._current_sig(1)
        self.status_var.set("Tab 2 极板几何与倾角仿真完成（参数已同步至第 1/3 页）。")

    # ------------------------------------------------------------------
    # TAB 3: Experimental Sensitivity, Range & Safety Planning
    # ------------------------------------------------------------------
    def _build_tab3_planning(self) -> None:
        _, left, self.fig3, self.can3 = self._make_split_tab("3. 实测灵敏度与量程规划 (实验闭环)")
        ctrl = ttk.LabelFrame(left, text="实验工况与硬件参数 (联动前两页极板与倾角)", padding=8)
        ctrl.pack(fill="x")

        self.t3_L0 = tk.DoubleVar(value=493.7)
        self.t3_dT = tk.DoubleVar(value=65.0)
        self.t3_gap0 = self.shared_gap
        self.t3_noise_fF = tk.DoubleVar(value=0.35)

        self._add_slider(ctrl, "样品铜杆长度 L₀ (mm)", self.t3_L0, 300.0, 600.0, "{:.1f}")
        self._add_slider(ctrl, "目标升温跨度 ΔT (°C)", self.t3_dT, 20.0, 80.0, "{:.1f}")
        self._add_slider(ctrl, "初始工作气隙 d₀ (mm, 联动)", self.t3_gap0, 0.60, 2.50, "{:.2f}")
        self._add_slider(ctrl, "实测平台底噪 σ_C (fF)", self.t3_noise_fF, 0.10, 2.00, "{:.2f}")

        ttk.Button(ctrl, text="▶ 运行实验量程、防碰余量与信噪比规划", command=self.run_tab3).pack(fill="x", pady=(8, 4))
        p3 = ttk.Frame(ctrl)
        p3.pack(fill="x", pady=(0, 2))
        ttk.Button(p3, text="12-07前期 (2.0)", command=lambda: self._apply_t3_preset(2.0, 60.0, 0.45)).pack(
            side="left", fill="x", expand=True, padx=(0, 2)
        )
        ttk.Button(p3, text="12-12实测 (1.5)", command=lambda: self._apply_t3_preset(1.5, 65.0, 0.35)).pack(
            side="left", fill="x", expand=True, padx=(0, 2)
        )
        ttk.Button(p3, text="一键套用算法推荐", command=self._apply_recommended_gap).pack(
            side="left", fill="x", expand=True
        )

        self.t3_res_lbl = self._add_output_card(left, "实验规划与精度预测 (联动第 1/2 页)", font_size=10)

        self._add_equation_box(
            left,
            "为什么叫“量程规划”？",
            "• 实验前的权衡优化：初始气隙 d₀ 越小，电容变化率越大、位移分辨力 σ_L 越细；但铜杆升温伸长 ΔL_max = α·L₀·ΔT（约 0.53 mm）会让极板越靠越近。\n"
            "• 算法推荐机制：先用红区底线 d_safe = ΔL_max + 0.25 mm 守住“全程不碰板”，再留 0.20 mm 防倾余量，自动算出兼顾高灵敏度与安全性的最佳初始气隙 d_opt（约 1.00 mm）。",
        )

    def _compute_recommended_gap(self, L0_mm: float, dT_max: float) -> tuple[float, float]:
        dL_max_mm = 16.5e-6 * L0_mm * dT_max
        d_safe_min = dL_max_mm + 0.25
        d_opt_mm = round(max(0.85, d_safe_min + 0.20) * 20.0) / 20.0
        return d_safe_min, d_opt_mm

    def _apply_recommended_gap(self) -> None:
        _, d_opt_mm = self._compute_recommended_gap(self.t3_L0.get(), self.t3_dT.get())
        self.shared_gap.set(d_opt_mm)
        self.run_tab3()

    def _apply_t3_preset(self, d0: float, dT: float, noise: float) -> None:
        self.shared_gap.set(d0)
        self.t3_dT.set(dT)
        self.t3_noise_fF.set(noise)
        self.run_tab3()

    def _compute_linked_sensor(
        self, r_fix_m: float, r_mov_m: float, d0_m: float, thick_m: float, theta_deg: float
    ) -> tuple[float, float, float]:
        d0_m = max(d0_m, 0.20e-3)
        key = (
            round(r_fix_m, 7),
            round(r_mov_m, 7),
            round(d0_m, 7),
            round(thick_m, 7),
            round(theta_deg, 4),
        )
        if key in self._sens_cache:
            return self._sens_cache[key]

        d_lo = max(d0_m - 0.05e-3, 0.12e-3)
        d_hi = d0_m + 0.05e-3
        r_lo = solve_electrostatic_2d(r_fix_m, r_mov_m, d_lo, thick_m)
        r_0 = solve_electrostatic_2d(r_fix_m, r_mov_m, d0_m, thick_m)
        r_hi = solve_electrostatic_2d(r_fix_m, r_mov_m, d_hi, thick_m)

        c_lo = tilted_disk_capacitance_pf(r_fix_m, r_mov_m, d_lo, theta_deg, r_lo["C_mut_pF"] / r_lo["C_ideal_pF"])
        c_0 = tilted_disk_capacitance_pf(r_fix_m, r_mov_m, d0_m, theta_deg, r_0["C_mut_pF"] / r_0["C_ideal_pF"])
        c_hi = tilted_disk_capacitance_pf(r_fix_m, r_mov_m, d_hi, theta_deg, r_hi["C_mut_pF"] / r_hi["C_ideal_pF"])

        slope_ideal_fF_um = abs(c_lo - c_hi) * 1e3 / ((d_hi - d_lo) * 1e6)
        sens_eff_fF_um = max(0.05, 0.5 * slope_ideal_fF_um)
        out = (c_0, slope_ideal_fF_um, sens_eff_fF_um)
        self._sens_cache[key] = out
        return out

    def run_tab3(self) -> None:
        d_fix_mm = self.shared_dfix.get()
        d_mov_mm = self.shared_dmov.get()
        d0_mm = self.shared_gap.get()
        thick_mm = self.shared_thick.get()
        theta_deg = self.shared_tilt.get()
        L0_mm = self.t3_L0.get()
        dT_max = self.t3_dT.get()
        sigma_c = self.t3_noise_fF.get()

        r_fix = d_fix_mm * 0.5e-3
        r_mov = d_mov_mm * 0.5e-3
        thick = thick_mm * 1e-3

        alpha_cu = 16.5e-6
        dT_arr = np.linspace(0.0, dT_max, 25)
        dL_um_arr = alpha_cu * (L0_mm * 1e-3) * dT_arr * 1e6
        d_path_mm = d0_mm - dL_um_arr * 1e-3
        dL_max_um = float(dL_um_arr[-1])
        dL_max_mm = dL_max_um * 1e-3
        d_end_mm = float(d_path_mm[-1])

        # Linked C(d) at start, mid, and end of heating path
        c_start, _, s_start = self._compute_linked_sensor(r_fix, r_mov, d0_mm * 1e-3, thick, theta_deg)
        c_mid, _, s_mid = self._compute_linked_sensor(r_fix, r_mov, max(0.20, d0_mm - 0.5 * dL_max_mm) * 1e-3, thick, theta_deg)
        c_end, _, _ = self._compute_linked_sensor(r_fix, r_mov, max(0.20, d_end_mm) * 1e-3, thick, theta_deg)
        dc_traj_fF = np.interp(dT_arr, [0.0, 0.5 * dT_max, dT_max], [0.0, (c_mid - c_start) * 500.0, (c_end - c_start) * 500.0])

        dc_span_fF = float(dc_traj_fF[-1])
        sigma_L_um = sigma_c / max(s_mid, 1e-6)
        snr = dc_span_fF / max(sigma_c, 1e-6)
        safe = d_end_mm >= 0.25
        d_safe_min, d_opt_mm = self._compute_recommended_gap(L0_mm, dT_max)

        # Sweep initial gap d0 from 0.70 to 2.20 mm for trade-off curves
        d0_sweep = np.linspace(0.70, 2.20, 8)
        dc_sweep, sigL_sweep = [], []
        for g0 in d0_sweep:
            gm = max(0.20, g0 - 0.5 * dL_max_mm)
            _, _, s_k = self._compute_linked_sensor(r_fix, r_mov, gm * 1e-3, thick, theta_deg)
            dc_sweep.append(s_k * dL_max_um)
            sigL_sweep.append(sigma_c / max(s_k, 1e-6))
        dc_sweep_arr = np.asarray(dc_sweep)
        sigL_sweep_arr = np.asarray(sigL_sweep)

        self.fig3.clear()
        gs = self.fig3.add_gridspec(2, 2, width_ratios=[1.12, 1.0])
        ax_tr = self.fig3.add_subplot(gs[:, 0])
        ax_snr = self.fig3.add_subplot(gs[0, 1])
        ax_res = self.fig3.add_subplot(gs[1, 1])

        l1, = ax_tr.plot(dT_arr, d_path_mm, "-", color="#1d4ed8", lw=2.2, label="工作气隙 d(ΔT)")
        ax_tr.axhline(0.25, color="#dc2626", ls="--", lw=1.4, label="防碰撞安全底线 (0.25 mm)")
        ax_tr.set_xlabel("目标升温跨度 ΔT (°C)")
        ax_tr.set_ylabel("极板瞬时气隙 d (mm)", color="#1d4ed8")
        ax_tr.tick_params(axis="y", labelcolor="#1d4ed8")
        ax_tr.set_ylim(0.0, max(2.6, d0_mm + 0.25))
        ax_tr.set_title(f"升温行程气隙变化与预期信号 (ΔL_max = {dL_max_um:.0f} µm)")
        ax_tr.grid(alpha=0.28)

        ax_tr_r = ax_tr.twinx()
        l2, = ax_tr_r.plot(dT_arr, dc_traj_fF, "-.", color="#0f766e", lw=2.2, label="预期 ΔC 信号 (fF)")
        ax_tr_r.set_ylabel("有效电容增量 ΔC (fF)", color="#0f766e")
        ax_tr_r.tick_params(axis="y", labelcolor="#0f766e")
        ax_tr.legend(handles=[l1, ax_tr.lines[1], l2], loc="center left", fontsize=8.0)

        danger_limit = dL_max_mm + 0.25
        ax_snr.axvspan(0.60, min(danger_limit, 2.30), color="#fecaca", alpha=0.55, label="碰板风险区 (d_end < 0.25 mm)")
        ax_snr.axvline(d_opt_mm, color="#16a34a", ls="--", lw=1.6, label=f"算法推荐 $d_0$={d_opt_mm:.2f} mm")
        ax_snr.plot(d0_sweep, dc_sweep_arr, "o-", color="#0f766e", lw=2.0, ms=4, label="满量程电容信号 ΔC_span")
        ax_snr.scatter([d0_mm], [dc_span_fF], color="#dc2626", s=85, zorder=6, label=f"当前 $d_0$={d0_mm:.2f} mm ({dc_span_fF:.0f} fF)")
        ax_snr.set_xlim(0.65, 2.30)
        ax_snr.set_ylabel("总信号变化 ΔC (fF)")
        ax_snr.set_title("初始气隙越小信号越强（需避开左端碰板区）")
        ax_snr.legend(fontsize=7.3, loc="upper right")
        ax_snr.grid(alpha=0.28)

        ax_res.axvline(d_opt_mm, color="#16a34a", ls="--", lw=1.6, label=f"算法推荐 $d_0$={d_opt_mm:.2f} mm")
        ax_res.plot(d0_sweep, sigL_sweep_arr, "s-", color="#7c3aed", lw=2.0, ms=4, label="电容头位移分辨力 σ_L")
        ax_res.scatter([d0_mm], [sigma_L_um], color="#dc2626", s=80, zorder=6, label=f"当前分辨力 = {sigma_L_um:.2f} µm")
        ax_res.axhline(10.0, color="#64748b", ls="--", lw=1.4, label="传统光杠杆分辨力 (~10 µm)")
        ax_res.set_xlim(0.65, 2.30)
        ax_res.set_ylim(0.0, max(11.5, float(sigL_sweep_arr.max()) * 1.15))
        ax_res.set_xlabel("初始工作气隙 $d_0$ (mm)")
        ax_res.set_ylabel("分辨力 σ_L (µm)")
        ax_res.set_title("亚微米位移分辨力远超光杠杆")
        ax_res.legend(fontsize=7.3, loc="upper left")
        ax_res.grid(alpha=0.28)

        self.fig3.tight_layout()
        self.can3.draw()

        safe_txt = "✓ 安全 (无碰板风险)" if safe else "⚠ 警告：余量 < 0.25 mm，请调大 d₀！"
        self.t3_res_lbl.config(
            text=(
                f"• 行程与安全：ΔL_max={dL_max_um:.0f} µm，气隙 {d0_mm:.2f}→{d_end_mm:.2f} mm ({safe_txt})\n"
                f"• 算法推荐初始气隙：d_opt = {d_opt_mm:.2f} mm（防碰底线 {d_safe_min:.2f} mm + 防倾余量）\n"
                f"• 精度预测：灵敏度 {s_mid:.2f} fF/µm | ΔC = +{dc_span_fF:.0f} fF (SNR≈{snr:.0f}:1) | 分辨力 σ_L = {sigma_L_um:.2f} µm（光杠杆 ~10 µm 的 {10.0/max(sigma_L_um,1e-3):.0f} 倍）"
            )
        )
        self._tab_solved[2] = True
        self._tab_sig[2] = self._current_sig(2)
        self.status_var.set("Tab 3 实测灵敏度与实验量程规划完成（已联动第 1/2 页）。")


def main() -> None:
    root = tk.Tk()
    if "--smoke-test" in sys.argv:
        root.withdraw()
        app = SimStudioApp(root)
        app.run_tab1()
        app.run_tab2()
        app.run_tab3()
        app._apply_recommended_gap()
        root.destroy()
        return
    SimStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

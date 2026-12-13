"""GXC-S 电容位移法线胀仪 — 自动视觉读温采集与离线数据处理平台 (Tkinter GUI)

双击根目录的 `启动采集软件.bat` 即可运行，无需敲命令行。
支持：
  1. 自动扫描串口 (COMx) + 12-12 实测数据回放 / 无硬件全流程模拟演示
  2. 4 种阶段切换：空板验货 / 冷态标定 / 升降温实测 / 离线数据处理与出结果
  3. 实时显示 f0, f1, C0, C1, C_net=(C0-C1), 相对 ΔC 及最近 60 秒漂移速率 (fF/min)
  4. DroidCam / 摄像头视觉自动识别面板 LCD 温度并与电容 1 Hz 同步保存至 data/ CSV
  5. 离线“数据处理与出结果”页直接导入 data/ 原始 CSV 一键提取平台、标定拟合、反演 ΔL 并回归 α
"""

from __future__ import annotations

import csv
import json
import math
import os
import queue
import random
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk
import matplotlib

matplotlib.use("TkAgg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

APP_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[1]
)
ROOT_DIR = APP_DIR
if not getattr(sys, "frozen", False) and str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

try:
    from tools.lcd_ocr import TemperatureSmoother, read_lcd_temperature
except Exception:
    TemperatureSmoother = None  # type: ignore[assignment]
    read_lcd_temperature = None  # type: ignore[assignment]

try:
    from tools.analyze_1212_data import run_full_pipeline
except Exception:
    run_full_pipeline = None  # type: ignore[assignment]

try:
    import serial
    import serial.tools.list_ports
    HAS_PYSERIAL = True
except ImportError:
    serial = None
    HAS_PYSERIAL = False


DATA_DIR = APP_DIR / "data"
PROCESSED_DIR = APP_DIR / "processed_results"
CAL_PATH = DATA_DIR / "latest_calibration.json"
TEST_PANEL_PATH = APP_DIR / "assets" / "sample_lcd_panel.jpg"
THEORY_A_FF_MM = 6259.0
L0_M = 0.4937
DEMO_PORT_LABEL = "模拟演示模式 (无硬件全流程)"
REPLAY_PRESETS = {
    "回放: 12-12 全自动升温实测 (638s, 含视觉读温)": {
        "raw": [DATA_DIR / "20261212_150558_measure_raw.csv"],
        "marks": None,
        "mode": "measure",
    },
    "回放: 12-12 关火自然降温实测 (521s, 含视觉读温)": {
        "raw": [DATA_DIR / "20261212_152020_measure_raw.csv"],
        "marks": None,
        "mode": "measure",
    },
    "回放: 12-12 冷态标定实测 (0.9–1.5 mm)": {
        "raw": [DATA_DIR / "20261212_145139_calib_raw.csv"],
        "marks": None,
        "mode": "calib",
    },
    "回放: 12-11 差分空板验货": {
        "raw": [DATA_DIR / "20261211_114116_check_raw.csv"],
        "marks": None,
        "mode": "check",
    },
}

MODE_INFO = {
    "check": {
        "title": "0. 空板验货",
        "hint": "不接极板、不加热：确认差分 CH0/CH1 频率在 ~4.5–5.5 MHz 且底噪平稳（约 ±0.3 fF）。",
    },
    "calib": {
        "title": "1. 冷态标定",
        "hint": "装好铜杆和极板、不加热：开启记录后依次调节 0.9–1.5 mm，每档退离 1.5 m 等 15 秒；可在“数据处理”页一键提平台拟合。",
    },
    "measure": {
        "title": "2. 升降温实测",
        "hint": "开启右侧 DroidCam 自动读温并点“开始记录”，一次设好 80 °C 退离 1.5 m 全自动升温，也可继续录关火自然降温。",
    },
    "process": {
        "title": "3. 数据处理与出结果",
        "hint": "离线一键导入 CSV，自动完成平台提取、冷标定拟合、升降温反演与 α 回归，结果保存至 processed_results/。",
    },
}


def compute_drift_fF_per_min(t_arr: list[float], dc_fF_arr: list[float], window_s: float = 60.0) -> tuple[float | None, float]:
    """Return (slope_fF_per_min, span_s) over the trailing window_s seconds."""
    if len(t_arr) < 5:
        return None, 0.0
    t_end = t_arr[-1]
    xs, ys = [], []
    for t_val, y_val in zip(reversed(t_arr), reversed(dc_fF_arr)):
        if t_end - t_val > window_s:
            break
        xs.append(t_val - t_end)
        ys.append(y_val)
    if len(xs) < 5:
        return None, 0.0
    span = max(xs) - min(xs)
    if span < 15.0:
        return None, span
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    xm = x - x.mean()
    denom = float(np.dot(xm, xm))
    if denom <= 1e-12:
        return None, span
    slope_per_s = float(np.dot(xm, y - y.mean()) / denom)
    return slope_per_s * 60.0, span


def parse_csv_line(line: str) -> dict | None:
    """Parse one CSV data line from fdc2214_logger.ino."""
    s = line.strip()
    if not s or s.startswith("#") or s.startswith("t_ms"):
        return None
    parts = s.split(",")
    if len(parts) < 7:
        return None
    try:
        return {
            "t_ms": int(float(parts[0])),
            "data_ch0": int(float(parts[1])),
            "data_ch1": int(float(parts[2])),
            "f0_MHz": float(parts[3]),
            "f1_MHz": float(parts[4]),
            "c0_pF": float(parts[5]),
            "c1_pF": float(parts[6]),
        }
    except ValueError:
        return None


class FdcGuiApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("GXC-S 电容位移法线胀仪 — 自动视觉采集与离线数据处理平台")
        self.root.geometry("1240x790")
        self.root.minsize(1060, 680)

        self.data_queue: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.reader_thread: threading.Thread | None = None
        self.ser = None
        self.connected = False

        self.recording = False
        self.raw_file = None
        self.raw_writer = None
        self.raw_path: Path | None = None
        self.rec_sample_count = 0
        self.save_dir: Path = DATA_DIR
        self.export_dir: Path = PROCESSED_DIR
        self.export_dir_var = tk.StringVar(value=str(self.export_dir))
        self.t_connect_0: float | None = None
        self.zero_offset_pF: float | None = None
        self.d_init_mm: float | None = None
        self.cal_params: dict | None = self._load_calibration()

        # Rolling history for plot & statistics (keep up to 4 hours @ 1 Hz)
        self.hist_t: deque[float] = deque(maxlen=14400)
        self.hist_c0: deque[float] = deque(maxlen=14400)
        self.hist_c1: deque[float] = deque(maxlen=14400)
        self.hist_dc_fF: deque[float] = deque(maxlen=14400)
        self.hist_f0: deque[float] = deque(maxlen=14400)
        self.hist_f1: deque[float] = deque(maxlen=14400)
        self.hist_temp: deque[float | None] = deque(maxlen=14400)
        self.hist_dl_um: deque[float | None] = deque(maxlen=14400)

        # Vision OCR state (DroidCam / Webcam)
        self.cam_active = False
        self.cam_cap = None
        self.cam_after_id: str | None = None
        self.cam_source_var = tk.StringVar(value="摄像头 0")
        self.auto_temp_var = tk.BooleanVar(value=True)
        self.ocr_status_var = tk.StringVar(value="视觉未开启（框选 LCD 数字后自动读温）")
        self.cam_roi: tuple[float, float, float, float] | None = None
        self._roi_drag_start: tuple[int, int] | None = None
        self._roi_rect_id: int | None = None
        self._cam_frame_raw: np.ndarray | None = None
        self._cam_photo = None
        self._cam_disp_box: tuple[int, int, int, int] = (0, 0, 300, 118)
        self.temp_smoother = TemperatureSmoother() if TemperatureSmoother is not None else None
        self.latest_cam_temp: float | None = None

        self.mode_var = tk.StringVar(value="calib")
        self._last_acq_mode = "calib"
        self._syncing_mode_tab = False
        self._poll_after_id: str | None = None
        self.port_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="未连接。请先选串口（或选“回放实测/模拟演示”），点击“连接”。")

        # Replay state
        self.replay_mode = False
        self.replay_playing = False
        self.replay_after_id: str | None = None
        self.replay_rows: list[dict] = []
        self.replay_idx = 0
        self.replay_speed_var = tk.StringVar(value="20×")
        self._demo_speed = 20
        self.replay_speed_var.trace_add("write", self._on_speed_change)
        self.replay_time_var = tk.StringVar(value="未加载回放数据")
        self._slider_updating = False

        self._build_ui()
        self._refresh_ports()
        self._on_mode_change()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_after_id = self.root.after(200, self._poll_queue)

    def _build_ui(self) -> None:
        # --- Top Bar: Connection & Recording ---
        top = ttk.LabelFrame(self.root, text="1. 连接设备与保存控制", padding=8)
        top.pack(fill="x", padx=10, pady=(8, 4))

        ttk.Label(top, text="串口:").pack(side="left", padx=(0, 4))
        self.port_combo = ttk.Combobox(top, textvariable=self.port_var, width=32, state="readonly")
        self.port_combo.pack(side="left", padx=4)

        ttk.Button(top, text="刷新串口", command=self._refresh_ports).pack(side="left", padx=4)
        self.btn_connect = ttk.Button(top, text="连接", command=self._toggle_connect)
        self.btn_connect.pack(side="left", padx=6)

        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=10)

        self.btn_record = ttk.Button(top, text="开始记录保存到 CSV", command=self._toggle_record, state="disabled")
        self.btn_record.pack(side="left", padx=4)
        ttk.Button(top, text="保存目录…", command=self._choose_save_dir).pack(side="left", padx=2)

        ttk.Button(top, text="归零 ΔC 显示", command=self._zero_dc).pack(side="left", padx=6)
        ttk.Button(top, text="清空曲线", command=self._clear_history).pack(side="left", padx=4)

        # --- Mode Bar ---
        mode_frame = ttk.LabelFrame(self.root, text="2. 选择当前实验阶段", padding=8)
        mode_frame.pack(fill="x", padx=10, pady=4)

        for key, info in MODE_INFO.items():
            ttk.Radiobutton(
                mode_frame,
                text=info["title"],
                value=key,
                variable=self.mode_var,
                command=self._on_mode_change,
            ).pack(side="left", padx=12)

        self.hint_label = ttk.Label(mode_frame, text="", foreground="#1f5a99")
        self.hint_label.pack(side="left", padx=16)

        # --- Replay Control Bar (enabled in Replay mode) ---
        replay_frame = ttk.LabelFrame(self.root, text="2b. 实测数据回放控制 (答辩演示可用进度条拖动)", padding=6)
        replay_frame.pack(fill="x", padx=10, pady=2)

        self.btn_replay_play = ttk.Button(replay_frame, text="▶ 播放", command=self._toggle_replay_play, state="disabled", width=9)
        self.btn_replay_play.pack(side="left", padx=(2, 6))

        ttk.Label(replay_frame, text="倍速:").pack(side="left")
        self.replay_speed_combo = ttk.Combobox(
            replay_frame, textvariable=self.replay_speed_var, values=["1×", "5×", "20×", "50×"], width=5, state="disabled"
        )
        self.replay_speed_combo.pack(side="left", padx=(4, 10))

        self.replay_scale = ttk.Scale(replay_frame, from_=0, to=100, orient="horizontal", command=self._on_replay_slider)
        self.replay_scale.state(["disabled"])
        self.replay_scale.pack(side="left", fill="x", expand=True, padx=6)

        self.lbl_replay_time = ttk.Label(replay_frame, textvariable=self.replay_time_var, width=26, anchor="e")
        self.lbl_replay_time.pack(side="left", padx=(6, 2))

        # --- Big Live Readout Panel ---
        readout = ttk.LabelFrame(self.root, text="3. 实时读数与稳定性判断", padding=8)
        readout.pack(fill="x", padx=10, pady=4)

        grid = ttk.Frame(readout)
        grid.pack(fill="x")

        self.lbl_cnet = self._make_metric(grid, 0, "极板净电容 C_net (pF)", "--", fg="#0b5394")
        self.lbl_dc = self._make_metric(grid, 1, "相对变化 ΔC (fF)", "--", fg="#1f77b4")
        self.lbl_temp = self._make_metric(grid, 2, "实时温度 T (°C)", "--", fg="#b03a2e")
        self.lbl_dl = self._make_metric(grid, 3, "实时伸长 ΔL (µm)", "--", fg="#196f3d")
        self.lbl_alpha = self._make_metric(grid, 4, "实时拟合 α (10⁻⁶/°C)", "--", fg="#6c3483")

        self.lbl_hw_detail = ttk.Label(readout, text=self._format_hw_detail(), foreground="#475569", font=("Microsoft YaHei", 9))
        self.lbl_hw_detail.pack(fill="x", pady=(4, 0))

        self.stability_label = tk.Label(
            readout,
            text="等待数据中...",
            font=("Microsoft YaHei", 12, "bold"),
            bg="#e0e0e0",
            fg="#333333",
            padx=14,
            pady=5,
            relief="groove",
        )
        self.stability_label.pack(fill="x", pady=(6, 0))

        # --- Main Split: Plot Notebook (left) + Vision & Marking Panel (right) ---
        mid = ttk.PanedWindow(self.root, orient="horizontal")
        mid.pack(fill="both", expand=True, padx=10, pady=4)

        self.plot_nb = ttk.Notebook(mid)
        mid.add(self.plot_nb, weight=3)

        tab_curve = ttk.Frame(self.plot_nb, padding=4)
        self.plot_nb.add(tab_curve, text="实时曲线：ΔC(t) 与 自动读温")
        self.fig = Figure(figsize=(6.4, 3.8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("时间 (s)")
        self.ax.set_ylabel("相对 ΔC (fF)")
        self.ax.grid(True, alpha=0.3)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab_curve)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        tab_fit = ttk.Frame(self.plot_nb, padding=4)
        self.plot_nb.add(tab_fit, text="2. 实时拟合：ΔL vs T（直接输出 α）")
        self.fig_fit = Figure(figsize=(6.4, 3.8), dpi=100)
        self.ax_fit = self.fig_fit.add_subplot(111)
        self.ax_fit.set_xlabel("面板温度 T (°C)")
        self.ax_fit.set_ylabel("铜杆伸长 ΔL (µm)")
        self.ax_fit.grid(True, alpha=0.3)
        self.canvas_fit = FigureCanvasTkAgg(self.fig_fit, master=tab_fit)
        self.canvas_fit.get_tk_widget().pack(fill="both", expand=True)

        tab_proc = ttk.Frame(self.plot_nb, padding=6)
        self.plot_nb.add(tab_proc, text="3. 离线数据处理与一键出结果")
        self._build_proc_tab(tab_proc)
        self.plot_nb.bind("<<NotebookTabChanged>>", self._on_plot_tab_changed)

        right = ttk.Frame(mid)
        mid.add(right, weight=2)

        vis_frame = ttk.LabelFrame(right, text="4. 视觉自动读温 (DroidCam / 摄像头)", padding=6)
        vis_frame.pack(fill="x", pady=(0, 6))

        cam_row = ttk.Frame(vis_frame)
        cam_row.pack(fill="x", pady=(0, 4))
        ttk.Label(cam_row, text="信号源:").pack(side="left")
        self.cam_combo = ttk.Combobox(
            cam_row,
            textvariable=self.cam_source_var,
            values=["摄像头 0", "摄像头 1", "摄像头 2", "测试图: sample_lcd_panel.jpg"],
            width=18,
            state="readonly",
        )
        self.cam_combo.pack(side="left", padx=4)
        self.btn_cam_toggle = ttk.Button(cam_row, text="开启视觉", command=self._toggle_camera, width=9)
        self.btn_cam_toggle.pack(side="left", padx=2)
        ttk.Button(cam_row, text="重置框选", command=self._reset_cam_roi, width=9).pack(side="left", padx=2)

        self.cam_canvas = tk.Canvas(
            vis_frame, width=300, height=118, bg="#1b2631", highlightthickness=1, highlightbackground="#566573", cursor="crosshair"
        )
        self.cam_canvas.pack(fill="x", pady=2)
        self.cam_canvas.create_text(
            150, 59, text="点击“开启视觉”后，用鼠标在画面上框选 LCD 数字", fill="#cbd5e1", font=("Microsoft YaHei", 9)
        )
        self.cam_canvas.bind("<ButtonPress-1>", self._on_cam_mouse_down)
        self.cam_canvas.bind("<B1-Motion>", self._on_cam_mouse_drag)
        self.cam_canvas.bind("<ButtonRelease-1>", self._on_cam_mouse_up)

        ocr_row = ttk.Frame(vis_frame)
        ocr_row.pack(fill="x", pady=(2, 0))
        ttk.Checkbutton(ocr_row, text="升温自动同步记温 (无需人工打点)", variable=self.auto_temp_var).pack(side="left")
        ttk.Label(ocr_row, textvariable=self.ocr_status_var, foreground="#145a32", font=("Microsoft YaHei", 9, "bold")).pack(
            side="right"
        )

        info_frame = ttk.LabelFrame(right, text="5. 原始 CSV 数据说明与处理入口", padding=8)
        info_frame.pack(fill="both", expand=True)

        self.lbl_rec_info = tk.Label(
            info_frame,
            text=f"记录状态：未开启保存（默认保存目录：{self.save_dir}，全程无需人工打点）",
            justify="left",
            anchor="nw",
            wraplength=420,
            bg="#f8fafc",
            fg="#1e293b",
            font=("Microsoft YaHei", 9, "bold"),
            padx=8,
            pady=6,
            relief="groove",
            bd=1,
        )
        self.lbl_rec_info.pack(fill="x", pady=(0, 6))

        csv_desc = (
            "本工具按 1 Hz 实时记录完全公开、可直接互换的原始物理量 CSV（12 列）：\n"
            "• f0_MHz, f1_MHz：FDC2214 两通道实测 LC 谐振频率（CH0 测极板，CH1 空载参考）\n"
            "• c0_pF, c1_pF：各通道总电容；差值 C_net = C0 - C1 抵消板级温漂\n"
            "• dc_rel_fF：相对初始基线的净电容变化量 ΔC (fF)\n"
            "• T_auto_C：DroidCam 视觉自动识别面板温度（°C，全程无人工打点）\n"
            "• dL_um：冷标定反演实时伸长量（µm）；所有 CSV 保存在 data/，可直接导入“数据处理”页离线一键出结果。"
        )
        tk.Label(
            info_frame,
            text=csv_desc,
            justify="left",
            anchor="nw",
            wraplength=420,
            font=("Microsoft YaHei", 9),
            fg="#334155",
        ).pack(fill="both", expand=True, pady=(0, 6))

        btn_row2 = ttk.Frame(info_frame)
        btn_row2.pack(fill="x", pady=(2, 0))
        ttk.Button(
            btn_row2,
            text="前往离线数据处理与一键出结果 →",
            command=lambda: (self.mode_var.set("process"), self._on_mode_change()),
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(btn_row2, text="打开数据目录 (data/)", command=self._open_data_dir).pack(side="left")

        # --- Bottom Status Bar ---
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w", padding=(8, 4))
        status_bar.pack(fill="x", side="bottom")

    def _make_metric(self, parent: ttk.Frame, col: int, title: str, init_val: str, fg: str = "#111111") -> tk.Label:
        box = ttk.Frame(parent, padding=4)
        box.grid(row=0, column=col, sticky="ew", padx=4)
        parent.columnconfigure(col, weight=1)
        ttk.Label(box, text=title, foreground="#555555").pack(anchor="center")
        lbl = tk.Label(box, text=init_val, font=("Consolas", 15, "bold"), fg=fg)
        lbl.pack(anchor="center")
        return lbl

    def _refresh_ports(self) -> None:
        ports = []
        if HAS_PYSERIAL:
            for p in serial.tools.list_ports.comports():
                ports.append(f"{p.device} - {p.description}")
        for label, spec in REPLAY_PRESETS.items():
            if all(p.exists() for p in spec["raw"]):
                ports.append(label)
        ports.append(DEMO_PORT_LABEL)
        self.port_combo["values"] = ports
        if ports:
            self.port_var.set(ports[0])

    def _on_mode_change(self) -> None:
        if self._syncing_mode_tab:
            return
        self._syncing_mode_tab = True
        try:
            mode = self.mode_var.get()
            info = MODE_INFO[mode]
            self.hint_label.config(text=info["hint"])
            if hasattr(self, "plot_nb"):
                if mode == "process":
                    if self.plot_nb.index(self.plot_nb.select()) != 2:
                        self.plot_nb.select(2)
                else:
                    self._last_acq_mode = mode
                    if self.plot_nb.index(self.plot_nb.select()) == 2:
                        self.plot_nb.select(0)
        finally:
            self._syncing_mode_tab = False

    def _on_plot_tab_changed(self, _event=None) -> None:
        if self._syncing_mode_tab or not hasattr(self, "plot_nb"):
            return
        self._syncing_mode_tab = True
        try:
            idx = self.plot_nb.index(self.plot_nb.select())
            if idx == 2 and self.mode_var.get() != "process":
                self.mode_var.set("process")
                self.hint_label.config(text=MODE_INFO["process"]["hint"])
            elif idx in (0, 1) and self.mode_var.get() == "process":
                target = self._last_acq_mode if self._last_acq_mode in ("check", "calib", "measure") else "calib"
                self.mode_var.set(target)
                self.hint_label.config(text=MODE_INFO[target]["hint"])
        finally:
            self._syncing_mode_tab = False

    def _choose_save_dir(self) -> None:
        chosen = filedialog.askdirectory(
            title="选择原始 CSV 保存目录",
            initialdir=str(self.save_dir if self.save_dir.exists() else APP_DIR),
        )
        if chosen:
            self.save_dir = Path(chosen)
            if not self.recording:
                self._update_rec_info(
                    f"记录状态：未开启保存（当前保存目录：{self.save_dir}，原有 data/ 数据保持不变）"
                )
            self.status_var.set(f"原始 CSV 保存目录已切换为：{self.save_dir}")

    def _choose_export_dir(self) -> None:
        cur = Path(self.export_dir_var.get().strip()) if self.export_dir_var.get().strip() else self.export_dir
        chosen = filedialog.askdirectory(
            title="选择离线处理结果导出目录",
            initialdir=str(cur if cur.exists() else APP_DIR),
        )
        if chosen:
            self.export_dir = Path(chosen)
            self.export_dir_var.set(str(self.export_dir))
            self.status_var.set(f"离线结果导出目录已切换为：{self.export_dir}")

    def _open_export_dir(self) -> None:
        cur = Path(self.export_dir_var.get().strip()) if self.export_dir_var.get().strip() else self.export_dir
        cur.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(cur))
        except Exception as exc:
            messagebox.showinfo("导出目录位置", f"离线结果导出目录：\n{cur}\n({exc})")

    def _open_data_dir(self) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(self.save_dir))
        except Exception as exc:
            messagebox.showinfo("数据目录位置", f"原始 CSV 保存目录：\n{self.save_dir}\n({exc})")

    def _update_rec_info(self, text: str, fg: str = "#1e293b", bg: str = "#f8fafc") -> None:
        if hasattr(self, "lbl_rec_info"):
            self.lbl_rec_info.config(text=text, fg=fg, bg=bg)

    def _build_proc_tab(self, parent: ttk.Frame) -> None:
        def _default_str(p: Path) -> str:
            return str(p) if p.exists() else ""

        self.proc_calib_var = tk.StringVar(value=_default_str(DATA_DIR / "20261212_145139_calib_raw.csv"))
        self.proc_heat_var = tk.StringVar(value=_default_str(DATA_DIR / "20261212_150558_measure_raw.csv"))
        self.proc_cool_var = tk.StringVar(value=_default_str(DATA_DIR / "20261212_152020_measure_raw.csv"))
        self.proc_gap0_var = tk.StringVar(value="0.9")
        self.proc_step_var = tk.StringVar(value="0.1")
        self.proc_thresh_var = tk.StringVar(value="-1000")
        self.proc_hlo_var = tk.StringVar(value="20.0")
        self.proc_hhi_var = tk.StringVar(value="85.4")
        self.proc_clo_var = tk.StringVar(value="47.5")
        self.proc_chi_var = tk.StringVar(value="80.3")

        cfg = ttk.LabelFrame(parent, text="输入原始 CSV 文件与处理参数（直接读取本机采集产物，离线一键计算）", padding=6)
        cfg.pack(fill="x", pady=(0, 4))

        r0 = ttk.Frame(cfg)
        r0.pack(fill="x", pady=2)
        ttk.Label(r0, text="冷标定 CSV:", width=10).pack(side="left")
        ttk.Entry(r0, textvariable=self.proc_calib_var, width=32).pack(side="left", padx=3, fill="x", expand=True)
        ttk.Button(r0, text="浏览", width=5, command=lambda: self._browse_csv(self.proc_calib_var)).pack(side="left", padx=2)
        ttk.Label(r0, text="起点(mm):").pack(side="left", padx=(4, 1))
        ttk.Entry(r0, textvariable=self.proc_gap0_var, width=5).pack(side="left")
        ttk.Label(r0, text="步长:").pack(side="left", padx=(4, 1))
        ttk.Entry(r0, textvariable=self.proc_step_var, width=5).pack(side="left")
        ttk.Label(r0, text="阈值(fF):").pack(side="left", padx=(4, 1))
        ttk.Entry(r0, textvariable=self.proc_thresh_var, width=6).pack(side="left")

        r1 = ttk.Frame(cfg)
        r1.pack(fill="x", pady=2)
        ttk.Label(r1, text="升温 CSV:", width=10).pack(side="left")
        ttk.Entry(r1, textvariable=self.proc_heat_var, width=32).pack(side="left", padx=3, fill="x", expand=True)
        ttk.Button(r1, text="浏览", width=5, command=lambda: self._browse_csv(self.proc_heat_var)).pack(side="left", padx=2)
        ttk.Label(r1, text="有效温区(°C):").pack(side="left", padx=(4, 2))
        ttk.Entry(r1, textvariable=self.proc_hlo_var, width=5).pack(side="left")
        ttk.Label(r1, text="~").pack(side="left", padx=2)
        ttk.Entry(r1, textvariable=self.proc_hhi_var, width=5).pack(side="left")

        r2 = ttk.Frame(cfg)
        r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="降温 CSV:", width=10).pack(side="left")
        ttk.Entry(r2, textvariable=self.proc_cool_var, width=32).pack(side="left", padx=3, fill="x", expand=True)
        ttk.Button(r2, text="浏览", width=5, command=lambda: self._browse_csv(self.proc_cool_var)).pack(side="left", padx=2)
        ttk.Label(r2, text="有效温区(°C):").pack(side="left", padx=(4, 2))
        ttk.Entry(r2, textvariable=self.proc_clo_var, width=5).pack(side="left")
        ttk.Label(r2, text="~").pack(side="left", padx=2)
        ttk.Entry(r2, textvariable=self.proc_chi_var, width=5).pack(side="left")

        r3 = ttk.Frame(cfg)
        r3.pack(fill="x", pady=2)
        ttk.Label(r3, text="导出目录:", width=10).pack(side="left")
        ttk.Entry(r3, textvariable=self.export_dir_var, width=32).pack(side="left", padx=3, fill="x", expand=True)
        ttk.Button(r3, text="浏览", width=5, command=self._choose_export_dir).pack(side="left", padx=2)
        ttk.Button(r3, text="打开", width=5, command=self._open_export_dir).pack(side="left", padx=2)

        ttk.Button(
            cfg,
            text="▶ 一键执行全流程数据处理（提平台 → 标定拟合 → 升降温反演 → 导出产物）",
            command=self._run_offline_processing,
        ).pack(fill="x", pady=(5, 2))

        self.proc_res_lbl = tk.Label(
            parent,
            text="等待执行：点击上方按钮即可自动完成平台提取、冷标拟合、反演位移与 α 回归并导出产物。",
            justify="left",
            anchor="nw",
            bg="#eef7f1",
            fg="#145a32",
            font=("Microsoft YaHei", 10, "bold"),
            padx=8,
            pady=5,
            relief="groove",
            bd=1,
        )
        self.proc_res_lbl.pack(fill="x", pady=(0, 4))

        self.fig_proc = Figure(figsize=(6.4, 2.7), dpi=96)
        self.canvas_proc = FigureCanvasTkAgg(self.fig_proc, master=parent)
        self.canvas_proc.get_tk_widget().pack(fill="both", expand=True)

    def _browse_csv(self, target_var: tk.StringVar) -> None:
        init_dir = self.save_dir if self.save_dir.exists() else (DATA_DIR if DATA_DIR.exists() else APP_DIR)
        p = filedialog.askopenfilename(
            title="选择采集 CSV 文件",
            initialdir=str(init_dir),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if p:
            target_var.set(p)

    def _run_offline_processing(self, show_dialog: bool = True, out_subdir: str | None = None) -> dict | None:
        if run_full_pipeline is None:
            if show_dialog:
                messagebox.showerror("模块缺失", "未找到 tools/analyze_1212_data.py 处理模块。")
            return None
        cal_str = self.proc_calib_var.get().strip()
        if not cal_str or not Path(cal_str).exists():
            if show_dialog:
                messagebox.showwarning("缺少冷标定文件", "请先选择有效的冷态标定原始 CSV。")
            return None
        heat_str = self.proc_heat_var.get().strip()
        cool_str = self.proc_cool_var.get().strip()
        heat_path = Path(heat_str) if (heat_str and Path(heat_str).exists()) else None
        cool_path = Path(cool_str) if (cool_str and Path(cool_str).exists()) else None
        if heat_path is None and cool_path is None:
            if show_dialog:
                messagebox.showwarning("缺少测温数据", "请至少选择一个有效的升温或降温原始 CSV。")
            return None

        try:
            gap0 = float(self.proc_gap0_var.get())
            step = float(self.proc_step_var.get())
            thresh = float(self.proc_thresh_var.get())
            h_rng = (float(self.proc_hlo_var.get()), float(self.proc_hhi_var.get()))
            c_rng = (float(self.proc_clo_var.get()), float(self.proc_chi_var.get()))
        except ValueError:
            if show_dialog:
                messagebox.showerror("参数错误", "请确认起点、步长、阈值与温区均输入有效数字。")
            return None

        sub_name = out_subdir or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        exp_text = self.export_dir_var.get().strip()
        base_export = Path(exp_text) if exp_text else self.export_dir
        self.export_dir = base_export
        out_dir = base_export / sub_name
        try:
            out = run_full_pipeline(
                Path(cal_str),
                heat_path,
                cool_path,
                out_dir,
                gap_start_mm=gap0,
                gap_step_mm=step,
                calib_rel_thresh_fF=thresh,
                heat_T_range=h_rng,
                cool_T_range=c_rng,
            )
        except Exception as exc:
            if show_dialog:
                messagebox.showerror("处理失败", f"离线数据处理出错：\n{exc}")
            return None

        s = out["summary"]
        cal_s = s["cold_calibration"]
        self.cal_params = {
            "A_fF_mm": cal_s["A_fF_mm"],
            "d_off_mm": cal_s["d_off_mm"],
            "C_stray_fF": cal_s["C_stray_fF"],
            "r2": cal_s["r2"],
            "rmse_fF": cal_s["rmse_fF"],
            "sens_1mm": cal_s["sens_1p0mm_fF_um"],
            "sens_2mm": cal_s["A_fF_mm"] / ((2.0 + cal_s["d_off_mm"]) ** 2) * 1e-3,
            "n_pts": cal_s["n_plateaus"],
        }
        self._save_calibration(self.cal_params)
        self.lbl_hw_detail.config(text=self._format_hw_detail())

        h_s = s["heating"]
        c_s = s["cooling"]
        parts = [
            f"• 冷标定 ({cal_s['n_plateaus']} 平台): A={cal_s['A_fF_mm']:.1f} fF·mm, d_off={cal_s['d_off_mm']:.3f} mm, R²={cal_s['r2']:.4f}, 1mm灵敏度={cal_s['sens_1p0mm_fF_um']:.2f} fF/µm",
        ]
        line2 = []
        if h_s:
            line2.append(f"升温 α_升={h_s['alpha_ppm']:.2f}×10⁻⁶/°C (R²={h_s['r2']:.4f}, {h_s['n_pts']}点)")
        if c_s:
            line2.append(f"降温 α_降={c_s['alpha_ppm']:.2f}×10⁻⁶/°C (R²={c_s['r2']:.4f}, {c_s['n_pts']}点)")
        parts.append("• " + " | ".join(line2))
        parts.append(
            f"• 最终结果 α = {s['final_alpha_ppm']:.2f}×10⁻⁶ /°C (相对铜真值 16.50 偏差 {s['rel_err_vs_cu_pct']:+.2f}%)  |  已导出至: {out_dir}"
        )
        self.proc_res_lbl.config(text="\n".join(parts))

        # Plot summary directly in GUI
        self.fig_proc.clear()
        ax_cal = self.fig_proc.add_subplot(1, 2, 1)
        ax_res = self.fig_proc.add_subplot(1, 2, 2)

        pts = out["plateaus"]
        gaps = np.array([p["gap_mm"] for p in pts])
        meds = np.array([p["cnet_med_fF"] / 1e3 for p in pts])
        gd = np.linspace(float(gaps.min()) - 0.05, float(gaps.max()) + 0.05, 80)
        cf = (cal_s["A_fF_mm"] / (gd + cal_s["d_off_mm"]) + cal_s["C_stray_fF"]) / 1e3
        ax_cal.plot(gaps, meds, "ro", ms=5, label="提取平台中位数")
        ax_cal.plot(gd, cf, "-", color="#1e3a8a", lw=1.8, label=f"拟合 R²={cal_s['r2']:.4f}")
        ax_cal.set_xlabel("气隙 d (mm)")
        ax_cal.set_ylabel("净电容 (pF)")
        ax_cal.set_title("冷态标定拟合")
        ax_cal.legend(fontsize=7.5)
        ax_cal.grid(alpha=0.28)

        hf, cf_d = out["h_fit"], out["c_fit"]
        if hf is not None:
            sh = max(1, hf["n_pts"] // 90)
            ax_res.scatter(hf["T_arr"][::sh], hf["dL_um"][::sh], s=10, alpha=0.55, color="#ea580c")
            ax_res.plot(hf["T_arr"], hf["pred_um"], "-", lw=1.8, color="#c2410c", label=f"升温: {hf['alpha_ppm']:.2f}")
        if cf_d is not None:
            sc = max(1, cf_d["n_pts"] // 90)
            shift_y = hf["dL_um"][-1] if hf is not None else 0.0
            dLc_al = cf_d["dL_um"] - cf_d["dL_um"][0] + shift_y
            pred_al = cf_d["pred_um"] - cf_d["dL_um"][0] + shift_y
            ax_res.scatter(cf_d["T_arr"][::sc], dLc_al[::sc], s=10, alpha=0.55, color="#0284c7")
            ax_res.plot(cf_d["T_arr"], pred_al, "-", lw=1.8, color="#0369a1", label=f"降温: {cf_d['alpha_ppm']:.2f}")
        ax_res.set_xlabel("面板温度 (°C)")
        ax_res.set_ylabel("伸长 ΔL (µm)")
        ax_res.set_title(f"最终 α = {s['final_alpha_ppm']:.2f}×$10^{{-6}}$/°C ({s['rel_err_vs_cu_pct']:+.2f}%)")
        ax_res.legend(fontsize=7.5, loc="upper left")
        ax_res.grid(alpha=0.28)

        self.fig_proc.tight_layout()
        self.canvas_proc.draw_idle()
        self.status_var.set(f"离线全流程处理完成 → {out_dir}")
        return out

    def _toggle_connect(self) -> None:
        if self.connected:
            self._disconnect()
        else:
            self._connect()

    def _connect(self) -> None:
        sel = self.port_var.get()
        if not sel:
            messagebox.showwarning("提示", "请先选择一个串口，或选择“回放/模拟演示模式”。")
            return
        self.stop_event.clear()
        self.replay_mode = False
        if sel in REPLAY_PRESETS:
            self._start_replay_session(sel)
            return
        if sel == DEMO_PORT_LABEL:
            self._clear_history()
            self.mode_var.set("measure")
            self._on_mode_change()
            if self.cal_params is None:
                self.cal_params = {
                    "A_fF_mm": 2324.6,
                    "d_off_mm": 0.458,
                    "C_stray_fF": 11391.4,
                    "r2": 0.9755,
                    "rmse_fF": 27.6,
                    "sens_1mm": 1.093,
                    "sens_2mm": 0.384,
                    "n_pts": 7,
                }
            self.connected = True
            self.replay_speed_combo.config(state="readonly")
            self.reader_thread = threading.Thread(target=self._demo_worker, daemon=True)
            self.reader_thread.start()
            self.status_var.set(f"已进入【无实物全流程演示 ({self._demo_speed}× 倍速)】— 同步模拟 C_net 与温度 T，实时直出 ΔL 和 α。")
        else:
            if not HAS_PYSERIAL:
                messagebox.showerror("缺少依赖", "未安装 pyserial，无法打开真实串口。")
                return
            port_name = sel.split(" - ")[0].strip()
            try:
                self.ser = serial.Serial(port_name, 115200, timeout=1.0)
            except Exception as exc:
                messagebox.showerror("串口打开失败", f"无法打开 {port_name}：\n{exc}\n\n请确认 Arduino IDE 串口监视器已关闭！")
                return
            self.connected = True
            self.reader_thread = threading.Thread(target=self._serial_worker, daemon=True)
            self.reader_thread.start()
            self.status_var.set(f"已连接 {port_name} (115200 baud)，等待 Arduino 吐出数据...")

        self.btn_connect.config(text="断开")
        self.btn_record.config(state="normal")
        self.port_combo.config(state="disabled")

    def _disconnect(self) -> None:
        if self.replay_after_id is not None:
            try:
                self.root.after_cancel(self.replay_after_id)
            except Exception:
                pass
            self.replay_after_id = None
        self.replay_playing = False
        self.replay_mode = False
        self.btn_replay_play.config(text="▶ 播放", state="disabled")
        self.replay_speed_combo.config(state="disabled")
        self.replay_scale.state(["disabled"])
        self.replay_time_var.set("未加载回放数据")

        if self.recording:
            self._stop_recording()
        self.stop_event.set()
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None
        self.connected = False
        self.btn_connect.config(text="连接")
        self.btn_record.config(state="disabled")
        self.port_combo.config(state="readonly")
        self.status_var.set("已断开连接。")

    def _start_replay_session(self, label: str) -> None:
        spec = REPLAY_PRESETS[label]
        self._clear_history()

        rows: list[dict] = []
        for raw_path in spec["raw"]:
            with raw_path.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    rows.append({
                        "t_s": float(r["t_s"]),
                        "f0_MHz": float(r["f0_MHz"]),
                        "f1_MHz": float(r["f1_MHz"]),
                        "c0_pF": float(r["c0_pF"]),
                        "c1_pF": float(r["c1_pF"]),
                        "T_auto_C": float(r["T_auto_C"]) if r.get("T_auto_C") else None,
                    })
        if not rows:
            messagebox.showwarning("提示", "回放文件为空。")
            return

        if "12-12" in label and self.cal_params is None:
            sum_path = next(
                (
                    p
                    for p in (
                        APP_DIR / "docs" / "summary_1212.json",
                        APP_DIR / "real_results_1212" / "summary_1212.json",
                    )
                    if p.exists()
                ),
                None,
            )
            if sum_path is not None:
                try:
                    cold = json.loads(sum_path.read_text(encoding="utf-8"))["cold_calibration"]
                    self.cal_params = {
                        "A_fF_mm": cold["A_fF_mm"],
                        "d_off_mm": cold["d_off_mm"],
                        "C_stray_fF": cold["C_stray_fF"],
                        "r2": cold["r2"],
                        "rmse_fF": cold["rmse_fF"],
                        "sens_1mm": cold["sens_1p0mm_fF_um"],
                        "sens_2mm": cold["A_fF_mm"] / ((2.0 + cold["d_off_mm"]) ** 2) * 1e-3,
                        "n_pts": cold["n_plateaus"],
                    }
                except Exception:
                    pass

        self.mode_var.set(spec["mode"])
        self._on_mode_change()

        self.replay_rows = rows
        self.replay_mode = True
        self.replay_playing = True
        self.connected = True

        self.btn_connect.config(text="断开")
        self.btn_record.config(state="disabled")
        self.port_combo.config(state="disabled")
        self.btn_replay_play.config(text="⏸ 暂停", state="normal")
        self.replay_speed_combo.config(state="readonly")
        self.replay_scale.state(["!disabled"])
        self._slider_updating = True
        self.replay_scale.config(from_=0, to=len(rows) - 1)
        self.replay_scale.set(0)
        self._slider_updating = False

        self._seek_replay(0)
        self.status_var.set(f"已进入【{label}】— 可直接拖动进度条或切换 1×~50× 倍速。")
        self.replay_after_id = self.root.after(120, self._replay_tick)

    def _toggle_replay_play(self) -> None:
        if not self.replay_mode:
            return
        if self.replay_playing:
            self.replay_playing = False
            self.btn_replay_play.config(text="▶ 播放")
            if self.replay_after_id is not None:
                try:
                    self.root.after_cancel(self.replay_after_id)
                except Exception:
                    pass
                self.replay_after_id = None
        else:
            if self.replay_idx >= len(self.replay_rows) - 1:
                self._seek_replay(0)
            self.replay_playing = True
            self.btn_replay_play.config(text="⏸ 暂停")
            self.replay_after_id = self.root.after(100, self._replay_tick)

    def _on_replay_slider(self, val_str: str) -> None:
        if self._slider_updating or not self.replay_mode:
            return
        idx = int(round(float(val_str)))
        self._seek_replay(idx)

    def _seek_replay(self, idx: int) -> None:
        if not self.replay_rows:
            return
        idx = max(0, min(idx, len(self.replay_rows) - 1))
        self.replay_idx = idx
        sub = self.replay_rows[: idx + 1]
        base_off = sub[0]["c0_pF"] - sub[0]["c1_pF"]
        if self.zero_offset_pF is None:
            self.zero_offset_pF = base_off

        self.hist_t = deque((r["t_s"] for r in sub), maxlen=14400)
        self.hist_c0 = deque((r["c0_pF"] for r in sub), maxlen=14400)
        self.hist_c1 = deque((r["c1_pF"] for r in sub), maxlen=14400)
        self.hist_dc_fF = deque(((r["c0_pF"] - r["c1_pF"] - self.zero_offset_pF) * 1e3 for r in sub), maxlen=14400)
        self.hist_f0 = deque((r["f0_MHz"] for r in sub), maxlen=14400)
        self.hist_f1 = deque((r["f1_MHz"] for r in sub), maxlen=14400)
        self.hist_temp = deque((r.get("T_auto_C") for r in sub), maxlen=14400)
        if self.cal_params is not None:
            if self.d_init_mm is None:
                self.d_init_mm = self._invert_cap_to_gap_mm(self.zero_offset_pF * 1e3)
            dl_list = []
            for r in sub:
                d_cur = self._invert_cap_to_gap_mm((r["c0_pF"] - r["c1_pF"]) * 1e3)
                dl_list.append((self.d_init_mm - d_cur) * 1000.0 if (self.d_init_mm is not None and d_cur is not None) else None)
            self.hist_dl_um = deque(dl_list, maxlen=14400)
        else:
            self.hist_dl_um = deque((None for _ in sub), maxlen=14400)

        t_cur = sub[-1]["t_s"]
        t_end = self.replay_rows[-1]["t_s"]
        pct = (idx + 1) / len(self.replay_rows) * 100.0
        self.replay_time_var.set(f"t = {t_cur:.0f} / {t_end:.0f} s ({pct:.0f}%)")

        self._slider_updating = True
        self.replay_scale.set(idx)
        self._slider_updating = False
        self._update_display()

    def _replay_tick(self) -> None:
        self.replay_after_id = None
        if not self.replay_mode or not self.replay_playing:
            return
        speed_txt = self.replay_speed_var.get().replace("×", "").strip()
        step = max(1, int(float(speed_txt)) // 5) if int(float(speed_txt)) >= 5 else 1
        interval_ms = 200 if int(float(speed_txt)) >= 5 else 1000
        nxt = min(self.replay_idx + step, len(self.replay_rows) - 1)
        self._seek_replay(nxt)
        if nxt >= len(self.replay_rows) - 1:
            self.replay_playing = False
            self.btn_replay_play.config(text="▶ 重播")
            return
        self.replay_after_id = self.root.after(interval_ms, self._replay_tick)

    def _serial_worker(self) -> None:
        assert self.ser is not None
        while not self.stop_event.is_set():
            try:
                raw = self.ser.readline()
                if not raw:
                    continue
                text = raw.decode("utf-8", errors="ignore").strip()
                if text.startswith("#"):
                    self.data_queue.put(("msg", text))
                    continue
                rec = parse_csv_line(text)
                if rec is not None:
                    self.data_queue.put(("data", rec))
            except Exception as exc:
                self.data_queue.put(("err", str(exc)))
                break

    def _on_speed_change(self, *_args) -> None:
        try:
            self._demo_speed = max(1, int(float(self.replay_speed_var.get().replace("×", "").strip())))
        except Exception:
            self._demo_speed = 20

    def _demo_worker(self) -> None:
        sim_t = 0.0
        while not self.stop_event.is_set():
            # Full-pipeline copper heating demo (20 -> 85 C) using real 12-12 calibration scale
            T_demo = min(85.0, 20.0 + 0.25 * sim_t)
            dL_mm = 16.5e-6 * L0_M * (T_demo - 20.0) * 1e3
            d_now = max(0.50, 1.50 - dL_mm)
            cnet_fF = 2324.6 / (d_now + 0.458) + 11391.4 + random.gauss(0.0, 0.30)
            c1 = 53.95 + random.gauss(0.0, 0.00012)
            c0 = c1 + cnet_fF * 1e-3
            f0 = 1.0 / (2.0 * math.pi * math.sqrt(18e-6 * c0 * 1e-12)) * 1e-6
            f1 = 1.0 / (2.0 * math.pi * math.sqrt(18e-6 * c1 * 1e-12)) * 1e-6
            rec = {
                "t_ms": int(sim_t * 1000),
                "data_ch0": int(f0 * 1e6 / 40e6 * (2**28)),
                "data_ch1": int(f1 * 1e6 / 40e6 * (2**28)),
                "f0_MHz": f0,
                "f1_MHz": f1,
                "c0_pF": c0,
                "c1_pF": c1,
                "T_demo_C": round(T_demo, 1),
            }
            self.data_queue.put(("data", rec))
            sim_t += 1.0
            time.sleep(max(0.03, 1.0 / self._demo_speed))

    def _toggle_record(self) -> None:
        if self.recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode = self.mode_var.get()
        if mode == "process":
            mode = self._last_acq_mode if self._last_acq_mode in ("check", "calib", "measure") else "measure"
        self.raw_path = self.save_dir / f"{ts}_{mode}_raw.csv"
        self.rec_sample_count = 0

        self.raw_file = self.raw_path.open("w", newline="", encoding="utf-8-sig")
        self.raw_writer = csv.writer(self.raw_file)
        self.raw_writer.writerow(
            ["pc_time", "t_s", "t_ms", "data_ch0", "data_ch1", "f0_MHz", "f1_MHz", "c0_pF", "c1_pF", "dc_rel_fF", "T_auto_C", "dL_um"]
        )
        self.raw_file.flush()

        self.recording = True
        self.btn_record.config(text="停止保存")
        self._update_rec_info(f"正在保存：{self.raw_path.name}（已写入 0 行）", fg="#145a32", bg="#eef7f1")
        self.status_var.set(f"正在记录保存 → {self.raw_path.name}")

    def _stop_recording(self) -> None:
        self.recording = False
        if self.raw_file is not None:
            try:
                self.raw_file.flush()
                self.raw_file.close()
            except Exception:
                pass
            self.raw_file = None
            self.raw_writer = None
        self.btn_record.config(text="开始记录保存到 CSV")
        if self.raw_path is not None:
            self._update_rec_info(
                f"已保存：{self.raw_path.name}（共 {self.rec_sample_count} 行，可直接去“数据处理”页出结果）",
                fg="#1e3a8a",
                bg="#eff6ff",
            )
            self.status_var.set(f"已保存完毕：{self.raw_path.name}（共 {self.rec_sample_count} 条 1 Hz 记录）")

    def _zero_dc(self) -> None:
        if self.hist_c0:
            self.zero_offset_pF = self.hist_c0[-1] - self.hist_c1[-1]
            self.d_init_mm = self._invert_cap_to_gap_mm(self.zero_offset_pF * 1e3)
            self.hist_dc_fF = deque(
                [(c0 - c1 - self.zero_offset_pF) * 1e3 for c0, c1 in zip(self.hist_c0, self.hist_c1)],
                maxlen=self.hist_dc_fF.maxlen,
            )
            new_dl: deque[float | None] = deque(maxlen=self.hist_dl_um.maxlen)
            for c0, c1 in zip(self.hist_c0, self.hist_c1):
                d_cur = self._invert_cap_to_gap_mm((c0 - c1) * 1e3)
                if self.d_init_mm is not None and d_cur is not None:
                    new_dl.append((self.d_init_mm - d_cur) * 1000.0)
                else:
                    new_dl.append(None)
            self.hist_dl_um = new_dl
            self._update_display()

    def _clear_history(self) -> None:
        self.hist_t.clear()
        self.hist_c0.clear()
        self.hist_c1.clear()
        self.hist_dc_fF.clear()
        self.hist_f0.clear()
        self.hist_f1.clear()
        self.hist_temp.clear()
        self.hist_dl_um.clear()
        self.t_connect_0 = None
        self.zero_offset_pF = None
        self.d_init_mm = None
        self._redraw_plot()

    # ------------------------------------------------------------------
    # Cold Calibration Fit & Live Displacement / Alpha Computation
    # ------------------------------------------------------------------
    def _load_calibration(self) -> dict | None:
        if not CAL_PATH.exists():
            return None
        try:
            data = json.loads(CAL_PATH.read_text(encoding="utf-8"))
            if all(k in data for k in ("A_fF_mm", "d_off_mm", "C_stray_fF")):
                return data
        except Exception:
            pass
        return None

    def _save_calibration(self, cal: dict) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CAL_PATH.write_text(json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8")

    def _format_hw_detail(self) -> str:
        f0_s = f"{self.hist_f0[-1]:.4f}" if self.hist_f0 else "--"
        f1_s = f"{self.hist_f1[-1]:.4f}" if self.hist_f1 else "--"
        c0_s = f"{self.hist_c0[-1]:.4f}" if self.hist_c0 else "--"
        c1_s = f"{self.hist_c1[-1]:.4f}" if self.hist_c1 else "--"
        if self.cal_params is None:
            cal_s = "未标定（请在“3. 数据处理与出结果”页导入冷标 CSV 拟合）"
        else:
            cal_s = (
                f"已标定: A={self.cal_params['A_fF_mm']:.0f} fF·mm (理论{THEORY_A_FF_MM:.0f}), "
                f"1mm灵敏度={self.cal_params['sens_1mm']:.2f} fF/µm, R²={self.cal_params['r2']:.4f}"
            )
        return f"CH0: {f0_s} MHz / {c0_s} pF   |   CH1: {f1_s} MHz / {c1_s} pF   |   {cal_s}"

    def _invert_cap_to_gap_mm(self, c_diff_fF: float) -> float | None:
        if self.cal_params is None:
            return None
        denom = c_diff_fF - float(self.cal_params["C_stray_fF"])
        if denom <= 10.0:
            return None
        d_mm = float(self.cal_params["A_fF_mm"]) / denom - float(self.cal_params["d_off_mm"])
        if not (0.1 <= d_mm <= 5.0):
            return None
        return d_mm

    def _compute_live_alpha(self) -> tuple[float, float, float, float, np.ndarray, np.ndarray] | None:
        pairs = [(t, dl) for t, dl in zip(self.hist_temp, self.hist_dl_um) if t is not None and dl is not None]
        if len(pairs) < 10:
            return None
        ts = np.array([p[0] for p in pairs], dtype=float)
        dls = np.array([p[1] for p in pairs], dtype=float)
        if (ts.max() - ts.min()) < 5.0:
            return None
        xm, ym = float(ts.mean()), float(dls.mean())
        sxx = float(np.sum((ts - xm) ** 2))
        if sxx <= 1e-12:
            return None
        slope = float(np.sum((ts - xm) * (dls - ym)) / sxx)
        intercept = ym - slope * xm
        pred = slope * ts + intercept
        ss_res = float(np.sum((dls - pred) ** 2))
        ss_tot = float(np.sum((dls - ym) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        alpha_ppm = slope / L0_M
        return alpha_ppm, r2, slope, intercept, ts, dls

    # ------------------------------------------------------------------
    # DroidCam / Webcam LCD OCR Vision Pipeline
    # ------------------------------------------------------------------
    def _toggle_camera(self) -> None:
        if self.cam_active:
            self._stop_camera()
            return
        if not HAS_CV2 or read_lcd_temperature is None:
            messagebox.showerror("缺少视觉库", "当前环境未加载 OpenCV / lcd_ocr 模块，无法开启视觉读温。")
            return

        src = self.cam_source_var.get()
        if "测试图" in src:
            if not TEST_PANEL_PATH.exists():
                messagebox.showerror("文件不存在", f"找不到测试图：\n{TEST_PANEL_PATH}")
                return
            img = cv2.imdecode(np.fromfile(str(TEST_PANEL_PATH), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                messagebox.showerror("读取失败", f"无法解码图像：\n{TEST_PANEL_PATH}")
                return
            self.cam_cap = img
        else:
            try:
                idx = int(src.split()[-1])
            except Exception:
                idx = 0
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                cap.release()
                messagebox.showerror(
                    "摄像头打开失败",
                    f"无法打开【{src}】。\n\n若使用手机 DroidCam：\n"
                    "1. 确认手机与电脑已用 USB 线连好且开启 USB 调试；\n"
                    "2. 打开电脑端 DroidCam Client 并已点击 Start 看到画面；\n"
                    "3. 若仍打不开，尝试切换为“摄像头 1”或“摄像头 2”。",
                )
                return
            self.cam_cap = cap

        if self.temp_smoother is not None:
            self.temp_smoother.reset()
        self.latest_cam_temp = None
        self.cam_active = True
        self.btn_cam_toggle.config(text="关闭视觉")
        self.ocr_status_var.set("请用鼠标在画面上框选 LCD 数字")
        self._poll_camera()

    def _stop_camera(self) -> None:
        self.cam_active = False
        if self.cam_after_id is not None:
            try:
                self.root.after_cancel(self.cam_after_id)
            except Exception:
                pass
            self.cam_after_id = None
        if self.cam_cap is not None and not isinstance(self.cam_cap, np.ndarray):
            try:
                self.cam_cap.release()
            except Exception:
                pass
        self.cam_cap = None
        self.btn_cam_toggle.config(text="开启视觉")
        self.ocr_status_var.set("视觉已关闭")

    def _reset_cam_roi(self) -> None:
        self.cam_roi = None
        self.latest_cam_temp = None
        if self.temp_smoother is not None:
            self.temp_smoother.reset()
        self.ocr_status_var.set("框选已重置，请拖动鼠标重新框选数字")

    def _canvas_to_norm_roi(self, x0: int, y0: int, x1: int, y1: int) -> tuple[float, float, float, float] | None:
        ox, oy, dw, dh = self._cam_disp_box
        if dw <= 10 or dh <= 10:
            return None
        nx0 = max(0.0, min(1.0, (min(x0, x1) - ox) / dw))
        ny0 = max(0.0, min(1.0, (min(y0, y1) - oy) / dh))
        nx1 = max(0.0, min(1.0, (max(x0, x1) - ox) / dw))
        ny1 = max(0.0, min(1.0, (max(y0, y1) - oy) / dh))
        if (nx1 - nx0) < 0.04 or (ny1 - ny0) < 0.04:
            return None
        return (nx0, ny0, nx1, ny1)

    def _on_cam_mouse_down(self, event) -> None:
        if not self.cam_active:
            return
        self._roi_drag_start = (event.x, event.y)

    def _on_cam_mouse_drag(self, event) -> None:
        if self._roi_drag_start is None:
            return
        x0, y0 = self._roi_drag_start
        if self._roi_rect_id is not None:
            self.cam_canvas.delete(self._roi_rect_id)
        self._roi_rect_id = self.cam_canvas.create_rectangle(x0, y0, event.x, event.y, outline="#2ecc71", width=2)

    def _on_cam_mouse_up(self, event) -> None:
        if self._roi_drag_start is None:
            return
        x0, y0 = self._roi_drag_start
        self._roi_drag_start = None
        roi = self._canvas_to_norm_roi(x0, y0, event.x, event.y)
        if roi is not None:
            self.cam_roi = roi
            if self.temp_smoother is not None:
                self.temp_smoother.reset()
            self.latest_cam_temp = None
            self.ocr_status_var.set("已锁定框选区，正在识别...")

    def _poll_camera(self) -> None:
        if not self.cam_active or self.cam_cap is None:
            return
        if isinstance(self.cam_cap, np.ndarray):
            frame = self.cam_cap.copy()
        else:
            ok, frame = self.cam_cap.read()
            if not ok or frame is None:
                self.cam_after_id = self.root.after(250, self._poll_camera)
                return

        self._cam_frame_raw = frame
        fh, fw = frame.shape[:2]
        disp = frame.copy()

        if self.cam_roi is not None and read_lcd_temperature is not None:
            rx0 = max(0, min(fw - 1, int(round(self.cam_roi[0] * fw))))
            ry0 = max(0, min(fh - 1, int(round(self.cam_roi[1] * fh))))
            rx1 = max(rx0 + 2, min(fw, int(round(self.cam_roi[2] * fw))))
            ry1 = max(ry0 + 2, min(fh, int(round(self.cam_roi[3] * fh))))
            roi_bgr = frame[ry0:ry1, rx0:rx1]
            raw_t, _txt, ann = read_lcd_temperature(roi_bgr)
            if self.temp_smoother is not None:
                smoothed = self.temp_smoother.update(raw_t)
            else:
                smoothed = raw_t
            disp[ry0:ry1, rx0:rx1] = ann
            cv2.rectangle(disp, (rx0, ry0), (rx1, ry1), (46, 204, 113), 2)
            if smoothed is not None:
                self.latest_cam_temp = smoothed
                self.ocr_status_var.set(f"自动识别: {smoothed:.1f} °C")
                self.lbl_temp.config(text=f"{smoothed:.1f}")
            else:
                self.ocr_status_var.set("等待稳定数字（请对准 3 位数字）")

        cw = max(280, int(self.cam_canvas.winfo_width()))
        ch = max(110, int(self.cam_canvas.winfo_height()))
        scale = min(cw / fw, ch / fh)
        dw, dh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        ox, oy = (cw - dw) // 2, (ch - dh) // 2
        self._cam_disp_box = (ox, oy, dw, dh)

        rgb = cv2.cvtColor(cv2.resize(disp, (dw, dh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self._cam_photo = ImageTk.PhotoImage(pil_img)
        self.cam_canvas.delete("all")
        self._roi_rect_id = None
        self.cam_canvas.create_image(ox, oy, anchor="nw", image=self._cam_photo)

        self.cam_after_id = self.root.after(250, self._poll_camera)

    def _poll_queue(self) -> None:
        self._poll_after_id = None
        updated = False
        while True:
            try:
                kind, payload = self.data_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "msg":
                self.status_var.set(f"Arduino 消息: {payload}")
            elif kind == "err":
                self.status_var.set(f"串口读取异常: {payload}")
                self._disconnect()
            elif kind == "data":
                self._handle_sample(payload)
                updated = True

        if updated:
            self._update_display()
        self._poll_after_id = self.root.after(200, self._poll_queue)

    def _handle_sample(self, rec: dict) -> None:
        t_now = rec["t_ms"] * 1e-3
        if self.t_connect_0 is None:
            self.t_connect_0 = t_now
        t_rel = t_now - self.t_connect_0

        c0 = rec["c0_pF"]
        c1 = rec["c1_pF"]
        c_net = c0 - c1
        if self.zero_offset_pF is None:
            self.zero_offset_pF = c_net
        dc_rel_fF = (c_net - self.zero_offset_pF) * 1e3

        if self.cal_params is not None:
            if self.d_init_mm is None:
                self.d_init_mm = self._invert_cap_to_gap_mm(self.zero_offset_pF * 1e3)
            d_cur = self._invert_cap_to_gap_mm(c_net * 1e3)
            dl_um = (self.d_init_mm - d_cur) * 1000.0 if (self.d_init_mm is not None and d_cur is not None) else None
        else:
            dl_um = None

        t_auto = rec.get("T_demo_C")
        if t_auto is None and self.auto_temp_var.get() and self.latest_cam_temp is not None:
            t_auto = self.latest_cam_temp

        self.hist_t.append(t_rel)
        self.hist_c0.append(c0)
        self.hist_c1.append(c1)
        self.hist_dc_fF.append(dc_rel_fF)
        self.hist_f0.append(rec["f0_MHz"])
        self.hist_f1.append(rec["f1_MHz"])
        self.hist_temp.append(t_auto)
        self.hist_dl_um.append(dl_um)

        if self.recording and self.raw_writer is not None:
            self.raw_writer.writerow([
                datetime.now().strftime("%H:%M:%S"),
                f"{t_rel:.2f}",
                rec["t_ms"],
                rec["data_ch0"],
                rec["data_ch1"],
                f"{rec['f0_MHz']:.6f}",
                f"{rec['f1_MHz']:.6f}",
                f"{c0:.6f}",
                f"{c1:.6f}",
                f"{dc_rel_fF:.3f}",
                "" if t_auto is None else f"{t_auto:.1f}",
                "" if dl_um is None else f"{dl_um:.3f}",
            ])
            self.rec_sample_count += 1
            if len(self.hist_t) % 5 == 0 and self.raw_file is not None:
                self.raw_file.flush()
            if self.raw_path is not None and (self.rec_sample_count == 1 or self.rec_sample_count % 5 == 0):
                self._update_rec_info(
                    f"正在保存：{self.raw_path.name}（已写入 {self.rec_sample_count} 行）",
                    fg="#145a32",
                    bg="#eef7f1",
                )

    def _update_display(self) -> None:
        if not self.hist_t:
            self._redraw_plot()
            return

        c_net = self.hist_c0[-1] - self.hist_c1[-1]
        self.lbl_cnet.config(text=f"{c_net:.4f}")
        self.lbl_dc.config(text=f"{self.hist_dc_fF[-1]:+.2f}")

        t_show = self.latest_cam_temp if self.latest_cam_temp is not None else self.hist_temp[-1]
        self.lbl_temp.config(text="--" if t_show is None else f"{t_show:.1f}")

        dl_show = self.hist_dl_um[-1] if self.hist_dl_um else None
        self.lbl_dl.config(text="--" if dl_show is None else f"{dl_show:+.2f}")

        fit_res = self._compute_live_alpha()
        self.lbl_alpha.config(text="--" if fit_res is None else f"{fit_res[0]:.2f}")
        self.lbl_hw_detail.config(text=self._format_hw_detail())

        drift, span = compute_drift_fF_per_min(list(self.hist_t), list(self.hist_dc_fF), 60.0)
        if drift is None or span < 45.0:
            self.stability_label.config(
                text=f"正在积累稳定窗口 ({span:.0f} / 60 s)...",
                bg="#e0e0e0",
                fg="#333333",
            )
        elif abs(drift) < 1.0:
            self.stability_label.config(
                text=f"✓ 已稳定！最近 60 秒漂移 = {drift:+.2f} fF/min (< 1.0 fF/min)，当前平台平稳",
                bg="#c8f7c5",
                fg="#145a32",
            )
        else:
            self.stability_label.config(
                text=f"⏳ 当前变化率 = {drift:+.2f} fF/min (升温阶段含铜杆膨胀梯度属正常)",
                bg="#fdebd0",
                fg="#9c640c",
            )

        self._redraw_plot()

    def _redraw_plot(self) -> None:
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("时间 (s)")
        self.ax.set_ylabel("相对 ΔC = C0−C1 (fF)", color="#1f77b4")
        self.ax.grid(True, alpha=0.3)
        if self.hist_t:
            ts = list(self.hist_t)
            self.ax.plot(ts, list(self.hist_dc_fF), lw=1.6, color="#1f77b4", label="ΔC (fF)")
            t_pts = [(t_v, tv) for t_v, tv in zip(ts, self.hist_temp) if tv is not None]
            if t_pts:
                ax_t = self.ax.twinx()
                ax_t.plot([p[0] for p in t_pts], [p[1] for p in t_pts], "--", lw=1.4, color="#c0392b", label="自动温度 T (°C)")
                ax_t.set_ylabel("面板温度 T (°C)", color="#c0392b")
                ax_t.tick_params(axis="y", labelcolor="#c0392b")
        self.fig.tight_layout()
        self.canvas.draw_idle()

        self.fig_fit.clear()
        self.ax_fit = self.fig_fit.add_subplot(111)
        self.ax_fit.set_xlabel("面板温度 T (°C)")
        self.ax_fit.set_ylabel("铜杆伸长 ΔL (µm)")
        self.ax_fit.grid(True, alpha=0.3)
        fit_res = self._compute_live_alpha()
        if fit_res is not None:
            alpha_ppm, r2, slope, intercept, ts_arr, dls_arr = fit_res
            self.ax_fit.scatter(ts_arr, dls_arr, s=16, alpha=0.75, color="#196f3d", label="实测 (T_auto, ΔL)")
            tx = np.linspace(float(ts_arr.min()), float(ts_arr.max()), 50)
            self.ax_fit.plot(
                tx,
                slope * tx + intercept,
                "-",
                lw=2.0,
                color="#6c3483",
                label=f"实时拟合 α = {alpha_ppm:.2f}×$10^{{-6}}$ /°C (R² = {r2:.4f})",
            )
            self.ax_fit.set_title(f"实时实测线胀系数 α = {alpha_ppm:.2f}×$10^{{-6}}$ /°C  (R² = {r2:.4f})")
            self.ax_fit.legend(loc="upper left", fontsize=9)
        else:
            self.ax_fit.set_title("开启视觉读温并完成冷标定，升温 ≥ 5 °C 后自动实时拟合并显示 α")
        self.fig_fit.tight_layout()
        self.canvas_fit.draw_idle()

    def _on_close(self) -> None:
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except Exception:
                pass
            self._poll_after_id = None
        if self.replay_after_id is not None:
            try:
                self.root.after_cancel(self.replay_after_id)
            except Exception:
                pass
            self.replay_after_id = None
        self._stop_camera()
        if self.recording:
            self._stop_recording()
        self.stop_event.set()
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    if "--smoke-test" in sys.argv:
        import shutil
        root.withdraw()
        app = FdcGuiApp(root)
        assert DATA_DIR.exists(), f"Missing DATA_DIR: {DATA_DIR}"
        assert TEST_PANEL_PATH.exists(), f"Missing TEST_PANEL_PATH: {TEST_PANEL_PATH}"
        preset = next(iter(REPLAY_PRESETS))
        app._start_replay_session(preset)
        app._seek_replay(min(20, len(app.replay_rows) - 1))
        app._disconnect()
        out = app._run_offline_processing(show_dialog=False, out_subdir="_exe_smoke_tmp")
        assert out is not None, "Offline processing returned None"
        tmp_dir = PROCESSED_DIR / "_exe_smoke_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        if PROCESSED_DIR.exists() and not any(PROCESSED_DIR.iterdir()):
            PROCESSED_DIR.rmdir()
        app._on_close()
        return
    FdcGuiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

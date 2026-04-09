#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════╗
║   リアルタイム変声器  (Real-time Voice Changer)      ║
║   IT系ハード科 作品  |  Mac対応版 (tkinter版)        ║
╚══════════════════════════════════════════════════════╝
依存: sounddevice  numpy  scipy  (tkinter は Python 標準同梱)
"""

import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox

try:
    import sounddevice as sd
except ImportError:
    print("[エラー] sounddevice が見つかりません。")
    print("  pip3 install sounddevice  を実行してください。")
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    print("[エラー] numpy が見つかりません。")
    print("  pip3 install numpy  を実行してください。")
    sys.exit(1)

# ─────────────────────────────────────────────
# 定数
# ─────────────────────────────────────────────
SAMPLE_RATE = 44100
BLOCK_SIZE  = 2048
CHANNELS    = 1

# ─────────────────────────────────────────────
# カラーテーマ
# ─────────────────────────────────────────────
BG       = "#1e1e2e"
BG2      = "#2a2a3e"
BG3      = "#313145"
ACCENT   = "#4fc3f7"
FG       = "#e0e0e0"
FG2      = "#a0a0b0"
GREEN    = "#4caf50"
YELLOW   = "#ffee58"
RED      = "#ef5350"
BTN_GO   = "#2e7d32"
BTN_STOP = "#b71c1c"
BTN_FG   = "#ffffff"


# ══════════════════════════════════════════════
# 音声処理エンジン
# ══════════════════════════════════════════════
class AudioEngine:
    def __init__(self):
        self._lock        = threading.Lock()
        self._pitch       = 0.0
        self._robot       = False
        self._echo        = False
        self._echo_amount = 0.30
        self._echo_delay  = int(SAMPLE_RATE * 0.25)
        self._echo_buf    = np.zeros(self._echo_delay, dtype=np.float32)
        self._echo_idx    = 0
        self._vu_rms      = 0.0
        self.stream       = None
        self.running      = False

    # ── スレッドセーフなプロパティ ──────────────
    @property
    def pitch(self):        return self._pitch
    @pitch.setter
    def pitch(self, v):
        with self._lock: self._pitch = float(v)

    @property
    def robot(self):        return self._robot
    @robot.setter
    def robot(self, v):
        with self._lock: self._robot = bool(v)

    @property
    def echo(self):         return self._echo
    @echo.setter
    def echo(self, v):
        with self._lock: self._echo = bool(v)

    @property
    def echo_amount(self):  return self._echo_amount
    @echo_amount.setter
    def echo_amount(self, v):
        with self._lock: self._echo_amount = float(v)

    @property
    def vu_rms(self):       return self._vu_rms

    # ── エフェクト ─────────────────────────────
    def _pitch_shift(self, audio, semitones):
        factor   = 2.0 ** (semitones / 12.0)
        n        = len(audio)
        fft      = np.fft.rfft(audio, n=n)
        n_bins   = len(fft)
        src      = (np.arange(n_bins) / factor).astype(int)
        valid    = (src >= 0) & (src < n_bins)
        out_fft  = np.zeros(n_bins, dtype=complex)
        out_fft[valid] = fft[src[valid]]
        return np.fft.irfft(out_fft, n=n).astype(np.float32)

    def _robot_voice(self, audio):
        t       = np.arange(len(audio), dtype=np.float32) / SAMPLE_RATE
        carrier = np.sin(2.0 * np.pi * 80.0 * t)
        return (audio * 0.3 + audio * carrier * 0.7).astype(np.float32)

    def _echo_effect(self, audio):
        out, amt = audio.copy(), self._echo_amount
        idx, buf, dly = self._echo_idx, self._echo_buf, self._echo_delay
        for i in range(len(audio)):
            delayed  = buf[idx]
            out[i]   = audio[i] + delayed * amt
            buf[idx] = out[i]
            idx      = (idx + 1) % dly
        self._echo_idx = idx
        return out.astype(np.float32)

    # ── コールバック ──────────────────────────
    def _callback(self, indata, outdata, frames, time_info, status):
        with self._lock:
            pitch = self._pitch
            robot = self._robot
            echo  = self._echo
        audio = indata[:, 0].copy().astype(np.float32)
        if abs(pitch) > 0.05:
            audio = self._pitch_shift(audio, pitch)
        if robot:
            audio = self._robot_voice(audio)
        if echo:
            audio = self._echo_effect(audio)
        self._vu_rms = float(np.sqrt(np.mean(audio ** 2)))
        peak = np.max(np.abs(audio))
        if peak > 0.95:
            audio *= 0.95 / peak
        outdata[:] = audio.reshape(-1, 1)

    def start(self, in_device=None, out_device=None):
        try:
            self.stream = sd.Stream(
                device=(in_device, out_device),
                samplerate=SAMPLE_RATE,
                blocksize=BLOCK_SIZE,
                dtype="float32",
                channels=CHANNELS,
                callback=self._callback,
                latency="low",
            )
            self.stream.start()
            self.running = True
            return True
        except Exception as e:
            print(f"[ストリームエラー] {e}")
            self.running = False
            return False

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.running = False


# ══════════════════════════════════════════════
# GUI
# ══════════════════════════════════════════════
class VoiceChangerApp:
    PRESETS = {
        "OFF":        {"pitch":  0, "robot": False, "echo": False, "icon": "🔇"},
        "女性↑":      {"pitch":  5, "robot": False, "echo": False, "icon": "👩"},
        "男性↓":      {"pitch": -5, "robot": False, "echo": False, "icon": "👨"},
        "子供":       {"pitch":  8, "robot": False, "echo": False, "icon": "🧒"},
        "ロボット":   {"pitch":  0, "robot": True,  "echo": False, "icon": "🤖"},
        "サイボーグ": {"pitch": -3, "robot": True,  "echo": True,  "icon": "⚡"},
        "宇宙人":     {"pitch":  7, "robot": True,  "echo": True,  "icon": "👽"},
    }

    def __init__(self):
        self.engine    = AudioEngine()
        self.is_active = False

        self.root = tk.Tk()
        self.root.title("🎤 リアルタイム変声器")
        self.root.geometry("600x700")
        self.root.resizable(False, False)
        self.root.configure(bg=BG)

        self._style_ttk()
        self._build()
        self._refresh_devices()
        self._update_vu()

    # ── ttk スタイル ──────────────────────────
    def _style_ttk(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".",              background=BG,  foreground=FG,
                     fieldbackground=BG2, troughcolor=BG3,
                     selectbackground=ACCENT, selectforeground=BG,
                     font=("Helvetica", 12))
        s.configure("TFrame",         background=BG)
        s.configure("Card.TFrame",    background=BG2, relief="flat")
        s.configure("TLabel",         background=BG,  foreground=FG)
        s.configure("Card.TLabel",    background=BG2, foreground=FG)
        s.configure("Sub.TLabel",     background=BG,  foreground=FG2,
                     font=("Helvetica", 10))
        s.configure("TCombobox",      fieldbackground=BG3, background=BG3,
                     foreground=FG,  selectbackground=ACCENT,
                     arrowcolor=FG,  borderwidth=0)
        s.map("TCombobox",
              fieldbackground=[("readonly", BG3)],
              foreground=[("readonly", FG)])
        s.configure("TScale",         background=BG2, troughcolor=BG3,
                     sliderlength=18, sliderrelief="flat")
        s.configure("TCheckbutton",   background=BG2, foreground=FG,
                     indicatorbackground=BG3, indicatorforeground=ACCENT)
        s.map("TCheckbutton",
              background=[("active", BG2)],
              indicatorbackground=[("selected", ACCENT)])

    # ── UIビルド ──────────────────────────────
    def _build(self):
        root = self.root

        # ── ヘッダー ──────────────────────────
        hdr = tk.Frame(root, bg="#12122a", pady=14)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🎤  リアルタイム変声器",
                 font=("Helvetica", 22, "bold"),
                 bg="#12122a", fg=ACCENT).pack()
        tk.Label(hdr, text="IT系ハード科 作品  ｜  Mac対応版  ｜  ピッチシフト + AI変声プリセット",
                 font=("Helvetica", 10),
                 bg="#12122a", fg=FG2).pack(pady=(2, 0))

        # ── デバイス選択 ──────────────────────
        self._card("デバイス設定", self._build_device_section)

        # ── ON/OFF ボタン ─────────────────────
        btn_frame = tk.Frame(root, bg=BG)
        btn_frame.pack(pady=8)
        self.toggle_btn = tk.Button(
            btn_frame, text="▶  変声を開始",
            font=("Helvetica", 15, "bold"),
            bg=BTN_GO, fg=BTN_FG, activebackground="#388e3c",
            relief="flat", bd=0, padx=30, pady=10, cursor="hand2",
            command=self._toggle)
        self.toggle_btn.pack()

        # ── VUメーター ────────────────────────
        vu_outer = tk.Frame(root, bg=BG2, padx=14, pady=8)
        vu_outer.pack(fill="x", padx=16, pady=(0, 4))
        vu_row = tk.Frame(vu_outer, bg=BG2)
        vu_row.pack(fill="x")
        tk.Label(vu_row, text="入力レベル", bg=BG2, fg=FG2,
                 font=("Helvetica", 11), width=9, anchor="w").pack(side="left")
        self._vu_cv = tk.Canvas(vu_row, width=420, height=18,
                                bg="#111122", highlightthickness=1,
                                highlightbackground="#444")
        self._vu_cv.pack(side="left", padx=8)
        self._vu_bar = self._vu_cv.create_rectangle(0, 0, 0, 18,
                                                     fill=GREEN, outline="")
        self._vu_pct = tk.Label(vu_row, text="  0 %", bg=BG2, fg=FG2,
                                font=("Helvetica", 11), width=5)
        self._vu_pct.pack(side="left")

        # ── プリセット ────────────────────────
        self._card("🎭  声のプリセット（AIプリセット）",
                   self._build_preset_section)

        # ── エフェクト調整 ────────────────────
        self._card("🎛  エフェクト調整", self._build_fx_section)

        # ── ステータス ────────────────────────
        self.status_lbl = tk.Label(root, text="⚫  停止中",
                                   font=("Helvetica", 12),
                                   bg=BG, fg=FG2)
        self.status_lbl.pack(pady=6)
        tk.Label(root,
                 text="※ 本格的なAI変声(RVC)はモデルファイルをダウンロード後に統合可能",
                 font=("Helvetica", 9), bg=BG, fg="#546e7a").pack()

    def _card(self, title, builder):
        """タイトル付きカードフレームを作成"""
        outer = tk.Frame(self.root, bg=BG, padx=16, pady=3)
        outer.pack(fill="x")
        inner = tk.Frame(outer, bg=BG2, padx=12, pady=10)
        inner.pack(fill="x")
        tk.Label(inner, text=title, font=("Helvetica", 12, "bold"),
                 bg=BG2, fg=ACCENT).pack(anchor="w", pady=(0, 6))
        builder(inner)

    def _build_device_section(self, parent):
        row1 = tk.Frame(parent, bg=BG2)
        row1.pack(fill="x", pady=2)
        tk.Label(row1, text="🎙 入力 (マイク)", bg=BG2, fg=FG,
                 width=16, anchor="w").pack(side="left")
        self.in_combo = ttk.Combobox(row1, state="readonly", width=40)
        self.in_combo.pack(side="left", padx=6)

        row2 = tk.Frame(parent, bg=BG2)
        row2.pack(fill="x", pady=2)
        tk.Label(row2, text="🔊 出力 (スピーカー)", bg=BG2, fg=FG,
                 width=16, anchor="w").pack(side="left")
        self.out_combo = ttk.Combobox(row2, state="readonly", width=40)
        self.out_combo.pack(side="left", padx=6)

        tk.Button(parent, text="🔄 デバイス更新", font=("Helvetica", 10),
                  bg=BG3, fg=FG, relief="flat", padx=8, pady=3,
                  cursor="hand2", command=self._refresh_devices
                  ).pack(anchor="e", pady=(6, 0))

    def _build_preset_section(self, parent):
        row = tk.Frame(parent, bg=BG2)
        row.pack(fill="x")
        self._preset_btns = {}
        for name, cfg in self.PRESETS.items():
            label = f"{cfg['icon']} {name}"
            b = tk.Button(row, text=label, font=("Helvetica", 11),
                          bg=BG3, fg=FG, relief="flat", padx=6, pady=5,
                          cursor="hand2",
                          command=lambda n=name: self._apply_preset(n))
            b.pack(side="left", padx=3)
            self._preset_btns[name] = b

    def _build_fx_section(self, parent):
        # ピッチスライダー
        self._pitch_val = tk.DoubleVar(value=0)
        self._build_slider(parent, "ピッチ (半音)",
                           -12, 12, self._pitch_val,
                           fmt=lambda v: f"{int(v):+d}",
                           on_change=lambda v: setattr(self.engine, "pitch", v))

        # エコー量スライダー
        self._echo_val = tk.DoubleVar(value=30)
        self._build_slider(parent, "エコー量",
                           0, 100, self._echo_val,
                           fmt=lambda v: f"{int(v)} %",
                           on_change=lambda v: setattr(self.engine, "echo_amount", v / 100))

        # スイッチ行
        sw = tk.Frame(parent, bg=BG2)
        sw.pack(fill="x", pady=(8, 2))

        self._robot_var = tk.BooleanVar(value=False)
        self._echo_var  = tk.BooleanVar(value=False)

        def make_toggle(parent, text, var, attr):
            def toggle():
                setattr(self.engine, attr, var.get())
                btn.config(relief="sunken" if var.get() else "flat",
                           bg=ACCENT if var.get() else BG3,
                           fg=BG if var.get() else FG)
            btn = tk.Checkbutton(parent, text=text,
                                 font=("Helvetica", 12),
                                 variable=var, command=toggle,
                                 bg=BG2, fg=FG, selectcolor=BG3,
                                 activebackground=BG2,
                                 relief="flat", padx=10, pady=4,
                                 indicatoron=False, cursor="hand2")
            return btn

        rb = make_toggle(sw, "🤖  ロボット声", self._robot_var, "robot")
        rb.pack(side="left", padx=6)
        eb = make_toggle(sw, "🌊  エコー",     self._echo_var,  "echo")
        eb.pack(side="left", padx=6)
        self._robot_btn = rb
        self._echo_btn  = eb

    def _build_slider(self, parent, label, from_, to_, var, fmt, on_change):
        row = tk.Frame(parent, bg=BG2)
        row.pack(fill="x", pady=3)

        tk.Label(row, text=label, bg=BG2, fg=FG,
                 width=14, anchor="w").pack(side="left")

        val_lbl = tk.Label(row, text=fmt(var.get()), bg=BG2, fg=ACCENT,
                           font=("Helvetica", 12, "bold"), width=6, anchor="e")
        val_lbl.pack(side="right", padx=6)

        def on_slide(v, _lbl=val_lbl, _fmt=fmt, _cb=on_change):
            fv = float(v)
            _lbl.config(text=_fmt(fv))
            _cb(fv)

        sc = ttk.Scale(row, from_=from_, to=to_, variable=var,
                       orient="horizontal", command=on_slide)
        sc.pack(fill="x", expand=True, padx=6)

    # ── デバイス管理 ──────────────────────────
    def _refresh_devices(self):
        devs = sd.query_devices()
        in_names, out_names = [], []
        self._in_ids, self._out_ids = [], []
        for i, d in enumerate(devs):
            if d["max_input_channels"] > 0:
                in_names.append(f"[{i}] {d['name']}")
                self._in_ids.append(i)
            if d["max_output_channels"] > 0:
                out_names.append(f"[{i}] {d['name']}")
                self._out_ids.append(i)
        self.in_combo["values"]  = in_names
        self.out_combo["values"] = out_names
        try:
            di, do = sd.default.device
            if di in self._in_ids:
                self.in_combo.current(self._in_ids.index(di))
            elif in_names:
                self.in_combo.current(0)
            if do in self._out_ids:
                self.out_combo.current(self._out_ids.index(do))
            elif out_names:
                self.out_combo.current(0)
        except Exception:
            if in_names:  self.in_combo.current(0)
            if out_names: self.out_combo.current(0)

    def _get_device_ids(self):
        def parse(s):
            try:   return int(s.split("]")[0].strip("["))
            except: return None
        return parse(self.in_combo.get()), parse(self.out_combo.get())

    # ── ON/OFF ────────────────────────────────
    def _toggle(self):
        if not self.is_active:
            in_id, out_id = self._get_device_ids()
            ok = self.engine.start(in_id, out_id)
            if ok:
                self.is_active = True
                self.toggle_btn.config(text="■  変声を停止",
                                       bg=BTN_STOP, activebackground="#c62828")
                self.status_lbl.config(text="🟢  変声中 — マイクから入力されています",
                                       fg=GREEN)
            else:
                self.status_lbl.config(
                    text="❌  デバイスエラー — デバイスを確認してください", fg=RED)
        else:
            self.engine.stop()
            self.is_active = False
            self.toggle_btn.config(text="▶  変声を開始",
                                   bg=BTN_GO, activebackground="#388e3c")
            self.status_lbl.config(text="⚫  停止中", fg=FG2)

    # ── プリセット ────────────────────────────
    def _apply_preset(self, name):
        cfg = self.PRESETS[name]
        self._pitch_val.set(cfg["pitch"])
        self.engine.pitch = cfg["pitch"]

        self._robot_var.set(cfg["robot"])
        self.engine.robot = cfg["robot"]
        self._robot_btn.config(bg=ACCENT if cfg["robot"] else BG3,
                               fg=BG if cfg["robot"] else FG)

        self._echo_var.set(cfg["echo"])
        self.engine.echo = cfg["echo"]
        self._echo_btn.config(bg=ACCENT if cfg["echo"] else BG3,
                              fg=BG if cfg["echo"] else FG)

        for n, b in self._preset_btns.items():
            b.config(bg="#1565c0" if n == name else BG3,
                     fg=BTN_FG if n == name else FG)

    # ── VUメーター更新 ────────────────────────
    def _update_vu(self):
        level = min(self.engine.vu_rms * 6.0, 1.0)
        w     = int(420 * level)
        color = GREEN if level < 0.4 else (YELLOW if level < 0.7 else RED)
        self._vu_cv.coords(self._vu_bar, 0, 0, w, 18)
        self._vu_cv.itemconfig(self._vu_bar, fill=color)
        self._vu_pct.config(text=f"{int(level*100):3d} %")
        self.root.after(50, self._update_vu)

    def run(self):
        self.root.mainloop()
        self.engine.stop()


if __name__ == "__main__":
    app = VoiceChangerApp()
    app.run()

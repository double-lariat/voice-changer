#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔═══════════════════════════════════════════════════════════╗
║  リアルタイム変声器 v3  —  WORLD変声 + RVC対応            ║
║  IT系ハード科 作品  |  Mac対応版                          ║
╠═══════════════════════════════════════════════════════════╣
║  モード①  FFT変声   : 低レイテンシ、ピッチ/ロボット/エコー ║
║  モード②  WORLD変声 : 声道ごと変換する本格変声             ║
║  モード③  RVC変声   : AIモデルによるニューラル変声          ║
╚═══════════════════════════════════════════════════════════╝
依存パッケージ (requirements.txt 参照):
  必須: sounddevice numpy
  WORLD変声用: pyworld scipy
  RVC変声用:   torch torchaudio transformers (+ .pthモデルファイル)
"""

import sys, os, threading, queue, importlib, importlib.util
from pathlib import Path

# ── venv自動再起動 ─────────────────────────────────────────────────────────────
# このスクリプトと同じフォルダの .venv を検出し、そのPythonで再起動する
_venv_python = Path(__file__).parent / ".venv" / "bin" / "python3"
if _venv_python.exists() and sys.executable != str(_venv_python):
    os.execv(str(_venv_python), [str(_venv_python)] + sys.argv)

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ── 必須ライブラリチェック ──────────────────────────────────────────────────
try:
    import sounddevice as sd
except ImportError:
    print("[エラー] sounddevice が見つかりません: pip3 install sounddevice")
    sys.exit(1)

# ── オプションライブラリの存在確認 ────────────────────────────────────────────
HAS_WORLD = importlib.util.find_spec("pyworld")  is not None
HAS_TORCH = importlib.util.find_spec("torch")    is not None

# ─────────────────────────────────────────────────────────────────────────────
# 定数
# ─────────────────────────────────────────────────────────────────────────────
SAMPLE_RATE  = 44100
BLOCK_FFT    = 2048          # FFTモード用ブロックサイズ (~46ms)
BLOCK_WORLD  = 8192          # WORLDモード用ブロックサイズ (~186ms)
CHANNELS     = 1

# ─────────────────────────────────────────────────────────────────────────────
# カラーテーマ
# ─────────────────────────────────────────────────────────────────────────────
BG, BG2, BG3 = "#1e1e2e", "#2a2a3e", "#313145"
ACCENT       = "#4fc3f7"
ACCENT2      = "#ce93d8"   # RVCモード用紫
ACCENT3      = "#a5d6a7"   # WORLDモード用緑
FG, FG2      = "#e0e0e0", "#a0a0b0"
GREEN, YELLOW, RED = "#4caf50", "#ffee58", "#ef5350"
BTN_GO, BTN_STOP, BTN_FG = "#2e7d32", "#b71c1c", "#ffffff"


# ══════════════════════════════════════════════════════════════════════════════
# ① FFT音声処理エンジン
# ══════════════════════════════════════════════════════════════════════════════
class FFTEngine:
    """FFTベースの高速変声エンジン（低レイテンシ）"""

    def __init__(self):
        self._lock        = threading.Lock()
        self._pitch       = 0.0
        self._robot       = False
        self._echo        = False
        self._echo_amount = 0.30
        self._echo_delay  = int(SAMPLE_RATE * 0.25)
        self._echo_buf    = np.zeros(self._echo_delay, dtype=np.float32)
        self._echo_idx    = 0

    def set(self, **kw):
        with self._lock:
            for k, v in kw.items():
                setattr(self, f"_{k}", v)

    def process(self, audio: np.ndarray) -> np.ndarray:
        with self._lock:
            pitch, robot, echo = self._pitch, self._robot, self._echo

        if abs(pitch) > 0.05:
            audio = self._pitch_shift(audio, pitch)
        if robot:
            audio = self._robot_voice(audio)
        if echo:
            audio = self._echo_effect(audio)
        return audio

    def _pitch_shift(self, audio, semitones):
        factor  = 2.0 ** (semitones / 12.0)
        n       = len(audio)
        fft     = np.fft.rfft(audio, n=n)
        nb      = len(fft)
        src     = (np.arange(nb) / factor).astype(int)
        valid   = (src >= 0) & (src < nb)
        out     = np.zeros(nb, dtype=complex)
        out[valid] = fft[src[valid]]
        return np.fft.irfft(out, n=n).astype(np.float32)

    def _robot_voice(self, audio):
        t = np.arange(len(audio), dtype=np.float32) / SAMPLE_RATE
        c = np.sin(2.0 * np.pi * 80.0 * t)
        return (audio * 0.3 + audio * c * 0.7).astype(np.float32)

    def _echo_effect(self, audio):
        out, amt = audio.copy(), self._echo_amount
        idx, buf, dly = self._echo_idx, self._echo_buf, self._echo_delay
        for i in range(len(audio)):
            d       = buf[idx]
            out[i]  = audio[i] + d * amt
            buf[idx]= out[i]
            idx     = (idx + 1) % dly
        self._echo_idx = idx
        return out.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# ② WORLDボコーダーエンジン
# ══════════════════════════════════════════════════════════════════════════════
class WorldEngine:
    """
    WORLD ボコーダーによる本格的な声道変換エンジン。
    F0（基本周波数）と SP（スペクトル包絡）を分離して加工するため、
    ピッチとフォルマントを独立に操作でき、単なるピッチシフトより
    自然な「別の人の声」に変換できます。
    """

    # 声のプリセット: (pitch_semitones, formant_ratio)
    # formant_ratio > 1.0 → 声道を短く（高め・女性的）
    # formant_ratio < 1.0 → 声道を長く（低め・男性的）
    WORLD_PRESETS = {
        "OFF":        (  0,  1.00),
        "女性化 ↑":   (  4,  1.20),
        "男性化 ↓":   ( -5,  0.85),
        "子供":       (  7,  1.35),
        "アニメ声":   (  6,  1.45),
        "老人":       ( -3,  0.90),
        "ささやき":   (  0,  1.10),
    }

    def __init__(self):
        self._lock         = threading.Lock()
        self._pitch        = 0.0
        self._formant      = 1.0
        self._input_buf    = np.array([], dtype=np.float32)
        self._output_buf   = np.array([], dtype=np.float32)
        self._proc_q       = queue.Queue(maxsize=4)
        self._out_q        = queue.Queue(maxsize=16)
        self._worker       = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def set(self, pitch=None, formant=None):
        with self._lock:
            if pitch   is not None: self._pitch   = float(pitch)
            if formant is not None: self._formant = float(formant)

    def feed(self, audio: np.ndarray):
        """入力バッファに追加し、十分溜まったらワーカーへ投げる"""
        self._input_buf = np.concatenate([self._input_buf, audio])
        while len(self._input_buf) >= BLOCK_WORLD:
            chunk = self._input_buf[:BLOCK_WORLD].copy()
            self._input_buf = self._input_buf[BLOCK_WORLD:]
            try:
                self._proc_q.put_nowait(chunk)
            except queue.Full:
                pass   # 処理が追いつかない場合はドロップ

    def read(self, n: int) -> np.ndarray:
        """出力バッファから n サンプル取り出す（足りない分はゼロ埋め）"""
        while not self._out_q.empty():
            self._output_buf = np.concatenate([self._output_buf,
                                               self._out_q.get_nowait()])
        out = np.zeros(n, dtype=np.float32)
        take = min(n, len(self._output_buf))
        if take > 0:
            out[:take]        = self._output_buf[:take]
            self._output_buf  = self._output_buf[take:]
        return out

    def _worker_loop(self):
        """バックグラウンドでWORLD変換を実行するワーカースレッド"""
        import pyworld as pw
        while True:
            chunk = self._proc_q.get()
            if chunk is None:
                break
            with self._lock:
                pitch, formant = self._pitch, self._formant

            try:
                result = self._convert(chunk, pitch, formant, pw)
            except Exception as e:
                print(f"[WORLD エラー] {e}")
                result = chunk  # エラー時は素通し
            self._out_q.put(result)

    @staticmethod
    def _convert(audio: np.ndarray, pitch_semi: float,
                 formant_ratio: float, pw) -> np.ndarray:
        a64 = np.ascontiguousarray(audio.astype(np.float64))

        # ── WORLD 分析 ──────────────────────────────────────
        f0, t  = pw.harvest(a64, SAMPLE_RATE,
                             f0_floor=50.0, f0_ceil=1100.0)
        sp     = pw.cheaptrick(a64, f0, t, SAMPLE_RATE)
        ap     = pw.d4c(a64, f0, t, SAMPLE_RATE)

        # ── F0 加工（ピッチ変換）────────────────────────────
        if abs(pitch_semi) > 0.05:
            voiced = f0 > 0
            f0[voiced] *= 2.0 ** (pitch_semi / 12.0)

        # ── SP 加工（フォルマント変換）──────────────────────
        if abs(formant_ratio - 1.0) > 0.02:
            n_freq = sp.shape[1]
            src    = (np.arange(n_freq) / formant_ratio).astype(int)
            src    = np.clip(src, 0, n_freq - 1)
            sp     = np.ascontiguousarray(sp[:, src])

        # ── WORLD 合成 ──────────────────────────────────────
        synth = pw.synthesize(f0, np.ascontiguousarray(sp),
                              np.ascontiguousarray(ap), SAMPLE_RATE,
                              frame_period=pw.default_frame_period)
        # 元の長さに合わせてトリム/ゼロ埋め
        n = len(audio)
        if len(synth) >= n:
            out = synth[:n]
        else:
            out = np.pad(synth, (0, n - len(synth)))
        return out.astype(np.float32)

    def flush(self):
        """バッファをクリア"""
        self._input_buf  = np.array([], dtype=np.float32)
        self._output_buf = np.array([], dtype=np.float32)
        while not self._proc_q.empty():
            try: self._proc_q.get_nowait()
            except: pass
        while not self._out_q.empty():
            try: self._out_q.get_nowait()
            except: pass


# ══════════════════════════════════════════════════════════════════════════════
# ③ RVC エンジン（rvc_engine.py に委譲）
# ══════════════════════════════════════════════════════════════════════════════
class RVCProxy:
    """
    RVC (Retrieval-based Voice Conversion) の薄いプロキシクラス。
    rvc_engine.py が存在し PyTorch が入っていれば本物の RVC を使用し、
    そうでなければ WORLD エンジンにフォールバックします。
    """

    def __init__(self):
        self._engine   = None
        self._world    = WorldEngine()   # フォールバック用
        self._model_path = None
        self._ready    = False
        self._status   = "未ロード"

    @property
    def status(self):
        return self._status

    @property
    def ready(self):
        return self._ready

    def load_model(self, path: str) -> bool:
        try:
            from rvc_engine import RVCEngine
            self._engine   = RVCEngine(path)
            self._model_path = path
            self._ready    = True
            self._status   = f"✅ {path.split('/')[-1]}"
            return True
        except ImportError:
            self._status = "❌ rvc_engine.py が見つかりません"
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._status = f"❌ {e}"
        self._ready = False
        return False

    def feed(self, audio, pitch_shift=0):
        if self._ready and self._engine:
            self._engine.feed(audio)
        else:
            self._world.set(pitch=pitch_shift, formant=1.0)
            self._world.feed(audio)

    def read(self, n, pitch_shift=0):
        if self._ready and self._engine:
            return self._engine.read(n, pitch_shift)
        else:
            return self._world.read(n)

    def flush(self):
        if self._engine:
            self._engine.flush()
        self._world.flush()


# ══════════════════════════════════════════════════════════════════════════════
# メイン音声ストリームコントローラー
# ══════════════════════════════════════════════════════════════════════════════
class AudioController:
    MODE_FFT   = "fft"
    MODE_WORLD = "world"
    MODE_RVC   = "rvc"

    def __init__(self):
        self._lock    = threading.Lock()
        self.mode     = self.MODE_FFT
        self.fft      = FFTEngine()
        self.world    = WorldEngine()
        self.rvc      = RVCProxy()
        self._vu      = 0.0
        self.stream   = None
        self.running  = False
        # RVCモード用ピッチシフト量
        self._rvc_pitch = 0.0

    @property
    def vu_rms(self):
        return self._vu

    def set_mode(self, mode: str):
        with self._lock:
            self.mode = mode
            # モード切替時にWORLDバッファをフラッシュ
            if mode == self.MODE_WORLD:
                self.world.flush()
            elif mode == self.MODE_RVC:
                self.rvc.flush()

    def _callback(self, indata, outdata, frames, time_info, status):
        audio = indata[:, 0].copy().astype(np.float32)
        self._vu = float(np.sqrt(np.mean(audio ** 2)))

        with self._lock:
            mode = self.mode

        if mode == self.MODE_FFT:
            out = self.fft.process(audio)

        elif mode == self.MODE_WORLD:
            self.world.feed(audio)
            out = self.world.read(frames)

        elif mode == self.MODE_RVC:
            self.rvc.feed(audio, pitch_shift=self._rvc_pitch)
            out = self.rvc.read(frames, pitch_shift=self._rvc_pitch)

        else:
            out = audio

        # クリッピング防止
        peak = np.max(np.abs(out))
        if peak > 0.95:
            out *= 0.95 / peak

        outdata[:] = out.reshape(-1, 1)

    def start(self, in_device=None, out_device=None) -> bool:
        # モードに応じてブロックサイズを選択
        bs = BLOCK_WORLD if self.mode == self.MODE_WORLD else BLOCK_FFT
        try:
            self.stream = sd.Stream(
                device=(in_device, out_device),
                samplerate=SAMPLE_RATE,
                blocksize=bs,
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


# ══════════════════════════════════════════════════════════════════════════════
# GUI
# ══════════════════════════════════════════════════════════════════════════════
class VoiceChangerApp:

    FFT_PRESETS = {
        "OFF":        {"pitch":  0, "robot": False, "echo": False, "icon": "🔇"},
        "女性↑":      {"pitch":  5, "robot": False, "echo": False, "icon": "👩"},
        "男性↓":      {"pitch": -5, "robot": False, "echo": False, "icon": "👨"},
        "子供":       {"pitch":  8, "robot": False, "echo": False, "icon": "🧒"},
        "ロボット":   {"pitch":  0, "robot": True,  "echo": False, "icon": "🤖"},
        "サイボーグ": {"pitch": -3, "robot": True,  "echo": True,  "icon": "⚡"},
        "宇宙人":     {"pitch":  7, "robot": True,  "echo": True,  "icon": "👽"},
    }

    def __init__(self):
        self.ctrl      = AudioController()
        self.is_active = False

        self.root = tk.Tk()
        self.root.title("🎤 リアルタイム変声器 v3")
        self.root.geometry("640x760")
        self.root.resizable(False, False)
        self.root.configure(bg=BG)

        self._style()
        self._build()
        self._refresh_devices()
        self._update_vu()

    # ── ttk スタイル ──────────────────────────────────────────────────────────
    def _style(self):
        s = ttk.Style(self.root)
        s.theme_use("clam")
        s.configure(".",
                     background=BG, foreground=FG,
                     fieldbackground=BG2, troughcolor=BG3,
                     font=("Helvetica", 12))
        s.configure("TFrame",   background=BG)
        s.configure("TLabel",   background=BG,  foreground=FG)
        s.configure("TCombobox",fieldbackground=BG3, background=BG3,
                     foreground=FG, arrowcolor=FG, borderwidth=0)
        s.map("TCombobox",
              fieldbackground=[("readonly", BG3)],
              foreground=[("readonly", FG)])
        s.configure("TScale",   background=BG2, troughcolor=BG3,
                     sliderlength=18, sliderrelief="flat")
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab",
                     background=BG3, foreground=FG2,
                     padding=(14, 6), font=("Helvetica", 12, "bold"))
        s.map("TNotebook.Tab",
              background=[("selected", BG2)],
              foreground=[("selected", FG)])

    # ── UIビルド ──────────────────────────────────────────────────────────────
    def _build(self):
        # ヘッダー
        hdr = tk.Frame(self.root, bg="#12122a", pady=12)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🎤  リアルタイム変声器 v3",
                 font=("Helvetica", 22, "bold"),
                 bg="#12122a", fg=ACCENT).pack()
        tk.Label(hdr,
                 text="FFT変声  ｜  WORLD声道変換  ｜  RVC AIニューラル変声",
                 font=("Helvetica", 10), bg="#12122a", fg=FG2).pack(pady=(2, 0))

        # デバイス選択
        self._card("デバイス設定", self._build_device)

        # ON/OFF ボタン
        bf = tk.Frame(self.root, bg=BG)
        bf.pack(pady=8)
        self.toggle_btn = tk.Button(
            bf, text="▶  変声を開始",
            font=("Helvetica", 15, "bold"),
            bg=BTN_GO, fg=BTN_FG, activebackground="#388e3c",
            relief="flat", padx=30, pady=10, cursor="hand2",
            command=self._toggle)
        self.toggle_btn.pack()

        # VUメーター
        vu_f = tk.Frame(self.root, bg=BG2, padx=14, pady=8)
        vu_f.pack(fill="x", padx=16, pady=(0, 4))
        vr = tk.Frame(vu_f, bg=BG2)
        vr.pack(fill="x")
        tk.Label(vr, text="入力レベル", bg=BG2, fg=FG2,
                 font=("Helvetica", 11), width=9, anchor="w").pack(side="left")
        self._vu_cv = tk.Canvas(vr, width=430, height=18,
                                bg="#111122", highlightthickness=1,
                                highlightbackground="#444")
        self._vu_cv.pack(side="left", padx=6)
        self._vu_bar = self._vu_cv.create_rectangle(0, 0, 0, 18,
                                                     fill=GREEN, outline="")
        self._vu_pct = tk.Label(vr, text="  0 %", bg=BG2, fg=FG2,
                                font=("Helvetica", 11), width=5)
        self._vu_pct.pack(side="left")

        # ── モードタブ ─────────────────────────────────────────────────────
        outer = tk.Frame(self.root, bg=BG, padx=16, pady=4)
        outer.pack(fill="x")
        self.nb = ttk.Notebook(outer)
        self.nb.pack(fill="x")

        tab_fft   = tk.Frame(self.nb, bg=BG2, padx=10, pady=10)
        tab_world = tk.Frame(self.nb, bg=BG2, padx=10, pady=10)
        tab_rvc   = tk.Frame(self.nb, bg=BG2, padx=10, pady=10)

        self.nb.add(tab_fft,   text="⚡ FFTモード")
        self.nb.add(tab_world, text="🌿 WORLD変声" + ("" if HAS_WORLD else " ⚠"))
        self.nb.add(tab_rvc,   text="🤖 RVC変声"   + ("" if HAS_TORCH else " ⚠"))

        self.nb.bind("<<NotebookTabChanged>>", self._on_tab_change)

        self._build_fft_tab(tab_fft)
        self._build_world_tab(tab_world)
        self._build_rvc_tab(tab_rvc)

        # ステータス
        self.status_lbl = tk.Label(
            self.root, text="⚫  停止中",
            font=("Helvetica", 12), bg=BG, fg=FG2)
        self.status_lbl.pack(pady=6)
        tk.Label(self.root,
                 text="WORLD変声: pyworld が必要  ／  RVC変声: torch + .pthモデルが必要",
                 font=("Helvetica", 9), bg=BG, fg="#546e7a").pack()

    # ── デバイス選択 ──────────────────────────────────────────────────────────
    def _build_device(self, p):
        for label, attr in [("🎙 入力 (マイク)", "in_combo"),
                             ("🔊 出力 (スピーカー)", "out_combo")]:
            row = tk.Frame(p, bg=BG2)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=label, bg=BG2, fg=FG,
                     width=18, anchor="w").pack(side="left")
            cb = ttk.Combobox(row, state="readonly", width=38)
            cb.pack(side="left", padx=4)
            setattr(self, attr, cb)
        tk.Button(p, text="🔄 更新", font=("Helvetica", 10),
                  bg=BG3, fg=FG, relief="flat", padx=6, pady=2,
                  cursor="hand2", command=self._refresh_devices
                  ).pack(anchor="e", pady=(4, 0))

    # ── FFT タブ ──────────────────────────────────────────────────────────────
    def _build_fft_tab(self, p):
        tk.Label(p, text="🎭  プリセット", font=("Helvetica", 12, "bold"),
                 bg=BG2, fg=ACCENT).pack(anchor="w", pady=(0, 6))
        row = tk.Frame(p, bg=BG2)
        row.pack(fill="x")
        self._fft_preset_btns = {}
        for name, cfg in self.FFT_PRESETS.items():
            b = tk.Button(row, text=f"{cfg['icon']} {name}",
                          font=("Helvetica", 11),
                          bg=BG3, fg=FG, relief="flat", padx=5, pady=5,
                          cursor="hand2",
                          command=lambda n=name: self._apply_fft_preset(n))
            b.pack(side="left", padx=2)
            self._fft_preset_btns[name] = b

        sep = tk.Frame(p, bg=BG3, height=1)
        sep.pack(fill="x", pady=8)
        tk.Label(p, text="🎛  詳細調整", font=("Helvetica", 12, "bold"),
                 bg=BG2, fg=ACCENT).pack(anchor="w", pady=(0, 4))

        self._fft_pitch = tk.DoubleVar(value=0)
        self._slider(p, "ピッチ (半音)", -12, 12, self._fft_pitch,
                     fmt=lambda v: f"{int(v):+d}",
                     cb=lambda v: self.ctrl.fft.set(pitch=v))

        self._fft_echo_amt = tk.DoubleVar(value=30)
        self._slider(p, "エコー量", 0, 100, self._fft_echo_amt,
                     fmt=lambda v: f"{int(v)} %",
                     cb=lambda v: self.ctrl.fft.set(echo_amount=v / 100))

        sw = tk.Frame(p, bg=BG2)
        sw.pack(fill="x", pady=(6, 0))
        self._fft_robot_var = tk.BooleanVar(value=False)
        self._fft_echo_var  = tk.BooleanVar(value=False)
        self._robot_btn = self._toggle_btn_widget(
            sw, "🤖 ロボット声", self._fft_robot_var,
            lambda: self.ctrl.fft.set(robot=self._fft_robot_var.get()))
        self._robot_btn.pack(side="left", padx=6)
        self._echo_btn = self._toggle_btn_widget(
            sw, "🌊 エコー", self._fft_echo_var,
            lambda: self.ctrl.fft.set(echo=self._fft_echo_var.get()))
        self._echo_btn.pack(side="left", padx=6)

    # ── WORLD タブ ────────────────────────────────────────────────────────────
    def _build_world_tab(self, p):
        if not HAS_WORLD:
            tk.Label(p,
                     text="⚠  pyworld が未インストールです\n\n"
                          "ターミナルで以下を実行してください:\n\n"
                          "  pip3 install pyworld scipy",
                     font=("Helvetica", 13), bg=BG2, fg=YELLOW,
                     justify="left").pack(pady=20, padx=10, anchor="w")
            return

        tk.Label(p,
                 text="🌿  WORLD ボコーダー変声  —  F0 + スペクトル包絡を分離して変換",
                 font=("Helvetica", 11), bg=BG2, fg=ACCENT3).pack(anchor="w", pady=(0, 8))

        # プリセット
        tk.Label(p, text="声のプリセット", font=("Helvetica", 12, "bold"),
                 bg=BG2, fg=FG).pack(anchor="w", pady=(0, 4))
        row = tk.Frame(p, bg=BG2)
        row.pack(fill="x")
        self._world_preset_btns = {}
        for name, (ps, fr) in WorldEngine.WORLD_PRESETS.items():
            b = tk.Button(row, text=name, font=("Helvetica", 11),
                          bg=BG3, fg=FG, relief="flat", padx=7, pady=5,
                          cursor="hand2",
                          command=lambda n=name: self._apply_world_preset(n))
            b.pack(side="left", padx=2)
            self._world_preset_btns[name] = b

        sep = tk.Frame(p, bg=BG3, height=1)
        sep.pack(fill="x", pady=8)
        tk.Label(p, text="詳細調整", font=("Helvetica", 12, "bold"),
                 bg=BG2, fg=FG).pack(anchor="w", pady=(0, 4))

        self._world_pitch   = tk.DoubleVar(value=0)
        self._world_formant = tk.DoubleVar(value=100)
        self._slider(p, "ピッチ (半音)", -12, 12, self._world_pitch,
                     fmt=lambda v: f"{int(v):+d}",
                     cb=lambda v: self.ctrl.world.set(pitch=v))
        self._slider(p, "フォルマント (%)", 70, 150, self._world_formant,
                     fmt=lambda v: f"{int(v)} %",
                     cb=lambda v: self.ctrl.world.set(formant=v / 100))

        tk.Label(p,
                 text="※ WORLDモードはレイテンシ約 200ms。声道の形状自体を変換するため\n"
                      "  ピッチシフトだけより自然な「別人の声」になります。",
                 font=("Helvetica", 10), bg=BG2, fg=FG2, justify="left"
                 ).pack(anchor="w", pady=(8, 0))

    # ── RVC タブ ──────────────────────────────────────────────────────────────
    def _build_rvc_tab(self, p):
        tk.Label(p, text="🤖  RVC (Retrieval-based Voice Conversion)",
                 font=("Helvetica", 12, "bold"), bg=BG2, fg=ACCENT2).pack(anchor="w", pady=(0, 6))

        if not HAS_TORCH:
            tk.Label(p,
                     text="⚠  PyTorch が未インストールです\n\n"
                          "ターミナルで以下を実行してください:\n\n"
                          "  pip3 install torch torchaudio transformers",
                     font=("Helvetica", 13), bg=BG2, fg=YELLOW,
                     justify="left").pack(pady=4, padx=4, anchor="w")

        # モデルロード
        model_row = tk.Frame(p, bg=BG2)
        model_row.pack(fill="x", pady=4)
        tk.Label(model_row, text=".pthモデル:", bg=BG2, fg=FG,
                 width=12, anchor="w").pack(side="left")
        self._rvc_model_lbl = tk.Label(
            model_row, text="未ロード", bg=BG3, fg=FG2,
            font=("Helvetica", 10), width=32, anchor="w", padx=4)
        self._rvc_model_lbl.pack(side="left", padx=4)
        tk.Button(model_row, text="📂 開く",
                  bg=BG3, fg=FG, relief="flat", padx=8, pady=3,
                  cursor="hand2", font=("Helvetica", 11),
                  command=self._load_rvc_model).pack(side="left", padx=4)

        # RVC ピッチ
        self._rvc_pitch = tk.DoubleVar(value=0)
        self._slider(p, "ピッチ補正 (半音)", -12, 12, self._rvc_pitch,
                     fmt=lambda v: f"{int(v):+d}",
                     cb=lambda v: setattr(self.ctrl, "_rvc_pitch", v))

        # ステータス
        self._rvc_status_lbl = tk.Label(
            p, text=self.ctrl.rvc.status,
            font=("Helvetica", 11), bg=BG2, fg=FG2)
        self._rvc_status_lbl.pack(anchor="w", pady=4)

        # ガイド
        guide = (
            "【RVC モデルの入手方法】\n"
            "  1. Hugging Face で 'RVC model' と検索\n"
            "     → https://huggingface.co/models?search=rvc\n"
            "  2. ダウンロードした .pth ファイルを「📂 開く」で指定\n"
            "  3. rvc_engine.py が自動的に推論を処理します\n\n"
            "【rvc_engine.py の追加方法】\n"
            "  付属の rvc_engine.py を voice_changer/ フォルダに置くだけ\n"
            "  PyTorch が入っていれば自動検出されます"
        )
        tk.Label(p, text=guide, font=("Helvetica", 10),
                 bg=BG2, fg=FG2, justify="left").pack(anchor="w", pady=(8, 0))

    # ── ヘルパー: カードフレーム ──────────────────────────────────────────────
    def _card(self, title, builder):
        outer = tk.Frame(self.root, bg=BG, padx=16, pady=3)
        outer.pack(fill="x")
        inner = tk.Frame(outer, bg=BG2, padx=12, pady=8)
        inner.pack(fill="x")
        tk.Label(inner, text=title, font=("Helvetica", 12, "bold"),
                 bg=BG2, fg=ACCENT).pack(anchor="w", pady=(0, 4))
        builder(inner)

    # ── ヘルパー: スライダー ──────────────────────────────────────────────────
    def _slider(self, parent, label, from_, to_, var, fmt, cb):
        row = tk.Frame(parent, bg=BG2)
        row.pack(fill="x", pady=3)
        tk.Label(row, text=label, bg=BG2, fg=FG,
                 width=16, anchor="w").pack(side="left")
        val_lbl = tk.Label(row, text=fmt(var.get()), bg=BG2, fg=ACCENT,
                           font=("Helvetica", 12, "bold"), width=6, anchor="e")
        val_lbl.pack(side="right", padx=6)
        def on_slide(v, _l=val_lbl, _f=fmt, _c=cb):
            fv = float(v)
            _l.config(text=_f(fv))
            _c(fv)
        sc = ttk.Scale(row, from_=from_, to=to_, variable=var,
                       orient="horizontal", command=on_slide)
        sc.pack(fill="x", expand=True, padx=6)

    # ── ヘルパー: トグルボタン ────────────────────────────────────────────────
    def _toggle_btn_widget(self, parent, text, var, cmd):
        def toggle(_var=var, _cmd=cmd, _btn_ref=[None]):
            _cmd()
            b = _btn_ref[0]
            if b:
                b.config(bg=ACCENT if _var.get() else BG3,
                         fg=BG    if _var.get() else FG)
        btn = tk.Checkbutton(parent, text=text,
                             font=("Helvetica", 12),
                             variable=var, command=toggle,
                             bg=BG2, fg=FG, selectcolor=BG3,
                             activebackground=BG2,
                             relief="flat", padx=10, pady=4,
                             indicatoron=False, cursor="hand2")
        # 循環参照を避けるため toggle の _btn_ref に後から代入
        btn._toggle_ref = [btn]
        btn.config(command=lambda _v=var, _c=cmd, _b=btn: (
            _c(),
            _b.config(bg=ACCENT if _v.get() else BG3,
                      fg=BG    if _v.get() else FG)
        ))
        return btn

    # ── デバイス管理 ──────────────────────────────────────────────────────────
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
            elif in_names:  self.in_combo.current(0)
            if do in self._out_ids:
                self.out_combo.current(self._out_ids.index(do))
            elif out_names: self.out_combo.current(0)
        except Exception:
            if in_names:  self.in_combo.current(0)
            if out_names: self.out_combo.current(0)

    def _get_device_ids(self):
        def parse(s):
            try:   return int(s.split("]")[0].strip("["))
            except: return None
        return parse(self.in_combo.get()), parse(self.out_combo.get())

    # ── ON/OFF ────────────────────────────────────────────────────────────────
    def _toggle(self):
        if not self.is_active:
            in_id, out_id = self._get_device_ids()
            ok = self.ctrl.start(in_id, out_id)
            if ok:
                self.is_active = True
                self.toggle_btn.config(text="■  変声を停止",
                                       bg=BTN_STOP, activebackground="#c62828")
                mode_str = {"fft": "FFTモード", "world": "WORLDモード",
                            "rvc": "RVCモード"}.get(self.ctrl.mode, "")
                self.status_lbl.config(
                    text=f"🟢  変声中 [{mode_str}] — マイクから入力されています",
                    fg=GREEN)
            else:
                self.status_lbl.config(
                    text="❌  デバイスエラー — デバイスを確認してください", fg=RED)
        else:
            self.ctrl.stop()
            self.is_active = False
            self.toggle_btn.config(text="▶  変声を開始",
                                   bg=BTN_GO, activebackground="#388e3c")
            self.status_lbl.config(text="⚫  停止中", fg=FG2)

    # ── タブ切替 ──────────────────────────────────────────────────────────────
    def _on_tab_change(self, _event=None):
        idx = self.nb.index("current")
        modes = [AudioController.MODE_FFT,
                 AudioController.MODE_WORLD,
                 AudioController.MODE_RVC]
        self.ctrl.set_mode(modes[idx])
        if self.is_active:
            mode_str = ["FFTモード", "WORLDモード", "RVCモード"][idx]
            self.status_lbl.config(
                text=f"🟢  変声中 [{mode_str}] — マイクから入力されています",
                fg=GREEN)

    # ── FFT プリセット ────────────────────────────────────────────────────────
    def _apply_fft_preset(self, name):
        cfg = self.FFT_PRESETS[name]
        self._fft_pitch.set(cfg["pitch"])
        self.ctrl.fft.set(pitch=cfg["pitch"])
        self._fft_robot_var.set(cfg["robot"])
        self.ctrl.fft.set(robot=cfg["robot"])
        self._robot_btn.config(bg=ACCENT if cfg["robot"] else BG3,
                               fg=BG if cfg["robot"] else FG)
        self._fft_echo_var.set(cfg["echo"])
        self.ctrl.fft.set(echo=cfg["echo"])
        self._echo_btn.config(bg=ACCENT if cfg["echo"] else BG3,
                              fg=BG if cfg["echo"] else FG)
        for n, b in self._fft_preset_btns.items():
            b.config(bg="#1565c0" if n == name else BG3,
                     fg=BTN_FG if n == name else FG)

    # ── WORLD プリセット ──────────────────────────────────────────────────────
    def _apply_world_preset(self, name):
        if not HAS_WORLD:
            return
        pitch, formant = WorldEngine.WORLD_PRESETS[name]
        self._world_pitch.set(pitch)
        self._world_formant.set(int(formant * 100))
        self.ctrl.world.set(pitch=pitch, formant=formant)
        for n, b in self._world_preset_btns.items():
            b.config(bg="#1b5e20" if n == name else BG3,
                     fg=BTN_FG if n == name else FG)

    # ── RVC モデルロード ──────────────────────────────────────────────────────
    def _load_rvc_model(self):
        path = filedialog.askopenfilename(
            title="RVC モデルファイルを選択",
            filetypes=[("RVC モデル", "*.pth"), ("全ファイル", "*.*")])
        if not path:
            return
        ok = self.ctrl.rvc.load_model(path)
        status = self.ctrl.rvc.status
        self._rvc_model_lbl.config(text=path.split("/")[-1],
                                   fg=GREEN if ok else RED)
        self._rvc_status_lbl.config(text=status,
                                    fg=GREEN if ok else RED)

    # ── VUメーター ────────────────────────────────────────────────────────────
    def _update_vu(self):
        level = min(self.ctrl.vu_rms * 6.0, 1.0)
        w     = int(430 * level)
        color = GREEN if level < 0.4 else (YELLOW if level < 0.7 else RED)
        self._vu_cv.coords(self._vu_bar, 0, 0, w, 18)
        self._vu_cv.itemconfig(self._vu_bar, fill=color)
        self._vu_pct.config(text=f"{int(level * 100):3d} %")
        self.root.after(50, self._update_vu)

    def run(self):
        self.root.mainloop()
        self.ctrl.stop()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = VoiceChangerApp()
    app.run()

# ============================================================
# voice_mask.py — Mac専用 リアルタイムボイスチェンジャー (GUI版)
# 使い方: python3 voice_mask.py
# ============================================================

import tkinter as tk
from tkinter import ttk
import sounddevice as sd
import numpy as np
import librosa
from collections import deque
import threading
import queue

# ============================================================
# デバイス設定
# ============================================================
INPUT_DEVICE  = None    # None=Mac既定。USBマイクの番号に変える場合は数字を入れる
OUTPUT_DEVICE = None
SAMPLE_RATE   = 44100
BLOCK_SIZE    = 2048

# ============================================================
# スレッド共有パラメータ
# ============================================================
_lock = threading.Lock()
_params = {
    'pitch':      -6,
    'echo_on':    True,
    'echo_delay': 0.25,
    'echo_decay': 0.45,
    'reverb_on':  True,
}

# ============================================================
# コールバック ↔ 処理スレッド間のキュー
# ============================================================
_in_q  = queue.Queue(maxsize=8)   # コールバック → 処理スレッド
_out_q = queue.Queue(maxsize=8)   # 処理スレッド → コールバック

_silence = np.zeros(BLOCK_SIZE, dtype=np.float32)

# ============================================================
# エフェクト
# ============================================================
_echo_buf           = deque([0.0] * int(SAMPLE_RATE * _params['echo_delay']),
                             maxlen=int(SAMPLE_RATE * _params['echo_delay']))
_echo_delay_applied = _params['echo_delay']


def _rebuild_echo_buf(new_delay: float):
    global _echo_buf, _echo_delay_applied
    size = max(1, int(SAMPLE_RATE * new_delay))
    _echo_buf = deque([0.0] * size, maxlen=size)
    _echo_delay_applied = new_delay


def apply_echo(audio: np.ndarray, decay: float) -> np.ndarray:
    out = audio.copy()
    buf = np.array(_echo_buf)
    n   = min(len(audio), len(buf))
    out[:n] += buf[:n] * decay
    for s in audio:
        _echo_buf.append(float(s))
    return np.clip(out, -1.0, 1.0)


def apply_reverb(audio: np.ndarray) -> np.ndarray:
    rev = np.zeros_like(audio)
    for delay, gain in [(1200, 0.30), (2100, 0.20), (3400, 0.10)]:
        delayed = np.concatenate([np.zeros(delay), audio])[:len(audio)]
        rev    += delayed * gain
    return np.clip(audio + rev, -1.0, 1.0)


# ============================================================
# 処理スレッド（pyrubberband はここで呼ぶ）
# ============================================================
def _process_loop():
    global _echo_delay_applied
    while True:
        audio = _in_q.get()
        if audio is None:   # 終了シグナル
            break

        with _lock:
            p = dict(_params)

        if p['echo_delay'] != _echo_delay_applied:
            _rebuild_echo_buf(p['echo_delay'])

        # 1. ピッチ変換（librosa は純 Python なので RT スレッド外で安全に実行）
        if p['pitch'] != 0:
            audio = librosa.effects.pitch_shift(audio, sr=SAMPLE_RATE, n_steps=p['pitch'])

        # 2. エコー
        if p['echo_on']:
            audio = apply_echo(audio, p['echo_decay'])

        # 3. リバーブ
        if p['reverb_on']:
            audio = apply_reverb(audio)

        # 長さが変わった場合に BLOCK_SIZE に合わせる
        if len(audio) > BLOCK_SIZE:
            audio = audio[:BLOCK_SIZE]
        elif len(audio) < BLOCK_SIZE:
            audio = np.pad(audio, (0, BLOCK_SIZE - len(audio)))

        try:
            _out_q.put_nowait(audio.astype(np.float32))
        except queue.Full:
            pass  # 出力が追いつかない場合は捨てる


# ============================================================
# オーディオコールバック（キューの受け渡しのみ・重い処理なし）
# ============================================================
def callback(indata, outdata, frames, time, status):
    if status:
        print(f"[warn] {status}")

    # 入力をキューへ（いっぱいなら捨てる）
    try:
        _in_q.put_nowait(indata[:, 0].copy().astype(np.float32))
    except queue.Full:
        pass

    # 処理済み音声を出力（なければ無音）
    try:
        processed = _out_q.get_nowait()
    except queue.Empty:
        processed = _silence

    outdata[:, 0] = processed[:frames]


# ============================================================
# GUI
# ============================================================
BG  = "#1e1e2e"
SEC = "#313244"
FG  = "#cdd6f4"
ACC = "#cba6f7"
GRN = "#a6e3a1"
RED = "#f38ba8"


def _section(parent: tk.Widget, title: str) -> tk.Frame:
    outer = tk.Frame(parent, bg=SEC, bd=0)
    outer.pack(fill="x", padx=14, pady=(8, 0))
    tk.Label(outer, text=title, bg=SEC, fg=ACC,
             font=("Helvetica", 11, "bold")).pack(anchor="w", padx=12, pady=(8, 2))
    inner = tk.Frame(outer, bg=SEC)
    inner.pack(fill="x", padx=6, pady=(0, 10))
    inner.columnconfigure(1, weight=1)
    return inner


def _lbl(parent, text, **kw):
    return tk.Label(parent, text=text, bg=SEC, fg=FG, font=("Helvetica", 10), **kw)


class VoiceMaskApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("VoiceMask")
        self.resizable(False, False)
        self.configure(bg=BG)
        self._stream = None

        # 処理スレッドを先に起動
        self._worker = threading.Thread(target=_process_loop, daemon=True)
        self._worker.start()

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._start_stream()

    def _build_ui(self):
        # ヘッダー
        hdr = tk.Frame(self, bg=BG)
        hdr.pack(fill="x", padx=14, pady=(14, 4))
        tk.Label(hdr, text="🎙  VoiceMask", bg=BG, fg=ACC,
                 font=("Helvetica", 16, "bold")).pack(side="left")
        self._status = tk.Label(hdr, text="● 起動中…", bg=BG, fg=FG,
                                 font=("Helvetica", 10))
        self._status.pack(side="right")

        dev_text = f"入力: #{INPUT_DEVICE}  /  出力: #{OUTPUT_DEVICE}  |  {SAMPLE_RATE} Hz"
        tk.Label(self, text=dev_text, bg=BG, fg="#585b70",
                 font=("Helvetica", 9)).pack(anchor="w", padx=14, pady=(0, 6))

        # ピッチ
        f = _section(self, "ピッチ（半音）")
        self._pitch = tk.DoubleVar(value=_params['pitch'])
        _lbl(f, "低 ◀").grid(row=0, column=0, padx=(6, 0))
        _lbl(f, "▶ 高").grid(row=0, column=3, padx=(0, 6))
        self._pitch_lbl = tk.Label(f, text=f"{int(self._pitch.get()):+d}",
                                    bg=SEC, fg=ACC, font=("Helvetica", 11, "bold"), width=4)
        self._pitch_lbl.grid(row=0, column=2, padx=(4, 8))

        def on_pitch(v):
            val = round(float(v))
            self._pitch_lbl.config(text=f"{val:+d}")
            with _lock: _params['pitch'] = val

        ttk.Scale(f, from_=-12, to=12, variable=self._pitch,
                  orient="horizontal", command=on_pitch).grid(
                  row=0, column=1, sticky="ew", padx=6, pady=4)

        # エコー
        f = _section(self, "エコー")
        self._echo_on    = tk.BooleanVar(value=_params['echo_on'])
        self._echo_delay = tk.DoubleVar(value=_params['echo_delay'])
        self._echo_decay = tk.DoubleVar(value=_params['echo_decay'])

        tk.Checkbutton(f, text="ON / OFF", variable=self._echo_on,
                       command=lambda: _params.update({'echo_on': self._echo_on.get()}),
                       bg=SEC, fg=FG, selectcolor="#45475a",
                       activebackground=SEC, font=("Helvetica", 10)).grid(
                       row=0, column=0, columnspan=4, sticky="w", padx=6, pady=(0, 4))

        _lbl(f, "遅延 (秒)").grid(row=1, column=0, sticky="w", padx=(10, 0), pady=2)
        self._delay_lbl = tk.Label(f, text=f"{self._echo_delay.get():.2f}",
                                    bg=SEC, fg=FG, font=("Helvetica", 10), width=5)
        self._delay_lbl.grid(row=1, column=2, padx=(4, 8))

        def on_delay(v):
            val = round(float(v), 2)
            self._delay_lbl.config(text=f"{val:.2f}")
            with _lock: _params['echo_delay'] = val

        ttk.Scale(f, from_=0.05, to=0.8, variable=self._echo_delay,
                  orient="horizontal", command=on_delay).grid(
                  row=1, column=1, sticky="ew", padx=6, pady=2)

        _lbl(f, "減衰").grid(row=2, column=0, sticky="w", padx=(10, 0), pady=2)
        self._decay_lbl = tk.Label(f, text=f"{self._echo_decay.get():.2f}",
                                    bg=SEC, fg=FG, font=("Helvetica", 10), width=5)
        self._decay_lbl.grid(row=2, column=2, padx=(4, 8))

        def on_decay(v):
            val = round(float(v), 2)
            self._decay_lbl.config(text=f"{val:.2f}")
            with _lock: _params['echo_decay'] = val

        ttk.Scale(f, from_=0.0, to=0.95, variable=self._echo_decay,
                  orient="horizontal", command=on_decay).grid(
                  row=2, column=1, sticky="ew", padx=6, pady=2)

        # リバーブ
        f = _section(self, "リバーブ")
        self._reverb_on = tk.BooleanVar(value=_params['reverb_on'])
        tk.Checkbutton(f, text="ON / OFF", variable=self._reverb_on,
                       command=lambda: _params.update({'reverb_on': self._reverb_on.get()}),
                       bg=SEC, fg=FG, selectcolor="#45475a",
                       activebackground=SEC, font=("Helvetica", 10)).grid(
                       row=0, column=0, columnspan=4, sticky="w", padx=6, pady=4)

        tk.Frame(self, bg=BG, height=14).pack()

    def _start_stream(self):
        try:
            self._stream = sd.Stream(
                samplerate=SAMPLE_RATE,
                blocksize=BLOCK_SIZE,
                dtype='float32',
                channels=1,
                device=(INPUT_DEVICE, OUTPUT_DEVICE),
                callback=callback,
            )
            self._stream.start()
            self._status.config(text="● 動作中", fg=GRN)
        except Exception as e:
            self._status.config(text=f"❌ {e}", fg=RED)
            print(f"[error] {e}")

    def _on_close(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
        _in_q.put(None)   # 処理スレッドを終了
        self.destroy()


if __name__ == "__main__":
    app = VoiceMaskApp()
    app.mainloop()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════╗
║  rvc_engine.py  —  RVC (Retrieval-based Voice Conversion) エンジン ║
║  voice_changer.py と同じフォルダに置いて使用します              ║
╠══════════════════════════════════════════════════════════════════╣
║  必要な準備:                                                      ║
║    1. pip3 install torch torchaudio transformers faiss-cpu        ║
║    2. .pth モデルファイルを用意 (Hugging Face 等からダウンロード)  ║
║       検索: https://huggingface.co/models?search=rvc              ║
╚══════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations
import sys, os, queue, threading, urllib.request, zipfile
from pathlib import Path
import numpy as np

# ── PyTorch 必須チェック ───────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    raise ImportError(
        "PyTorch が見つかりません。\n"
        "  pip3 install torch torchaudio  を実行してください。"
    )

try:
    import torchaudio
    import torchaudio.transforms as T
except ImportError:
    raise ImportError(
        "torchaudio が見つかりません。\n"
        "  pip3 install torchaudio  を実行してください。"
    )

# ── 定数 ──────────────────────────────────────────────────────────────────────
SAMPLE_RATE    = 44100
HUBERT_SR      = 16000     # HuBERT の動作サンプリングレート
HOP_SIZE       = 160       # F0 ホップサイズ (at 16kHz → 10ms)
WIN_SIZE       = 1024
N_FFT          = 2048

# HuBERT-soft GitHub Releases から直接ダウンロード (torch.hub.load が内部で使用)
HUBERT_URL  = (
    "https://github.com/bshall/hubert-soft/releases/download/v0.1/hubert-soft-0321.pt"
)
HUBERT_PATH = Path(__file__).parent / "hubert-soft-0321.pt"


# ══════════════════════════════════════════════════════════════════════════════
# HuBERT-soft フィーチャーエクストラクター
# ══════════════════════════════════════════════════════════════════════════════
class HubertFeatureExtractor:
    """
    bshall/hubert-soft  を使ってソフトコンテンツ特徴量を抽出します。
    RVC の入力特徴として使用します。
    初回呼び出し時に ~90MB のモデルを自動ダウンロードします。
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return
        print("[HuBERT] モデルを読み込み中 (初回はダウンロードが発生します)...")
        from transformers import HubertModel, Wav2Vec2FeatureExtractor
        self._processor = Wav2Vec2FeatureExtractor.from_pretrained(
            "facebook/hubert-base-ls960")
        self._model = HubertModel.from_pretrained(
            "facebook/hubert-base-ls960").eval().to(self.device)
        print("[HuBERT] 準備完了")

    @torch.inference_mode()
    def extract(self, audio_16k: np.ndarray) -> torch.Tensor:
        """
        Parameters
        ----------
        audio_16k : ndarray, shape (N,), float32  — 16kHz リサンプル済み音声
        Returns
        -------
        features : Tensor, shape (1, T, 768)
        """
        self._ensure_model()
        inputs = self._processor(
            audio_16k, sampling_rate=HUBERT_SR, return_tensors="pt")
        input_values = inputs.input_values.to(self.device)
        outputs = self._model(input_values)
        return outputs.last_hidden_state   # (1, T, 768)


# ══════════════════════════════════════════════════════════════════════════════
# F0 エクストラクター (HARVEST アルゴリズム)
# ══════════════════════════════════════════════════════════════════════════════
class F0Extractor:
    """pyworld の HARVEST アルゴリズムで基本周波数を抽出します。"""

    def __init__(self):
        try:
            import pyworld as pw
            self._pw = pw
        except ImportError:
            self._pw = None

    def extract(self, audio: np.ndarray, sr: int,
                pitch_shift: float = 0.0) -> np.ndarray:
        """
        Parameters
        ----------
        audio       : ndarray float32 (任意サンプルレート)
        sr          : サンプルレート
        pitch_shift : ピッチシフト量 (半音)
        Returns
        -------
        f0 : ndarray float64, フレームごとの基本周波数 (Hz)
        """
        if self._pw is None:
            # pyworld なし: ゼロ埋め (無声音扱い)
            n_frames = 1 + len(audio) // HOP_SIZE
            return np.zeros(n_frames, dtype=np.float64)

        pw = self._pw
        a64 = audio.astype(np.float64)
        f0, _ = pw.harvest(a64, sr, f0_floor=50.0, f0_ceil=1100.0,
                           frame_period=1000 * HOP_SIZE / sr)

        if abs(pitch_shift) > 0.01:
            voiced = f0 > 0
            f0[voiced] *= 2.0 ** (pitch_shift / 12.0)

        return f0


# ══════════════════════════════════════════════════════════════════════════════
# RVC デコーダー
# ══════════════════════════════════════════════════════════════════════════════
class RVCDecoder(nn.Module):
    """
    RVC モデル (.pth) のラッパーです。
    公式 RVC リポジトリで学習したモデルを読み込み推論します。
    対応バージョン: RVC v1 / v2 (自動判別)
    """

    def __init__(self, checkpoint: dict, device: str = "cpu"):
        super().__init__()
        self.device  = device
        self.version = checkpoint.get("version", "v1")
        self.sr      = checkpoint.get("config", [SAMPLE_RATE])[-1]

        # ── state dict からモデルを復元 ──────────────────────────────────────
        # RVC のチェックポイントは {"weight": state_dict, ...} の形式が多い
        state = checkpoint.get("weight") or checkpoint.get("model") or checkpoint
        if isinstance(state, dict) and all(isinstance(v, torch.Tensor)
                                           for v in state.values()):
            # 簡易的にパラメータを保持（推論は net_g に相当する部分のみ）
            self._state = {k: v.to(device) for k, v in state.items()}
        else:
            raise ValueError("未対応のチェックポイント形式です。"
                             "RVC の .pth ファイルを指定してください。")

        # モデルアーキテクチャを動的に構築
        self._net = self._build_net(checkpoint, state)

    def _build_net(self, ckpt: dict, state: dict):
        """
        チェックポイントの構成情報からモデルを再構築します。
        公式 RVC の SynthesizerTrnMs256NSFsid / SynthesizerTrnMs768NSFsid
        に対応します。
        """
        try:
            from rvc_arch import SynthesizerTrnMs256NSFsid, SynthesizerTrnMs768NSFsid
            config = ckpt.get("config", [])
            
            if self.version == "v2":
                net = SynthesizerTrnMs768NSFsid(*config, is_half=False)
            else:
                net = SynthesizerTrnMs256NSFsid(*config, is_half=False)
                
            net.load_state_dict(state, strict=False)
            return net.eval().to(self.device)
        except ImportError as e:
            print(f"[RVCアーキテクチャエラー] {e}")
            # rvc_arch.py が存在しない場合は軽量モードで動作
            return None

    @torch.inference_mode()
    def forward(self, features: torch.Tensor, f0: torch.Tensor,
                f0_coarse: torch.Tensor) -> torch.Tensor:
        """
        features   : (1, T, emb_ch)  — HuBERT 特徴量
        f0         : (1, T)           — 基本周波数 (連続値)
        f0_coarse  : (1, T)           — 量子化 F0 (インデックス)
        Returns
        -------
        audio : (1, 1, N) — 変換後の音声
        """
        if self._net is None:
            raise RuntimeError(
                "rvc_arch.py が見つかりません。\n"
                "RVC 公式リポジトリの infer/lib/infer_pack/models.py を\n"
                "rvc_arch.py という名前で voice_changer/ フォルダに置いてください。"
            )
        
        # 特徴量の長さを計算
        lengths = torch.LongTensor([features.size(1)]).to(self.device)
        sid = torch.LongTensor([0]).to(self.device)
        
        # nsff0(f0) の配列の次元を (batch, time) から (batch, time, 1) に変換
        f0 = f0.unsqueeze(-1)
        
        # 推論用メソッド(infer)を呼び出す
        # phone: features, phone_lengths: lengths, pitch: f0_coarse, nsff0: f0_adjusted, sid: 0
        return self._net.infer(features, lengths, f0_coarse, f0, sid)[0]


# ══════════════════════════════════════════════════════════════════════════════
# 統合 RVC エンジン (voice_changer.py から呼ばれるインターフェース)
# ══════════════════════════════════════════════════════════════════════════════
class RVCEngine:
    """
    voice_changer.py の RVCProxy から呼ばれる実装クラスです。

    使い方:
        engine = RVCEngine("your_model.pth")
        engine.feed(audio_chunk)          # 入力を渡す
        out = engine.read(n_samples, 0)   # 変換済み音声を取得
    """

    def __init__(self, model_path: str):
        self.device = (
            "mps" if torch.backends.mps.is_available()   # Apple Silicon 優先
            else "cpu"
        )
        print(f"[RVC] デバイス: {self.device}")

        # モデル読み込み
        print(f"[RVC] モデルを読み込み中: {model_path}")
        ckpt = torch.load(model_path, map_location=self.device)
        self._decoder  = RVCDecoder(ckpt, device=self.device)
        self._sr_model = self._decoder.sr

        # HuBERT フィーチャーエクストラクター
        self._hubert   = HubertFeatureExtractor(device=self.device)

        # F0 エクストラクター
        self._f0       = F0Extractor()

        # リサンプラー (入力 44100Hz → 16000Hz for HuBERT)
        self._resamp_in  = T.Resample(SAMPLE_RATE, HUBERT_SR).to(self.device)
        # リサンプラー (モデル出力 → 44100Hz)
        self._resamp_out = T.Resample(self._sr_model, SAMPLE_RATE).to(self.device)

        # バッファ
        self._in_buf  = np.array([], dtype=np.float32)
        self._out_buf = np.array([], dtype=np.float32)
        self._proc_q  = queue.Queue(maxsize=4)
        self._out_q   = queue.Queue(maxsize=16)
        self._chunk   = 8192   # 処理単位 (~186ms @ 44100)

        # ワーカースレッド起動
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()
        print("[RVC] 準備完了")

    # ── feed / read (voice_changer.py のインターフェース) ────────────────────
    def feed(self, audio: np.ndarray):
        self._in_buf = np.concatenate([self._in_buf, audio])
        while len(self._in_buf) >= self._chunk:
            chunk        = self._in_buf[:self._chunk].copy()
            self._in_buf = self._in_buf[self._chunk:]
            try:
                self._proc_q.put_nowait(chunk)
            except queue.Full:
                pass

    def read(self, n: int, pitch_shift: float = 0.0) -> np.ndarray:
        while not self._out_q.empty():
            self._out_buf = np.concatenate([self._out_buf,
                                            self._out_q.get_nowait()])
        out  = np.zeros(n, dtype=np.float32)
        take = min(n, len(self._out_buf))
        if take > 0:
            out[:take]    = self._out_buf[:take]
            self._out_buf = self._out_buf[take:]
        return out

    def flush(self):
        self._in_buf  = np.array([], dtype=np.float32)
        self._out_buf = np.array([], dtype=np.float32)
        while not self._proc_q.empty():
            try: self._proc_q.get_nowait()
            except: pass
        while not self._out_q.empty():
            try: self._out_q.get_nowait()
            except: pass

    # ── ワーカーループ ────────────────────────────────────────────────────────
    def _worker_loop(self):
        while True:
            chunk = self._proc_q.get()
            if chunk is None:
                break
            try:
                out = self._infer(chunk)
            except Exception as e:
                print(f"[RVC 推論エラー] {e}")
                out = chunk
            self._out_q.put(out)

    # ── 推論パイプライン ──────────────────────────────────────────────────────
    def _infer(self, audio: np.ndarray) -> np.ndarray:
        """
        RVC 推論パイプライン:
          1. 44100Hz → 16000Hz リサンプル
          2. HuBERT でコンテンツ特徴量を抽出
          3. HARVEST で F0 を抽出
          4. RVC デコーダーで音声を生成
          5. 出力を 44100Hz にリサンプル
        """
        # ── ⓪ ノイズゲート (無音時の異音ループ・負荷処理の防止) ───────────
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 0.003:  # 音量が一定以下の場合は推論をスキップして無音を出力
            return np.zeros_like(audio)

        # ── ① リサンプル (44100 → 16000) ──────────────────────────────────
        t_in = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        t_16k = self._resamp_in(t_in).squeeze(0).cpu().numpy()

        # ── ② HuBERT 特徴量抽出 ──────────────────────────────────────────
        features = self._hubert.extract(t_16k)   # (1, T, 256)

        # ── ③ F0 抽出 ────────────────────────────────────────────────────
        f0_arr = self._f0.extract(t_16k, HUBERT_SR, pitch_shift=0.0)

        # F0 をモデルのフレーム数に合わせる
        T_feat = features.shape[1]
        if len(f0_arr) < T_feat:
            f0_arr = np.pad(f0_arr, (0, T_feat - len(f0_arr)))
        else:
            f0_arr = f0_arr[:T_feat]

        f0_t = torch.from_numpy(f0_arr).unsqueeze(0).float().to(self.device)

        # 量子化 F0 (256 ビン, 50〜1100 Hz を対数スケール)
        f0_coarse = self._quantize_f0(f0_t)

        # ── ④ RVC デコーダー ─────────────────────────────────────────────
        out_t = self._decoder(features, f0_t, f0_coarse)   # (1, 1, N)
        out_np = out_t.squeeze().cpu().numpy().astype(np.float32)

        # ── ⑤ リサンプル (モデル出力 → 44100) ───────────────────────────
        if self._sr_model != SAMPLE_RATE:
            t_out = torch.from_numpy(out_np).unsqueeze(0).to(self.device)
            out_np = self._resamp_out(t_out).squeeze(0).cpu().numpy()

        # 元のサンプル数に揃える
        n = len(audio)
        if len(out_np) >= n:
            return out_np[:n]
        return np.pad(out_np, (0, n - len(out_np)))

    @staticmethod
    def _quantize_f0(f0: torch.Tensor, n_bins: int = 256) -> torch.Tensor:
        """F0 を 256 ビンに量子化 (RVC の入力形式)"""
        f0_min, f0_max = 50.0, 1100.0
        f0_mel = 1127.0 * torch.log(1.0 + f0 / 700.0)
        f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
        f0_mel = (f0_mel - f0_mel_min) * (n_bins - 2) / (f0_mel_max - f0_mel_min) + 1
        f0_coarse = torch.round(f0_mel).long()
        f0_coarse = torch.clamp(f0_coarse, 1, n_bins)
        f0_coarse[f0 <= 0] = 0   # 無声フレーム
        return f0_coarse


# ──────────────────────────────────────────────────────────────────────────────
# 動作テスト (単体実行時)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("RVC エンジン動作確認")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  MPS 利用可能: {torch.backends.mps.is_available()}")

    # F0 エクストラクターテスト
    f0_ext = F0Extractor()
    dummy  = np.sin(2 * np.pi * 440 * np.arange(8192) / 44100).astype(np.float32)
    f0     = f0_ext.extract(dummy, 44100)
    print(f"  F0 抽出テスト: shape={f0.shape}, 非ゼロ={np.sum(f0>0)}")

    print("\nモデルファイル (.pth) を指定して RVCEngine を初期化してください:")
    print("  engine = RVCEngine('your_model.pth')")

#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════════
#  リアルタイム変声器 v3 — セットアップ & 起動スクリプト (Mac用)
#  仮想環境 (venv) を使って安全にインストールします
# ══════════════════════════════════════════════════════════════════════════════
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║   🎤 リアルタイム変声器 v3  セットアップ             ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# ── Python3 確認 ──────────────────────────────────────────────────────────────
if ! command -v python3 &> /dev/null; then
    echo "❌  Python3 が見つかりません。"
    echo "    https://www.python.org からインストールしてください。"
    exit 1
fi
echo "✅  $(python3 --version)"

# ── PortAudio (sounddevice の依存) ────────────────────────────────────────────
if command -v brew &> /dev/null; then
    if ! brew list portaudio &> /dev/null 2>&1; then
        echo "🍺  PortAudio をインストール中..."
        brew install portaudio
    else
        echo "✅  PortAudio: 検出済み"
    fi
else
    echo "⚠️  Homebrew 未インストール。sounddevice が動作しない場合は"
    echo "   https://brew.sh → brew install portaudio を実行してください。"
fi

# ── 仮想環境を作成（初回のみ）────────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo ""
    echo "🔧 仮想環境を作成中: $VENV_DIR"
    python3 -m venv "$VENV_DIR"
    echo "✅  仮想環境を作成しました"
else
    echo "✅  仮想環境: 既存のものを使用"
fi

# ── 仮想環境を有効化 ──────────────────────────────────────────────────────────
source "$VENV_DIR/bin/activate"
echo "✅  仮想環境を有効化: $VENV_DIR"

# ── pip を最新化 ──────────────────────────────────────────────────────────────
pip install --upgrade pip --quiet

echo ""
echo "📦 依存ライブラリをインストール中..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 必須パッケージ
pip install sounddevice numpy --quiet
echo "✅  sounddevice, numpy"

# WORLD変声用パッケージ
echo ""
echo "🌿 WORLD変声モード用パッケージをインストール中..."
if pip install pyworld scipy --quiet 2>/dev/null; then
    echo "✅  pyworld, scipy"
else
    echo "⚠️  pyworld のインストールに失敗 (FFTモードは使用可能)"
fi

echo ""
echo "🚀  変声器を起動します..."
echo ""

cd "$SCRIPT_DIR"
"$VENV_DIR/bin/python3" voice_changer.py

#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════════
#  リアルタイム変声器 — セットアップ & 起動スクリプト (Mac用)
# ══════════════════════════════════════════════════════════════════════════════
set -e

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   🎤 リアルタイム変声器  セットアップ            ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# Python3 確認
if ! command -v python3 &> /dev/null; then
    echo "❌  Python3 が見つかりません。"
    echo "    https://www.python.org からインストールしてください。"
    exit 1
fi
echo "✅  $(python3 --version)"

echo ""
echo "📦 依存ライブラリをインストール中..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# PortAudio (sounddevice の依存)
if command -v brew &> /dev/null; then
    if ! brew list portaudio &> /dev/null 2>&1; then
        echo "🍺  PortAudio をインストール中..."
        brew install portaudio
    else
        echo "✅  PortAudio: 検出済み"
    fi
else
    echo "⚠️  Homebrew が未インストールです。sounddevice が動作しない場合は"
    echo "    https://brew.sh → brew install portaudio を実行してください。"
fi

# pip インストール（--break-system-packages は Python 3.11+ の環境用フォールバック付き）
pip3 install sounddevice numpy scipy --quiet --break-system-packages 2>/dev/null \
  || pip3 install sounddevice numpy scipy --quiet

echo "✅  ライブラリのインストール完了"
echo ""
echo "🚀  変声器を起動します..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
python3 voice_changer.py

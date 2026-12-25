#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$APP_DIR"

if ! command -v uv >/dev/null 2>&1; then
    echo "→ Устанавливаю менеджер пакетов uv…"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

EXTRA=cpu
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    EXTRA=cuda
    echo "→ Найдена видеокарта NVIDIA: будет установлена версия с CUDA"
fi

echo "→ Устанавливаю Python и библиотеки (это может занять несколько минут)…"
for attempt in 1 2 3; do
    uv sync --frozen --no-dev --extra "$EXTRA" && break
    if [[ $attempt == 3 ]]; then
        echo "! Не удалось установить библиотеки. Проверьте подключение к интернету и запустите скрипт ещё раз."
        exit 1
    fi
    echo "→ Сбой загрузки, повторяю…"
    sleep 5
done

BIN_DIR="$HOME/.local/bin"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICONS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps"
mkdir -p "$BIN_DIR" "$APPS_DIR" "$ICONS_DIR"

cat > "$BIN_DIR/voicenotes" <<EOF
#!/usr/bin/env bash
exec "$APP_DIR/.venv/bin/python" -m voicenotes "\$@"
EOF
chmod +x "$BIN_DIR/voicenotes"
cp "$APP_DIR/voicenotes/ui/icon.svg" "$ICONS_DIR/voicenotes.svg"

cat > "$APPS_DIR/voicenotes.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=VoiceNotes
Comment=Стенограммы, субтитры и конспекты аудиозаписей
Exec=$BIN_DIR/voicenotes %F
Icon=voicenotes
Terminal=false
Categories=AudioVideo;Audio;Office;
MimeType=audio/mpeg;audio/x-wav;audio/wav;audio/mp4;audio/x-m4a;audio/ogg;audio/flac;
StartupWMClass=voicenotes
EOF
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" || true

if command -v ldconfig >/dev/null 2>&1 && ! ldconfig -p | grep -q libxcb-cursor; then
    echo "! Для запуска под X11 может понадобиться библиотека libxcb-cursor0:"
    echo "  sudo apt install libxcb-cursor0   # Debian/Ubuntu"
fi

if [[ "${1:-}" == "--with-models" ]]; then
    echo "→ Скачиваю модели (~5 ГБ)…"
    "$APP_DIR/.venv/bin/python" -m voicenotes.hub
fi

echo
echo "Готово. VoiceNotes есть в меню приложений, также его можно запустить командой: voicenotes"
echo "При первом запуске приложение предложит скачать модели (~5 ГБ), затем работает без интернета."

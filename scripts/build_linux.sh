#!/usr/bin/env bash
# Build dist/Modeler-<version>-<arch>.AppImage on Linux (x86_64 or aarch64).
#
#   scripts/build_linux.sh            # current version
#   scripts/build_linux.sh 0.2.0      # bump, then build
#
# Needs: uv, curl, and (for the native window) the Qt runtime libs that PyQt6 wheels expect
# (on Ubuntu: libglib2.0-0 libfontconfig1 libdbus-1-3 libegl1 libxkbcommon-x11-0 libxcb-cursor0 libnss3 libxcomposite1 libxdamage1 libxrandr2 libxtst6).
# Without a GUI backend the app falls back to opening in the default browser.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

if [ "${1:-}" != "" ]; then
  sed -i -E "s/^__version__ = \".*\"/__version__ = \"$1\"/" modeler/__init__.py
fi
VERSION="$(sed -nE 's/^__version__ = "(.*)"/\1/p' modeler/__init__.py)"
ARCH="$(uname -m)"
UPDATE_DIR="${MODELER_UPDATE_DIR:-$ROOT/dist}"
echo "▶ Building Modeler $VERSION ($ARCH) · updates folder: $UPDATE_DIR"
printf '{"update_dir": "%s", "built": "%s", "version": "%s"}\n' "$UPDATE_DIR" "$(date -u +%FT%TZ)" "$VERSION" > modeler/_build_info.json

BUILD="$ROOT/build/linux"
rm -rf "$BUILD"
PYTHONPATH="$ROOT" uv run --with "pyinstaller>=6.6" --with "pywebview[qt]>=5.0" pyinstaller \
  --noconfirm --clean --windowed \
  --name modeler \
  --add-data "$ROOT/modeler/static:modeler/static" \
  --add-data "$ROOT/modeler/_build_info.json:modeler" \
  --paths "$ROOT" --collect-submodules modeler --hidden-import modeler.cli \
  --collect-submodules uvicorn --collect-submodules pypdf \
  --collect-all webview \
  --collect-submodules qtpy \
  --collect-submodules keyring --hidden-import keyring.backends.SecretService \
  --collect-submodules secretstorage --collect-submodules jeepney \
  --distpath "$BUILD/dist" --workpath "$BUILD/work" --specpath "$BUILD" \
  "$ROOT/packaging/launcher.py"
rm -f modeler/_build_info.json

echo "▶ Assembling AppDir"
APPDIR="$BUILD/Modeler.AppDir"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/icons/hicolor/512x512/apps"
cp -a "$BUILD/dist/modeler/." "$APPDIR/usr/bin/"
cp packaging/icon.png "$APPDIR/modeler.png"
cp packaging/icon.png "$APPDIR/usr/share/icons/hicolor/512x512/apps/modeler.png"
cat > "$APPDIR/modeler.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Modeler
Comment=Download, analyse, quantize, distill and deploy AI models
Exec=modeler
Icon=modeler
Categories=Development;Science;
Terminal=false
EOF
cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/bin/modeler" "$@"
EOF
chmod +x "$APPDIR/AppRun"

TOOL="$BUILD/appimagetool"
curl -fsSL -o "$TOOL" "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$ARCH.AppImage"
chmod +x "$TOOL"
mkdir -p "$ROOT/dist"
OUT="$ROOT/dist/Modeler-$VERSION-$ARCH.AppImage"
ARCH="$ARCH" "$TOOL" --appimage-extract-and-run "$APPDIR" "$OUT"
echo "✔ $OUT"
echo "  Run: chmod +x \"$OUT\" && \"$OUT\""

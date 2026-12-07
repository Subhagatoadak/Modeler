#!/usr/bin/env bash
# Build Modeler.app and dist/Modeler-<version>-<arch>.dmg on macOS.
#
#   scripts/build_macos.sh              # build with the version in modeler/__init__.py
#   scripts/build_macos.sh 0.2.0        # bump the version first, then build
#
# The built app checks $MODELER_UPDATE_DIR (default: this repo's dist/) for newer DMGs,
# so "bump → build" is all it takes to ship an update to yourself.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

if [ "${1:-}" != "" ]; then
  sed -i '' -E "s/^__version__ = \".*\"/__version__ = \"$1\"/" modeler/__init__.py
fi
VERSION="$(sed -nE 's/^__version__ = "(.*)"/\1/p' modeler/__init__.py)"
ARCH="$(uname -m)"
UPDATE_DIR="${MODELER_UPDATE_DIR:-$ROOT/dist}"
echo "▶ Building Modeler $VERSION ($ARCH) · updates folder: $UPDATE_DIR"

printf '{"update_dir": "%s", "built": "%s", "version": "%s"}\n' "$UPDATE_DIR" "$(date -u +%FT%TZ)" "$VERSION" > modeler/_build_info.json

BUILD="$ROOT/build/macos"
rm -rf "$BUILD" "$ROOT/dist/Modeler.app"
PYTHONPATH="$ROOT" uv run --with "pyinstaller>=6.6" pyinstaller \
  --noconfirm --clean --windowed \
  --name Modeler \
  --icon "$ROOT/packaging/Modeler.icns" \
  --osx-bundle-identifier dev.modeler.app \
  --add-data "$ROOT/modeler/static:modeler/static" \
  --add-data "$ROOT/modeler/_build_info.json:modeler" \
  --paths "$ROOT" --collect-submodules modeler --hidden-import modeler.cli \
  --collect-submodules uvicorn \
  --collect-all webview \
  --hidden-import objc --hidden-import Foundation --hidden-import AppKit --hidden-import WebKit \
  --distpath "$BUILD/dist" --workpath "$BUILD/work" --specpath "$BUILD" \
  "$ROOT/packaging/launcher.py"

APP="$BUILD/dist/Modeler.app"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $VERSION" "$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion $VERSION" "$APP/Contents/Info.plist" 2>/dev/null || \
  /usr/libexec/PlistBuddy -c "Add :CFBundleVersion string $VERSION" "$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Add :NSHighResolutionCapable bool true" "$APP/Contents/Info.plist" 2>/dev/null || true
/usr/libexec/PlistBuddy -c "Add :LSMinimumSystemVersion string 11.0" "$APP/Contents/Info.plist" 2>/dev/null || true

# Ad-hoc signature so Gatekeeper treats the bundle consistently (use a Developer ID to distribute to others).
codesign --force --deep --sign - "$APP" >/dev/null 2>&1 || echo "  (codesign skipped)"

echo "▶ Creating DMG"
mkdir -p "$ROOT/dist"
STAGE="$BUILD/dmg"
rm -rf "$STAGE" && mkdir -p "$STAGE"
ditto "$APP" "$STAGE/Modeler.app"
ln -s /Applications "$STAGE/Applications"
DMG="$ROOT/dist/Modeler-$VERSION-$ARCH.dmg"
rm -f "$DMG"
hdiutil create -volname "Modeler $VERSION" -srcfolder "$STAGE" -ov -format UDZO -fs HFS+ "$DMG" >/dev/null
rm -f modeler/_build_info.json

echo "✔ $DMG ($(du -h "$DMG" | cut -f1))"
echo "  Install: open the DMG and drag Modeler to Applications."
echo "  Update:  run this script again with a higher version - the running app offers the update."

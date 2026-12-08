#!/usr/bin/env bash
# Build Modeler.app and dist/Modeler-<version>-<arch>.dmg on macOS.
#
#   scripts/build_macos.sh              # build with the version in modeler/__init__.py
#   scripts/build_macos.sh 0.2.0        # bump the version first, then build
#
# The DMG is written to dist/ and copied to $MODELER_UPDATE_DIR (default: ~/Modeler-updates), the folder
# the built app checks for newer versions - so "bump → build" is all it takes to ship an update to yourself.
# (Not inside ~/Documents, ~/Desktop or ~/Downloads: macOS blocks apps from reading those without permission.)
#
# Signing for other Macs (optional - without it the app is ad-hoc signed and Gatekeeper warns):
#   MODELER_SIGN_IDENTITY="Developer ID Application: Your Name (TEAMID)"   sign with hardened runtime
# Notarization (needs a signing identity), either:
#   MODELER_NOTARY_PROFILE=modeler      a profile saved with: xcrun notarytool store-credentials modeler
#   or APPLE_ID + APPLE_TEAM_ID + APPLE_APP_PASSWORD (an app-specific password from appleid.apple.com)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

if [ "${1:-}" != "" ]; then
  sed -i '' -E "s/^__version__ = \".*\"/__version__ = \"$1\"/" modeler/__init__.py
fi
VERSION="$(sed -nE 's/^__version__ = "(.*)"/\1/p' modeler/__init__.py)"
ARCH="$(uname -m)"
UPDATE_DIR="${MODELER_UPDATE_DIR:-~/Modeler-updates}"  # literal ~: the app expands it on the user's machine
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
  --collect-submodules uvicorn --collect-submodules pypdf \
  --collect-submodules keyring --hidden-import keyring.backends.macOS \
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
# Without these, macOS silently denies access to protected folders instead of asking
for key in NSDocumentsFolderUsageDescription NSDesktopFolderUsageDescription NSDownloadsFolderUsageDescription; do
  /usr/libexec/PlistBuddy -c "Add :$key string Modeler reads and writes models, downloads and updates in folders you choose." \
    "$APP/Contents/Info.plist" 2>/dev/null || true
done
/usr/libexec/PlistBuddy -c "Add :NSRemovableVolumesUsageDescription string Modeler can store models on external drives you choose." \
  "$APP/Contents/Info.plist" 2>/dev/null || true

IDENTITY="${MODELER_SIGN_IDENTITY:-}"
ENTITLEMENTS="$ROOT/packaging/entitlements.plist"
if [ -n "$IDENTITY" ]; then
  echo "▶ Signing with $IDENTITY (hardened runtime)"
  # inside-out: every native library and executable first, then the bundle
  find "$APP/Contents" -type f \( -name "*.so" -o -name "*.dylib" -o -perm -u+x \) -print0 |
    while IFS= read -r -d '' f; do
      if file "$f" | grep -q "Mach-O"; then
        codesign --force --timestamp --options runtime --entitlements "$ENTITLEMENTS" --sign "$IDENTITY" "$f"
      fi
    done
  codesign --force --timestamp --options runtime --entitlements "$ENTITLEMENTS" --sign "$IDENTITY" "$APP"
  codesign --verify --strict --deep "$APP"
else
  # Ad-hoc signature so Gatekeeper treats the bundle consistently on this Mac.
  codesign --force --deep --sign - "$APP" >/dev/null 2>&1 || echo "  (codesign skipped)"
fi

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

if [ -n "$IDENTITY" ]; then
  codesign --force --timestamp --sign "$IDENTITY" "$DMG"
  NOTARY=()
  if [ -n "${MODELER_NOTARY_PROFILE:-}" ]; then
    NOTARY=(--keychain-profile "$MODELER_NOTARY_PROFILE")
  elif [ -n "${APPLE_ID:-}" ] && [ -n "${APPLE_TEAM_ID:-}" ] && [ -n "${APPLE_APP_PASSWORD:-}" ]; then
    NOTARY=(--apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" --password "$APPLE_APP_PASSWORD")
  fi
  if [ ${#NOTARY[@]} -gt 0 ]; then
    echo "▶ Notarizing (usually 2-10 minutes)"
    xcrun notarytool submit "$DMG" "${NOTARY[@]}" --wait
    xcrun stapler staple "$DMG"
    spctl --assess --type open --context context:primary-signature -v "$DMG" || true
  else
    echo "  (signed but not notarized - set MODELER_NOTARY_PROFILE or APPLE_ID/APPLE_TEAM_ID/APPLE_APP_PASSWORD)"
  fi
fi

LOCAL_UPDATES="${UPDATE_DIR/#\~/$HOME}"
mkdir -p "$LOCAL_UPDATES"
if [ "$(cd "$ROOT/dist" && pwd)" != "$(cd "$LOCAL_UPDATES" && pwd)" ]; then
  cp -f "$DMG" "$LOCAL_UPDATES/"
  echo "  Copied to the updates folder: $LOCAL_UPDATES"
fi
echo "✔ $DMG ($(du -h "$DMG" | cut -f1))"
echo "  Install: open the DMG and drag Modeler to Applications."
echo "  Update:  run this script again with a higher version - the running app offers the update."

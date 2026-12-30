#!/bin/zsh
# Builds "Alethes Projector.app" into build/. A bundle, because macOS lets only those ask for the cameras.
set -e
cd "$(dirname "$0")"
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
rm -f "build/Alethes Projector.app/Contents/MacOS/AlethesProjector"
LOG=$(swift build -c release --product AlethesProjector 2>&1) || { print -r -- "$LOG" | grep -E "error" | sort -u | head -20; exit 1; }
A="build/Alethes Projector.app/Contents"
mkdir -p "$A/MacOS" "$A/Resources"
cp ../../examiner/projector/calibrate.py icon/Alethes.icns "$A/Resources/"
print -l "$PWD/../../examiner/projector/.venv/bin/python" "$PWD/../../examiner/.venv-scene/bin/python" > "$A/Resources/pythons.txt"
cp .build/release/AlethesProjector "$A/MacOS/"
cat > "$A/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>dev.boreal.rig</string><key>CFBundleName</key><string>Alethes Projector</string>
<key>CFBundleExecutable</key><string>AlethesProjector</string><key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleIconFile</key><string>Alethes</string>
<key>CFBundleShortVersionString</key><string>2.0</string><key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>14.0</string><key>NSHighResolutionCapable</key><true/>
<key>NSCameraUsageDescription</key><string>The two cameras beside the projector record.</string>
<key>NSLocalNetworkUsageDescription</key><string>Hashes go to notaries on your network.</string>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsArbitraryLoads</key><true/></dict>
</dict></plist>
PLIST
# with the same signature every time, macOS remembers that the cameras were allowed
ID=${SIGN:-$(security find-identity -v -p codesigning | awk '/[0-9A-F]{40}/ {print $2; exit}')}
codesign --force -s "${ID:--}" "build/Alethes Projector.app" 2>/dev/null || codesign --force -s - "build/Alethes Projector.app"
# a build that cannot record made-up frames for a few seconds without crashing is not one to open
"$A/MacOS/AlethesProjector" --check-recording 5 || { mv "$A/MacOS/AlethesProjector" "$A/MacOS/AlethesProjector.broken"; echo "error: the check failed, so this build cannot be opened"; exit 1; }
echo "build/Alethes Projector.app"

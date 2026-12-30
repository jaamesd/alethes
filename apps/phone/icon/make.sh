#!/bin/zsh
# make.sh: icon.svg (F1 from draw.py with its corners rounded by round.py, radius 28) into every icon the app, the viewer and the rig use
cd "${0:A:h}"; set -e
rsvg-convert -w 1024 -h 1024 icon.svg -o icon-1024.png
python3 - <<'PY'
from PIL import Image
im=Image.open("icon-1024.png").convert("RGB"); im.save("icon-1024.png")
im.save("../AlethesApp/Assets.xcassets/AppIcon.appiconset/AppIcon.png")
im.resize((192,192),Image.LANCZOS).save("../../../examiner/viewer/icon.png")
PY

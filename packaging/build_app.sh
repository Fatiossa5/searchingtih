#!/usr/bin/env bash
# Builds the Linux desktop app: dist/Searchingtih/Searchingtih (one folder, no console) and
# dist/Searchingtih-v<version>-linux-<arch>.tar.gz.
# Usage (from anywhere): bash packaging/build_app.sh
# Uses the project .venv; creates it with the GUI dependencies when it does not exist yet.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="$root/.venv/bin/python"

if [ ! -x "$python" ]; then
    python3 -m venv "$root/.venv"
    "$python" -m pip install --quiet --upgrade pip
    "$python" -m pip install --quiet -e "$root[gui]"
fi

"$python" -m pip install --quiet "pyinstaller>=6.16"
"$python" -m PyInstaller --noconfirm --clean \
    --distpath "$root/dist" \
    --workpath "$root/build" \
    "$root/packaging/searchingtih.spec"

app="$root/dist/Searchingtih"
install -m 644 "$root/searchingtih/gui/assets/icon.png" "$app/searchingtih.png"   # used by install.sh
install -m 755 "$root/packaging/linux/install.sh" "$app/install.sh"
# Licenses travel with the bundled libraries (LGPL-3.0 for Qt/PySide6 requires the LGPL and GPL texts).
install -d "$app/licenses"
install -m 644 "$root/LICENSE" "$root/THIRD_PARTY_NOTICES.md" "$root"/packaging/licenses/*.txt "$app/licenses/"

version="$("$python" -c 'import searchingtih; print(searchingtih.__version__)')"
archive="$root/dist/Searchingtih-v$version-linux-$(uname -m).tar.gz"
tar -C "$root/dist" -czf "$archive" Searchingtih

echo "Built: $app/Searchingtih"
echo "Archive: $archive"

#!/bin/sh
# Adds Searchingtih to the application menu of the current user (no root needed).
# Run it from the extracted Searchingtih folder:
#   ./install.sh            add a menu entry that starts the Searchingtih binary next to this script
#   ./install.sh --remove   remove the menu entry and icon again
# Moving the folder later breaks the entry; run ./install.sh again from the new place.
set -eu

here="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
data="${XDG_DATA_HOME:-}"
case "$data" in
    /*) ;;
    *) data="$HOME/.local/share" ;;   # the XDG spec says to ignore relative values
esac
desktop="$data/applications/searchingtih.desktop"
icon="$data/icons/hicolor/256x256/apps/searchingtih.png"

refresh() {
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q "$data/applications" || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q -t "$data/icons/hicolor" || true
    fi
}

if [ "${1:-}" = "--remove" ]; then
    rm -f "$desktop" "$icon"
    refresh
    echo "Removed: $desktop"
    exit 0
fi

if [ ! -x "$here/Searchingtih" ]; then
    echo "Searchingtih: run this script from the extracted Searchingtih folder." >&2
    exit 1
fi

# Desktop entries cannot reliably quote these characters in Exec; refuse instead of writing a broken entry.
case "$here" in
    *'"'* | *'`'* | *'$'* | *'\'* | *[[:cntrl:]]*)
        echo "Searchingtih: move this folder to a path without \" \` \$ \\ or control characters (line breaks, tabs), then run ./install.sh again." >&2
        exit 1 ;;
esac
exec_path="$(printf '%s' "$here/Searchingtih" | sed 's/%/%%/g')"   # % is a field code in Exec

mkdir -p "$(dirname "$desktop")" "$(dirname "$icon")"
rm -f "$desktop" "$icon"   # never write through a link that may already sit at these paths
cp "$here/searchingtih.png" "$icon"
cat > "$desktop" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=Searchingtih
Comment=Label-only analysis of object detection datasets
Comment[tr]=Nesne tespiti veri setlerinin yalnızca etiketlerle analizi
Exec="$exec_path"
Icon=searchingtih
Terminal=false
Categories=Science;DataVisualization;Development;
StartupWMClass=Searchingtih
EOF
chmod 644 "$desktop" "$icon"
refresh
echo "Installed: $desktop"

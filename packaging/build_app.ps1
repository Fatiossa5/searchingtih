# Builds dist\Searchingtih\Searchingtih.exe from the project venv.
# Usage (from the project root): powershell -ExecutionPolicy Bypass -File packaging\build_app.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"

& $python -m pip install --quiet "pyinstaller>=6.16" "pillow>=10"   # Pillow: .ico conversion only
& $python -m PyInstaller --noconfirm --clean `
    --distpath (Join-Path $root "dist") `
    --workpath (Join-Path $root "build") `
    (Join-Path $PSScriptRoot "searchingtih.spec")
# Ship the .ico next to the exe so shortcuts can use it directly (Explorer caches exe icons stubbornly).
Copy-Item (Join-Path $root "build\searchingtih\searchingtih.ico") (Join-Path $root "dist\Searchingtih\Searchingtih.ico") -Force
# Licenses travel with the bundled libraries (LGPL-3.0 for Qt/PySide6 requires the LGPL and GPL texts).
$licenses = New-Item -ItemType Directory -Force (Join-Path $root "dist\Searchingtih\licenses")
Copy-Item (Join-Path $root "LICENSE"), (Join-Path $root "THIRD_PARTY_NOTICES.md") $licenses -Force
Copy-Item (Join-Path $PSScriptRoot "licenses\*.txt") $licenses -Force
Write-Host "Built: $(Join-Path $root 'dist\Searchingtih\Searchingtih.exe')"

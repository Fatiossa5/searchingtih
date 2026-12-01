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
Write-Host "Built: $(Join-Path $root 'dist\Searchingtih\Searchingtih.exe')"

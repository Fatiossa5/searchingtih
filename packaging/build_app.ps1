# Builds dist\Searchingtih from the project venv:
#   dist\Searchingtih\Searchingtih.exe       small launcher; can be moved or copied anywhere
#   dist\Searchingtih\app\Searchingtih.exe   the application (needs app\_internal next to it)
# Usage (from the project root): powershell -ExecutionPolicy Bypass -File packaging\build_app.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$out = Join-Path $root "dist\Searchingtih"
$frozen = Join-Path $root "build\pyinstaller-dist"

& $python -m pip install --quiet "pyinstaller>=6.16" "pillow>=10"   # Pillow: .ico conversion only
& $python -m PyInstaller --noconfirm --clean `
    --distpath $frozen `
    --workpath (Join-Path $root "build") `
    (Join-Path $PSScriptRoot "searchingtih.spec")
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force $out | Out-Null
Move-Item (Join-Path $frozen "Searchingtih") (Join-Path $out "app")

# The launcher, compiled with the C# compiler of the .NET Framework that ships with every Windows 10/11.
$icon = Join-Path $root "build\searchingtih\searchingtih.ico"
$csc = Join-Path ([Runtime.InteropServices.RuntimeEnvironment]::GetRuntimeDirectory()) "csc.exe"
if (-not (Test-Path $csc)) { $csc = Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe" }
$launcher = Join-Path $out "Searchingtih.exe"
$source = Join-Path $PSScriptRoot "windows\launcher.cs"
& $csc /nologo /target:winexe /optimize+ /codepage:65001 "/win32icon:$icon" `
    /reference:System.Windows.Forms.dll "/out:$launcher" $source
if ($LASTEXITCODE -ne 0) { throw "The launcher could not be compiled (csc exit code $LASTEXITCODE)." }

# Ship the .ico next to the exe so shortcuts can use it directly (Explorer caches exe icons stubbornly).
Copy-Item $icon (Join-Path $out "Searchingtih.ico") -Force
# Licenses travel with the bundled libraries (LGPL-3.0 for Qt/PySide6 requires the LGPL and GPL texts).
$licenses = New-Item -ItemType Directory -Force (Join-Path $out "licenses")
Copy-Item (Join-Path $root "LICENSE"), (Join-Path $root "THIRD_PARTY_NOTICES.md") $licenses -Force
Copy-Item (Join-Path $PSScriptRoot "licenses\*.txt") $licenses -Force
Write-Host "Built: $(Join-Path $out 'Searchingtih.exe') (application: $(Join-Path $out 'app\Searchingtih.exe'))"

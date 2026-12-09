<#
.SYNOPSIS
    Build the standalone "VisionCore_Portable" bundle and VisionCore_Portable.zip
    for Windows 10/11 (compatible locally and on GitHub Actions windows-latest).
#>
[CmdletBinding()]
param(
    [switch]$KeepInstallers,
    [switch]$BuildInstaller,
    [string]$InstallerVersion = "1.2.1"
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RepoRoot   = Split-Path -Parent $PSScriptRoot
$BundleDir  = Join-Path $RepoRoot "VisionCore_Portable"
$ZipPath    = Join-Path $RepoRoot "VisionCore_Portable.zip"
$RuntimeDir = Join-Path $BundleDir "runtime"
$SitePkgDir = Join-Path $RuntimeDir "Lib\site-packages"

$PythonZipUrl  = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip"
$GetPipUrl     = "https://bootstrap.pypa.io/get-pip.py"
$PythonZipPath = Join-Path $RuntimeDir "python-3.11.9-embed-amd64.zip"
$GetPipPath    = Join-Path $RuntimeDir "get-pip.py"
$PythonExe     = Join-Path $RuntimeDir "python.exe"

$AsciiEnc  = [System.Text.Encoding]::ASCII
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Building VisionCore_Portable + VisionCore_Portable.zip" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Verify required source assets exist
$ModelSrc = Join-Path $RepoRoot "models\yolov8n.onnx"
$AppSrc   = Join-Path $RepoRoot "viva_app.py"
$VivaSrc  = Join-Path $RepoRoot "visioncore\viva"
$ReqSrc   = Join-Path $RepoRoot "requirements-viva.txt"
$DemoSrc  = Join-Path $RepoRoot "demo_videos"

foreach ($reqPath in @($ModelSrc, $AppSrc, $VivaSrc, $ReqSrc)) {
    if (-not (Test-Path $reqPath)) {
        throw "Required source asset not found: $reqPath"
    }
}

# 1. Clean prior build & ZIP
if (Test-Path $BundleDir) {
    Write-Host "[1/7] Removing existing VisionCore_Portable directory..."
    Remove-Item -Path $BundleDir -Recurse -Force
}
if (Test-Path $ZipPath) {
    Remove-Item -Path $ZipPath -Force
}

New-Item -ItemType Directory -Path $RuntimeDir -Force | Out-Null
New-Item -ItemType Directory -Path $SitePkgDir -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $BundleDir "models") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $BundleDir "demo_videos") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $BundleDir "artifacts") -Force | Out-Null

# 2. Download and extract official Python 3.11.9 Windows Embeddable Package
Write-Host "[2/7] Downloading python-3.11.9-embed-amd64.zip..."
Invoke-WebRequest -Uri $PythonZipUrl -OutFile $PythonZipPath -UseBasicParsing
Expand-Archive -Path $PythonZipPath -DestinationPath $RuntimeDir -Force

# 3. Write runtime\python311._pth (ASCII encoding, no BOM)
Write-Host "[3/7] Writing runtime\python311._pth (ASCII)..."
$PthPath = Join-Path $RuntimeDir "python311._pth"
$PthContent = @(
    "python311.zip",
    ".",
    "..",
    "Lib\site-packages",
    "import site"
) -join "`r`n"
[System.IO.File]::WriteAllText($PthPath, "$PthContent`r`n", $AsciiEnc)

# 4. Bootstrap pip and install requirements-viva.txt with PYTHONNOUSERSITE=1
Write-Host "[4/7] Bootstrapping pip and installing requirements-viva.txt..."
$PrevUserSite = $env:PYTHONNOUSERSITE
$PrevNoBytecode = $env:PYTHONDONTWRITEBYTECODE
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
try {
    Invoke-WebRequest -Uri $GetPipUrl -OutFile $GetPipPath -UseBasicParsing
    & $PythonExe $GetPipPath --no-cache-dir --no-warn-script-location
    if ($LASTEXITCODE -ne 0) {
        throw "get-pip.py failed with exit code $LASTEXITCODE"
    }
    Remove-Item -Path $GetPipPath -Force -ErrorAction SilentlyContinue

    & $PythonExe -m pip install --no-cache-dir --no-warn-script-location --target $SitePkgDir -r $ReqSrc
    if ($LASTEXITCODE -ne 0) {
        throw "pip install requirements-viva.txt failed with exit code $LASTEXITCODE"
    }
}
finally {
    if ($null -eq $PrevUserSite) {
        Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONNOUSERSITE = $PrevUserSite
    }
    if ($null -eq $PrevNoBytecode) {
        Remove-Item Env:PYTHONDONTWRITEBYTECODE -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONDONTWRITEBYTECODE = $PrevNoBytecode
    }
}

if (-not $KeepInstallers) {
    Remove-Item -Path $PythonZipPath -Force -ErrorAction SilentlyContinue
}

# 5. Copy portable app files, model, and demo_videos (strip __pycache__ and .pyc)
Write-Host "[5/7] Copying app files, models\yolov8n.onnx, and demo_videos\..."
Copy-Item -Path $AppSrc -Destination (Join-Path $BundleDir "viva_app.py") -Force

$DstVisionCore = Join-Path $BundleDir "visioncore"
$DstViva       = Join-Path $DstVisionCore "viva"
New-Item -ItemType Directory -Path $DstViva -Force | Out-Null
[System.IO.File]::WriteAllText(
    (Join-Path $DstVisionCore "__init__.py"),
    '"""VisionCore Portable Runtime Package."""' + "`r`n",
    $AsciiEnc
)
Get-ChildItem -Path $VivaSrc -Filter "*.py" -File | ForEach-Object {
    Copy-Item -Path $_.FullName -Destination (Join-Path $DstViva $_.Name) -Force
}

Copy-Item -Path $ModelSrc -Destination (Join-Path $BundleDir "models\yolov8n.onnx") -Force

if (Test-Path $DemoSrc) {
    Get-ChildItem -Path $DemoSrc -File | ForEach-Object {
        Copy-Item -Path $_.FullName -Destination (Join-Path $BundleDir "demo_videos\$($_.Name)") -Force
    }
}

$DstStreamlitCfgDir = Join-Path $BundleDir ".streamlit"
New-Item -ItemType Directory -Path $DstStreamlitCfgDir -Force | Out-Null
$RepoStreamlitToml = Join-Path $RepoRoot ".streamlit\config.toml"
if (Test-Path $RepoStreamlitToml) {
    Copy-Item -Path $RepoStreamlitToml -Destination (Join-Path $DstStreamlitCfgDir "config.toml") -Force
} else {
    $StreamlitToml = @(
        "[theme]",
        'base = "dark"',
        "",
        "[browser]",
        "gatherUsageStats = false"
    ) -join "`r`n"
    [System.IO.File]::WriteAllText(
        (Join-Path $DstStreamlitCfgDir "config.toml"),
        "$StreamlitToml`r`n",
        $Utf8NoBom
    )
}

# Strip any __pycache__ directories and .pyc files across VisionCore_Portable
Get-ChildItem -Path $BundleDir -Directory -Recurse -Filter "__pycache__" -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Path $BundleDir -File -Recurse -Filter "*.pyc" -ErrorAction SilentlyContinue |
    Remove-Item -Force -ErrorAction SilentlyContinue

# 6. Generate START_VISIONCORE.bat (fallback) and compile native VisionCore.exe
Write-Host "[6/8] Generating START_VISIONCORE.bat and compiling VisionCore.exe..."
$BatContent = @(
    "@echo off",
    "setlocal",
    'cd /d "%~dp0"',
    "set PYTHONHOME=",
    "set PYTHONPATH=",
    "set PYTHONNOUSERSITE=1",
    "set PYTHONDONTWRITEBYTECODE=1",
    "set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false",
    "",
    "if not exist ""%~dp0runtime\python.exe"" goto :not_extracted",
    "if not exist ""%~dp0viva_app.py"" goto :not_extracted",
    "if not exist ""%~dp0models\yolov8n.onnx"" goto :not_extracted",
    "",
    "echo ============================================================",
    "echo   VisionCore Portable Windows Edition",
    "echo ============================================================",
    "echo Starting Streamlit dashboard on http://localhost:8501 ...",
    """%~dp0runtime\python.exe"" -m streamlit run ""%~dp0viva_app.py"" --server.port 8501 --server.headless false",
    "if errorlevel 1 (",
    "    echo.",
    "    echo [ERROR] VisionCore exited with an error.",
    "    pause",
    ")",
    "goto :eof",
    "",
    ":not_extracted",
    "echo [ERROR] Required portable runtime files were not found next to START_VISIONCORE.bat.",
    "echo If you opened VisionCore_Portable.zip directly, please right-click and choose 'Extract All...' first.",
    "pause",
    "exit /b 1",
    "endlocal"
) -join "`r`n"
[System.IO.File]::WriteAllText(
    (Join-Path $BundleDir "START_VISIONCORE.bat"),
    "$BatContent`r`n",
    $AsciiEnc
)

$LauncherCs = Join-Path $RepoRoot "installer\VisionCoreLauncher.cs"
$LauncherExe = Join-Path $BundleDir "VisionCore.exe"
if (-not (Test-Path $LauncherCs)) {
    throw "Missing C# launcher source: $LauncherCs"
}

$CscCandidates = @(
    "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"
)
$CscExe = $CscCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $CscExe) {
    $CscCmd = Get-Command csc.exe -ErrorAction SilentlyContinue
    if ($CscCmd) { $CscExe = $CscCmd.Source }
}
if (-not $CscExe) {
    throw "Could not locate .NET Framework csc.exe to compile VisionCore.exe"
}

& $CscExe /nologo /target:exe /optimize+ /reference:System.Windows.Forms.dll "/out:$LauncherExe" "$LauncherCs"
if ($LASTEXITCODE -ne 0) {
    throw "csc.exe failed compiling $LauncherCs (exit code $LASTEXITCODE)"
}

# 7. Compress VisionCore_Portable into VisionCore_Portable.zip
Write-Host "[7/8] Compressing VisionCore_Portable/ into VisionCore_Portable.zip..."
$TarCmd = Get-Command tar.exe -ErrorAction SilentlyContinue
if ($TarCmd) {
    & $TarCmd.Source -a -c -f $ZipPath -C $RepoRoot "VisionCore_Portable"
    if ($LASTEXITCODE -ne 0) {
        throw "tar.exe failed while creating $ZipPath (exit code $LASTEXITCODE)"
    }
} else {
    Compress-Archive -Path $BundleDir -DestinationPath $ZipPath -CompressionLevel Optimal -Force
}

# 8. Compile VisionCore_Setup.exe via Inno Setup if ISCC.exe is found or -BuildInstaller is set
$IsccCandidates = @(
    (Get-Command ISCC.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "C:\Program Files\Inno Setup 7\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 7\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 7\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { $_ -and (Test-Path $_) }
$IsccExe = $IsccCandidates | Select-Object -First 1
$IssFile = Join-Path $RepoRoot "installer\VisionCore.iss"

if ($IsccExe -and (Test-Path $IssFile)) {
    Write-Host "[8/8] Compiling dist\VisionCore_Setup.exe using $IsccExe..."
    & $IsccExe "/DMyAppVersion=$InstallerVersion" "$IssFile"
    if ($LASTEXITCODE -ne 0) {
        throw "ISCC.exe failed with exit code $LASTEXITCODE"
    }
} elseif ($BuildInstaller) {
    throw "Inno Setup (ISCC.exe) not found, cannot build VisionCore_Setup.exe."
} else {
    Write-Host "[8/8] Skipping VisionCore_Setup.exe (ISCC.exe not found locally)."
}

$DirBytes = (Get-ChildItem -Path $BundleDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$ZipBytes = (Get-Item $ZipPath).Length
$DirMB = [Math]::Round($DirBytes / 1MB, 2)
$ZipMB = [Math]::Round($ZipBytes / 1MB, 2)
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  SUCCESS! Built $BundleDir ($DirMB MB)" -ForegroundColor Green
Write-Host "  ZIP Archive: $ZipPath ($ZipMB MB)" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green

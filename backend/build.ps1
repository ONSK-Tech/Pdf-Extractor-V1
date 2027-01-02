<#
.SYNOPSIS
    Build the ONSK PDF Extractor Windows desktop executable using PyInstaller (--onedir).
.DESCRIPTION
    Builds backend/launcher.py as dist/ONSKExtractor/ONSKExtractor.exe using backend/venv311,
    then copies runtime assets (models, tools, frontend/dist, paddlex_cache/official_models)
    and installs Playwright Chromium into dist/ONSKExtractor/ms-playwright.
#>
param(
    [switch]$ReuseBuild
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$BackendDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot    = Split-Path -Parent $BackendDir
$PythonExe   = Join-Path $BackendDir "venv311\Scripts\python.exe"
$EntryPy     = Join-Path $BackendDir "launcher.py"
$IconIco     = Join-Path $BackendDir "installer_assets\onsk.ico"
$DistDir     = Join-Path $BackendDir "dist"
$BuildDir    = Join-Path $BackendDir "build"
$AppDistDir  = Join-Path $DistDir "ONSKExtractor"

$SrcModels       = Join-Path $BackendDir "models"
$SrcTools        = Join-Path $BackendDir "tools"
$SrcFrontendDist = Join-Path $RepoRoot "frontend\dist"
$SrcPaddlexCache = Join-Path $env:USERPROFILE ".paddlex\official_models"

if (-not (Test-Path $PythonExe)) {
    Write-Error "venv311 Python not found at: $PythonExe"
    exit 1
}
if (-not (Test-Path $EntryPy)) {
    Write-Error "launcher.py not found at: $EntryPy"
    exit 1
}
if (-not (Test-Path -LiteralPath $IconIco -PathType Leaf)) {
    Write-Error "App icon not found at: $IconIco"
    exit 1
}

# Pre-flight source checks before starting long PyInstaller build
$RequiredSources = @(
    @{ Label = "backend/models";                 Path = $SrcModels },
    @{ Label = "backend/tools";                  Path = $SrcTools },
    @{ Label = "frontend/dist";                  Path = $SrcFrontendDist },
    @{ Label = "PaddleX official_models cache";  Path = $SrcPaddlexCache }
)
$MissingSources = @()
foreach ($src in $RequiredSources) {
    if (-not (Test-Path -LiteralPath $src.Path -PathType Container)) {
        $MissingSources += "$($src.Label) ($($src.Path))"
    }
}
if (-not (Test-Path -LiteralPath (Join-Path $SrcFrontendDist "index.html") -PathType Leaf)) {
    $MissingSources += "frontend/dist/index.html"
}
if (-not (Test-Path -LiteralPath (Join-Path $SrcTools "llama_cpp\llama-server.exe") -PathType Leaf)) {
    $MissingSources += "backend/tools/llama_cpp/llama-server.exe"
}
if ($MissingSources.Count -gt 0) {
    Write-Error "Missing required source(s):`n - $($MissingSources -join "`n - ")"
    exit 1
}

Write-Host "=== Building ONSKExtractor with venv311 ==="
& $PythonExe --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $PythonExe -m PyInstaller --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$CollectAllPackages = @(
    "paddle",
    "paddleocr",
    "paddlex",
    "playwright",
    "pypdfium2",
    "pypdfium2_raw",
    "ctranslate2",
    "minisbd",
    "py3langid",
    "sacremoses",
    "sentencepiece",
    "rapidfuzz",
    "docx",
    "openpyxl",
    "pymupdf",
    "cv2",
    "ftfy",
    "latex2mathml",
    "einops",
    "premailer",
    "tiktoken",
    "tokenizers",
    "pyclipper",
    "bidi",
    "table_export"
)

$CollectSubmodules = @(
    "uvicorn",
    "fastapi",
    "starlette",
    "pydantic",
    "scipy.special",
    "scipy.spatial",
    "scipy.linalg",
    "scipy.ndimage",
    "sklearn",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineCore",
    "PIL",
    "fitz"
)

$CollectData = @(
    "certifi",
    "bs4",
    "imagesize",
    "shapely",
    "tiktoken_ext"
)

$CollectBinaries = @(
    "scipy",
    "sklearn",
    "onnxruntime"
)

$HiddenImports = @(
    "api",
    "app_paths",
    "diagnostics",
    "digital_pdf_worker",
    "exporters",
    "grid_table_ocr",
    "indic_ocr",
    "layout_sort",
    "llm_corrector",
    "marathi_postprocessor",
    "ocr_engines",
    "pdf_extractor",
    "pdf_to_images",
    "pipeline",
    "post_processor",
    "table_ocr_assist",
    "translator",
    "vlm_server",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "multipart",
    "python_multipart",
    "pkg_resources",
    "tiktoken_ext.openai_public",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineCore",
    "PySide6.QtNetwork",
    "PySide6.QtPrintSupport",
    "PySide6.QtSvg"
)

# Copy package metadata required by paddlex[ocr], paddleocr, and runtime importlib.metadata checks
$CopyMetadata = @(
    "paddlepaddle",
    "paddleocr",
    "paddlex",
    "PyYAML",
    "chardet",
    "colorlog",
    "filelock",
    "huggingface-hub",
    "modelscope",
    "numpy",
    "pandas",
    "pillow",
    "prettytable",
    "py-cpuinfo",
    "pydantic",
    "requests",
    "ruamel.yaml",
    "typing-extensions",
    "ujson",
    "beautifulsoup4",
    "einops",
    "ftfy",
    "imagesize",
    "Jinja2",
    "latex2mathml",
    "lxml",
    "opencv-contrib-python",
    "openpyxl",
    "premailer",
    "pyclipper",
    "pypdfium2",
    "python-bidi",
    "regex",
    "safetensors",
    "scikit-learn",
    "scipy",
    "sentencepiece",
    "shapely",
    "tiktoken",
    "tokenizers",
    "playwright",
    "ctranslate2",
    "py3langid",
    "minisbd",
    "sacremoses",
    "python-docx",
    "pymupdf",
    "rapidfuzz",
    "fastapi",
    "starlette",
    "uvicorn",
    "openai",
    "tqdm",
    "python-multipart",
    "PySide6",
    "onnxruntime"
)

$PyArgs = @(
    "-m", "PyInstaller",
    "--onedir",
    "--noconfirm",
    "--clean",
    "--noconsole",
    "--icon", $IconIco,
    "--name", "ONSKExtractor",
    "--distpath", $DistDir,
    "--workpath", $BuildDir,
    "--specpath", $BackendDir,
    "--paths", $BackendDir
)

foreach ($pkg in $CollectAllPackages) { $PyArgs += @("--collect-all", $pkg) }
foreach ($mod in $CollectSubmodules)  { $PyArgs += @("--collect-submodules", $mod) }
foreach ($dat in $CollectData)        { $PyArgs += @("--collect-data", $dat) }
foreach ($bin in $CollectBinaries)    { $PyArgs += @("--collect-binaries", $bin) }
foreach ($imp in $HiddenImports)      { $PyArgs += @("--hidden-import", $imp) }
foreach ($meta in $CopyMetadata)      { $PyArgs += @("--copy-metadata", $meta) }

$PyArgs += $EntryPy

# Strip ReadOnly attributes from any previous dist folder so PyInstaller's rmtree won't hit WinError 5
# (OneDrive and robocopy often propagate the ReadOnly flag on subdirectories).
if (Test-Path -LiteralPath $AppDistDir) {
    Write-Host "Clearing ReadOnly attributes on existing dist folder..."
    Get-ChildItem -LiteralPath $AppDistDir -Recurse -Force -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_.Attributes -band [System.IO.FileAttributes]::ReadOnly) {
            $_.Attributes = $_.Attributes -bxor [System.IO.FileAttributes]::ReadOnly
        }
    }
    $rootItem = Get-Item -LiteralPath $AppDistDir -Force -ErrorAction SilentlyContinue
    if ($null -ne $rootItem -and ($rootItem.Attributes -band [System.IO.FileAttributes]::ReadOnly)) {
        $rootItem.Attributes = $rootItem.Attributes -bxor [System.IO.FileAttributes]::ReadOnly
    }
}

$SpecPath = Join-Path $BackendDir "ONSKExtractor.spec"
Push-Location $BackendDir
try {
    if ($ReuseBuild -and (Test-Path -LiteralPath $SpecPath)) {
        Write-Host "Reusing existing build cache via $SpecPath ..."
        & $PythonExe -m PyInstaller --noconfirm --distpath $DistDir --workpath $BuildDir $SpecPath
    } else {
        & $PythonExe @PyArgs
    }
    $buildExit = $LASTEXITCODE
} finally {
    Pop-Location
}

if ($buildExit -ne 0) {
    Write-Error "PyInstaller build failed with exit code $buildExit"
    exit $buildExit
}

Write-Host "`n=== Verifying PyInstaller Output & Qt WebEngine Files ==="
$ExePath = Join-Path $AppDistDir "ONSKExtractor.exe"
if (-not (Test-Path $ExePath)) {
    Write-Error "Missing executable: $ExePath"
    exit 1
}

$WebEngineProc = Get-ChildItem $AppDistDir -Recurse -Filter "QtWebEngineProcess.exe" -File -ErrorAction SilentlyContinue | Select-Object -First 1
$IcuDat        = Get-ChildItem $AppDistDir -Recurse -Filter "icudtl.dat" -File -ErrorAction SilentlyContinue | Select-Object -First 1
$ResPak        = Get-ChildItem $AppDistDir -Recurse -Filter "qtwebengine_resources*.pak" -File -ErrorAction SilentlyContinue
$LocalesDir    = Get-ChildItem $AppDistDir -Recurse -Filter "qtwebengine_locales" -Directory -ErrorAction SilentlyContinue | Select-Object -First 1

$Missing = @()
if (-not $WebEngineProc) { $Missing += "QtWebEngineProcess.exe" }
if (-not $IcuDat)        { $Missing += "icudtl.dat" }
if (-not $ResPak)        { $Missing += "qtwebengine_resources*.pak" }
if (-not $LocalesDir) {
    $Missing += "qtwebengine_locales directory"
} else {
    $PakCount = @(Get-ChildItem $LocalesDir.FullName -Filter "*.pak" -File -ErrorAction SilentlyContinue).Count
    if ($PakCount -eq 0) { $Missing += "qtwebengine_locales/*.pak" }
}

if ($Missing.Count -gt 0) {
    Write-Error "Qt WebEngine verification FAILED. Missing: $($Missing -join ', ')"
    exit 1
}

function Invoke-VerifiedCopy {
    param(
        [Parameter(Mandatory)][string]$Source,
        [Parameter(Mandatory)][string]$Destination,
        [Parameter(Mandatory)][string]$Label,
        [string[]]$ExtraExcludeFiles = @(),
        [string[]]$ExtraExcludeDirs = @()
    )
    if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
        Write-Error "Source directory missing for ${Label}: $Source"
        exit 1
    }
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    Write-Host "  Copying $Label -> $Destination"
    $XfList = @("*.log", "*.tmp", "*.pdf") + $ExtraExcludeFiles
    $XdList = @("outputs", "temp_uploads", "venv", "venv311", "__pycache__", ".pytest_cache") + $ExtraExcludeDirs
    $RoboArgs = @(
        $Source,
        $Destination,
        "/E", "/R:2", "/W:2", "/NP", "/NFL", "/NDL", "/A-:R",
        "/XF"
    ) + $XfList + @("/XD") + $XdList
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & robocopy @RoboArgs | Out-Null
        $rc = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    if ($rc -ge 8) {
        Write-Error "robocopy FAILED for $Label (exit code $rc)"
        exit $rc
    }
    $bytes = (Get-ChildItem -LiteralPath $Destination -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $bytes) { $bytes = 0 }
    Write-Host ("    [OK] {0}: {1:N1} MB ({2:N2} GB) (robocopy exit {3})" -f $Label, ($bytes / 1MB), ($bytes / 1GB), $rc)
}

Write-Host "`n=== Copying Runtime Assets Next to ONSKExtractor.exe ==="
$DstModels       = Join-Path $AppDistDir "models"
$DstTools        = Join-Path $AppDistDir "tools"
$DstFrontendDist = Join-Path $AppDistDir "frontend\dist"
$DstPaddlexCache = Join-Path $AppDistDir "paddlex_cache\official_models"
$DstPlaywright   = Join-Path $AppDistDir "ms-playwright"

Invoke-VerifiedCopy -Source $SrcModels       -Destination $DstModels       -Label "models"
Invoke-VerifiedCopy -Source $SrcTools        -Destination $DstTools        -Label "tools"
Invoke-VerifiedCopy -Source $SrcFrontendDist -Destination $DstFrontendDist -Label "frontend/dist"
# Exclude unused native PaddleOCR-VL safetensors weights (llama-server uses models/*.gguf)
# and unused dev/comparison cache models; keep PaddleOCR-VL config/tokenizer files and auto-router models.
Invoke-VerifiedCopy -Source $SrcPaddlexCache -Destination $DstPaddlexCache -Label "paddlex_cache/official_models" `
    -ExtraExcludeFiles @("model.safetensors") `
    -ExtraExcludeDirs @("PP-OCRv6_medium_rec", "PP-OCRv6_medium_det", "en_PP-OCRv5_mobile_rec")

Write-Host "  Installing Playwright Chromium (headless shell only) -> $DstPlaywright"
New-Item -ItemType Directory -Force -Path $DstPlaywright | Out-Null
$hadPwEnv = Test-Path Env:PLAYWRIGHT_BROWSERS_PATH
$prevPwEnv = if ($hadPwEnv) { $env:PLAYWRIGHT_BROWSERS_PATH } else { $null }
try {
    $env:PLAYWRIGHT_BROWSERS_PATH = $DstPlaywright
    & $PythonExe -m playwright install chromium --only-shell
    $pwExit = $LASTEXITCODE
} finally {
    if ($hadPwEnv) {
        $env:PLAYWRIGHT_BROWSERS_PATH = $prevPwEnv
    } else {
        Remove-Item Env:PLAYWRIGHT_BROWSERS_PATH -ErrorAction SilentlyContinue
    }
}
if ($pwExit -ne 0) {
    Write-Error "Playwright Chromium install into ms-playwright FAILED (exit code $pwExit)"
    exit $pwExit
}

$PwBytes = (Get-ChildItem -LiteralPath $DstPlaywright -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
if ($null -eq $PwBytes -or $PwBytes -le 0) {
    Write-Error "ms-playwright is empty after installation!"
    exit 1
}
Write-Host ("    [OK] ms-playwright: {0:N1} MB ({1:N2} GB)" -f ($PwBytes / 1MB), ($PwBytes / 1GB))

Write-Host "`n=== Build Verification Summary ==="
$TotalBytes = (Get-ChildItem $AppDistDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$TotalMB = [math]::Round($TotalBytes / 1MB, 1)
$TotalGB = [math]::Round($TotalBytes / 1GB, 2)

Write-Host "  [OK] Executable          : $ExePath"
Write-Host "  [OK] QtWebEngineProcess  : $($WebEngineProc.FullName)"
Write-Host "  [OK] icudtl.dat          : $($IcuDat.FullName)"
Write-Host "  [OK] Resource .pak files : $(@($ResPak).Count)"
Write-Host "  [OK] qtwebengine_locales : $($LocalesDir.FullName) ($PakCount .pak files)"
Write-Host "  [OK] models              : $DstModels"
Write-Host "  [OK] tools               : $DstTools"
Write-Host "  [OK] frontend/dist       : $DstFrontendDist"
Write-Host "  [OK] paddlex_cache       : $DstPaddlexCache"
Write-Host "  [OK] ms-playwright       : $DstPlaywright"
Write-Host "  [OK] Total build size    : $TotalMB MB ($TotalGB GB)"

Write-Host "`n=== Optional Models Status ==="
$IndicOk = (Test-Path (Join-Path $DstModels "indic-ocr-GGUF\IndicBlockOCR-Q8_0.gguf")) -and (Test-Path (Join-Path $DstModels "indic-ocr-GGUF\mmproj-IndicBlockOCR-Q8_0.gguf"))
$OpusOk  = (Test-Path (Join-Path $DstModels "translation\opus-mt-roa-en-ct2\model.bin"))
$ArgosDirs = @(Get-ChildItem (Join-Path $DstModels "argos_packages") -Directory -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
$MrDictOk = (Test-Path (Join-Path $DstModels "marathi_dict\mr_IN.dic"))
Write-Host "  IndicOCR (OCR-I)     : $(if ($IndicOk) { 'PRESENT' } else { 'MISSING' })"
Write-Host "  Translation OPUS-MT  : $(if ($OpusOk) { 'PRESENT' } else { 'MISSING' })"
Write-Host "  Translation Argos    : $(if ($ArgosDirs.Count -gt 0) { 'PRESENT (' + ($ArgosDirs -join ', ') + ')' } else { 'MISSING' })"
Write-Host "  Marathi dictionary   : $(if ($MrDictOk) { 'PRESENT' } else { 'MISSING' })"

Write-Host "`nBUILD SUCCESSFUL."
exit 0

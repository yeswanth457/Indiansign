param(
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "common.ps1")

$logFile = Initialize-LogFile -ProjectRoot $ProjectRoot -LogName "install.log"
$unresolvedIssues = [System.Collections.Generic.List[string]]::new()

Write-Log -Level 'INFO' -Message "Starting intelligent installation for Indian Sign Language Recognition System"
Write-Log -Level 'INFO' -Message "Detected project root: $ProjectRoot"
Write-Log -Level 'INFO' -Message "Log file: $logFile"

# -----------------------------------------------------------------------------
# 1. Inspect Project Structure & Stack
# -----------------------------------------------------------------------------
Write-Log -Level 'INFO' -Message "Inspecting project structure and dependency manifests..."

$backendDir = Join-Path $ProjectRoot "backend"
$frontendDir = Join-Path $ProjectRoot "frontend"
$reqFile = Join-Path $ProjectRoot "requirements.txt"
$runtimeFile = Join-Path $ProjectRoot "runtime.txt"
$pkgJsonFile = Join-Path $frontendDir "package.json"
$envExampleFile = Join-Path $ProjectRoot ".env.example"
$envFile = Join-Path $ProjectRoot ".env"
$modelFile = Join-Path $ProjectRoot "hand_landmarker.task"

$needsPython = (Test-Path $reqFile) -or (Test-Path (Join-Path $backendDir "server.py"))
$needsNode = Test-Path $pkgJsonFile

if (-not $needsPython) {
    Write-Log -Level 'ERROR' -Message "Backend manifest (requirements.txt / backend/server.py) not found."
    $unresolvedIssues.Add("Missing backend files in $ProjectRoot")
} else {
    Write-Log -Level 'OK' -Message "Detected Python backend (Flask REST API + MediaPipe/OpenCV)."
}

if (-not $needsNode) {
    Write-Log -Level 'ERROR' -Message "Frontend manifest (frontend/package.json) not found."
    $unresolvedIssues.Add("Missing frontend/package.json")
} else {
    Write-Log -Level 'OK' -Message "Detected React + Vite frontend in frontend/."
}

$targetRuntimeNote = ""
if (Test-Path $runtimeFile) {
    $targetRuntimeNote = (Get-Content -Path $runtimeFile -TotalCount 1 -ErrorAction SilentlyContinue).Trim()
    Write-Log -Level 'INFO' -Message "Project runtime.txt specifies: $targetRuntimeNote (compatible with Python 3.9 - 3.12)"
}

# Detect frontend package manager from lockfiles
$pkgManager = "npm"
if (Test-Path (Join-Path $frontendDir "pnpm-lock.yaml")) {
    $pkgManager = "pnpm"
} elseif (Test-Path (Join-Path $frontendDir "yarn.lock")) {
    $pkgManager = "yarn"
}
Write-Log -Level 'INFO' -Message "Selected frontend package manager: $pkgManager"

# Connectivity check (informational)
$hasInternet = Test-InternetAvailable
if ($hasInternet) {
    Write-Log -Level 'OK' -Message "Internet connectivity verified (PyPI reachable)."
} else {
    Write-Log -Level 'WARN' -Message "Internet appears unavailable or restricted. Offline/cached packages will be used if present."
}

# -----------------------------------------------------------------------------
# 2. Detect & Install Required Runtimes (Python & Node.js only)
# -----------------------------------------------------------------------------
$pythonCmd = $null
$minPython = [Version]::new(3, 9, 0)

function Find-WorkingPython {
    foreach ($candidate in @("python", "py")) {
        if (Test-CommandExists $candidate) {
            try {
                $verOut = if ($candidate -eq "py") { & py -3 --version 2>&1 } else { & python --version 2>&1 }
                $ver = Get-ParsedVersion "$verOut"
                if ($ver -and (Test-VersionAtLeast -Current $ver -Minimum $minPython)) {
                    $exe = if ($candidate -eq "py") { (& py -3 -c "import sys; print(sys.executable)" 2>$null).Trim() } else { (Get-Command python).Source }
                    return @{ Exe = $exe; Version = $ver }
                }
            } catch {
                continue
            }
        }
    }
    return $null
}

if ($needsPython) {
    Write-Log -Level 'INFO' -Message "Checking Python installation (minimum >= 3.9.0)..."
    $pyInfo = Find-WorkingPython
    if ($pyInfo) {
        $pythonCmd = $pyInfo.Exe
        Write-Log -Level 'OK' -Message "Found Python $($pyInfo.Version) at $pythonCmd"
    } else {
        Write-Log -Level 'WARN' -Message "Compatible Python (>= 3.9.0) not found. Attempting installation via winget..."
        if (Install-WithWinget -PackageId "Python.Python.3.12" -DisplayName "Python 3.12") {
            $pyInfo = Find-WorkingPython
            if ($pyInfo) {
                $pythonCmd = $pyInfo.Exe
                Write-Log -Level 'OK' -Message "Verified installed Python $($pyInfo.Version) at $pythonCmd"
            }
        }
        if (-not $pythonCmd) {
            Write-Log -Level 'ERROR' -Message "Python 3.9+ is required but could not be detected or installed automatically."
            $unresolvedIssues.Add("Python 3.9+ missing")
        }
    }
}

$nodeOk = $false
$minNode = [Version]::new(18, 0, 0)

if ($needsNode) {
    Write-Log -Level 'INFO' -Message "Checking Node.js installation (minimum >= 18.0.0)..."
    $nodeVer = $null
    if (Test-CommandExists "node") {
        $nodeOut = (& node -v 2>&1)
        $nodeVer = Get-ParsedVersion "$nodeOut"
    }
    if ($nodeVer -and (Test-VersionAtLeast -Current $nodeVer -Minimum $minNode)) {
        $nodeOk = $true
        Write-Log -Level 'OK' -Message "Found Node.js v$nodeVer"
    } else {
        Write-Log -Level 'WARN' -Message "Compatible Node.js (>= 18.0.0) not found. Attempting installation via winget..."
        if (Install-WithWinget -PackageId "OpenJS.NodeJS.LTS" -DisplayName "Node.js LTS") {
            if (Test-CommandExists "node") {
                $nodeVer = Get-ParsedVersion "$(& node -v 2>&1)"
                if ($nodeVer -and (Test-VersionAtLeast -Current $nodeVer -Minimum $minNode)) {
                    $nodeOk = $true
                    Write-Log -Level 'OK' -Message "Verified installed Node.js v$nodeVer"
                }
            }
        }
        if (-not $nodeOk) {
            Write-Log -Level 'ERROR' -Message "Node.js 18+ is required but could not be detected or installed automatically."
            $unresolvedIssues.Add("Node.js 18+ missing")
        }
    }

    if ($nodeOk -and -not (Test-CommandExists $pkgManager)) {
        if ($pkgManager -ne "npm" -and (Test-CommandExists "npm")) {
            Write-Log -Level 'WARN' -Message "$pkgManager not found; falling back to npm."
            $pkgManager = "npm"
        } else {
            Write-Log -Level 'ERROR' -Message "Package manager '$pkgManager' not found in PATH."
            $unresolvedIssues.Add("Package manager $pkgManager missing")
        }
    } else {
        Write-Log -Level 'OK' -Message "Verified package manager '$pkgManager'."
    }
}

# Check Redis Server (for high-speed cache & landmark telemetry)
$redisExe = "C:\Program Files\Redis\redis-server.exe"
if ((Test-CommandExists "redis-server") -or (Test-Path $redisExe)) {
    Write-Log -Level 'OK' -Message "Redis server detected on Windows."
} else {
    Write-Log -Level 'INFO' -Message "Redis server not found. Attempting installation via winget (Redis.Redis)..."
    if (-not (Install-WithWinget -PackageId "Redis.Redis" -DisplayName "Redis on Windows")) {
        Write-Log -Level 'WARN' -Message "Redis installation skipped/failed; application will use in-memory fallback."
    }
}

# -----------------------------------------------------------------------------
# 3. Initialize Project Folders & Environment Configuration
# -----------------------------------------------------------------------------
Write-Log -Level 'INFO' -Message "Validating required project directories and configuration..."
foreach ($relDir in @("logs", "data\logs", "assets")) {
    $fullDir = Join-Path $ProjectRoot $relDir
    if (-not (Test-Path $fullDir)) {
        New-Item -ItemType Directory -Path $fullDir -Force | Out-Null
        Write-Log -Level 'FIX' -Message "Created missing directory: $relDir"
    }
}

if ((Test-Path $envExampleFile) -and (-not (Test-Path $envFile))) {
    Copy-Item -Path $envExampleFile -Destination $envFile
    Write-Log -Level 'OK' -Message "Created .env from .env.example (preserved future user edits)."
} elseif (Test-Path $envFile) {
    Write-Log -Level 'OK' -Message "Existing .env configuration preserved."
} else {
    Write-Log -Level 'WARN' -Message "Neither .env nor .env.example found; default ports (5000/5173) will be used."
}

if (Test-Path $modelFile) {
    $modelSize = (Get-Item $modelFile).Length
    if ($modelSize -gt 100000) {
        Write-Log -Level 'OK' -Message "Verified hand_landmarker.task ($([math]::Round($modelSize / 1MB, 2)) MB)."
    } else {
        Write-Log -Level 'WARN' -Message "hand_landmarker.task appears incomplete ($modelSize bytes); backend will re-download if online."
    }
} else {
    Write-Log -Level 'WARN' -Message "hand_landmarker.task not found locally; backend will attempt download on first launch."
}

# -----------------------------------------------------------------------------
# 4. Backend Virtual Environment & Python Dependencies (with Self-Healing)
# -----------------------------------------------------------------------------
$venvDir = Join-Path $ProjectRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$backendOk = $false

if ($pythonCmd -and $needsPython) {
    Write-Log -Level 'INFO' -Message "Setting up Python virtual environment at .venv..."

    $venvHealthy = $false
    if (Test-Path $venvPython) {
        try {
            $null = & $venvPython -m pip --version 2>&1
            if ($LASTEXITCODE -eq 0) {
                $venvHealthy = $true
                Write-Log -Level 'OK' -Message "Existing .venv is healthy."
            }
        } catch {
            $venvHealthy = $false
        }
        if (-not $venvHealthy) {
            Write-Log -Level 'WARN' -Message "Detected broken or corrupted .venv. Attempting safe repair..."
            Assert-PathInsideProject -TargetPath $venvDir -ProjectRoot $ProjectRoot | Out-Null
            Write-Log -Level 'FIX' -Message "Removing corrupted project virtual environment: $venvDir"
            Remove-Item -Path $venvDir -Recurse -Force
        }
    }

    if (-not $venvHealthy) {
        try {
            Invoke-WithRetry -Description "Create Python virtual environment" -Action {
                & $pythonCmd -m venv $venvDir
                if ($LASTEXITCODE -ne 0) { throw "venv creation exited with code $LASTEXITCODE" }
            }
            Write-Log -Level 'OK' -Message "Created .venv successfully."
        } catch {
            $unresolvedIssues.Add("Failed to create Python .venv: $($_.Exception.Message)")
        }
    }

    if (Test-Path $venvPython) {
        try {
            Invoke-WithRetry -Description "Upgrade pip inside .venv" -Action {
                & $venvPython -m pip install --upgrade pip --quiet
                if ($LASTEXITCODE -ne 0) { throw "pip upgrade exited with code $LASTEXITCODE" }
            }
            Write-Log -Level 'OK' -Message "pip upgraded inside .venv."
        } catch {
            Write-Log -Level 'WARN' -Message "pip upgrade failed; continuing with existing pip version."
        }

        Write-Log -Level 'INFO' -Message "Installing backend dependencies from requirements.txt..."
        try {
            Invoke-WithRetry -Description "Install requirements.txt" -MaxAttempts 2 -Action {
                & $venvPython -m pip install -r $reqFile
                if ($LASTEXITCODE -ne 0) { throw "pip install exited with code $LASTEXITCODE" }
            }
            $backendOk = $true
        } catch {
            Write-Log -Level 'FIX' -Message "Standard pip install failed. Retrying with --no-cache-dir..."
            try {
                & $venvPython -m pip install --no-cache-dir -r $reqFile
                if ($LASTEXITCODE -eq 0) {
                    $backendOk = $true
                    Write-Log -Level 'OK' -Message "Backend dependencies installed via --no-cache-dir recovery."
                } else {
                    throw "pip --no-cache-dir exited with code $LASTEXITCODE"
                }
            } catch {
                Write-Log -Level 'ERROR' -Message "Backend dependency installation failed: $($_.Exception.Message)"
                $unresolvedIssues.Add("Backend pip dependencies failed to install")
            }
        }
    }
}

# -----------------------------------------------------------------------------
# 5. Frontend Dependencies (with Self-Healing)
# -----------------------------------------------------------------------------
$frontendOk = $false
$nodeModulesDir = Join-Path $frontendDir "node_modules"
$viteBin = Join-Path $nodeModulesDir ".bin\vite.cmd"

if ($nodeOk -and $needsNode) {
    Write-Log -Level 'INFO' -Message "Installing frontend dependencies in frontend/ using $pkgManager..."

    $installFrontendAction = {
        Push-Location $frontendDir
        try {
            & $pkgManager install
            if ($LASTEXITCODE -ne 0) { throw "$pkgManager install exited with code $LASTEXITCODE" }
        } finally {
            Pop-Location
        }
    }

    $needCleanRetry = $false
    try {
        Invoke-WithRetry -Description "Frontend $pkgManager install" -MaxAttempts 2 -Action $installFrontendAction
        if (-not (Test-Path $viteBin)) {
            Write-Log -Level 'WARN' -Message "vite binary missing after install; node_modules may be corrupted."
            $needCleanRetry = $true
        } else {
            $frontendOk = $true
            Write-Log -Level 'OK' -Message "Frontend dependencies installed cleanly."
        }
    } catch {
        $needCleanRetry = $true
    }

    if ($needCleanRetry) {
        if (Test-Path $nodeModulesDir) {
            Assert-PathInsideProject -TargetPath $nodeModulesDir -ProjectRoot $ProjectRoot | Out-Null
            Write-Log -Level 'FIX' -Message "Removing potentially corrupted frontend/node_modules for clean reinstall..."
            Remove-Item -Path $nodeModulesDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        try {
            Invoke-WithRetry -Description "Clean frontend $pkgManager install" -MaxAttempts 2 -Action $installFrontendAction
            if (Test-Path $viteBin) {
                $frontendOk = $true
                Write-Log -Level 'OK' -Message "Frontend dependencies repaired and installed."
            } else {
                throw "vite.cmd still missing after clean reinstall."
            }
        } catch {
            Write-Log -Level 'ERROR' -Message "Frontend dependency installation failed: $($_.Exception.Message)"
            $unresolvedIssues.Add("Frontend dependencies failed to install")
        }
    }
}

# -----------------------------------------------------------------------------
# 6. Final Health Validation
# -----------------------------------------------------------------------------
Write-Log -Level 'INFO' -Message "Running final installation health validation..."

if ($backendOk -and (Test-Path $venvPython)) {
    $importCheck = & $venvPython -c "import flask, flask_cors, cv2, mediapipe, numpy, dotenv, requests; print('IMPORTS_OK')" 2>&1
    if ("$importCheck" -match "IMPORTS_OK") {
        Write-Log -Level 'OK' -Message "Python backend imports verified (flask, flask_cors, cv2, mediapipe, numpy, dotenv, requests)."
    } else {
        Write-Log -Level 'ERROR' -Message "Python import validation failed: $importCheck"
        $unresolvedIssues.Add("Python core package imports failed")
    }
}

if ($frontendOk -and (Test-Path $viteBin)) {
    Write-Log -Level 'OK' -Message "Frontend Vite toolchain verified at frontend/node_modules/.bin/vite.cmd."
} else {
    if (-not $unresolvedIssues.Contains("Frontend dependencies failed to install")) {
        $unresolvedIssues.Add("Frontend Vite binary missing")
    }
}

Write-Host ""
if ($unresolvedIssues.Count -eq 0) {
    Write-Log -Level 'OK' -Message "INSTALLATION SUCCESSFUL! Run start.bat to launch the application."
    Write-Log -Level 'INFO' -Message "Full log saved to: $logFile"
    exit 0
} else {
    Write-Log -Level 'ERROR' -Message "INSTALLATION COMPLETED WITH UNRESOLVED ISSUES:"
    foreach ($issue in $unresolvedIssues) {
        Write-Log -Level 'ERROR' -Message "  - $issue"
    }
    Write-Log -Level 'INFO' -Message "Full log saved to: $logFile"
    exit 1
}

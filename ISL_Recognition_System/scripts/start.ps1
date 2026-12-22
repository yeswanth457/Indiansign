param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "common.ps1")

$logFile = Initialize-LogFile -ProjectRoot $ProjectRoot -LogName "start.log"
Write-Log -Level 'INFO' -Message "Starting Indian Sign Language Recognition System launcher"
Write-Log -Level 'INFO' -Message "Project root: $ProjectRoot"
Write-Log -Level 'INFO' -Message "Log file: $logFile"

# -----------------------------------------------------------------------------
# 1. Load Configuration & Ports
# -----------------------------------------------------------------------------
$envCfg = Read-EnvConfig -ProjectRoot $ProjectRoot
$backendPort = 5000
$frontendPort = 5173
if ($envCfg["BACKEND_PORT"] -match '^\d+$') { $backendPort = [int]$envCfg["BACKEND_PORT"] }
if ($envCfg["FRONTEND_PORT"] -match '^\d+$') { $frontendPort = [int]$envCfg["FRONTEND_PORT"] }

$backendUrl = "http://127.0.0.1:$backendPort"
$backendHealthUrl = "$backendUrl/api/health"
$frontendUrl = "http://127.0.0.1:$frontendPort"
Write-Log -Level 'INFO' -Message "Configured endpoints: Backend=$backendUrl, Frontend=$frontendUrl"

# -----------------------------------------------------------------------------
# 2. Quick Environment & Dependency Health Check (Auto-Repair via install.ps1)
# -----------------------------------------------------------------------------
$venvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$frontendDir = Join-Path $ProjectRoot "frontend"
$viteBin = Join-Path $frontendDir "node_modules\.bin\vite.cmd"
$backendScript = Join-Path $ProjectRoot "backend\server.py"
$envFile = Join-Path $ProjectRoot ".env"

function Test-PrerequisitesReady {
    if (-not (Test-Path $venvPython)) { return $false }
    if (-not (Test-Path $viteBin)) { return $false }
    if (-not (Test-Path $backendScript)) { return $false }
    $check = & $venvPython -c "import flask, flask_cors, cv2, mediapipe; print('OK')" 2>$null
    if ("$check" -notmatch "OK") { return $false }
    return $true
}

if (-not (Test-PrerequisitesReady)) {
    Write-Log -Level 'WARN' -Message "Missing or incomplete prerequisites detected. Running automated installer/repair..."
    & (Join-Path $PSScriptRoot "install.ps1") -Quiet
    if ($LASTEXITCODE -ne 0 -or -not (Test-PrerequisitesReady)) {
        Write-Log -Level 'ERROR' -Message "Automatic installation/repair did not resolve all prerequisites. Check logs/install.log."
        exit 1
    }
    Write-Log -Level 'OK' -Message "Prerequisites repaired successfully."
} else {
    Write-Log -Level 'OK' -Message "Environment and dependency health check passed."
}

if (-not (Test-Path $envFile) -and (Test-Path (Join-Path $ProjectRoot ".env.example"))) {
    Copy-Item -Path (Join-Path $ProjectRoot ".env.example") -Destination $envFile
    Write-Log -Level 'FIX' -Message "Initialized missing .env from .env.example."
}

# -----------------------------------------------------------------------------
# 3. Port & Existing Instance Detection
# -----------------------------------------------------------------------------
$backendListener = Get-PortListenerInfo -Port $backendPort
$frontendListener = Get-PortListenerInfo -Port $frontendPort

$backendIsOurs = Test-IsProjectProcess -ListenerInfo $backendListener -ProjectRoot $ProjectRoot
$frontendIsOurs = Test-IsProjectProcess -ListenerInfo $frontendListener -ProjectRoot $ProjectRoot

if ($backendListener.InUse -and -not $backendIsOurs) {
    Write-Log -Level 'ERROR' -Message "Port $backendPort is already in use by an unrelated process: $($backendListener.ProcessName) (PID $($backendListener.Pid))."
    Write-Log -Level 'INFO' -Message "Update BACKEND_PORT in .env or stop that process, then run start.bat again."
    exit 1
}

if ($frontendListener.InUse -and -not $frontendIsOurs) {
    Write-Log -Level 'ERROR' -Message "Port $frontendPort is already in use by an unrelated process: $($frontendListener.ProcessName) (PID $($frontendListener.Pid))."
    Write-Log -Level 'INFO' -Message "Update FRONTEND_PORT in .env or stop that process, then run start.bat again."
    exit 1
}

if ($backendIsOurs -and $frontendIsOurs) {
    Write-Log -Level 'OK' -Message "Application is already running (Backend PID $($backendListener.Pid), Frontend PID $($frontendListener.Pid))."
    if (-not $NoBrowser) {
        Write-Log -Level 'INFO' -Message "Opening existing application in default browser: $frontendUrl"
        Start-Process $frontendUrl
    }
    exit 0
}

# -----------------------------------------------------------------------------
# 4. Helper Functions for Service Startup & Health Polling
# -----------------------------------------------------------------------------
function Wait-ForHttpReady {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)]$Process,
        [Parameter(Mandatory = $true)][string]$ServiceName,
        [int]$TimeoutSeconds = 40
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) {
            Write-Log -Level 'ERROR' -Message "$ServiceName process (PID $($Process.Id)) exited unexpectedly with code $($Process.ExitCode)."
            return $false
        }
        try {
            $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3 -ErrorAction Stop
            if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500) {
                return $true
            }
        } catch {
            Start-Sleep -Milliseconds 700
        }
    }
    Write-Log -Level 'ERROR' -Message "$ServiceName did not respond at $Url within ${TimeoutSeconds}s."
    return $false
}

$logsDir = Join-Path $ProjectRoot "logs"
$backendProc = $null
$frontendProc = $null

# -----------------------------------------------------------------------------
# 4.5 Ensure Redis Cache Service is Running (if installed)
# -----------------------------------------------------------------------------
$redisListener = Get-PortListenerInfo -Port 6379
if ($redisListener.InUse) {
    Write-Log -Level 'OK' -Message "Redis cache server is active on port 6379 (PID $($redisListener.Pid))."
} else {
    $redisStarted = $false
    $redisSvc = Get-Service -Name "Redis" -ErrorAction SilentlyContinue
    if ($redisSvc) {
        try {
            Start-Service -Name "Redis" -ErrorAction Stop
            $redisStarted = $true
        } catch {}
    }
    if (-not $redisStarted) {
        $redisExe = "C:\Program Files\Redis\redis-server.exe"
        $redisConf = "C:\Program Files\Redis\redis.windows.conf"
        if (Test-Path $redisExe) {
            $rArgs = if (Test-Path $redisConf) { @("`"$redisConf`"") } else { @() }
            Start-Process -FilePath $redisExe -ArgumentList $rArgs -WindowStyle Hidden | Out-Null
            Start-Sleep -Milliseconds 800
            $redisListener = Get-PortListenerInfo -Port 6379
            $redisStarted = $redisListener.InUse
        }
    }
    if ($redisStarted) {
        Write-Log -Level 'OK' -Message "Started Redis cache server on port 6379."
    } else {
        Write-Log -Level 'WARN' -Message "Redis server not running on port 6379; backend will use in-memory fallback."
    }
}

# -----------------------------------------------------------------------------
# 5. Start Backend (if not already running)
# -----------------------------------------------------------------------------
if ($backendIsOurs) {
    Write-Log -Level 'OK' -Message "Backend is already running on port $backendPort (PID $($backendListener.Pid))."
} else {
    Write-Log -Level 'INFO' -Message "Starting Python Flask backend on $backendUrl..."
    $env:BACKEND_PORT = "$backendPort"
    $env:BACKEND_HOST = "127.0.0.1"

    $bOut = Join-Path $logsDir "backend.log"
    $bErr = Join-Path $logsDir "backend.err.log"

    $backendProc = Start-Process -FilePath $venvPython `
        -ArgumentList @("`"$backendScript`"") `
        -WorkingDirectory $ProjectRoot `
        -RedirectStandardOutput $bOut `
        -RedirectStandardError $bErr `
        -WindowStyle Hidden `
        -PassThru

    Write-Log -Level 'INFO' -Message "Backend launched (PID $($backendProc.Id)). Waiting for /api/health..."
    if (-not (Wait-ForHttpReady -Url $backendHealthUrl -Process $backendProc -ServiceName "Backend" -TimeoutSeconds 45)) {
        if (Test-Path $bErr) {
            $tail = (Get-Content -Path $bErr -Tail 10 -ErrorAction SilentlyContinue) -join " | "
            if ($tail) { Write-Log -Level 'ERROR' -Message "Backend stderr: $tail" }
        }
        Write-Log -Level 'FIX' -Message "Attempting backend recovery by running installer repair..."
        & (Join-Path $PSScriptRoot "install.ps1") -Quiet
        if ($LASTEXITCODE -eq 0) {
            $backendProc = Start-Process -FilePath $venvPython `
                -ArgumentList @("`"$backendScript`"") `
                -WorkingDirectory $ProjectRoot `
                -RedirectStandardOutput $bOut `
                -RedirectStandardError $bErr `
                -WindowStyle Hidden `
                -PassThru
            if (-not (Wait-ForHttpReady -Url $backendHealthUrl -Process $backendProc -ServiceName "Backend" -TimeoutSeconds 45)) {
                Write-Log -Level 'ERROR' -Message "Backend failed to start after recovery. See $bErr and $logFile."
                exit 1
            }
        } else {
            exit 1
        }
    }
    Write-Log -Level 'OK' -Message "Backend is healthy at $backendHealthUrl (PID $($backendProc.Id))."
}

# -----------------------------------------------------------------------------
# 6. Start Frontend (if not already running)
# -----------------------------------------------------------------------------
if ($frontendIsOurs) {
    Write-Log -Level 'OK' -Message "Frontend is already running on port $frontendPort (PID $($frontendListener.Pid))."
} else {
    Write-Log -Level 'INFO' -Message "Starting React Vite frontend on $frontendUrl..."
    $env:BACKEND_PORT = "$backendPort"
    $env:FRONTEND_PORT = "$frontendPort"

    $fOut = Join-Path $logsDir "frontend.log"
    $fErr = Join-Path $logsDir "frontend.err.log"

    $npmCmd = (Get-Command "npm.cmd" -ErrorAction SilentlyContinue).Source
    if (-not $npmCmd) { $npmCmd = "npm" }

    $frontendProc = Start-Process -FilePath $npmCmd `
        -ArgumentList @("run", "dev", "--", "--port", "$frontendPort", "--host", "127.0.0.1") `
        -WorkingDirectory $frontendDir `
        -RedirectStandardOutput $fOut `
        -RedirectStandardError $fErr `
        -WindowStyle Hidden `
        -PassThru

    Write-Log -Level 'INFO' -Message "Frontend launched (PID $($frontendProc.Id)). Waiting for $frontendUrl..."
    if (-not (Wait-ForHttpReady -Url $frontendUrl -Process $frontendProc -ServiceName "Frontend" -TimeoutSeconds 30)) {
        if (Test-Path $fErr) {
            $tail = (Get-Content -Path $fErr -Tail 10 -ErrorAction SilentlyContinue) -join " | "
            if ($tail) { Write-Log -Level 'ERROR' -Message "Frontend stderr: $tail" }
        }
        Write-Log -Level 'ERROR' -Message "Frontend failed to start. See $fErr and $logFile."
        exit 1
    }
    Write-Log -Level 'OK' -Message "Frontend is live at $frontendUrl (PID $($frontendProc.Id))."
}

# -----------------------------------------------------------------------------
# 7. Launch Browser & Final Status
# -----------------------------------------------------------------------------
if (-not $NoBrowser) {
    Write-Log -Level 'INFO' -Message "Opening $frontendUrl in default browser..."
    Start-Process $frontendUrl
}

Write-Log -Level 'OK' -Message "Application startup complete! Frontend: $frontendUrl | Backend: $backendUrl"
exit 0

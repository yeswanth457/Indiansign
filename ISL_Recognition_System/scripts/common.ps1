# Common helper functions for ISL Recognition System installer & launcher

$script:LogFilePath = $null

function Initialize-LogFile {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [Parameter(Mandatory = $true)][string]$LogName
    )
    $logsDir = Join-Path $ProjectRoot "logs"
    if (-not (Test-Path $logsDir)) {
        New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
    }
    $script:LogFilePath = Join-Path $logsDir $LogName
    $header = "==================== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') [$LogName] ===================="
    Add-Content -Path $script:LogFilePath -Value $header -Encoding UTF8
    return $script:LogFilePath
}

function Write-Log {
    param(
        [Parameter(Mandatory = $true)][ValidateSet('INFO', 'OK', 'WARN', 'ERROR', 'FIX', 'RETRY')][string]$Level,
        [Parameter(Mandatory = $true)][string]$Message
    )
    $ts = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    $tag = "[$Level]"
    $line = "$ts $tag $Message"

    if ($script:LogFilePath) {
        try {
            Add-Content -Path $script:LogFilePath -Value $line -Encoding UTF8
        } catch {
            # Ignore file lock errors during logging
        }
    }

    $colorMap = @{
        'INFO'  = 'Cyan'
        'OK'    = 'Green'
        'WARN'  = 'Yellow'
        'ERROR' = 'Red'
        'FIX'   = 'Magenta'
        'RETRY' = 'DarkYellow'
    }

    try {
        Write-Host "$tag " -ForegroundColor $colorMap[$Level] -NoNewline
        Write-Host $Message
    } catch {
        Write-Output "$tag $Message"
    }
}

function Refresh-ProcessPath {
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $combined = @($machinePath, $userPath) -join ";"
    $env:Path = $combined
    Write-Log -Level 'INFO' -Message "Refreshed process PATH environment variable."
}

function Test-CommandExists {
    param([Parameter(Mandatory = $true)][string]$CommandName)
    return [bool](Get-Command $CommandName -ErrorAction SilentlyContinue)
}

function Get-ParsedVersion {
    param([string]$RawText)
    if (-not $RawText) { return $null }
    if ($RawText -match '(\d+)\.(\d+)\.(\d+)') {
        return [Version]::new([int]$Matches[1], [int]$Matches[2], [int]$Matches[3])
    }
    if ($RawText -match '(\d+)\.(\d+)') {
        return [Version]::new([int]$Matches[1], [int]$Matches[2], 0)
    }
    return $null
}

function Test-VersionAtLeast {
    param(
        [Version]$Current,
        [Version]$Minimum
    )
    if ($null -eq $Current) { return $false }
    return ($Current -ge $Minimum)
}

function Test-InternetAvailable {
    try {
        $req = [System.Net.WebRequest]::Create("https://pypi.org/simple/")
        $req.Method = "HEAD"
        $req.Timeout = 5000
        $resp = $req.GetResponse()
        $resp.Close()
        return $true
    } catch {
        return $false
    }
}

function Invoke-WithRetry {
    param(
        [Parameter(Mandatory = $true)][scriptblock]$Action,
        [Parameter(Mandatory = $true)][string]$Description,
        [int]$MaxAttempts = 3,
        [int]$DelaySeconds = 3
    )
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        try {
            $result = & $Action
            return $result
        } catch {
            $errMsg = $_.Exception.Message
            if ($attempt -lt $MaxAttempts) {
                Write-Log -Level 'RETRY' -Message "$Description failed (attempt $attempt/$MaxAttempts): $errMsg. Retrying in ${DelaySeconds}s..."
                Start-Sleep -Seconds $DelaySeconds
            } else {
                Write-Log -Level 'ERROR' -Message "$Description failed after $MaxAttempts attempts: $errMsg"
                throw
            }
        }
    }
}

function Install-WithWinget {
    param(
        [Parameter(Mandatory = $true)][string]$PackageId,
        [Parameter(Mandatory = $true)][string]$DisplayName
    )
    if (-not (Test-CommandExists "winget")) {
        Write-Log -Level 'ERROR' -Message "winget is not available on this system. Please install $DisplayName manually."
        return $false
    }
    Write-Log -Level 'INFO' -Message "Installing $DisplayName via winget ($PackageId)..."
    try {
        $proc = Start-Process -FilePath "winget" `
            -ArgumentList @("install", "--id", $PackageId, "-e", "--silent", "--accept-package-agreements", "--accept-source-agreements") `
            -Wait -PassThru -NoNewWindow
        if ($proc.ExitCode -eq 0) {
            Refresh-ProcessPath
            Write-Log -Level 'OK' -Message "$DisplayName installed successfully via winget."
            return $true
        } else {
            Write-Log -Level 'ERROR' -Message "winget exited with code $($proc.ExitCode) while installing $DisplayName."
            return $false
        }
    } catch {
        Write-Log -Level 'ERROR' -Message "Failed to run winget for ${DisplayName}: $($_.Exception.Message)"
        return $false
    }
}

function Read-EnvConfig {
    param([Parameter(Mandatory = $true)][string]$ProjectRoot)
    $config = @{
        "BACKEND_PORT"  = "5000"
        "FRONTEND_PORT" = "5173"
    }
    $envPath = Join-Path $ProjectRoot ".env"
    if (-not (Test-Path $envPath)) {
        $envPath = Join-Path $ProjectRoot ".env.example"
    }
    if (Test-Path $envPath) {
        foreach ($line in (Get-Content -Path $envPath -ErrorAction SilentlyContinue)) {
            $trimmed = $line.Trim()
            if (-not $trimmed -or $trimmed.StartsWith("#")) { continue }
            $parts = $trimmed.Split("=", 2)
            if ($parts.Count -eq 2) {
                $k = $parts[0].Trim()
                $v = $parts[1].Trim()
                if ($k) { $config[$k] = $v }
            }
        }
    }
    return $config
}

function Assert-PathInsideProject {
    param(
        [Parameter(Mandatory = $true)][string]$TargetPath,
        [Parameter(Mandatory = $true)][string]$ProjectRoot
    )
    $fullTarget = [System.IO.Path]::GetFullPath($TargetPath).TrimEnd('\')
    $fullRoot = [System.IO.Path]::GetFullPath($ProjectRoot).TrimEnd('\')
    if (-not $fullTarget.StartsWith($fullRoot + "\", [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Safety check failed: '$fullTarget' is outside project root '$fullRoot'."
    }
    if ($fullTarget -eq $fullRoot) {
        throw "Safety check failed: refusing destructive operation on project root itself."
    }
    return $true
}

function Get-PortListenerInfo {
    param([Parameter(Mandatory = $true)][int]$Port)
    try {
        $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($conn) {
            $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $($conn.OwningProcess)" -ErrorAction SilentlyContinue
            return [PSCustomObject]@{
                InUse       = $true
                Port        = $Port
                Pid         = [int]$conn.OwningProcess
                ProcessName = if ($proc) { $proc.Name } else { "Unknown" }
                CommandLine = if ($proc) { $proc.CommandLine } else { "" }
            }
        }
    } catch {
        # Fallback to netstat if Get-NetTCPConnection is unavailable
        $netstatLines = netstat -ano -p TCP 2>$null | Select-String ":\s*$Port\s+.*LISTENING\s+(\d+)"
        foreach ($m in $netstatLines) {
            if ($m.Matches.Count -gt 0) {
                $procId = [int]$m.Matches[0].Groups[1].Value
                $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $procId" -ErrorAction SilentlyContinue
                return [PSCustomObject]@{
                    InUse       = $true
                    Port        = $Port
                    Pid         = $procId
                    ProcessName = if ($proc) { $proc.Name } else { "Unknown" }
                    CommandLine = if ($proc) { $proc.CommandLine } else { "" }
                }
            }
        }
    }
    return [PSCustomObject]@{
        InUse       = $false
        Port        = $Port
        Pid         = 0
        ProcessName = ""
        CommandLine = ""
    }
}

function Test-IsProjectProcess {
    param(
        [Parameter(Mandatory = $true)]$ListenerInfo,
        [Parameter(Mandatory = $true)][string]$ProjectRoot
    )
    if (-not $ListenerInfo.InUse) { return $false }
    $cmd = $ListenerInfo.CommandLine
    if (-not $cmd) { return $false }
    $normalizedRoot = $ProjectRoot.Replace('/', '\')
    if ($cmd.IndexOf($normalizedRoot, [System.StringComparison]::OrdinalIgnoreCase) -ge 0) {
        return $true
    }
    if ($cmd -match 'backend[\\/]server\.py' -or $cmd -match 'isl-recognition-web') {
        return $true
    }
    return $false
}

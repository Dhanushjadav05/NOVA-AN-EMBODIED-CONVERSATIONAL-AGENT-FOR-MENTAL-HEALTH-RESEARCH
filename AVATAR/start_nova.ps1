# ==============================================================================
# NOVA MASTER SYSTEM STARTUP SCRIPT
# Automated initialization for FastAPI Backend, Multimodal Models, Unity WebGL & Researcher Dashboard
# ==============================================================================

[CmdletBinding()]
param(
    [switch]$NoBrowser,
    [int]$BackendPort = 8000,
    [int]$DashboardPort = 5173
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   NOVA MENTAL HEALTH RESEARCH SYSTEM - MASTER INTEGRATION  " -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Verify Python Environment
Write-Host "`n[1/6] Verifying Python Environment..." -ForegroundColor Yellow

$PythonCommand = Get-Command python -ErrorAction SilentlyContinue
$PythonCmd = $null

if ($PythonCommand) {
    $PythonCmd = $PythonCommand.Source
}

if (-not $PythonCmd) {
    if (Test-Path "C:\Users\dhanu\anaconda3\python.exe") {
        $PythonCmd = "C:\Users\dhanu\anaconda3\python.exe"
    } else {
        Write-Host "Python was not found on PATH. Activate your Python environment and retry." -ForegroundColor Red
        exit 1
    }
}

Write-Host "  Using Python: $PythonCmd" -ForegroundColor Green

# 2. Check Trained Model Artifacts
Write-Host "`n[2/6] Checking Multimodal Model Artifacts..." -ForegroundColor Yellow

$ModelPaths = @(
    @{ Name = "Audio Baseline (64D)"; Path = "C:\Users\dhanu\OneDrive\Documents\NOVA_Audio_Model\models\nova_audio_baseline.joblib" },
    @{ Name = "Face Model (AU 35D)"; Path = "C:\Users\dhanu\OneDrive\Documents\Nova_Face_Model\Nova Face Model\models\best_model.joblib" },
    @{ Name = "Gaze Model V2 (Participant)"; Path = "C:\Users\dhanu\OneDrive\Documents\NOVA_Gaze_Model\models\nova_gaze_v2.joblib" },
    @{ Name = "Fusion Transformer (.pt)"; Path = (Join-Path $ScriptDir "backend\data\models\nova_fusion_transformer.pt") },
    @{ Name = "Adaptive RL Policy (.json)"; Path = (Join-Path $ScriptDir "backend\data\models\nova_rl_policy.json") }
)

foreach ($m in $ModelPaths) {
    if (Test-Path $m.Path) {
        Write-Host "  [+] $($m.Name): File found" -ForegroundColor Green
    } else {
        Write-Host "  [!] $($m.Name): Not found at $($m.Path)" -ForegroundColor DarkYellow
        Write-Host "      The backend may need to use a fallback or provisional mode." -ForegroundColor DarkYellow
    }
}

# 3. Verify Unity WebGL Avatar Build
Write-Host "`n[3/6] Verifying Unity WebGL Avatar Build..." -ForegroundColor Yellow

$UnityWasm = Join-Path $ScriptDir "dashboard\public\unity\Build\unity.wasm"
$UnityData = Join-Path $ScriptDir "dashboard\public\unity\Build\unity.data"
$UnityHtml = Join-Path $ScriptDir "dashboard\public\unity\index.html"

if ((Test-Path $UnityWasm) -and (Test-Path $UnityData) -and (Test-Path $UnityHtml)) {
    $WasmSize = (Get-Item $UnityWasm).Length / 1MB
    $DataSize = (Get-Item $UnityData).Length / 1MB

    Write-Host "  [+] Unity WebGL files found: Wasm ($([math]::Round($WasmSize, 1)) MB), Data ($([math]::Round($DataSize, 1)) MB)" -ForegroundColor Green
} else {
    Write-Host "  [!] Expected Unity WebGL files are missing." -ForegroundColor Red
    Write-Host "      Check dashboard\public\unity and the actual Unity build output." -ForegroundColor Yellow
}

# 4. Start FastAPI Backend
Write-Host "`n[4/6] Initializing FastAPI Backend on port $BackendPort..." -ForegroundColor Yellow

$BackendBusy = Get-NetTCPConnection -LocalPort $BackendPort -State Listen -ErrorAction SilentlyContinue

if ($BackendBusy) {
    Write-Host "  A process is already listening on port $BackendPort. Will check its health." -ForegroundColor Cyan
} else {
    $BackendDir = Join-Path $ScriptDir "backend"

    if (-not (Test-Path $BackendDir)) {
        Write-Host "Backend directory not found: $BackendDir" -ForegroundColor Red
        exit 1
    }

    $BackendProcess = Start-Process -FilePath $PythonCmd `
        -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$BackendPort") `
        -WorkingDirectory $BackendDir `
        -PassThru

    Write-Host "  Backend process launched (PID: $($BackendProcess.Id)). Waiting for health check..." -ForegroundColor Green
}

# 5. Wait for Backend Health
$MaxRetries = 20
$BackendHealthy = $false
$HealthRes = $null

for ($i = 1; $i -le $MaxRetries; $i++) {
    try {
        $HealthRes = Invoke-RestMethod `
            -Uri "http://127.0.0.1:$BackendPort/health" `
            -Method Get `
            -TimeoutSec 2 `
            -ErrorAction Stop

        if ($HealthRes.status -eq "ok") {
            $BackendHealthy = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 800
    }
}

if (-not $BackendHealthy) {
    Write-Host "Backend health check failed at http://127.0.0.1:$BackendPort/health" -ForegroundColor Red
    Write-Host "Check backend dependencies, startup logs, and whether the port is used by another application." -ForegroundColor Yellow
    exit 1
}

$SystemId = "NOVA"

if ($HealthRes.system_id) {
    $SystemId = [string]$HealthRes.system_id
}

Write-Host "  [+] FastAPI Backend Healthy (System ID: $SystemId)" -ForegroundColor Green

# 6. Start Researcher Dashboard
Write-Host "`n[5/6] Initializing Researcher Dashboard on port $DashboardPort..." -ForegroundColor Yellow

$DashboardBusy = Get-NetTCPConnection -LocalPort $DashboardPort -State Listen -ErrorAction SilentlyContinue

if ($DashboardBusy) {
    Write-Host "  A process is already listening on dashboard port $DashboardPort." -ForegroundColor Cyan
} else {
    $DashboardDir = Join-Path $ScriptDir "dashboard"

    if (-not (Test-Path $DashboardDir)) {
        Write-Host "Dashboard directory not found: $DashboardDir" -ForegroundColor Red
        exit 1
    }

    $NpmCommand = Get-Command npm -ErrorAction SilentlyContinue
    $NpmCmd = $null

    if ($NpmCommand) {
        $NpmCmd = $NpmCommand.Source
    }

    if (-not $NpmCmd) {
        Write-Host "npm was not found. Install Node.js or add npm to PATH." -ForegroundColor Red
        exit 1
    }

    $DashProcess = Start-Process -FilePath $NpmCmd `
        -ArgumentList @("run", "dev", "--", "--port", "$DashboardPort", "--host", "127.0.0.1") `
        -WorkingDirectory $DashboardDir `
        -PassThru

    Write-Host "  Dashboard process launched (PID: $($DashProcess.Id))." -ForegroundColor Green
}

# Wait briefly for dashboard server
$DashboardReady = $false

for ($i = 1; $i -le 20; $i++) {
    try {
        $DashboardResponse = Invoke-WebRequest `
            -Uri "http://127.0.0.1:$DashboardPort" `
            -TimeoutSec 2 `
            -UseBasicParsing `
            -ErrorAction Stop

        if ($DashboardResponse.StatusCode -ge 200 -and $DashboardResponse.StatusCode -lt 500) {
            $DashboardReady = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

Write-Host "`n[6/6] Startup Summary" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan

if ($DashboardReady) {
    Write-Host "  [+] Dashboard responds to HTTP requests." -ForegroundColor Green
} else {
    Write-Host "  [!] Dashboard did not respond during the startup check." -ForegroundColor Yellow
    Write-Host "      Check the dashboard terminal and npm dependencies." -ForegroundColor Yellow
}

Write-Host "  * RESEARCHER DASHBOARD : http://localhost:$DashboardPort" -ForegroundColor White
Write-Host "  * FASTAPI BACKEND      : http://localhost:$BackendPort" -ForegroundColor White
Write-Host "  * SWAGGER API DOCS     : http://localhost:$BackendPort/docs" -ForegroundColor White
Write-Host "  * UNITY AVATAR         : http://localhost:$DashboardPort/unity/index.html" -ForegroundColor White
Write-Host "============================================================" -ForegroundColor Cyan

if (-not $NoBrowser -and $DashboardReady) {
    Start-Process "http://localhost:$DashboardPort"
}
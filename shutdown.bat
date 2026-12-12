@echo off
setlocal EnableExtensions
title ASTRA - Stop Server

pushd "%~dp0"
if errorlevel 1 (
    echo ERROR: Could not open the project folder.
    pause
    exit /b 1
)

set "ASTRA_PROJECT_DIR=%CD%"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference = 'Stop'; ^
$root = $env:ASTRA_PROJECT_DIR; ^
$pythonFile = Join-Path $root '.venv\Scripts\python.exe'; ^
$stateDir = Join-Path $root '.astra'; ^
$pidFile = Join-Path $stateDir 'server.pid'; ^
if (-not (Test-Path -LiteralPath $pidFile)) { ^
  Write-Host 'No ASTRA server PID file was found. The server may already be stopped.'; ^
  Write-Host 'No other application will be stopped.'; ^
  exit 0; ^
} ^
$serverId = 0; ^
$rawPid = (Get-Content -LiteralPath $pidFile -Raw).Trim(); ^
if (-not [int]::TryParse($rawPid, [ref]$serverId)) { ^
  Remove-Item -LiteralPath $pidFile -Force; ^
  Write-Host 'Removed an invalid ASTRA PID file. No process was stopped.'; ^
  exit 0; ^
} ^
$target = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $serverId) -ErrorAction SilentlyContinue; ^
if (-not $target) { ^
  Remove-Item -LiteralPath $pidFile -Force; ^
  Write-Host 'ASTRA is already stopped. Removed the stale PID file.'; ^
  exit 0; ^
} ^
$expectedPython = $null; ^
if (Test-Path -LiteralPath $pythonFile) { $expectedPython = (Resolve-Path -LiteralPath $pythonFile).Path; } ^
$isAstra = $expectedPython -and $target.ExecutablePath -ieq $expectedPython -and $target.CommandLine -like '*uvicorn*' -and $target.CommandLine -like '*astra.api:app*' -and $target.CommandLine -like '*--port 8000*'; ^
if (-not $isAstra) { ^
  Remove-Item -LiteralPath $pidFile -Force; ^
  Write-Host ('PID ' + $serverId + ' no longer belongs to this ASTRA server.'); ^
  Write-Host 'The process was not stopped; no unrelated application was touched.'; ^
  exit 0; ^
} ^
Write-Host ('Stopping ASTRA server (PID ' + $serverId + ')...'); ^
Stop-Process -Id $serverId -Force; ^
$stillRunning = $true; ^
for ($i = 0; $i -lt 20; $i++) { ^
  Start-Sleep -Milliseconds 500; ^
  $check = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $serverId) -ErrorAction SilentlyContinue; ^
  if (-not $check) { $stillRunning = $false; break; } ^
} ^
if ($stillRunning) { ^
  Write-Host 'ERROR: Windows did not confirm that the ASTRA process stopped.'; ^
  exit 1; ^
} ^
Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue; ^
Write-Host 'ASTRA server stopped successfully.'; ^
Write-Host 'The server logs have been kept in .astra\logs.'";
set "ASTRA_EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%ASTRA_EXIT_CODE%"=="0" (
    echo Shutdown did not complete successfully.
)
pause
popd
exit /b %ASTRA_EXIT_CODE%

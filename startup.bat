@echo off
setlocal EnableExtensions
title ASTRA - Start Server

pushd "%~dp0"
if errorlevel 1 (
    echo ERROR: Could not open the project folder.
    pause
    exit /b 1
)

set "ASTRA_PROJECT_DIR=%CD%"
set "ASTRA_HOST=127.0.0.1"
set "ASTRA_PORT=8000"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: The Python virtual environment was not found.
    echo.
    echo First complete the project setup:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\activate
    echo   python -m pip install -r requirements.txt
    echo.
    pause
    popd
    exit /b 1
)

echo Starting ASTRA server...
echo Project: %ASTRA_PROJECT_DIR%
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference = 'Stop'; ^
$root = $env:ASTRA_PROJECT_DIR; ^
$python = (Resolve-Path -LiteralPath (Join-Path $root '.venv\Scripts\python.exe')).Path; ^
$stateDir = Join-Path $root '.astra'; ^
$logDir = Join-Path $stateDir 'logs'; ^
New-Item -ItemType Directory -Path $logDir -Force | Out-Null; ^
$pidFile = Join-Path $stateDir 'server.pid'; ^
$stdout = Join-Path $logDir 'server.out.log'; ^
$stderr = Join-Path $logDir 'server.err.log'; ^
if (Test-Path -LiteralPath $pidFile) { ^
  $oldId = 0; ^
  $rawPid = (Get-Content -LiteralPath $pidFile -Raw).Trim(); ^
  if ([int]::TryParse($rawPid, [ref]$oldId)) { ^
    $oldProcess = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $oldId) -ErrorAction SilentlyContinue; ^
    if ($oldProcess -and $oldProcess.ExecutablePath -ieq $python -and $oldProcess.CommandLine -like '*uvicorn*' -and $oldProcess.CommandLine -like '*astra.api:app*' -and $oldProcess.CommandLine -like ('*--port ' + $env:ASTRA_PORT + '*')) { ^
      Write-Host ('ASTRA is already running. PID: ' + $oldId); ^
      Write-Host ('Open: http://' + $env:ASTRA_HOST + ':' + $env:ASTRA_PORT); ^
      exit 0; ^
    } ^
  } ^
  Remove-Item -LiteralPath $pidFile -Force; ^
} ^
$listener = $null; ^
if (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue) { ^
  $listener = Get-NetTCPConnection -LocalPort ([int]$env:ASTRA_PORT) -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1; ^
} ^
if ($listener) { ^
  $listeningProcess = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $listener.OwningProcess) -ErrorAction SilentlyContinue; ^
  if ($listeningProcess -and $listeningProcess.ExecutablePath -ieq $python -and $listeningProcess.CommandLine -like '*uvicorn*' -and $listeningProcess.CommandLine -like '*astra.api:app*') { ^
    Set-Content -LiteralPath $pidFile -Value $listener.OwningProcess -Encoding ASCII; ^
    Write-Host ('ASTRA is already running. PID: ' + $listener.OwningProcess); ^
    Write-Host ('Open: http://' + $env:ASTRA_HOST + ':' + $env:ASTRA_PORT); ^
    exit 0; ^
  } ^
  Write-Host ('ERROR: Port ' + $env:ASTRA_PORT + ' is already in use (PID ' + $listener.OwningProcess + ').'); ^
  Write-Host 'Close the other application or change ASTRA_PORT in startup.bat.'; ^
  exit 1; ^
} ^
$process = Start-Process -FilePath $python -ArgumentList @('-m', 'uvicorn', 'astra.api:app', '--host', $env:ASTRA_HOST, '--port', $env:ASTRA_PORT) -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru; ^
Set-Content -LiteralPath $pidFile -Value $process.Id -Encoding ASCII; ^
$deadline = (Get-Date).AddSeconds(30); ^
$ready = $false; ^
while ((Get-Date) -lt $deadline) { ^
  Start-Sleep -Seconds 1; ^
  $process.Refresh(); ^
  if ($process.HasExited) { break; } ^
  $client = New-Object System.Net.Sockets.TcpClient; ^
  try { $client.Connect($env:ASTRA_HOST, [int]$env:ASTRA_PORT); $ready = $true; } catch { } finally { $client.Close(); } ^
  if ($ready) { break; } ^
} ^
$process.Refresh(); ^
if ($ready) { ^
  Write-Host 'ASTRA server started successfully.'; ^
  Write-Host ('Open: http://' + $env:ASTRA_HOST + ':' + $env:ASTRA_PORT); ^
  Write-Host ('Server PID: ' + $process.Id); ^
  Write-Host ('Logs: ' + $logDir); ^
} elseif ($process.HasExited) { ^
  Remove-Item -LiteralPath $pidFile -Force -ErrorAction SilentlyContinue; ^
  Write-Host 'ERROR: The ASTRA server stopped during startup.'; ^
  if (Test-Path -LiteralPath $stderr) { Get-Content -LiteralPath $stderr -Tail 25; } ^
  exit 1; ^
} else { ^
  Write-Host 'The ASTRA process is running, but port 8000 did not respond within 30 seconds.'; ^
  Write-Host ('Check the startup logs: ' + $stderr); ^
  Write-Host ('Server PID: ' + $process.Id); ^
}";
set "ASTRA_EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%ASTRA_EXIT_CODE%"=="0" (
    echo Startup did not complete successfully.
) 
pause
popd
exit /b %ASTRA_EXIT_CODE%

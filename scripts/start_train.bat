@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0.."

set "CPU_PCT=%~1"
if "%CPU_PCT%"=="" set "CPU_PCT=50"

echo ==================================================
echo   TetrisBot - Start / Resume Training (CPU %CPU_PCT%%%)
echo   Repo: %CD%
echo ==================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command "$d = @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match '^python|^py\.exe' -and $_.CommandLine -match 'live-dashboard\.py' }).Count; exit $d"
if %ERRORLEVEL% EQU 0 (
    echo [1/2] Starting Live Dashboard...
    start "TetrisBot Dashboard" cmd /k "cd /d ""%CD%"" && py -3.12 tools\live-dashboard.py --host 0.0.0.0 --port 8765 --run-dir runs --live runs\live.jsonl"
) else (
    echo [1/2] Live Dashboard is already running - skipping duplicate launch.
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "$t = @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match '^python|^py\.exe' -and $_.CommandLine -match 'train-loop\.py' }).Count; exit $t"
if %ERRORLEVEL% EQU 0 (
    echo [2/2] Starting Training Loop (CPU cap %CPU_PCT%%%, auto-resume without --clean)...
    start "TetrisBot Training (CPU %CPU_PCT%%%)" cmd /k "cd /d ""%CD%"" && py -3.12 tools\train-loop.py --arena-mode zzz --cpu-pct %CPU_PCT% --replay-window 16 --rounds 240 --gen-games 24 --gen-pieces 320 --gen-budget 450 --eval-games 20 --eval-ms 100 --epochs 32 --batch-groups 2048 --run-dir runs"
) else (
    echo [2/2] Training Loop is already running - skipping duplicate launch.
)

echo.
for /f "usebackq delims=" %%I in (`powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $s = New-Object System.Net.Sockets.UdpClient; $s.Connect('8.8.8.8', 80); $ip = $s.Client.LocalEndPoint.Address.ToString(); $s.Close(); $ip } catch { '127.0.0.1' }"`) do set "LAN_IP=%%I"
echo Dashboard (Local): http://127.0.0.1:8765/
echo Dashboard (LAN)  : http://%LAN_IP%:8765/
echo.
echo [Note] Automatically resumes from saved shards, champ.nnue/champ.pt, and locked_gates.
echo [Note] To safely pause before shutting down PC, double-click scripts\pause_train.bat.
echo.
pause

@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

echo ==================================================
echo   TetrisBot - Safe Pause Before Shutdown
echo   Repo: %CD%
echo ==================================================
echo.

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$targets = Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and ($_.Name -match 'bot_experiment|zzz_worker_x86|tetris_ai_server' -or ($_.Name -match '^python|^py\.exe' -and $_.CommandLine -match 'train-loop\.py|live-dashboard\.py')) }; " ^
  "if ($targets) { " ^
  "  Write-Host ('Stopping ' + @($targets).Count + ' training/dashboard process(es)...'); " ^
  "  $targets | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; " ^
  "} else { " ^
  "  Write-Host 'No running training/dashboard processes found.'; " ^
  "} " ^
  "Start-Sleep -Milliseconds 500; " ^
  "Get-Process zzz_worker_x86, bot_experiment -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; " ^
  "Start-Sleep -Milliseconds 200; " ^
  "Remove-Item 'runs\zzz_pool_v6\.tmp_*' -Force -ErrorAction SilentlyContinue; " ^
  "$orph = @(Get-Process zzz_worker_x86 -ErrorAction SilentlyContinue).Count; " ^
  "$shards = @(Get-ChildItem 'runs\zzz_pool_v6\shard_*.bin' -ErrorAction SilentlyContinue).Count; " ^
  "Write-Host ('ORPHAN_ZZZ_WORKERS=' + $orph); " ^
  "Write-Host ('SAVED_SHARDS=' + $shards + ' (runs\zzz_pool_v6)'); " ^
  "$evoPath = 'runs\evolution_state.json'; " ^
  "if (Test-Path $evoPath) { " ^
  "  $evo = Get-Content $evoPath -Raw -Encoding UTF8 | ConvertFrom-Json; " ^
  "  $locked = if ($evo.locked_gates) { ($evo.locked_gates -join ', ') } else { 'none' }; " ^
  "  Write-Host ('SAVED_STATE: stage=' + $evo.stage + ' champ_round=' + $evo.champ_round + ' best_score=' + $evo.best_score + ' elo=' + $evo.elo); " ^
  "  Write-Host ('LOCKED_GATES: ' + $locked); " ^
  "} else { " ^
  "  Write-Host 'SAVED_STATE: evolution_state.json not created yet (shards preserved).'; " ^
  "} " ^
  "if ($orph -eq 0) { Write-Host '[OK] Safe to shut down PC. Double-click scripts\start_train.bat tomorrow to resume.' } else { Write-Host '[WARN] Some worker processes may still be exiting; please wait a moment and re-run.' }"

echo.
pause

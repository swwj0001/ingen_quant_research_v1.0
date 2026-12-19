@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "MODE=%~1"
if not defined MODE set "MODE=check"
if /i "%MODE%"=="holdout" (
  echo Use the dedicated Python command only after a reviewed freeze.
  exit /b 2
)
uv run --locked python scripts\run_week7.py "%MODE%"
exit /b %errorlevel%

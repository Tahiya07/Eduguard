@echo off
setlocal EnableExtensions
cd /d "%~dp0" || goto :fail

rem Rebuilds launcher, frontend and backend code inside an existing dist\EduGuard package.
rem It preserves .env, local access codes, sessions, uploaded documents and model files.
rem Usage: update_dist.bat [--no-pause]

set "NO_PAUSE=%~1"
set "PY=.venv-build\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
set "STAGE=build\update_dist"

echo ========================================
echo     Updating EduGuard frontend/backend
echo ========================================

if not exist "%PY%" (
    echo ERROR: no Python environment found ^(.venv-build or .venv^).
    goto :fail
)
"%PY%" -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo ERROR: PyInstaller is missing from %PY%.
    echo Install it with: %PY% -m pip install pyinstaller
    goto :fail
)
if not exist "frontend\node_modules\next\dist\bin\next" (
    echo ERROR: Frontend dependencies are missing. Run: cd frontend ^&^& npm ci
    goto :fail
)
if not exist "dist\EduGuard\EduGuard.exe" (
    echo ERROR: dist\EduGuard\EduGuard.exe not found. Run build_exe.bat first.
    goto :fail
)
if not exist "dist\EduGuard\.env" (
    echo ERROR: dist\EduGuard\.env not found. Run build_exe.bat first.
    goto :fail
)
if not exist "dist\EduGuard\_internal" (
    echo ERROR: dist\EduGuard\_internal not found. Run build_exe.bat first.
    goto :fail
)

rem Updating a running app can leave the frontend and backend on different versions.
tasklist /FI "IMAGENAME eq EduGuard.exe" /NH | find /I "EduGuard.exe" >nul
if not errorlevel 1 (
    echo ERROR: Close EduGuard before updating, then run this script again.
    goto :fail
)
tasklist /FI "IMAGENAME eq EduGuardBackend.exe" /NH | find /I "EduGuardBackend.exe" >nul
if not errorlevel 1 (
    echo ERROR: Close EduGuardBackend before updating, then run this script again.
    goto :fail
)

echo [1/5] Building the standalone frontend...
set "NEXT_PUBLIC_API_URL=http://127.0.0.1:8000"
set "NEXT_TELEMETRY_DISABLED=1"
pushd frontend
call npm run build
if errorlevel 1 (
    popd
    echo ERROR: npm run build failed.
    goto :fail
)
popd
if not exist "frontend\.next\standalone\server.js" (
    echo ERROR: Next.js standalone server was not produced.
    goto :fail
)

echo [2/5] Building the backend into staging...
if not exist "%STAGE%\dist" mkdir "%STAGE%\dist"
if not exist "%STAGE%\work" mkdir "%STAGE%\work"
"%PY%" -m PyInstaller --noconfirm "EduGuardBackend.spec" --distpath "%STAGE%\dist" --workpath "%STAGE%\work"
if errorlevel 1 (
    echo ERROR: PyInstaller backend build failed. Existing package is unchanged.
    goto :fail
)
if not exist "%STAGE%\dist\EduGuardBackend\EduGuardBackend.exe" (
    echo ERROR: Staged EduGuardBackend.exe was not produced.
    goto :fail
)
if not exist "%STAGE%\dist\EduGuardBackend\_internal" (
    echo ERROR: Staged backend libraries are missing.
    goto :fail
)

echo [3/5] Building the launcher into staging...
if not exist "%STAGE%\launcher-dist" mkdir "%STAGE%\launcher-dist"
if not exist "%STAGE%\launcher-work" mkdir "%STAGE%\launcher-work"
"%PY%" -m PyInstaller --noconfirm "EduGuard.spec" --distpath "%STAGE%\launcher-dist" --workpath "%STAGE%\launcher-work"
if errorlevel 1 (
    echo ERROR: PyInstaller launcher build failed. Existing package is unchanged.
    goto :fail
)
if not exist "%STAGE%\launcher-dist\EduGuard\EduGuard.exe" (
    echo ERROR: Staged EduGuard.exe was not produced.
    goto :fail
)
if not exist "%STAGE%\launcher-dist\EduGuard\_internal" (
    echo ERROR: Staged launcher libraries are missing.
    goto :fail
)

echo [4/5] Updating package launcher, frontend and backend...
copy /Y "%STAGE%\launcher-dist\EduGuard\EduGuard.exe" "dist\EduGuard\EduGuard.exe" >nul
if errorlevel 1 goto :fail
robocopy "%STAGE%\launcher-dist\EduGuard\_internal" "dist\EduGuard\_internal" /MIR /NFL /NDL /NJH /NJS /NC /NS /NP
if errorlevel 8 goto :fail
robocopy "frontend\.next\standalone" "dist\EduGuard\frontend\.next\standalone" /MIR /NFL /NDL /NJH /NJS /NC /NS /NP
if errorlevel 8 (
    echo ERROR: Could not update the standalone frontend.
    goto :fail
)
robocopy "%STAGE%\dist\EduGuardBackend" "dist\EduGuard\backend" /MIR /NFL /NDL /NJH /NJS /NC /NS /NP
if errorlevel 8 (
    echo ERROR: Could not update the backend. Close EduGuard and retry.
    goto :fail
)
rem The app serves public assets from the standalone tree; this old copy is redundant.
if exist "dist\EduGuard\frontend\public" rmdir /s /q "dist\EduGuard\frontend\public"
rem Remove the legacy backend executable after the replacement folder is in place.
if exist "dist\EduGuard\EduGuardBackend.exe" del /f /q "dist\EduGuard\EduGuardBackend.exe"

echo [5/5] Checking package files and preserved local settings...
for %%F in (
    "EduGuard.exe"
    "node.exe"
    "backend\EduGuardBackend.exe"
    "backend\_internal"
    "frontend\.next\standalone\server.js"
    "frontend\.next\standalone\.next\static"
    "frontend\.next\standalone\public"
    ".env"
) do (
    if not exist "dist\EduGuard\%%~F" (
        echo ERROR: missing from package: dist\EduGuard\%%~F
        goto :fail
    )
)

echo.
echo UPDATE COMPLETED. Frontend and backend code are current.
echo Local settings, access codes, user data, and models were preserved.
echo Start: dist\EduGuard\EduGuard.exe
if /i not "%NO_PAUSE%"=="--no-pause" pause
exit /b 0

:fail
echo.
echo UPDATE FAILED.
if /i not "%NO_PAUSE%"=="--no-pause" pause
exit /b 1

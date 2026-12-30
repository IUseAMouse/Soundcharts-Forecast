@echo off
setlocal
title Soundcharts Forecast
cd /d "%~dp0"

rem Everything goes into this one folder: no Python, no git, no admin rights needed.
set "APP_HOME=%LOCALAPPDATA%\SoundchartsForecast"
set "UV_PROJECT_ENVIRONMENT=%APP_HOME%\venv"
set "UV_UNMANAGED_INSTALL=%APP_HOME%\uv"
set "UV=%APP_HOME%\uv\uv.exe"
set "PYTHONUTF8=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

if not exist "pyproject.toml" goto not_extracted
if exist "%UV%" goto runtime

echo Premiere utilisation : installation en cours, gardez cette fenetre ouverte.
echo Cela peut prendre plusieurs minutes selon votre connexion.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/0.6.3/install.ps1 | iex"
if not exist "%UV%" goto failed

:runtime
rem PyTorch needs the Microsoft Visual C++ runtime, present on most computers.
if exist "%SystemRoot%\System32\vcruntime140_1.dll" if exist "%SystemRoot%\System32\msvcp140.dll" goto sync
echo Installation du composant Microsoft Visual C++ : acceptez la demande de Windows.
winget install --id Microsoft.VCRedist.2015+.x64 -e --accept-package-agreements --accept-source-agreements

:sync
echo Verification de l'installation...
"%UV%" sync --frozen --no-install-project --python 3.12
if errorlevel 1 goto failed

"%UV_PROJECT_ENVIRONMENT%\Scripts\python.exe" run.py
if errorlevel 1 goto failed
goto end

:not_extracted
echo Le dossier est encore compresse.
echo Faites un clic droit sur le fichier .zip, "Extraire tout", puis relancez run.bat depuis le dossier extrait.
goto end

:failed
echo.
echo L'application n'a pas pu demarrer. Verifiez votre connexion Internet et relancez run.bat.
echo Si cela continue, envoyez une photo de cette fenetre a la personne qui vous a donne l'application.

:end
echo.
pause

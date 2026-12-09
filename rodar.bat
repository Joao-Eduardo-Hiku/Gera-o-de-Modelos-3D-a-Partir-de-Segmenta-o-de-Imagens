
@echo off
setlocal

cd /d "%~dp0"

call .venv\Scripts\activate.bat

set "PYTHONPATH=%CD%\src"

rem Localiza automaticamente o Octave
set "OCTAVE_EXECUTABLE="

for /f "delims=" %%i in ('where.exe octave-cli 2^>nul') do (
    if not defined OCTAVE_EXECUTABLE set "OCTAVE_EXECUTABLE=%%i"
)

if not defined OCTAVE_EXECUTABLE (
    echo ERRO: Octave nao encontrado no PATH.
    exit /b 1
)

echo Octave localizado: %OCTAVE_EXECUTABLE%

python %*

endlocal
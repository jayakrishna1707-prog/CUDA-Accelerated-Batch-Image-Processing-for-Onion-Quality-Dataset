
@echo off
setlocal EnableExtensions

title CUDA Onion Image Processing

echo ==========================================
echo   CUDA Batch Image Processing
echo ==========================================
echo.

REM Check command-line arguments
if "%~1"=="" goto :usage
if "%~2"=="" goto :usage

set "INPUT_DIR=%~1"
set "OUTPUT_DIR=%~2"
set "EXE=build\Release\image_processor.exe"

REM Check input directory
if not exist "%INPUT_DIR%\" (
    echo ERROR: Input directory does not exist.
    echo Path: %INPUT_DIR%
    exit /b 1
)

REM Check executable
if not exist "%EXE%" (
    echo ERROR: CUDA executable not found.
    echo Please build the project first.
    echo.
    echo Run:
    echo cmake -S . -B build
    echo cmake --build build --config Release
    exit /b 1
)

REM Create output directory
if not exist "%OUTPUT_DIR%" (
    mkdir "%OUTPUT_DIR%"
)

echo Input folder : %INPUT_DIR%
echo Output folder: %OUTPUT_DIR%
echo.
echo Starting CUDA image processing...
echo ==========================================
echo.

REM Execute CUDA application
"%EXE%" --input "%INPUT_DIR%" --output "%OUTPUT_DIR%"

if errorlevel 1 (
    echo.
    echo ERROR: Image processing failed.
    exit /b 1
)

echo.
echo ==========================================
echo   Processing completed successfully!
echo ==========================================
echo Results saved in: %OUTPUT_DIR%

exit /b 0

:usage
echo Usage:
echo   run.bat INPUT_FOLDER OUTPUT_FOLDER
echo.
echo Example:
echo   run.bat dataset output
exit /b 1

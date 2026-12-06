

@echo off
setlocal

if "%~2"=="" (
    echo Usage: run.bat INPUT_FOLDER OUTPUT_FOLDER
    exit /b 1
)

if not exist build\image_processor.exe (
    echo Error: Build the project first.
    exit /b 1
)

build\image_processor.exe --input "%~1" --output "%~2"

endlocal

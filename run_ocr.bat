@echo off
chcp 65001 > nul
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if defined PYTHONPATH (
    set "PYTHONPATH=%SCRIPT_DIR%;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%SCRIPT_DIR%"
)

echo ============================================================
echo   Strata + Qwen4-35B-A3B 日本語書籍 OCR ランチャー
echo ============================================================
echo.

rem --- Python 実行環境の検出 (.venv 優先) ---
set "PYTHON_EXE="
set "PYTHON_ARGS="
if exist "%SCRIPT_DIR%.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"
    goto :python_ready
)
where python > nul 2>&1
if not errorlevel 1 (
    set "PYTHON_EXE=python"
    goto :python_ready
)
where py > nul 2>&1
if not errorlevel 1 (
    set "PYTHON_EXE=py"
    set "PYTHON_ARGS=-3"
    goto :python_ready
)

echo [エラー] Python が見つかりません。
echo 以下のコマンドで仮想環境を作成し、依存パッケージをインストールしてください:
echo   python -m venv .venv
echo   .venv\Scripts\activate
echo   pip install -r requirements.txt
echo.
pause
exit /b 1

:python_ready
echo [使用 Python] "%PYTHON_EXE%" %PYTHON_ARGS%
echo.

rem --- 対象フォルダの取得 (ドラッグ&ドロップ対応 / ダイアログ / 手入力) ---
set "TARGET_DIR=%~1"
if defined TARGET_DIR goto :validate_folder

:select_folder_menu
echo 対象フォルダが指定されていません。指定方法を選択してください:
echo   [1] Windows フォルダ選択ダイアログを開く (Enter で選択)
echo   [2] フォルダパスを手入力する
echo.
set "INPUT_METHOD="
set /p "INPUT_METHOD=番号を入力 [1]: "
if not defined INPUT_METHOD set "INPUT_METHOD=1"
if "%INPUT_METHOD%"=="1" goto :pick_dialog
if "%INPUT_METHOD%"=="2" goto :pick_manual
echo 無効な選択です。1 または 2 を入力してください。
echo.
goto :select_folder_menu

:pick_dialog
echo フォルダ選択ダイアログを開いています...
set "TARGET_DIR="
set "TMP_PICK=%TEMP%\strata_ocr_pick_%RANDOM%.txt"
if exist "%TMP_PICK%" del /q "%TMP_PICK%" > nul 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -STA -Command "Add-Type -AssemblyName System.Windows.Forms; $f=New-Object System.Windows.Forms.Form; $f.TopMost=$true; $d=New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description='OCR対象の画像フォルダを選択してください'; $d.ShowNewFolderButton=$false; if($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK){[System.IO.File]::WriteAllText($env:TMP_PICK, $d.SelectedPath, [System.Text.UTF8Encoding]::new($false))}"
if exist "%TMP_PICK%" (
    set /p "TARGET_DIR=" < "%TMP_PICK%"
    del /q "%TMP_PICK%" > nul 2>&1
)
if defined TARGET_DIR goto :validate_folder
echo.
echo フォルダ選択がキャンセルされました。パスを手入力するか、空のまま Enter で終了します。

:pick_manual
set "TARGET_DIR="
set /p "TARGET_DIR=対象フォルダのパスを入力してください: "
if not defined TARGET_DIR goto :cancelled

:validate_folder
if defined TARGET_DIR set "TARGET_DIR=%TARGET_DIR:"=%"
call :normalize_dir
if not defined TARGET_DIR goto :cancelled
if not exist "%TARGET_DIR%\." (
    echo.
    echo [エラー] 指定されたフォルダが見つかりません: "%TARGET_DIR%"
    echo もう一度フォルダを指定してください。
    echo.
    goto :select_folder_menu
)

echo.
echo [対象フォルダ] %TARGET_DIR%
echo.

rem --- モデル選択メニュー ---
:select_model
echo 使用するモデルを選択してください:
echo   [1] ud-iq3_xxs (デフォルト)
echo   [2] iq3_xxs (ISTA-DASLab GSQ-RCO-IQ3_XXS)
echo.
set "MODEL_CHOICE="
set /p "MODEL_CHOICE=番号を入力 [1]: "
if not defined MODEL_CHOICE set "MODEL_CHOICE=1"
if "%MODEL_CHOICE%"=="1" (
    set "MODEL=ud-iq3_xxs"
    goto :select_server_mode
)
if "%MODEL_CHOICE%"=="2" (
    set "MODEL=iq3_xxs"
    goto :select_server_mode
)
echo 無効な選択です。1 または 2 を入力してください。
echo.
goto :select_model

rem --- Strata サーバー接続方式メニュー ---
:select_server_mode
echo.
echo Strata サーバーの起動方式を選択してください:
echo   [1] Strata を自動起動・切替して実行 (デフォルト)
echo   [2] 起動済みの Strata サーバーに接続 (--no-launch)
echo.
set "SERVER_CHOICE="
set /p "SERVER_CHOICE=番号を入力 [1]: "
if not defined SERVER_CHOICE set "SERVER_CHOICE=1"
if "%SERVER_CHOICE%"=="1" (
    set "EXTRA_ARGS="
    goto :run_ocr
)
if "%SERVER_CHOICE%"=="2" (
    set "EXTRA_ARGS=--no-launch"
    goto :run_ocr
)
echo 無効な選択です。1 または 2 を入力してください。
echo.
goto :select_server_mode

:run_ocr
echo.
echo ------------------------------------------------------------
echo   実行コマンド:
echo   "%PYTHON_EXE%" %PYTHON_ARGS% -m strata_ocr ocr "%TARGET_DIR%" --model %MODEL% %EXTRA_ARGS%
echo ------------------------------------------------------------
echo.

"%PYTHON_EXE%" %PYTHON_ARGS% -m strata_ocr ocr "%TARGET_DIR%" --model %MODEL% %EXTRA_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo [完了] OCR 処理が正常に終了しました。
    echo   出力先: %TARGET_DIR%
) else (
    echo [エラー] OCR 処理が終了コード %EXIT_CODE% で終了しました。
)
echo.
pause
exit /b %EXIT_CODE%

:cancelled
echo キャンセルされました。
echo.
pause
exit /b 1

:normalize_dir
if not defined TARGET_DIR goto :eof
if "%TARGET_DIR:~-1%"=="\" (
    if /i not "%TARGET_DIR:~1,2%"==":\" (
        set "TARGET_DIR=%TARGET_DIR:~0,-1%"
        goto :normalize_dir
    )
    if not "%TARGET_DIR:~3%"=="" (
        set "TARGET_DIR=%TARGET_DIR:~0,-1%"
        goto :normalize_dir
    )
)
if "%TARGET_DIR:~1,2%"==":\" if "%TARGET_DIR:~3%"=="" set "TARGET_DIR=%TARGET_DIR%."
goto :eof

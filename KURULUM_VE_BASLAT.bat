@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
set "UV_CACHE_DIR=%ROOT%.uv-cache"
set "YOLO_CONFIG_DIR=%ROOT%.config\ultralytics"
set "TORCH_HOME=%ROOT%.config\torch"
cd /d "%ROOT%"
call "%ROOT%GUNCELLE.bat"

echo ========================================================
echo   LULULU - Tasinabilir Kurulum ve Baslatici
echo ========================================================
echo.

if not exist "%ROOT%.python311\python.exe" (
    echo [HATA] .python311 klasoru bulunamadi!
    echo Lutfen RAR dosyasinin tamamini bir klasore cikartin.
    echo.
    pause
    exit /b 1
)

if exist "%ROOT%.venv\Scripts\pythonw.exe" goto CHECK_PACKAGES

echo [1/4] Yerel Python ortami olusturuluyor...
"%ROOT%.python311\python.exe" -m venv "%ROOT%.venv"
if errorlevel 1 (
    echo [HATA] .venv ortami olusturulamadi!
    echo.
    pause
    exit /b 1
)

:CHECK_PACKAGES
echo [2/4] Gerekli kutuphaneler kontrol ediliyor...
"%ROOT%.venv\Scripts\python.exe" -c "import numpy, cv2, PIL, mss, onnxruntime" >nul 2>&1
if %errorlevel%==0 goto CREATE_SHORTCUT

"%ROOT%.venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>&1
where nvidia-smi >nul 2>&1
if %errorlevel%==0 goto INSTALL_CUDA

:INSTALL_CPU
echo   - Standart CPU kutuphaneleri kuruluyor...
"%ROOT%.venv\Scripts\python.exe" -m pip install -r "%ROOT%requirements-cpu.txt"
if errorlevel 1 goto INSTALL_FAIL
goto CREATE_SHORTCUT

:INSTALL_CUDA
echo   - NVIDIA ekran karti algilandi. CUDA hizlandirmasi kuruluyor...
"%ROOT%.venv\Scripts\python.exe" -m pip install -r "%ROOT%requirements-cuda.txt"
if errorlevel 1 (
    echo   [UYARI] CUDA paketleri kurulamadi, CPU surumu deneniyor...
    goto INSTALL_CPU
)
echo   - PyTorch CUDA 12.4 DLL destegi kuruluyor - bu adim biraz surebilir...
"%ROOT%.venv\Scripts\python.exe" -m pip install torch==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
    echo   [UYARI] PyTorch CUDA kurulamadi, CPU modunda devam ediliyor...
    "%ROOT%.venv\Scripts\python.exe" -m pip install -r "%ROOT%requirements-cpu.txt"
)
goto CREATE_SHORTCUT

:INSTALL_FAIL
echo.
echo [HATA] Paket kurulumu basarisiz oldu.
echo Internet baglantinizi kontrol edip tekrar deneyin.
echo.
pause
exit /b 1

:CREATE_SHORTCUT
echo [3/4] Masaustu kisayolu olusturuluyor...
set "ROOT_NODR=%ROOT:~0,-1%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $d = [Environment]::GetFolderPath([Environment+SpecialFolder]::Desktop); $sc = $ws.CreateShortcut((Join-Path $d 'LULULU.lnk')); $sc.TargetPath = $env:ROOT + 'BASLAT.bat'; $sc.WorkingDirectory = $env:ROOT_NODR; $sc.WindowStyle = 7; $sc.IconLocation = $env:ROOT + '.venv\Scripts\pythonw.exe'; $sc.Description = 'LULULU - Alfa2 Asistan'; $sc.Save()"

echo [4/4] Uygulama baslatiliyor...
start "" "%ROOT%.venv\Scripts\pythonw.exe" "%ROOT%main.py"
echo.
echo Kurulum tamamlandi! Sonraki acilislarda masaustundeki LULULU kisayolunu kullanabilirsiniz.
timeout /t 3 >nul
exit /b 0

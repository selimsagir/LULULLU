# Persistent Windows 11 native Turkish OCR worker using built-in Windows.Media.Ocr (Microsoft-signed OS API).
# Protocol: reads one UTF-8 image path per stdin line (or "EXIT"), writes one UTF-8 JSON line per stdout line.
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Storage.FileAccessMode, Windows.Foundation, ContentType = WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRt($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

$engine = $null
try {
    $trLang = New-Object Windows.Globalization.Language('tr')
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($trLang)
} catch {
    $engine = $null
}
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) {
    [Console]::Out.WriteLine('{"ready": false, "error": "No Windows OCR engine available"}')
    [Console]::Out.Flush()
    exit 1
}

[Console]::Out.WriteLine(('{"ready": true, "lang": "' + $engine.RecognizerLanguage.LanguageTag + '"}'))
[Console]::Out.Flush()

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    $path = $line.Trim()
    if ($path -eq '' -or $path -eq 'EXIT') { break }
    try {
        if (-not (Test-Path -LiteralPath $path)) {
            $errJson = @{ ok = $false; text = ""; error = "File not found" } | ConvertTo-Json -Compress
            [Console]::Out.WriteLine($errJson)
            [Console]::Out.Flush()
            continue
        }
        $bytes = [System.IO.File]::ReadAllBytes($path)
        $ms = New-Object System.IO.MemoryStream(,$bytes)
        try {
            $ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($ms)
            $decoder = Await-WinRt ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ras)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $softBmp = Await-WinRt ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $ocrResult = Await-WinRt ($engine.RecognizeAsync($softBmp)) ([Windows.Media.Ocr.OcrResult])
            $outJson = @{ ok = $true; text = [string]$ocrResult.Text } | ConvertTo-Json -Compress
            [Console]::Out.WriteLine($outJson)
            [Console]::Out.Flush()
        } finally {
            $ms.Dispose()
        }
    } catch {
        $errJson = @{ ok = $false; text = ""; error = $_.Exception.Message } | ConvertTo-Json -Compress
        [Console]::Out.WriteLine($errJson)
        [Console]::Out.Flush()
    }
}

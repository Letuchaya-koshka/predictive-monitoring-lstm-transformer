$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path '.\.venv\Scripts\python.exe')) {
    throw 'Не найдено виртуальное окружение .venv. Создайте его по инструкции README.md.'
}

$Python = '.\.venv\Scripts\python.exe'
Write-Host 'Шаг 1. Проверка данных, окон и порога без обучения...' -ForegroundColor Cyan
& $Python 'src\run_early_warning_from_forecasts.py' '--smoke-test'
if ($LASTEXITCODE -ne 0) { throw 'Предварительная проверка завершилась с ошибкой.' }

Write-Host ''
Write-Host 'Шаг 2. Финальный эксперимент. Обучаются LSTM и Transformer по 5 запусков.' -ForegroundColor Cyan
Write-Host 'Не закрывайте окно PowerShell до завершения.' -ForegroundColor Yellow
& $Python 'src\run_early_warning_from_forecasts.py'
if ($LASTEXITCODE -ne 0) { throw 'Финальный эксперимент завершился с ошибкой.' }

Write-Host ''
Write-Host 'Эксперимент завершён. Результаты: results\early_warning_from_forecasts\' -ForegroundColor Green

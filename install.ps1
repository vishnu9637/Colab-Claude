$ErrorActionPreference = "Stop"

$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = (Get-Command python -ErrorAction Stop).Source
$BinDir = Join-Path $env:USERPROFILE ".colab-claude\bin"

Write-Host "[colab-claude] Installing from: $RepoDir"
pip install --user google-colab-cli

$PyVer = & $PythonExe -c "import sys; print(f'{sys.version_info.major}{sys.version_info.minor}')"
$ColabExe = Join-Path $env:APPDATA "Python\Python$PyVer\Scripts\colab.exe"

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

@"
@echo off
"$PythonExe" "$RepoDir\colab_claude.py" _dispatch %*
exit /b %ERRORLEVEL%
"@ | Set-Content -Encoding ASCII (Join-Path $BinDir "claude.cmd")

@"
& "$PythonExe" "$RepoDir\colab_claude.py" _dispatch @args
exit `$LASTEXITCODE
"@ | Set-Content -Encoding UTF8 (Join-Path $BinDir "claude.ps1")

@"
@echo off
"$PythonExe" "$RepoDir\colab_claude.py" %*
exit /b %ERRORLEVEL%
"@ | Set-Content -Encoding ASCII (Join-Path $BinDir "colab-claude.cmd")

@"
& "$PythonExe" "$RepoDir\colab_claude.py" @args
exit `$LASTEXITCODE
"@ | Set-Content -Encoding UTF8 (Join-Path $BinDir "colab-claude.ps1")

@"
@echo off
"$ColabExe" %*
exit /b %ERRORLEVEL%
"@ | Set-Content -Encoding ASCII (Join-Path $BinDir "colab.cmd")

# Ensure ~/.colab-claude/bin is FIRST in User PATH (ahead of ~/.local/bin)
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$Parts = @($UserPath -split ';' | Where-Object { $_ -and $_ -ne $BinDir })
$NewPath = (@($BinDir) + $Parts) -join ';'
[Environment]::SetEnvironmentVariable("Path", $NewPath, "User")

Write-Host ""
Write-Host "[colab-claude] Setup complete! Open a new cmd/PowerShell window and run:"
Write-Host "  colab-claude set-pin"
Write-Host "  colab-claude login"
Write-Host "  claude <your-6-digit-pin>"

param([string]$Target)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$url = 'https://github.com/astral-sh/uv/releases/download/0.11.32/uv-x86_64-pc-windows-msvc.zip'
$expected = 'acfde570451cfdb8689fa159a138ee805ba4e241c466432750302c86254b0984'
try {
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    $zip = Join-Path $Target 'uv.zip'
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'The downloaded file is damaged.' }
    Expand-Archive -LiteralPath $zip -DestinationPath $Target -Force
    Remove-Item -LiteralPath $zip
} catch {
    Write-Host $_.Exception.Message
    exit 1
}

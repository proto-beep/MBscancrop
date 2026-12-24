param([string]$Target)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$url = 'https://github.com/astral-sh/uv/releases/download/0.11.32/uv-x86_64-pc-windows-msvc.zip'
$expected = 'acfde570451cfdb8689fa159a138ee805ba4e241c466432750302c86254b0984'
try {
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    $zip = Join-Path $Target 'uv.zip'
    # Read in blocks: Invoke-WebRequest is either silent or very slow with its own progress bar
    $request = [Net.WebRequest]::Create($url)
    $request.Timeout = 30000
    $request.ReadWriteTimeout = 60000
    $response = $request.GetResponse()
    $total = $response.ContentLength
    $source = $response.GetResponseStream()
    $file = [IO.File]::Create($zip)
    try {
        $block = New-Object byte[] 262144
        $done = 0
        $shown = -1
        while (($n = $source.Read($block, 0, $block.Length)) -gt 0) {
            $file.Write($block, 0, $n)
            $done += $n
            if ($total -gt 0) {
                $percent = [int][Math]::Floor(100 * $done / $total)
                if ($percent -ne $shown) {
                    $shown = $percent
                    $bar = ('#' * [int][Math]::Floor($percent / 4)).PadRight(25, '-')
                    $text = "`r  [{0}] {1,3} %  {2:0} of {3:0} MB" -f $bar, $percent, ($done / 1MB), ($total / 1MB)
                    Write-Host $text -NoNewline
                }
            }
        }
    } finally {
        $file.Close()
        $source.Close()
        $response.Close()
        Write-Host ''
    }
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'The downloaded file is damaged.' }
    Expand-Archive -LiteralPath $zip -DestinationPath $Target -Force
    Remove-Item -LiteralPath $zip
} catch {
    Write-Host $_.Exception.Message
    exit 1
}

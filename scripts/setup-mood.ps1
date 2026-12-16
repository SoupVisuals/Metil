# Windows x64. Only download model data and the CPU runtime, no Python required.
$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot '..\models'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
function Get-MetilAsset([string]$Url,[string]$Name,[string]$Sha256) {
    $file = Join-Path $dir $Name
    if (Test-Path -LiteralPath $file) {
        if ((Get-FileHash -LiteralPath $file).Hash -eq $Sha256) {return}
        throw "Unexpected existing file: $file"
    }
    curl.exe -fsSL --retry 2 --max-time 300 -o "$file.part" $Url
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath "$file.part").Hash -ne $Sha256) {
        throw "Download or checksum failed for $Name"
    }
    Move-Item -LiteralPath "$file.part" -Destination $file
}
Get-MetilAsset 'https://huggingface.co/huyleit/mert-v1-95m-music-emotion-int8/resolve/080701a30fa9021ccacd2a7bddb9d61f58c48ead/mert_emotion_int8.onnx' 'mert_emotion_int8.onnx' 'b05ef3fbe904f1121b32632da9ad4907afb676a11e348fe01484a71412c42e01'
Get-MetilAsset 'https://files.pythonhosted.org/packages/3a/db/1b4a62e23183a0c3fe441782462c0ede9a2a65c6bbffb9582fab7c7a0d38/onnxruntime-1.23.2-cp311-cp311-win_amd64.whl' 'ort-cpu.zip' '902c756d8b633ce0dedd889b7c08459433fbcf35e9c38d1c03ddc020f0648c6e'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive=[IO.Compression.ZipFile]::OpenRead((Join-Path $dir 'ort-cpu.zip'))
try {
    foreach ($item in @('onnxruntime/capi/onnxruntime.dll','onnxruntime/LICENSE','onnxruntime/ThirdPartyNotices.txt')) {
        $entry=$archive.GetEntry($item)
        if ($null -eq $entry) {throw "Missing $item"}
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,(Join-Path $dir $entry.Name),$true)
    }
} finally { $archive.Dispose() }
Write-Output 'Metil mood model ready.'

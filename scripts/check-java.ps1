param([string]$Jdk=$env:JAVA_HOME, [string]$RenderTest, [switch]$Bench)
$ErrorActionPreference = "Stop"
Push-Location "$PSScriptRoot/.."
try {
    function Invoke-CheckedTool($tool, [string[]]$arguments) {
        & $tool @arguments
        if ($LASTEXITCODE -ne 0) {throw "$tool exited with $LASTEXITCODE"}
    }
    $bin = if ($Jdk) {Join-Path $Jdk 'bin'} else {Split-Path (Get-Command javac).Source}
    Invoke-CheckedTool cargo @('build','--release','--lib')
    $files = @('java/Metil.java','java/Smoke.java','java/Benchmark.java')
    $modes = @('array','direct')
    if ($RenderTest) {
        $audio = Join-Path $RenderTest 'src/main/java/me/padej/breeze3d/audio'
        if (!(Select-String -Quiet -Path "$audio/SystemAudioCapture.java" -Pattern 'int BANDS = 32;')) {throw "Expected 32 bands"}
        # The standalone benchmark needs only the capture class constant.
        New-Item -ItemType Directory -Force target/comparison | Out-Null
        'package me.padej.breeze3d.audio; final class SystemAudioCapture { static final int BANDS=32; }' |
            Set-Content -Encoding ascii target/comparison/SystemAudioCapture.java
        $files += @('target/comparison/SystemAudioCapture.java','java/compare/RenderBaseline.java',
            "$audio/AudioAnalysis.java","$audio/MusicAnalyzer.java","$audio/MusicState.java")
        $modes += 'java'
        $hud = Join-Path $RenderTest 'src/main/java/me/padej/rendertest/client/hud/audio'
        'package me.padej.rendertest.client.hud.audio; final class SystemAudioCapture { static final int BANDS=32; }' |
            Set-Content -Encoding ascii target/comparison/HudCapture.java
        $files += @('target/comparison/HudCapture.java',"$hud/MusicState.java",
            'java/rendertest/MetilHud.java','java/rendertest/HudSmoke.java')
    }
    Invoke-CheckedTool "$bin/javac" (@('--release','25','-encoding','UTF-8','-d','target/java') + $files)
    $opts = @('--enable-native-access=ALL-UNNAMED','-cp','target/java')
    Invoke-CheckedTool "$bin/java" ($opts + 'me.padej.metil.Smoke')
    if ($RenderTest) {Invoke-CheckedTool "$bin/java" ($opts + 'me.padej.rendertest.client.hud.audio.HudSmoke')}
    if ($Bench) {Invoke-CheckedTool "$bin/java" ($opts + 'me.padej.metil.Benchmark' + $modes)}
} finally { Pop-Location }

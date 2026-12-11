<#
.SYNOPSIS
  Packages Soh for Windows x64 into a bilingual one-click Inno Setup installer
  (`target/packages/Soh-<Version>-x64-setup.exe`) + `.sha256`.
#>
[CmdletBinding()]
param(
    [string]$Version = "0.7.0",
    [string]$BuildDir = "",
    [string]$DictPath = "",
    [string]$LmPath = "",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $BuildDir) { $BuildDir = Join-Path $Root "target\windows" }
if (-not $DictPath) { $DictPath = Join-Path $Root "target\dict\system.sohdict" }
if (-not $LmPath) { $LmPath = Join-Path $Root "target\lm\system.sohlm" }
if (-not $OutputDir) { $OutputDir = Join-Path $Root "target\packages" }

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$DictNoticesDir = Join-Path (Split-Path -Parent $DictPath) "notices"
$LmNoticesDir = Join-Path (Split-Path -Parent $LmPath) "notices"

foreach ($req in @(
    (Join-Path $BuildDir "soh_tsf.dll"),
    (Join-Path $BuildDir "soh-server.exe"),
    $DictPath,
    $LmPath,
    $DictNoticesDir,
    $LmNoticesDir,
    (Join-Path $Root "LICENSE"),
    (Join-Path $Root "NOTICE"),
    (Join-Path $Root "THIRD_PARTY_NOTICES.md")
)) {
    if (-not (Test-Path $req)) {
        throw "Required packaging input missing: $req"
    }
}

$RequiredDictNotices = @(
    "mozc-LICENSE",
    "mozc-src_data_dictionary_oss_README.txt",
    "sudachi-LICENSE-2.0.txt",
    "sudachi-LEGAL"
)
foreach ($notice in $RequiredDictNotices) {
    $noticePath = Join-Path $DictNoticesDir $notice
    if (-not (Test-Path -Path $noticePath -PathType Leaf)) {
        throw "system.sohdict ($DictPath) must be accompanied by $notice in $DictNoticesDir"
    }
}

$HasLmApacheNotices = (Test-Path -Path (Join-Path $LmNoticesDir "llm-jp-3-Apache-2.0-LICENSE") -PathType Leaf) -and `
                      ((Test-Path -Path (Join-Path $LmNoticesDir "soh-lm-v5-NOTICE.txt") -PathType Leaf) -or `
                       (Test-Path -Path (Join-Path $LmNoticesDir "soh-lm-v4-NOTICE.txt") -PathType Leaf) -or `
                       (Test-Path -Path (Join-Path $LmNoticesDir "soh-lm-v2-NOTICE.txt") -PathType Leaf))
$HasRinnaNotice = Test-Path -Path (Join-Path $LmNoticesDir "rinna-LICENSE") -PathType Leaf
if (-not ($HasLmApacheNotices -or $HasRinnaNotice)) {
    throw "system.sohlm ($LmPath) must be accompanied by recognized LM license notices in $LmNoticesDir (llm-jp-3-Apache-2.0-LICENSE + soh-lm-v{2,4,5}-NOTICE.txt or rinna-LICENSE)"
}

$Iscc = $null
$Candidates = @(
    (Get-Command ISCC.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
)
foreach ($c in $Candidates) {
    if ($c -and (Test-Path $c)) {
        $Iscc = $c
        break
    }
}
if (-not $Iscc) {
    throw "Inno Setup 6 (ISCC.exe) not found. Install via 'choco install innosetup -y' or 'winget install JRSoftware.InnoSetup'."
}

$IssFile = Join-Path $Root "windows\installer\soh.iss"
Write-Host "== Building Inno Setup installer with $Iscc"
& $Iscc `
    "/DAppVersion=$Version" `
    "/DBuildDir=$BuildDir" `
    "/DDictFile=$DictPath" `
    "/DDictNoticesDir=$DictNoticesDir" `
    "/DLmFile=$LmPath" `
    "/DLmNoticesDir=$LmNoticesDir" `
    "/DOutputDir=$OutputDir" `
    $IssFile
if ($LASTEXITCODE -ne 0) { throw "ISCC.exe failed" }

$SetupExe = Join-Path $OutputDir "Soh-$Version-x64-setup.exe"
if (-not (Test-Path $SetupExe)) {
    throw "Expected installer not produced: $SetupExe"
}

$Hash = (Get-FileHash -Path $SetupExe -Algorithm SHA256).Hash.ToLowerInvariant()
$FileName = Split-Path -Leaf $SetupExe
"$Hash  $FileName" | Out-File -FilePath "$SetupExe.sha256" -Encoding ascii -NoNewline
Add-Content -Path "$SetupExe.sha256" -Value ""
Write-Host "== Packaged: $SetupExe ($((Get-Item $SetupExe).Length) bytes, sha256=$Hash)"

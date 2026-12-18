<#
.SYNOPSIS
  Builds Soh for Windows x64 (`soh_ffi.lib`, `soh-server.exe`, `soh_tsf.dll`, `host_harness.exe`)
  and runs the headless Windows verification suite.
#>
[CmdletBinding()]
param(
    [switch]$SkipCore,
    [switch]$SkipTests,
    [string]$Version = "0.8.3",
    [string]$DictPath = "",
    [string]$LmPath = ""
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$OutDir = Join-Path $Root "target\windows"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Locate MSVC Build Tools via vswhere when cl.exe is not already on PATH.
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "Visual Studio Build Tools (cl.exe / vswhere.exe) not found."
    }
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) {
        throw "MSVC x64 C++ build tools not installed."
    }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    Write-Host "== Loading MSVC x64 environment from $vcvars"
    $envDump = cmd /c "`"$vcvars`" >nul && set"
    foreach ($line in $envDump) {
        if ($line -match "^([^=]+)=(.*)$") {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
        }
    }
}

if (-not $SkipCore) {
    Write-Host "== Building soh_ffi.lib (release, x86_64-pc-windows-msvc, +crt-static)"
    Push-Location $Root
    $prevRustFlags = $env:RUSTFLAGS
    try {
        $env:RUSTFLAGS = if ($prevRustFlags) { "$prevRustFlags -C target-feature=+crt-static" } else { "-C target-feature=+crt-static" }
        cargo build --release -p soh-ffi
        if ($LASTEXITCODE -ne 0) { throw "cargo build -p soh-ffi failed" }
    } finally {
        $env:RUSTFLAGS = $prevRustFlags
        Pop-Location
    }
}

$FfiLib = Join-Path $Root "target\release\soh_ffi.lib"
if (-not (Test-Path $FfiLib)) {
    throw "Missing $FfiLib"
}

$IncRoot = Join-Path $Root "include"
$WinDir = Join-Path $Root "windows"
$CommonFlags = @("/nologo", "/utf-8", "/std:c++17", "/MT", "/O2", "/EHsc", "/W4", "/WX", "/DUNICODE", "/D_UNICODE", "/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX", "/DSOH_VERSION=$Version", "/I$IncRoot", "/I$WinDir")
# Rust std's single-CGU staticlib references WinSock symbols in unused std::net
# code (stripped by MSVC /OPT:REF; dumpbin /imports below enforces zero ws2_32.dll
# imports) and Win32 futex primitives (WaitOnAddress / WakeByAddress*) in
# synchronization.lib for std::sync::{Mutex, Condvar} (LmPool).
$RustSysLibs = @("ws2_32.lib", "bcrypt.lib", "synchronization.lib", "userenv.lib", "ntdll.lib", "advapi32.lib", "kernel32.lib")

# 1. Compile Win32 resources (.rc -> .res) with official Soh icon.
Write-Host "== Compiling Win32 resources (soh_server.res, soh_tsf.res)"
& rc.exe /nologo /fo (Join-Path $OutDir "soh_server.res") (Join-Path $WinDir "server\soh_server.rc")
if ($LASTEXITCODE -ne 0) { throw "rc.exe soh_server.rc failed" }
& rc.exe /nologo /fo (Join-Path $OutDir "soh_tsf.res") (Join-Path $WinDir "tsf\soh_tsf.rc")
if ($LASTEXITCODE -ne 0) { throw "rc.exe soh_tsf.rc failed" }

# 2. Build soh-server.exe (GUI subsystem, per-user engine + candidate popup + tray).
Write-Host "== Building soh-server.exe"
$ServerSrc = @(
    (Join-Path $WinDir "common\soh_win_logic.cpp"),
    (Join-Path $WinDir "common\soh_win_keymap.cpp"),
    (Join-Path $WinDir "common\soh_win_ipc.cpp"),
    (Join-Path $WinDir "common\soh_win_ipc_security.cpp"),
    (Join-Path $WinDir "server\soh_win_learner.cpp"),
    (Join-Path $WinDir "server\soh_candidate_window.cpp"),
    (Join-Path $WinDir "server\soh_server.cpp"),
    (Join-Path $WinDir "server\soh_server_ipc.cpp"),
    (Join-Path $WinDir "server\soh_server_tray.cpp")
)
$ServerArgs = $CommonFlags + $ServerSrc + @(
    (Join-Path $OutDir "soh_server.res"),
    "/Fo$OutDir\",
    "/Fe:$(Join-Path $OutDir 'soh-server.exe')",
    "/link", "/SUBSYSTEM:WINDOWS", "/OPT:REF",
    $FfiLib,
    "user32.lib", "gdi32.lib", "shell32.lib", "ole32.lib", "oleaut32.lib", "dwmapi.lib", "uuid.lib"
) + $RustSysLibs
& cl.exe @ServerArgs
if ($LASTEXITCODE -ne 0) { throw "cl.exe soh-server.exe failed" }

# 3. Build soh_tsf.dll (thin in-process TSF COM DLL, zero soh_ffi.lib dependency).
Write-Host "== Building soh_tsf.dll"
$TsfSrc = @(
    (Join-Path $WinDir "common\soh_win_logic.cpp"),
    (Join-Path $WinDir "common\soh_win_keymap.cpp"),
    (Join-Path $WinDir "common\soh_win_ipc.cpp"),
    (Join-Path $WinDir "common\soh_win_ipc_security.cpp"),
    (Join-Path $WinDir "tsf\soh_tsf_display_attr.cpp"),
    (Join-Path $WinDir "tsf\soh_tsf_langbar.cpp"),
    (Join-Path $WinDir "tsf\soh_tsf_service.cpp"),
    (Join-Path $WinDir "tsf\soh_tsf_keyevent.cpp"),
    (Join-Path $WinDir "tsf\soh_tsf_composition.cpp"),
    (Join-Path $WinDir "tsf\soh_tsf_context.cpp"),
    (Join-Path $WinDir "tsf\dllmain.cpp")
)
$TsfArgs = $CommonFlags + @("/LD") + $TsfSrc + @(
    (Join-Path $OutDir "soh_tsf.res"),
    "/Fo$OutDir\",
    "/Fe:$(Join-Path $OutDir 'soh_tsf.dll')",
    "/link",
    "/DEF:$(Join-Path $WinDir 'tsf\soh_tsf.def')",
    "user32.lib", "advapi32.lib", "ole32.lib", "oleaut32.lib", "uuid.lib", "kernel32.lib"
)
& cl.exe @TsfArgs
if ($LASTEXITCODE -ne 0) { throw "cl.exe soh_tsf.dll failed" }

# 4. Build host_harness.exe (console verification suite).
Write-Host "== Building host_harness.exe"
$HarnessSrc = @(
    (Join-Path $WinDir "common\soh_win_logic.cpp"),
    (Join-Path $WinDir "common\soh_win_keymap.cpp"),
    (Join-Path $WinDir "common\soh_win_ipc.cpp"),
    (Join-Path $WinDir "common\soh_win_ipc_security.cpp"),
    (Join-Path $WinDir "server\soh_win_learner.cpp"),
    (Join-Path $WinDir "tests\host_harness.cpp")
)
$HarnessArgs = $CommonFlags + $HarnessSrc + @(
    "/Fo$OutDir\",
    "/Fe:$(Join-Path $OutDir 'host_harness.exe')",
    "/link", "/SUBSYSTEM:CONSOLE", "/OPT:REF",
    $FfiLib,
    "user32.lib", "shell32.lib", "ole32.lib", "oleaut32.lib", "uuid.lib"
) + $RustSysLibs
& cl.exe @HarnessArgs
if ($LASTEXITCODE -ne 0) { throw "cl.exe host_harness.exe failed" }

# 5. Static PE import privacy & zero-redistributable audit.
Write-Host "== Auditing PE imports (zero network DLLs, zero VC++ redistributable DLLs)"
$ForbiddenImports = @("winhttp.dll", "wininet.dll", "urlmon.dll", "ws2_32.dll", "wsock32.dll", "mswsock.dll", "dnsapi.dll", "iphlpapi.dll", "cryptnet.dll", "webservices.dll", "httpapi.dll", "vcruntime140", "msvcp140")
$ForbiddenSymbols = @("WSAStartup", "WinHttpOpen", "InternetOpenA", "InternetOpenW", "URLDownloadToFile")
foreach ($binName in @("soh_tsf.dll", "soh-server.exe")) {
    $binPath = Join-Path $OutDir $binName
    $impOut = & dumpbin.exe /nologo /imports $binPath 2>&1
    if ($LASTEXITCODE -ne 0) { throw "dumpbin /imports failed for $binName" }
    $dlls = @($impOut | Where-Object { $_ -match '^\s{4}(\S+\.dll)\s*$' } | ForEach-Object { $Matches[1].ToLowerInvariant() } | Sort-Object -Unique)
    if ($dlls.Count -eq 0) {
        throw "Privacy/runtime check failed: dumpbin /imports parsed zero DLLs for $binName"
    }
    Write-Host "  $binName imports: $($dlls -join ', ')"
    foreach ($dll in $dlls) {
        foreach ($bad in $ForbiddenImports) {
            if ($dll -like "*$bad*") {
                throw "Privacy/runtime check failed: $binName imports forbidden DLL '$dll'"
            }
        }
    }
    foreach ($sym in $ForbiddenSymbols) {
        if ($impOut -match "\b$sym\b") {
            throw "Privacy/runtime check failed: $binName imports forbidden networking symbol '$sym'"
        }
    }
}

if (-not $SkipTests) {
    Write-Host "== Running Windows host_harness.exe"
    if (-not $DictPath) { $DictPath = Join-Path $Root "target\dict\system.sohdict" }
    if (-not $LmPath) { $LmPath = Join-Path $Root "target\lm\system.sohlm" }
    $HArgs = @("--bin-dir", $OutDir)
    if (Test-Path $DictPath) { $HArgs += @("--dict", $DictPath) }
    if (Test-Path $LmPath) { $HArgs += @("--lm", $LmPath) }
    & (Join-Path $OutDir "host_harness.exe") @HArgs
    if ($LASTEXITCODE -ne 0) { throw "host_harness.exe failed" }
}

Write-Host "== Windows build complete: $OutDir"
Get-ChildItem $OutDir -Include *.exe,*.dll | Select-Object Name, Length

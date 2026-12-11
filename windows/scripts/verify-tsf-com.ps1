<#
.SYNOPSIS
  Registers `soh_tsf.dll` with regsvr32, activates the IME through `ActivateSohImeW`,
  unregisters it and checks that the CLSID is gone.

.DESCRIPTION
  Needs administrator rights (per-machine COM registration under HKEY_CLASSES_ROOT).
  It changes the machine's registered input methods while it runs, so CI runs it only on
  GitHub-hosted runners, never on the shared self-hosted ones.
#>
param(
    [string]$Dll = "target\windows\soh_tsf.dll"
)
$ErrorActionPreference = "Stop"

$dll = (Resolve-Path $Dll).Path
$reg = Start-Process -FilePath "regsvr32.exe" -ArgumentList "/s `"$dll`"" -Wait -PassThru
if ($reg.ExitCode -ne 0) { throw "regsvr32 /s failed with exit code $($reg.ExitCode)" }
$clsidPath = "Registry::HKEY_CLASSES_ROOT\CLSID\{CFC74F58-1A45-440F-98A9-0026F1D0A428}\InprocServer32"
if (-not (Test-Path $clsidPath)) { throw "CLSID not registered at $clsidPath" }
Write-Host "Registered CLSID InprocServer32: $((Get-ItemProperty $clsidPath).'(default)')"
$act = Start-Process -FilePath "rundll32.exe" -ArgumentList "`"$dll`",ActivateSohImeW" -Wait -PassThru
if ($act.ExitCode -ne 0) { throw "rundll32 ActivateSohImeW failed with exit code $($act.ExitCode)" }
$unreg = Start-Process -FilePath "regsvr32.exe" -ArgumentList "/u /s `"$dll`"" -Wait -PassThru
if ($unreg.ExitCode -ne 0) { throw "regsvr32 /u /s failed with exit code $($unreg.ExitCode)" }
if (Test-Path $clsidPath) { throw "CLSID was not cleaned up by DllUnregisterServer" }
Write-Host "TSF COM register + ActivateSohImeW + unregister verified cleanly."

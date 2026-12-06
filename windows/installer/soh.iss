; Soh Windows 10/11 (x64) One-Click Installer (Inno Setup 6)
; Builds `Soh-<AppVersion>-x64-setup.exe` with official Soh icon, TSF COM
; registration (ja-JP), automatic logon launch, and clean upgrade/uninstall.

#ifndef AppVersion
  #define AppVersion "0.3.5"
#endif
#ifndef BuildDir
  #define BuildDir "..\..\target\windows"
#endif
#ifndef DictFile
  #define DictFile "..\..\target\dict\system.sohdict"
#endif
#ifndef DictNoticesDir
  #define DictNoticesDir "..\..\target\dict\notices"
#endif
#ifndef LmFile
  #define LmFile "..\..\target\lm\system.sohlm"
#endif
#ifndef LmNoticesDir
  #define LmNoticesDir "..\..\target\lm\notices"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\target\packages"
#endif

[Setup]
AppId={{8E9B3F22-5A6C-4C0E-9D1A-7C8F1A4B2E31}
AppName=Soh
AppVersion={#AppVersion}
AppVerName=Soh {#AppVersion}
AppPublisher=ELSOUL LABO B.V.
AppPublisherURL=https://soh.elsoul.nl
AppSupportURL=https://github.com/elsoul/soh
AppUpdatesURL=https://github.com/elsoul/soh/releases
DefaultDirName={autopf}\Soh
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
OutputDir={#OutputDir}
OutputBaseFilename=Soh-{#AppVersion}-x64-setup
SetupIconFile=..\assets\soh.ico
UninstallDisplayIcon={app}\soh-server.exe,0
UninstallDisplayName=Soh ({#AppVersion})
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
MinVersion=10.0.17763

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "{#BuildDir}\soh_tsf.dll"; DestDir: "{app}"; Flags: ignoreversion restartreplace uninsrestartdelete
Source: "{#BuildDir}\soh-server.exe"; DestDir: "{app}"; Flags: ignoreversion restartreplace
Source: "{#DictFile}"; DestDir: "{app}"; DestName: "system.sohdict"; Flags: ignoreversion
Source: "{#LmFile}"; DestDir: "{app}"; DestName: "system.sohlm"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\NOTICE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#DictNoticesDir}\*"; DestDir: "{app}\notices\dict"; Flags: ignoreversion
Source: "{#LmNoticesDir}\*"; DestDir: "{app}\notices\lm"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Registry]
; Auto-launch Soh's per-user engine server at Windows logon so first keystroke is instant.
Root: HKLM; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "SohImeServer"; ValueData: """{app}\soh-server.exe"""; Flags: uninsdeletevalue

[Run]
; Register TSF COM DLL (ja-JP profile + AppContainer/Immersive categories + official Soh icon).
Filename: "{sys}\regsvr32.exe"; Parameters: "/s ""{app}\soh_tsf.dll"""; StatusMsg: "Soh 日本語入力 (TSF) を登録しています..."; Flags: runhidden waituntilterminated
; Start soh-server.exe immediately in the current user session.
Filename: "{app}\soh-server.exe"; Flags: nowait postinstall runasoriginaluser skipifsilent

[UninstallRun]
Filename: "{sys}\taskkill.exe"; Parameters: "/F /IM soh-server.exe"; Flags: runhidden waituntilterminated; RunOnceId: "StopSohServer"
Filename: "{sys}\regsvr32.exe"; Parameters: "/u /s ""{app}\soh_tsf.dll"""; Flags: runhidden waituntilterminated; RunOnceId: "UnregSohTsf"

[Code]
procedure StopSohServerGracefully();
var
  ResultCode: Integer;
  Attempt: Integer;
begin
  // Attempt graceful WM_CLOSE shutdown so soh-server.exe flushes personal learning on upgrade/uninstall.
  if Exec(ExpandConstant('{sys}\taskkill.exe'), '/IM soh-server.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
  begin
    if ResultCode = 0 then
    begin
      for Attempt := 1 to 10 do
      begin
        Sleep(200);
        if (not Exec(ExpandConstant('{sys}\taskkill.exe'), '/IM soh-server.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode)) or (ResultCode <> 0) then
          Break;
      end;
    end;
  end;
  // Fallback force-kill if still running (no-op when already exited cleanly).
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM soh-server.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  StopSohServerGracefully();
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    StopSohServerGracefully();
  end;
end;

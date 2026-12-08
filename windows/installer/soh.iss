; Soh Windows 10/11 (x64) One-Click Installer (Inno Setup 6)
; Builds `Soh-<AppVersion>-x64-setup.exe` with official Soh icon, TSF COM
; registration (ja-JP), automatic logon launch, and clean upgrade/uninstall.

#ifndef AppVersion
  #define AppVersion "0.5.0"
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
LicenseFile=..\..\LICENSE
WizardImageFile=..\assets\wizard-sidebar.bmp
WizardSmallImageFile=..\assets\wizard-small.bmp
WizardImageBackColor=$1A1312
WizardImageStretch=yes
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

[Messages]
japanese.WelcomeLabel2=[name/ver] をコンピューターにインストールします。%n%nSoh（ソウ）は、メモリ安全な Rust コアと 100%% Apache-2.0 のオンデバイス言語モデル（Soh-LM v2）を搭載した完全オフライン日本語 IME です（外部通信 0 バイト）。%n%n続行する前に、開いているアプリでの作業内容を保存しておくことをおすすめします。
english.WelcomeLabel2=This will install [name/ver] on your computer.%n%nSoh is a 100%% on-device, zero-network Japanese Input Method powered by a memory-safe Rust core and an Apache-2.0 local language model (Soh-LM v2).%n%nIt is recommended that you save any open work before continuing.
japanese.FinishedLabel=コンピューターへの [name] のインストールが完了しました。%n%n下のチェックを入れたまま「完了」を押すと、すぐに Soh が既定の日本語入力に切り替わり、そのまま入力を始められます。%n  • 入力言語の切り替え：「Win + Space」（またはタスクバー右下の言語表示）%n  • ひらがな／直接入力の切り替え：「半角/全角」「Alt + `」「Ctrl + Space」またはタスクバーの「あ / A」
english.FinishedLabel=Setup has finished installing [name] on your computer.%n%nLeave the option below checked and click Finish to make Soh your active Japanese input method immediately.%n  • Switch input methods anytime: "Win + Space" (or taskbar language indicator)%n  • Toggle Hiragana (あ) / Direct (A): "Zenkaku/Hankaku", "Alt + `", "Ctrl + Space", or taskbar "あ / A"

[CustomMessages]
japanese.StatusRegisteringTsf=Soh 日本語入力 (TSF) を登録しています...
english.StatusRegisteringTsf=Registering Soh Japanese Input (TSF)...
japanese.ActivateSohNow=今すぐ Soh を既定の日本語入力に切り替える（推奨）
english.ActivateSohNow=Set Soh as my active Japanese input method now (Recommended)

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
Filename: "{sys}\regsvr32.exe"; Parameters: "/s ""{app}\soh_tsf.dll"""; StatusMsg: "{cm:StatusRegisteringTsf}"; Flags: runhidden waituntilterminated
; Start soh-server.exe immediately in the current user session without adding a second Finish checkbox.
Filename: "{app}\soh-server.exe"; Flags: nowait runasoriginaluser
; Activate Soh as the default & active Japanese TSF profile in the user's session (1-click ready-to-type).
Filename: "{sys}\rundll32.exe"; Parameters: """{app}\soh_tsf.dll"",ActivateSohImeW"; Description: "{cm:ActivateSohNow}"; Flags: postinstall runasoriginaluser runhidden waituntilterminated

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

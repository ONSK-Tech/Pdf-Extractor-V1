; Inno Setup 6 script for ONSK PDF Extractor (64-bit, per-user, offline)
#define MyAppName "ONSK PDF Extractor"
#define MyAppVersion "1.0"
#define MyAppPublisher "ONSK — Overseas Network System & Knowledge"
#define MyAppExeName "ONSKExtractor.exe"
#define MyAppId "{{7B4E2C9A-3F61-4D88-9A15-8C6E42F01B73}"

[Setup]
AppId={#MyAppId}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=installer_output
OutputBaseFilename=ONSK-PDF-Extractor-Setup-{#MyAppVersion}
SetupIconFile=installer_assets\onsk.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
DiskSpanning=yes
DiskSliceSize=1900000000
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
VersionInfoVersion=1.0.0.0
VersionInfoCompany={#MyAppPublisher}
VersionInfoProductName={#MyAppName}
VersionInfoDescription={#MyAppName} Offline Desktop Installer

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Full PyInstaller onedir bundle plus copied runtime assets (models, tools, frontend/dist, paddlex_cache, ms-playwright)
Source: "dist\ONSKExtractor\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; Official Microsoft Visual C++ 2015-2022 x64 Redistributable (offline fallback; executed only if missing)
Source: "installer_assets\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall nocompression; Check: not IsVCRedistX64Installed

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; IconFilename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
var
  VCRedistInstalledOnRun: Boolean;

function IsProcessRunning(ExeName: string): Boolean;
var
  FSWbemLocator: Variant;
  FWMIService: Variant;
  FWbemObjectSet: Variant;
begin
  Result := False;
  try
    FSWbemLocator := CreateOleObject('WbemScripting.SWbemLocator');
    FWMIService := FSWbemLocator.ConnectServer('', 'root\CIMV2', '', '');
    FWbemObjectSet := FWMIService.ExecQuery(
      Format('SELECT ProcessId FROM Win32_Process WHERE Name = "%s"', [ExeName])
    );
    Result := (FWbemObjectSet.Count > 0);
  except
    Result := False;
  end;
end;

function EnsureAppNotRunning(ContextLabel: string; IsSilent: Boolean): Boolean;
var
  RunningName: string;
  Msg: string;
  NL: string;
begin
  Result := True;
  NL := #13#10;
  while IsProcessRunning('ONSKExtractor.exe') or IsProcessRunning('llama-server.exe') do
  begin
    if IsProcessRunning('ONSKExtractor.exe') then
      RunningName := 'ONSKExtractor.exe'
    else
      RunningName := 'llama-server.exe';

    if IsSilent then
    begin
      Log(Format('%s aborted: %s is currently running.', [ContextLabel, RunningName]));
      Result := False;
      Exit;
    end;

    Msg := '{#MyAppName} (' + RunningName + ') is currently running.' + NL + NL +
      'Please close it before continuing ' + ContextLabel + ', then click Retry.';
    if MsgBox(Msg, mbError, MB_RETRYCANCEL) = IDCANCEL then
    begin
      Result := False;
      Exit;
    end;
  end;
end;

function InitializeSetup(): Boolean;
begin
  VCRedistInstalledOnRun := False;
  Result := EnsureAppNotRunning('installation', WizardSilent);
end;

function InitializeUninstall(): Boolean;
begin
  Result := EnsureAppNotRunning('uninstall', UninstallSilent);
end;

function IsVCRedistX64Installed(): Boolean;
var
  Installed: Cardinal;
begin
  Result := False;
  if RegQueryDWordValue(
    HKLM64,
    'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64',
    'Installed',
    Installed
  ) and (Installed = 1) then
  begin
    Result := True;
    Exit;
  end;
  if RegQueryDWordValue(
    HKLM32,
    'SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\x64',
    'Installed',
    Installed
  ) and (Installed = 1) then
  begin
    Result := True;
  end;
end;

procedure InstallVCRedistIfMissing();
var
  ExePath: string;
  ErrCode: Integer;
  NL: string;
  Msg: string;
begin
  if IsVCRedistX64Installed() or VCRedistInstalledOnRun then
    Exit;

  NL := #13#10;
  ExePath := ExpandConstant('{tmp}\vc_redist.x64.exe');
  if not FileExists(ExePath) then
  begin
    Log('vc_redist.x64.exe not extracted into {tmp}; skipping.');
    Exit;
  end;

  Log('Visual C++ x64 Redistributable missing — launching elevated installer.');
  { Use ShellExec with runas so PrivilegesRequired=lowest stays intact and UAC prompts cleanly only when needed. }
  if not ShellExec('runas', ExePath, '/install /passive /norestart', '', SW_SHOW, ewWaitUntilTerminated, ErrCode) then
  begin
    if not WizardSilent then
    begin
      Msg := 'The Microsoft Visual C++ 2015-2022 x64 Redistributable could not be installed (administrator approval was cancelled or denied).' + NL + NL +
        'ONSK PDF Extractor may require it to run. You can re-run setup or install vc_redist.x64.exe manually.';
      MsgBox(Msg, mbInformation, MB_OK);
    end;
    Exit;
  end;

  { 0 = success, 3010 = success (reboot required), 1638 = newer version already installed }
  if (ErrCode = 0) or (ErrCode = 3010) or (ErrCode = 1638) then
    VCRedistInstalledOnRun := True
  else if not WizardSilent then
  begin
    Msg := Format('Microsoft Visual C++ x64 Redistributable setup returned exit code %d.', [ErrCode]) + NL +
      'Please install it manually if {#MyAppName} fails to start.';
    MsgBox(Msg, mbInformation, MB_OK);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    InstallVCRedistIfMissing();
end;

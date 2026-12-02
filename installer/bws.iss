; Inno Setup script. Build with installer\build.ps1, which prepares installer\build first.
;
; The installer itself is small: it carries the app, the uv package manager and a
; setup script. The libraries are downloaded during installation: about 0.5 GB, plus
; PyTorch (about 3 GB) when the machine has an NVIDIA card to make use of it.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#define AppName "Better Windows Search"
#define TaskName "Better Windows Search file list"

[Setup]
AppId={{6B0C5E0B-3B0E-4E53-9A53-8F3B5A1D7C21}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Better Windows Search
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
; Installing for all users puts the app where only an administrator can change it,
; which is what makes it safe to give its file-list helper administrator rights.
; "Just for me" is still offered; that copy lists files the slower way instead.
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=build\out
OutputBaseFilename=BetterWindowsSearch-Setup-{#AppVersion}
SetupIconFile=build\bws.ico
UninstallDisplayIcon={app}\bws.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ExtraDiskSpaceRequired=2147483648
CloseApplications=no
; uv links its Python install through a folder junction. Redirection Guard makes
; Setup and the processes it starts refuse junctions created without administrator
; rights, which breaks the component download ("untrusted mount point", error 448).
RedirectionGuard=no

[Tasks]
Name: "autostart"; Description: "Start with Windows (recommended: keeps the index up to date)"
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked
Name: "light"; Description: "Smaller download: skip PyTorch (only matters with an NVIDIA card, where indexing becomes 3 to 4 times slower)"; Flags: unchecked

[Files]
Source: "build\uv.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "build\bws.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "build\wheel\*.whl"; DestDir: "{app}"; Flags: ignoreversion
Source: "setup-runtime.ps1"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\runtime\Scripts\pythonw.exe"; Parameters: "-m bws app"; IconFilename: "{app}\bws.ico"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\runtime\Scripts\pythonw.exe"; Parameters: "-m bws app"; IconFilename: "{app}\bws.ico"; Tasks: desktopicon

[Run]
; Start with Windows and the file-table helper are set up in CurStepChanged: [Run] entries
; without postinstall run before ssPostInstall, when the runtime does not exist yet.
Filename: "{app}\runtime\Scripts\pythonw.exe"; Parameters: "-m bws app"; Description: "Start {#AppName}"; Flags: postinstall nowait skipifsilent; Check: RuntimeReady

[UninstallRun]
Filename: "{app}\runtime\Scripts\python.exe"; Parameters: "-m bws quit"; Flags: runhidden; RunOnceId: "quit"
Filename: "{app}\runtime\Scripts\python.exe"; Parameters: "-m bws autostart off"; Flags: runhidden; RunOnceId: "autostart"
Filename: "schtasks.exe"; Parameters: "/delete /tn ""{#TaskName}"" /f"; Flags: runhidden; RunOnceId: "task"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\cache"
Type: files; Name: "{app}\setup.log"
Type: dirifempty; Name: "{app}"

[Code]
var
  RuntimeOk: Boolean;

function RuntimeReady: Boolean;
begin
  Result := RuntimeOk;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code, Show: Integer;
  Params, Py: String;
begin
  if CurStep = ssPostInstall then
  begin
    WizardForm.StatusLabel.Caption := 'Downloading components. This can take a while...';
    Params := '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\setup-runtime.ps1') +
              '" -AppDir "' + ExpandConstant('{app}') + '"';
    if WizardIsTaskSelected('light') then Params := Params + ' -Light';
    // A visible console shows real download progress; hidden when installing silently.
    if WizardSilent then Show := SW_HIDE else Show := SW_SHOWNORMAL;
    RuntimeOk := Exec('powershell.exe', Params, '', Show, ewWaitUntilTerminated, Code) and (Code = 0);
    if not RuntimeOk then
      SuppressibleMsgBox('The components could not be downloaded, so the app is not ready to run.' + #13#10 +
        'Check your internet connection and run this installer again.', mbError, MB_OK, IDOK)
    else
    begin
      Py := ExpandConstant('{app}\runtime\Scripts\pythonw.exe');
      // As the signed-in user, so it lands in their Run key even from an all-users install.
      if WizardIsTaskSelected('autostart') then
        ExecAsOriginalUser(Py, '-m bws autostart on', '', SW_HIDE, ewWaitUntilTerminated, Code);
      // Registers the helper that reads file names from the NTFS file table, then reads them once.
      if IsAdminInstallMode then
        Exec(Py, '-m bws allfiles install', '', SW_HIDE, ewNoWait, Code);
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: String;
begin
  if CurUninstallStep = usPostUninstall then
  begin
    Data := ExpandConstant('{localappdata}\BetterWindowsSearch');
    if DirExists(Data) and not UninstallSilent then
      if MsgBox('Also delete the search index and settings?' + #13#10 + Data, mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
        DelTree(Data, True, True, True);
  end;
end;

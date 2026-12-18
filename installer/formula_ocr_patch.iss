; FormulaOCR 轻量增量更新安装包脚本（Inno Setup 6）
; 仅更新 FormulaOCR.exe（约 7~8 MB），安装前强制校验目标目录已存在有效的完整安装。

#ifndef MyAppVersion
  #define MyAppVersion "1.4.1"
#endif
#ifndef SourceDistDir
  #define SourceDistDir "..\dist\FormulaOCR"
#endif
#ifndef OutputDir
  #define OutputDir "..\release_out"
#endif

#define MyAppName "FormulaOCR"
#define MyAppExeName "FormulaOCR.exe"

[Setup]
AppId={{9F2D7B4E-6E8A-4D1B-A8B2-3C7E5A910F42}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
DefaultDirName={autopf}\{#MyAppName}
UsePreviousAppDir=yes
DirExistsWarning=no
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
DisableFinishedPage=yes
CreateUninstallRegKey=no
Uninstallable=no
PrivilegesRequired=lowest
OutputDir={#OutputDir}
OutputBaseFilename=FormulaOCR-v{#MyAppVersion}-Update
SetupIconFile=..\assets\app.ico
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "{#SourceDistDir}\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ExeFile: String;
  InternalDir: String;
begin
  Result := '';
  ExeFile := ExpandConstant('{app}\{#MyAppExeName}');
  InternalDir := ExpandConstant('{app}\_internal');
  if (not FileExists(ExeFile)) or (not DirExists(InternalDir)) then
  begin
    Result :=
      'Target directory does not contain an existing FormulaOCR installation:' + #13#10 +
      ExpandConstant('{app}') + #13#10#13#10 +
      'Please download and run the full FormulaOCR-v{#MyAppVersion}-Setup.exe installer instead.';
  end;
end;

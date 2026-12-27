; FormulaOCR 轻量增量更新安装包脚本（Inno Setup 6）
; 与完整包一致使用管理员权限，默认自动定位已安装的 C:\Program Files\FormulaOCR 并覆盖 FormulaOCR.exe。

#ifndef MyAppVersion
  #define MyAppVersion "1.7.0"
#endif
#ifndef MyRuntimeRevision
  #define MyRuntimeRevision "7"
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
PrivilegesRequired=admin
OutputDir={#OutputDir}
OutputBaseFilename=FormulaOCR-v{#MyAppVersion}-Update
SetupIconFile=..\assets\app.ico
Compression=lzma2/normal
SolidCompression=no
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
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ExeFile: String;
  InternalDir, RevisionFile: String;
  Revision: AnsiString;
begin
  Result := '';
  ExeFile := ExpandConstant('{app}\{#MyAppExeName}');
  InternalDir := ExpandConstant('{app}\_internal');
  RevisionFile := InternalDir + '\runtime_revision.txt';
  Result := 'Incompatible or missing FormulaOCR runtime. Please download and run ' +
    'the full FormulaOCR-v{#MyAppVersion}-Setup.exe installer instead.';
  if (not FileExists(ExeFile)) or (not DirExists(InternalDir)) then
    Exit;

  if FileExists(RevisionFile) then
  begin
    if LoadStringFromFile(RevisionFile, Revision) then
      if Trim(String(Revision)) = '{#MyRuntimeRevision}' then
        Result := '';
  end
  else if ('{#MyRuntimeRevision}' = '6') and (not DirExists(RevisionFile)) and
    FileExists(InternalDir + '\assets\mathjax\tex-svg-lite.js') and
    FileExists(InternalDir + '\PySide6\Qt6Svg.dll') then
    Result := '';  // v1.6.0-v1.6.6 无标记的旧运行库
end;

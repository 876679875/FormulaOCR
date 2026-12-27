; FormulaOCR 完整 Windows 安装包脚本（Inno Setup 6）
; 默认安装到 C:\Program Files\FormulaOCR（需要管理员权限），升级自动检测并覆盖旧版；
; 同时兼容自动迁移并清理 v1.2~v1.4 的旧用户级目录安装，绝不丢失用户配置与历史。

#ifndef MyAppVersion
  #define MyAppVersion "1.7.0"
#endif
#ifndef MyRuntimeRevision
  #define MyRuntimeRevision "7"
#endif
#ifndef SourceDistDir
  #define SourceDistDir "..\dist\FormulaOCR"
#endif
#ifndef ModelDir
  #define ModelDir "..\models\mfr-1.5-onnx"
#endif
#ifndef OutputDir
  #define OutputDir "..\release_out"
#endif

#define MyAppName "FormulaOCR"
#define MyAppPublisher "FormulaOCR"
#define MyAppURL "https://github.com/876679875/FormulaOCR"
#define MyAppExeName "FormulaOCR.exe"
#define MyAppId "{9F2D7B4E-6E8A-4D1B-A8B2-3C7E5A910F42}"

[Setup]
AppId={{9F2D7B4E-6E8A-4D1B-A8B2-3C7E5A910F42}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} v{#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=admin
OutputDir={#OutputDir}
OutputBaseFilename=FormulaOCR-v{#MyAppVersion}-Setup
SetupIconFile=..\assets\app.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/normal
SolidCompression=no
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no
UsePreviousAppDir=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"

[Files]
; 程序本体与运行库（严格不包含用户 data/ 目录）
Source: "{#SourceDistDir}\*"; DestDir: "{app}"; Excludes: "data\*,data"; Flags: ignoreversion recursesubdirs createallsubdirs
; 外置离线 ONNX 模型，与 FormulaOCR.exe 同级，便于后续轻量增量升级复用
Source: "{#ModelDir}\*"; DestDir: "{app}\models\mfr-1.5-onnx"; Excludes: ".cache\*,.cache,.gitattributes"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
const
  LegacyKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#MyAppId}_is1';
var
  InternalDir, BackupDir: String;
  RuntimeBackedUp, InstallSucceeded: Boolean;

procedure CopyDirectoryRecursive(const SrcDir, DstDir: String);
var
  FindRec: TFindRec;
  SrcPath, DstPath: String;
begin
  if not DirExists(SrcDir) then
    Exit;
  ForceDirectories(DstDir);
  if FindFirst(AddBackslash(SrcDir) + '*', FindRec) then
  begin
    try
      repeat
        if (FindRec.Name <> '.') and (FindRec.Name <> '..') and
          ((FindRec.Attributes and $400) = 0) then  // 跳过重解析点
        begin
          SrcPath := AddBackslash(SrcDir) + FindRec.Name;
          DstPath := AddBackslash(DstDir) + FindRec.Name;
          if (FindRec.Attributes and FILE_ATTRIBUTE_DIRECTORY) <> 0 then
          begin
            // 跳过旧版浏览器缓存目录，避免将锁文件或损坏 Profile 迁移到新目录
            if (CompareText(FindRec.Name, 'webview2') <> 0) and (CompareText(FindRec.Name, 'webview2-v2') <> 0) then
              CopyDirectoryRecursive(SrcPath, DstPath);
          end
          else if not FileExists(DstPath) then
          begin
            FileCopy(SrcPath, DstPath, True);
          end;
        end;
      until not FindNext(FindRec);
    finally
      FindClose(FindRec);
    end;
  end;
end;

procedure MigrateLegacyData;
var
  OldLocation, OldDataDir, NewDataDir: String;
begin
  if RegQueryStringValue(HKEY_CURRENT_USER, LegacyKey, 'InstallLocation', OldLocation) then
  begin
    OldLocation := Trim(OldLocation);
    if OldLocation <> '' then
    begin
      OldDataDir := AddBackslash(OldLocation) + 'data';
      NewDataDir := ExpandConstant('{localappdata}\FormulaOCR');
      if DirExists(OldDataDir) then
        CopyDirectoryRecursive(OldDataDir, NewDataDir);
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
  begin
    InternalDir := ExpandConstant('{app}\_internal');
    BackupDir := ExpandConstant('{app}\_internal.bak');
    if DirExists(BackupDir) or FileExists(BackupDir) then
      RaiseException('Previous runtime backup exists. Please recover it first: ' + BackupDir);
    MigrateLegacyData;
    if DirExists(InternalDir) then
    begin
      if not RenameFile(InternalDir, BackupDir) then
        RaiseException('Cannot back up the existing runtime. Please close FormulaOCR and retry.');
      RuntimeBackedUp := True;
    end;
  end
  else if CurStep = ssPostInstall then
  begin
    if not SaveStringToFile(InternalDir + '\runtime_revision.txt', '{#MyRuntimeRevision}', False) then
      RaiseException('Cannot write runtime_revision.txt.');
    InstallSucceeded := True;
    if RuntimeBackedUp then
      if not DelTree(BackupDir, True, True, True) then
        Log('Could not remove the old runtime backup: ' + BackupDir);
    RegDeleteKeyIncludingSubkeys(HKEY_CURRENT_USER, LegacyKey);
  end;
end;

procedure DeinitializeSetup;
begin
  if RuntimeBackedUp and (not InstallSucceeded) then
  begin
    if DirExists(InternalDir) then
      DelTree(InternalDir, True, True, True);
    if not RenameFile(BackupDir, InternalDir) then
      MsgBox('Cannot restore the previous runtime. Backup retained at ' + BackupDir, mbError, MB_OK);
  end;
end;

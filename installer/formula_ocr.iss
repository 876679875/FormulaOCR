; FormulaOCR 完整 Windows 安装包脚本（Inno Setup 6）
; 默认安装到 C:\Program Files\FormulaOCR（需要管理员权限），升级自动检测并覆盖旧版；
; 同时兼容自动迁移并清理 v1.2~v1.4 的旧用户级目录安装，绝不丢失用户配置与历史。

#ifndef MyAppVersion
  #define MyAppVersion "1.5.4"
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
DefaultDirName={code:GetDefaultDir}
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

[InstallDelete]
; 升级时清理旧版 _internal 残留，严格保留用户数据与外置模型目录
Type: filesandordirs; Name: "{app}\_internal"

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
function GetDefaultDir(Param: String): String;
var
  UninstallKey, OldLocation: String;
begin
  Result := ExpandConstant('{autopf}\{#MyAppName}');
  UninstallKey := 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#MyAppId}_is1';
  if not RegKeyExists(HKEY_LOCAL_MACHINE, UninstallKey) then
  begin
    if RegQueryStringValue(HKEY_CURRENT_USER, UninstallKey, 'InstallLocation', OldLocation) then
    begin
      OldLocation := RemoveBackslashUnlessRoot(Trim(OldLocation));
      if OldLocation <> '' then
        Result := OldLocation;
    end;
  end;
end;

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
        if (FindRec.Name <> '.') and (FindRec.Name <> '..') then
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
            FileCopy(SrcPath, DstPath, False);
          end;
        end;
      until not FindNext(FindRec);
    finally
      FindClose(FindRec);
    end;
  end;
end;

procedure MigrateAndRemoveLegacyPerUserInstall();
var
  UninstallKey, Uninstaller, OldLocation, OldDataDir, NewDataDir: String;
  ResultCode: Integer;
begin
  UninstallKey := 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#MyAppId}_is1';
  if not RegKeyExists(HKEY_CURRENT_USER, UninstallKey) then
    Exit;

  OldLocation := '';
  if RegQueryStringValue(HKEY_CURRENT_USER, UninstallKey, 'InstallLocation', OldLocation) then
  begin
    OldLocation := RemoveBackslashUnlessRoot(Trim(OldLocation));
    if OldLocation <> '' then
    begin
      OldDataDir := AddBackslash(OldLocation) + 'data';
      NewDataDir := ExpandConstant('{localappdata}\FormulaOCR');
      if DirExists(OldDataDir) then
        CopyDirectoryRecursive(OldDataDir, NewDataDir);

      if CompareText(OldLocation, RemoveBackslashUnlessRoot(ExpandConstant('{app}'))) <> 0 then
      begin
        if RegQueryStringValue(HKEY_CURRENT_USER, UninstallKey, 'UninstallString', Uninstaller) then
        begin
          Uninstaller := RemoveQuotes(Trim(Uninstaller));
          if FileExists(Uninstaller) then
            Exec(Uninstaller, '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
        end;
      end
      else
      begin
        // 覆盖同一目录时清理旧 HKCU 卸载项，避免“已安装的应用”出现重复条目
        RegDeleteKeyIncludingSubkeys(HKEY_CURRENT_USER, UninstallKey);
      end;
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
    MigrateAndRemoveLegacyPerUserInstall();
end;

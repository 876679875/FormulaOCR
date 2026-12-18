; FormulaOCR 完整 Windows 安装包脚本（Inno Setup 6）
; 统一使用当前用户级安装（PrivilegesRequired=lowest），免 UAC 弹窗且与增量更新权限一致。

#ifndef MyAppVersion
  #define MyAppVersion "1.4.0"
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
#define MyAppURL "https://github.com/876679875/formula_ocr"
#define MyAppExeName "FormulaOCR.exe"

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
PrivilegesRequired=lowest
OutputDir={#OutputDir}
OutputBaseFilename=FormulaOCR-v{#MyAppVersion}-Setup
SetupIconFile=..\assets\app.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/ultra64
SolidCompression=yes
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
; 升级时清理旧版 _internal 残留（例如 v1.2/v1.3 的 QtWebEngine 文件），严格不触碰 data 与 models 目录
Type: filesandordirs; Name: "{app}\_internal"

[Files]
; 程序本体与运行库（严格不包含用户 data/ 目录，升级自动保留用户配置与历史）
Source: "{#SourceDistDir}\*"; DestDir: "{app}"; Excludes: "data\*,data"; Flags: ignoreversion recursesubdirs createallsubdirs
; 外置离线 ONNX 模型，与 FormulaOCR.exe 同级，便于后续轻量增量升级复用
Source: "{#ModelDir}\*"; DestDir: "{app}\models\mfr-1.5-onnx"; Excludes: ".cache\*,.cache,.gitattributes"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

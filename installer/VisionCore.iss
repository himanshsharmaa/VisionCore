#ifndef MyAppVersion
  #define MyAppVersion "1.2.1"
#endif

[Setup]
AppName=VisionCore
AppVersion={#MyAppVersion}
AppPublisher=VisionCore
DefaultDirName={localappdata}\VisionCore
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=VisionCore_Setup
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\VisionCore.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce

[Files]
Source: "..\VisionCore_Portable\*"; DestDir: "{app}"; Excludes: "*.pyc,*__pycache__*"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\VisionCore"; Filename: "{app}\VisionCore.exe"
Name: "{autodesktop}\VisionCore"; Filename: "{app}\VisionCore.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VisionCore.exe"; Description: "{cm:LaunchProgram,VisionCore}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\artifacts"

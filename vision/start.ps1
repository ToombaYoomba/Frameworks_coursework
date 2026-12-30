$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root '.venv\Scripts\python.exe'
$action = New-ScheduledTaskAction -Execute $python -Argument '-u vision\series.py' -WorkingDirectory $root
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 36) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName WasteYOLO26 -Action $action -Principal $principal -Settings $settings
Start-ScheduledTask -TaskName WasteYOLO26

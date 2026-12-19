@echo off
echo Starting Thalia Sculpt with GPU debugging and glitch workaround options, log files
echo will be created in your temp folder, windows explorer will open after you 
echo close Thalia Sculpt to help you find them.
echo.
echo If you report a bug on https://github.com/DaschiSculpt/thalia/issues you can attach these files
echo by dragging them into the text area of your bug report, please include both
echo thalia_debug_output.txt and thalia_system_info.txt in your report.
echo.
pause
echo.
echo Starting Thalia Sculpt and waiting for it to exit....
setlocal

set PYTHONPATH=
set DEBUGLOGS="%temp%\thalia-sculpt\debug_logs"
set VK_LOADER_DEBUG=all
mkdir "%DEBUGLOGS%" > NUL 2>&1

"%~dp0\thalia" --debug --debug-gpu --debug-gpu-force-workarounds --python-expr "import bpy; bpy.context.preferences.filepaths.temporary_directory=r'%DEBUGLOGS%'; bpy.ops.wm.sysinfo(filepath=r'%DEBUGLOGS%\thalia_system_info.txt')" > "%DEBUGLOGS%\thalia_debug_output.txt" 2>&1 < %0
explorer "%DEBUGLOGS%"

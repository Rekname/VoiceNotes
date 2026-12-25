param([switch]$WithModels, [switch]$Cpu)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

if (-not [Environment]::Is64BitProcess) {
    throw "Для установки нужна 64-разрядная Windows и 64-разрядная PowerShell."
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "→ Устанавливаю менеджер пакетов uv…"
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if ($LASTEXITCODE -ne 0) { throw "Не удалось установить uv." }
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

$extra = "cpu"
if (-not $Cpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $gpus = & nvidia-smi -L 2>$null
    if ($LASTEXITCODE -eq 0 -and $gpus -match "GPU [0-9]+:") {
        $extra = "cuda"
        Write-Host "→ Найдена видеокарта NVIDIA: будет установлена версия с CUDA"
    }
}

Write-Host "→ Устанавливаю Python и библиотеки (это может занять несколько минут)…"
foreach ($attempt in 1..3) {
    uv sync --frozen --no-dev --extra $extra
    if ($LASTEXITCODE -eq 0) { break }
    if ($attempt -eq 3) { throw "Не удалось установить библиотеки. Проверьте подключение к интернету и запустите скрипт ещё раз." }
    Write-Host "→ Сбой загрузки, повторяю…"
    Start-Sleep 5
}

$python = Join-Path $PSScriptRoot ".venv\Scripts\pythonw.exe"
$icon = Join-Path $PSScriptRoot "voicenotes\ui\icon.ico"
Write-Host "→ Проверяю загрузку библиотек…"
& (Join-Path $PSScriptRoot ".venv\Scripts\python.exe") -c "import voicenotes, torch, ctranslate2, llama_cpp, sherpa_onnx, av, PySide6.QtMultimedia"
if ($LASTEXITCODE -ne 0) {
    throw "Не удалось загрузить библиотеки. Проверьте Microsoft Visual C++ Redistributable x64 (https://aka.ms/vc14/vc_redist.x64.exe) и сообщения выше."
}

# WScript.Shell can reject paths outside the active ANSI code page.
# Use the Unicode shell interface for both the target and the shortcut.
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

[ComImport, Guid("00021401-0000-0000-C000-000000000046")]
class ShellLink {}

[ComImport, Guid("000214F9-0000-0000-C000-000000000046"),
 InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IShellLinkW {
    void GetPath(IntPtr path, int length, IntPtr findData, uint flags);
    void GetIDList(out IntPtr list);
    void SetIDList(IntPtr list);
    void GetDescription(IntPtr value, int length);
    void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string value);
    void GetWorkingDirectory(IntPtr value, int length);
    void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string value);
    void GetArguments(IntPtr value, int length);
    void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string value);
    void GetHotkey(out short key);
    void SetHotkey(short key);
    void GetShowCmd(out int cmd);
    void SetShowCmd(int cmd);
    void GetIconLocation(IntPtr file, int length, out int index);
    void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string file, int index);
    void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string value, uint flags);
    void Resolve(IntPtr window, uint flags);
    void SetPath([MarshalAs(UnmanagedType.LPWStr)] string value);
}

public static class VoiceNotesShortcut {
    public static void Save(string path, string python, string root, string icon) {
        var link = (IShellLinkW)new ShellLink();
        link.SetPath(python);
        link.SetArguments("-m voicenotes");
        link.SetWorkingDirectory(root);
        link.SetIconLocation(icon, 0);
        link.SetDescription("Стенограммы, субтитры и конспекты аудиозаписей");
        ((IPersistFile)link).Save(path, true);
    }
}
'@
foreach ($dir in @([Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("Programs"))) {
    [VoiceNotesShortcut]::Save((Join-Path $dir "VoiceNotes.lnk"), $python, $PSScriptRoot, $icon)
}

if ($WithModels) {
    Write-Host "→ Скачиваю модели (~5 ГБ)…"
    & (Join-Path $PSScriptRoot ".venv\Scripts\python.exe") -m voicenotes.hub
    if ($LASTEXITCODE -ne 0) { throw "Не все модели загружены. Повторите загрузку в настройках VoiceNotes." }
}

Write-Host ""
Write-Host "Готово. Ярлык VoiceNotes добавлен на рабочий стол и в меню «Пуск»."
if (-not $WithModels) { Write-Host "При первом запуске приложение предложит скачать модели (~5 ГБ)." }

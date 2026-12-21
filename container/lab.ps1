<#
.SYNOPSIS
  Control the lab from Windows: a thin wrapper running container/lab.sh inside WSL (docs/07-lab-environment.md).
.EXAMPLE
  .\container\lab.ps1 up
  .\container\lab.ps1 doctor
  .\container\lab.ps1 logs -f
.NOTES
  The repository must live in the WSL file system (e.g. \\wsl$\Ubuntu\home\<you>\llm-lab), not under C:\.
  Pick the distro with -Distro or $env:LAB_WSL_DISTRO; the default distro is used otherwise.
  Other LAB_* variables set here reach lab.sh, e.g. `$env:LAB_ENGINE = 'docker'` when both Podman and Docker exist.
  Run from a \\wsl$ path, PowerShell may block the script as remote: `Unblock-File .\container\lab.ps1` once,
  or `powershell -ExecutionPolicy Bypass -File .\container\lab.ps1 up`.
  Arguments for lab.sh that look like PowerShell switches (-v, -d) go after `--`: `.\container\lab.ps1 logs -- --tail 50`.
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('build', 'up', 'down', 'restart', 'status', 'shell', 'logs', 'test', 'doctor', 'reset-data', 'help')]
    [string] $Command = 'help',

    [string] $Distro = $env:LAB_WSL_DISTRO,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Rest = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    throw 'wsl.exe not found: install WSL2 and an Ubuntu distro first (docs/07-lab-environment.md).'
}

$distroArgs = @()
if ($Distro) { $distroArgs = @('--distribution', $Distro) }

# This script sits in <repo>\container; ask WSL for the Linux path of the repository root.
$repoRoot = Split-Path -Parent $PSScriptRoot
$linuxRoot = (& wsl.exe @distroArgs --exec wslpath -a -u $repoRoot | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxRoot) {
    throw "WSL could not translate '$repoRoot' to a Linux path."
}
if ($linuxRoot -like '/mnt/*') {
    Write-Warning "The repository is on a Windows drive ($linuxRoot): bind mounts there are slow and get permissions wrong. Move it into the WSL file system."
}

# WSL imports only the Windows variables WSLENV names: list every LAB_* one so lab.sh sees it (LAB_ENGINE,
# LAB_PORT, ...). Restored afterwards, since $env changes outlive the script in this PowerShell session.
$savedWslEnv = $env:WSLENV
$labVars = @(Get-ChildItem env: | Where-Object { $_.Name -like 'LAB_*' -and $_.Name -ne 'LAB_WSL_DISTRO' } | ForEach-Object Name)
try {
    if ($labVars.Count -gt 0) {
        $env:WSLENV = (@($savedWslEnv) + $labVars | Where-Object { $_ }) -join ':'
    }
    # --exec: no shell in between, so every argument reaches lab.sh verbatim. `bash` also works when a clone
    # through Windows lost the executable bit.
    & wsl.exe @distroArgs --cd $linuxRoot --exec bash ./container/lab.sh $Command @Rest
    $code = $LASTEXITCODE
} finally {
    $env:WSLENV = $savedWslEnv
}
exit $code

<#
.SYNOPSIS
    Audits (and optionally fixes) DualGPU Flow + AMD-NR (OptiScaler) game directories,
    Windows GPU preferences, and Desktop launcher shortcuts.

.DESCRIPTION
    Read-only by default. Pass -Fix to apply safe universal hygiene fixes:
      - Remove stale hardcoded AMDNR-NeuralHub-080 paths when the folder is absent
      - Strip UTF-8 BOM from OptiScaler.ini
      - Remove duplicate nvngx.dll_mgpu_bridge.addon64 files
      - Change ReShade2.ini KeyOverlay from Home (36,0,0,0) to PgDn (34,0,0,0)

    Never touches Steam multiplayer libraries, kernel anti-cheat titles, or
    per-game AutoHDR / OptiScaler hook workarounds.
#>
[CmdletBinding()]
param(
    [string]$GamesRoot = 'C:\Games',
    [string]$DesktopPath = "$env:USERPROFILE\Desktop",
    [switch]$Fix
)

$ErrorActionPreference = 'Stop'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$gpuPrefPath = 'HKCU:\Software\Microsoft\DirectX\UserGpuPreferences'

function Set-IniKey {
    param([string]$Content, [string]$Key, [string]$Value)
    $pattern = "(?m)^(\s*" + [regex]::Escape($Key) + "\s*=\s*).*$"
    if ([regex]::IsMatch($Content, $pattern)) {
        return [regex]::Replace($Content, $pattern, "`${1}$Value")
    }
    return $Content
}

$issues = 0
$fixed = 0

Write-Host "=== DualGPU Flow + AMD-NR Fleet Audit (Fix=$Fix, Root=$GamesRoot) ==="
$addons = Get-ChildItem -Path $GamesRoot -Filter 'mgpu_bridge.addon64' -Recurse -Depth 5 -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notmatch '\\STEAM Launcher\\' } |
    Sort-Object FullName -Unique

Write-Host "Found $($addons.Count) configured game directories."

foreach ($addon in $addons) {
    $dir = $addon.DirectoryName
    $label = $dir.Substring([Math]::Min($GamesRoot.Length + 1, $dir.Length))

    # 1. Duplicate nvngx.dll_mgpu_bridge.addon64
    $dup = Join-Path $dir 'nvngx.dll_mgpu_bridge.addon64'
    if (Test-Path $dup) {
        $issues++
        Write-Host "[ISSUE] $label : duplicate nvngx.dll_mgpu_bridge.addon64"
        if ($Fix) {
            Remove-Item -Path $dup -Force
            $fixed++
            Write-Host "  [FIXED] removed duplicate"
        }
    }

    # 2. OptiScaler.ini BOM & stale AMDNR-NeuralHub-080 paths
    $ini = Join-Path $dir 'OptiScaler.ini'
    if (Test-Path $ini) {
        $bytes = [System.IO.File]::ReadAllBytes($ini)
        $hasBom = ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)
        $raw = [System.IO.File]::ReadAllText($ini, $utf8NoBom)
        $hasStaleNh = ($raw -match 'AMDNR-NeuralHub-080') -and -not (Test-Path (Join-Path $dir 'AMDNR-NeuralHub-080'))

        if ($hasBom -or $hasStaleNh) {
            $issues++
            Write-Host "[ISSUE] $label : OptiScaler.ini BOM=$hasBom staleNeuralHub=$hasStaleNh"
            if ($Fix) {
                $new = $raw
                if ($hasStaleNh) {
                    $new = Set-IniKey $new 'NvngxPath' 'auto'
                    $new = Set-IniKey $new 'NvngxDlssPath' 'auto'
                    $new = Set-IniKey $new 'NvngxFeaturePath' 'auto'
                    $new = Set-IniKey $new 'NeuralHubEnabled' 'false'
                }
                [System.IO.File]::WriteAllText($ini, $new, $utf8NoBom)
                $fixed++
                Write-Host "  [FIXED] rewrote OptiScaler.ini (UTF-8 no-BOM)"
            }
        }
    }

    # 3. ReShade2.ini Home key conflict
    $rs2 = Join-Path $dir 'ReShade2.ini'
    if (Test-Path $rs2) {
        $rs2Raw = [System.IO.File]::ReadAllText($rs2, $utf8NoBom)
        if ($rs2Raw -match '(?m)^KeyOverlay=36,0,0,0') {
            $issues++
            Write-Host "[ISSUE] $label : ReShade2.ini KeyOverlay=Home (conflicts with AMD-NR ToggleKey)"
            if ($Fix) {
                $rs2New = [regex]::Replace($rs2Raw, '(?m)^KeyOverlay=36,0,0,0', 'KeyOverlay=34,0,0,0')
                [System.IO.File]::WriteAllText($rs2, $rs2New, $utf8NoBom)
                $fixed++
                Write-Host "  [FIXED] set KeyOverlay=34,0,0,0 (PgDn)"
            }
        }
    }
}

# 4. Desktop shortcut check
Write-Host "=== Desktop Shortcut Audit ($DesktopPath) ==="
$ws = New-Object -ComObject WScript.Shell
$lnks = Get-ChildItem -Path $DesktopPath -Filter '*.lnk' -File -ErrorAction SilentlyContinue | Sort-Object Name
foreach ($lnk in $lnks) {
    $sc = $ws.CreateShortcut($lnk.FullName)
    $tgt = $sc.TargetPath
    if (-not (Test-Path $tgt)) {
        $issues++
        Write-Host "[ISSUE] Shortcut missing target: $($lnk.Name) -> $tgt"
        continue
    }
    if ($tgt -like '*.bat') {
        $batTxt = Get-Content -Path $tgt -Raw -ErrorAction SilentlyContinue
        $matchesExe = [regex]::Matches($batTxt, '"(S:\\Games\\[^"]+\.(?:exe|bat))"')
        foreach ($m in $matchesExe) {
            if (-not (Test-Path $m.Groups[1].Value)) {
                $issues++
                Write-Host "[ISSUE] Shortcut bat references missing file: $($lnk.Name) -> $($m.Groups[1].Value)"
            }
        }
    }
}

# 5. Summary of AutoHDR entries on configured games (informational)
Write-Host "=== AutoHDR Flags Check (Informational) ==="
$prefs = Get-ItemProperty -Path $gpuPrefPath -ErrorAction SilentlyContinue
if ($prefs) {
    $prefs.PSObject.Properties |
        Where-Object { $_.Name -like "$GamesRoot\*" -and $_.Name -notmatch '\\STEAM Launcher\\' -and $_.Value -match 'AutoHDREnable=2097' } |
        Sort-Object Name |
        ForEach-Object {
            Write-Host "[INFO] AutoHDREnable=2097 on $($_.Name) (disable per-game if SDR SetColorSpace1 error occurs)"
        }
}

Write-Host "=== SUMMARY: games=$($addons.Count) shortcuts=$($lnks.Count) issues=$issues fixed=$fixed ==="
if ($issues -gt 0 -and -not $Fix) {
    exit 1
}
exit 0

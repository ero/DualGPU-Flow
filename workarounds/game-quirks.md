# Dual-GPU (`780M iGPU + GTX 1060 eGPU`) + AMD-NR Fleet Hygiene & Game Quirks

> Verified on Windows 11 (Build 26300), AMD Radeon 780M (`0x1002:0x15BF`), NVIDIA GeForce GTX 1060 6GB (`0x10DE:0x1C03`), AMD-NR `v0.3.5.8-Final` (`OptiScaler v11.0.0`), `NoExcuse-FG v1.7.3`, `DualGPU Flow (mgpu_bridge.addon64)` `v1.3.3` (`2026-12-31`).

---

## 1. Universal Rules (Apply to ALL Configured Games)

1. **No stale cross-game `NvngxPath` / `NeuralHubEnabled` references:**
   - When `AMDNR-NeuralHub-080` is not present inside a game folder, set:
     ```ini
     NeuralHubEnabled = false
     NvngxPath = auto
     NvngxDlssPath = auto
     NvngxFeaturePath = auto
     ```
   - On `2026-12-31`, 15/20 games carried a stale hardcoded path pointing to `<GamesRoot>\The Witcher 3 - Remastered\bin\x64_dx12\AMDNR-NeuralHub-080` (which did not exist even in Witcher 3). Removing it also fixed the intermittent `0xc0000005` crash in *Shadow of the Tomb Raider* (`0/3` → `3/3` clean launches).
2. **Always write `OptiScaler.ini` as UTF-8 WITHOUT BOM:**
   - PowerShell 5.1 `Set-Content -Encoding UTF8` prepends `EF BB BF`, which breaks the first `[Section]` header. Use `[System.IO.File]::WriteAllText($path, $text, (New-Object System.Text.UTF8Encoding($false)))`.
3. **No duplicate `nvngx.dll_mgpu_bridge.addon64`:**
   - Keep only `mgpu_bridge.addon64` next to the game `.exe` (`Failed to register add-on: 0`).
4. **Overlay hotkey separation:**
   - AMD-NR / `OptiScaler` toggle: `Home` (`0x24`) / menu `Insert` (`0x2D`) / FG toggle `End` (`0x23`).
   - `ReShade2.ini` (GPU 1 bridge overlay): `KeyOverlay=34,0,0,0` (`PgDn`) so it never collides with `Home`.
5. **Windows GPU preference:**
   - Set `GpuPreference=1;` in `HKCU:\Software\Microsoft\DirectX\UserGpuPreferences` for the game `.exe` so it renders on the **AMD Radeon 780M iGPU**, keeping the **GTX 1060 6GB** free for DualGPU Flow offload.
6. **Never touch multiplayer / kernel anti-cheat titles:**
   - Steam multiplayer/anti-cheat libraries (`CS2`, `PUBG`, `Hell Let Loose`, `Squad`, `Bodycam`, `Quake Champions`, `Star Trek Online`, `NBA 2K26`) and kernel anti-cheat folders (`Battlefield 6`, `TCGR - Wildlands`) are strictly excluded.

---

## 2. Per-Game Workarounds (Do NOT Copy Blindly to Other Games)

| Game | Specific Quirk / Fix | Why |
|---|---|---|
| **Shadow of the Tomb Raider** (`SOTTR.exe`) | `UserGpuPreferences`: `AutoHDREnable=0;GpuPreference=1;` | Windows 11 AutoHDR (`AutoHDREnable=2097`) caused `IDXGISwapChain3::SetColorSpace1(0)` to fail with `[SwapChain] Error occurred during creation.` in SDR mode (`HDR=0`). |
| **Shadow of the Tomb Raider** (`SOTTR.exe`) | `OptiScaler.ini`: `EnableDlssInputs = false`, `EnableXeSSInputs = true`, `FfxDenoiserAllowPreRdna4 = false`, `DxgiFactoryWrapping = false`, `EarlyHooking = false`, `Dxgi = false`, `UseFakenvapi = false`, `LoadReShade = true`, `NeuralHubEnabled = false`, `NvngxPath/NvngxDlssPath/NvngxFeaturePath = auto`, `DisableOverlays = true` | Eliminates intermittent `0xc0000005` (`0x...abe2`) right after `GFSDK_ShadowLib Context creation succeeded` and prevents `EOSOVH-Win64-Shipping.dll` from wedging `CreateSwapChainForHwnd`. Verified **3/3 consecutive clean launches** with `RayTracing = 3`. |
| **Cyberpunk 2077** (`Cyberpunk2077.exe`) | `NoExcuse-FG`: `DepthAwareMfg = 0`; `OptiScaler.ini`: `[FrameGen] Enabled = false` | `DepthAwareMfg = 1` crashes deterministically (`0xC0000005`); Cyberpunk RT on 780M runs `6.5–11.1 FPS` base, so iGPU FG starts OFF and can be toggled with `END`. |
| **Atomfall** (`Atomfall_dx12.exe`) | `bin\dxgi.dll` kept as direct `ReShade64.dll` (`5,592,064 B`) | Direct ReShade DXGI path. Not launched unattended (uses custom external launcher). |
| **The Witcher 3 - Remastered** (`witcher3.exe`) | `OptiScaler\rdna3_mlfg.ini`: `ManualVrrHz = 180`, `External = false` | Earlier `ManualVrrHz = 30` capped FPS to `28.9`. |
| **NBA 2K27** (`NBA2K27.exe`) | Streamline internal caught exception (`sl-sha-*.dmp`, missing OTA `dlss_0`) | Game stays alive and creates swapchain + selects `GTX 1060` cleanly (`failReg=0`). Monitor if issues appear in gameplay. |

---

## 3. Fleet Launch Verification Matrix (`2026-12-31`)

All 15 newly tested direct-launch DX12 titles passed (`ALIVE`, `failReg=0`, `GTX 1060` selected, `0` crashes, `0` orphan processes). Four titles use `LogToFile = false` in `OptiScaler.ini` by default, so `OptiScaler.log` is only emitted when enabled.

| Game | Status | Notes |
|---|---|---|
| Shadow of the Tomb Raider | **FIXED (3/3)** | `AutoHDREnable=0` + clean `OptiScaler.ini` + `DisableOverlays=true`; `RayTracing=3` kept |
| Cyberpunk 2077 | **VERIFIED** | Previously verified this session (`v0.3.5.8-Final`, `XeSS-FG 3.0.2`, `NoExcuse-FG`) |
| The Witcher 3 - Remastered | **VERIFIED** | Previously verified this session (`ManualVrrHz=180`, `External=false`) |
| Atomic Heart | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| Dying Light - The Beast | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` (has `AutoHDREnable=2097`; no swapchain error on boot, disable if SDR swapchain error ever appears) |
| Forza Horizon 6 | **PASS (20s)** | `hasSwap=True`, `hasGtx=True`, `failReg=0` (longer initial boot) |
| Gothic 1 Remake | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| Horizon - Forbidden West CE | **PASS (24s)** | `optiVer=True`, `optiSwap=True`, `rsAddon=True`, `failReg=0`, `gtx1060=True`, `presents=44` |
| INDUSTRIA 2 | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| Kingdom Come - Deliverance II | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| NBA 2K27 | **PASS (24s)** | `optiVer=True`, `optiSwap=True`, `rsAddon=True`, `failReg=0`, `gtx1060=True` (Streamline caught OTA `dlss_0` exception) |
| REANIMAL | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| S.T.A.L.K.E.R. 2 | **PASS (24s)** | `optiVer=True`, `optiSwap=True`, `rsAddon=True`, `failReg=0`, `gtx1060=True`, `presents=30` |
| Samson | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| Silent Hill 2 | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| The Alters | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| The Invincible | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| The Mound - Omen of Cthulhu | **PASS (24s)** | `rsAddon=True`, `rsSwap=True`, `failReg=0`, `gtx1060=True` |
| Atomfall | **SKIPPED (external launcher)** | INI cleaned (`BOM=False`), shortcut verified |
| Crimson Desert | **SKIPPED (external launcher)** | INI cleaned (`BOM=False`), shortcut verified |
| Mafia - The Old Country | **LAUNCHER OK** | No DualGPU addon / OptiScaler installed; Desktop shortcut verified |
| Skyrim - Anniversary Edition | **SHORTCUT ADDED** | Clean non-Steam SP; no DX12 addon injected (`SkyrimSE.exe` shortcut + `GpuPreference=1`) |
| STAR WARS - Squadrons | **SHORTCUT ADDED** | Clean non-Steam SP; no DX12 addon injected (`starwarssquadrons.exe` shortcut + `GpuPreference=1`) |
| Total Chaos | **SHORTCUT ADDED** | Clean non-Steam SP; no DX12 addon injected (`Total Chaos.exe` shortcut + `GpuPreference=1`) |

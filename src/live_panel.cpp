// MGPU Bridge - PanelOverPicture: the live panel. See live_panel.hpp.
//
// Contributed in the N01950 pull request (Far Cry 6 and Kingdom Come:
// Deliverance II on the contributor's rig), moved into its own file with its
// key read at attach, its event registered only with the key, R-numbered
// lines, and the R293 input-release guard.

#include <windows.h>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>

// Same ImGui preamble as dllmain.cpp (P7.1): ImTextureID must be ImU64 and the
// version must match reshade_overlay.hpp. Without ImGui, everything below
// compiles to "off".
#if defined(__has_include)
#  if __has_include(<imgui.h>)
#    define MGPU_HAVE_IMGUI 1
#    define ImTextureID ImU64
#    include <imgui.h>
#  endif
#endif

#include <reshade.hpp>

#include "live_panel.hpp"
#include "diag.hpp"
#include "fg_fsr.hpp"
#include "fg_neural_dp4a.hpp"
#include "fg_statfusion_v3.hpp"
#include "fg_rife_v425.hpp"
#include "fg_xess3.hpp"
#include "dataset_rec.hpp"
#include "fg_gpu1.hpp"
#include "gpu1_context.hpp"
#include "mgpu_ini_parser.hpp"
#include "telemetry_warp.hpp"
#include "xess_gpu1.hpp"

namespace mgpu::live_panel
{
namespace
{
// ---- R292: the key, read once at attach --------------------------------------
std::atomic<int> g_key{-1};   // -1 not read, 0 off, 1 on

int read_key(void *module)
{
    wchar_t mod[MAX_PATH] = {};
    const DWORD len = (module != nullptr) ? GetModuleFileNameW((HMODULE)module, mod, MAX_PATH) : 0;
    if (len == 0 || len >= MAX_PATH) return 0;
    wchar_t *slash = wcsrchr(mod, L'\\');
    if (slash == nullptr) return 0;
    slash[1] = L'\0';
    wchar_t path[MAX_PATH] = {};
    _snwprintf_s(path, MAX_PATH, _TRUNCATE, L"%lsmgpu.ini", mod);
    FILE *f = nullptr;
    if (_wfopen_s(&f, path, L"rb") != 0 || f == nullptr) return 0;
    static char buf[mgpu::config::MAX_BYTES + 2u];
    const size_t got = fread(buf, 1, mgpu::config::MAX_BYTES + 1u, f);
    fclose(f);
    if (got > mgpu::config::MAX_BYTES) return 0;
    buf[got] = '\0';
    const char *k = mgpu::config::find(buf, got, "PanelOverPicture");
    return (k != nullptr && *k == '1') ? 1 : 0;
}

// ---- the panel's state ------------------------------------------------------
std::atomic<int>    g_live{0};            // 1 = the panel is up on the neural layer
std::atomic<void *> g_game{nullptr};      // the game's effect runtime
std::atomic<void *> g_windowless{nullptr};// the GPU 1 runtime with no window = the neural picture
std::atomic<void *> g_gpu1_rt{nullptr};   // any GPU 1 runtime (including Gpu1Upscale=1 bridge_hwnd chain)
std::atomic<void *> g_host{nullptr};      // the runtime the panel was actually opened on
std::atomic<int>    g_said_host{0};
std::atomic<int>    g_probe{0};

// Live Numpad FrameGen/Warp hotkeys, HUD overlays (Num 9 FPS, Num 6 Latency/Warp), Warp menu (Num 0)
std::atomic<unsigned long long> g_toast_until_ms{0};
std::atomic<bool>   g_startup_toast_shown{false};
std::atomic<bool>   g_startup_toast_active{false};
std::atomic<bool>   g_bridge_welcome_shown{false};
std::atomic<unsigned long long> g_first_overlay_ms{0};
std::atomic<uint32_t> g_game_overlay_frames{0};
std::atomic<bool>   g_fps_hud{false};
std::atomic<bool>   g_lat_hud{false};
std::atomic<bool>   g_warp_menu{false};
std::atomic<bool>   g_help_menu{false};
std::atomic<int>    g_help_tab{0};
std::atomic<bool>   g_sf3_paused_by_xess{false}; // v1.1.4: auto-restore SF3 v3.3 when leaving XeSS!

// v1.1.3: Persistent User Slot (mgpu_user_slot.ini beside addon) + Best-Default Reset helpers
bool get_slot_ini_path(wchar_t out_path[MAX_PATH])
{
    HMODULE hm = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&get_slot_ini_path), &hm) || hm == nullptr)
        return false;
    const DWORD len = GetModuleFileNameW(hm, out_path, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return false;
    wchar_t *sl = wcsrchr(out_path, L'\\');
    if (!sl) return false;
    sl[1] = L'\0';
    wcscat_s(out_path, MAX_PATH, L"mgpu_user_slot.ini");
    return true;
}

void write_slot_int(const wchar_t *ini, const wchar_t *sec, const wchar_t *key, int val)
{
    wchar_t b[32];
    _snwprintf_s(b, 32, _TRUNCATE, L"%d", val);
    WritePrivateProfileStringW(sec, key, b, ini);
}
void write_slot_flt(const wchar_t *ini, const wchar_t *sec, const wchar_t *key, float val)
{
    wchar_t b[32];
    _snwprintf_s(b, 32, _TRUNCATE, L"%.4f", (double)val);
    WritePrivateProfileStringW(sec, key, b, ini);
}
int read_slot_int(const wchar_t *ini, const wchar_t *sec, const wchar_t *key, int def_v)
{
    return (int)GetPrivateProfileIntW(sec, key, def_v, ini);
}
float read_slot_flt(const wchar_t *ini, const wchar_t *sec, const wchar_t *key, float def_v)
{
    wchar_t b[48] = {};
    wchar_t d[32] = {};
    _snwprintf_s(d, 32, _TRUNCATE, L"%.4f", (double)def_v);
    GetPrivateProfileStringW(sec, key, d, b, 48, ini);
    return (float)_wtof(b);
}

void save_user_slot(int sec) // 0=ALL, 1=FG/Model, 2=Upscaler, 3=FrameWarp
{
    wchar_t ini[MAX_PATH] = {};
    if (!get_slot_ini_path(ini)) return;
    if (sec == 0 || sec == 3)
    {
        write_slot_int(ini, L"FrameWarp", L"Enabled",      mgpu::twarp::warp_enabled() ? 1 : 0);
        write_slot_int(ini, L"FrameWarp", L"AutoPause",    mgpu::twarp::warp_auto_menu_pause() ? 1 : 0);
        write_slot_int(ini, L"FrameWarp", L"InvertX",      mgpu::twarp::warp_invert_x() ? 1 : 0);
        write_slot_int(ini, L"FrameWarp", L"InvertY",      mgpu::twarp::warp_invert_y() ? 1 : 0);
        write_slot_flt(ini, L"FrameWarp", L"SensX",        mgpu::twarp::warp_sens_x());
        write_slot_flt(ini, L"FrameWarp", L"SensY",        mgpu::twarp::warp_sens_y());
        write_slot_flt(ini, L"FrameWarp", L"TauMs",        mgpu::twarp::warp_tau_ms());
        write_slot_flt(ini, L"FrameWarp", L"MaxShiftPx",   mgpu::twarp::warp_max_px());
        write_slot_flt(ini, L"FrameWarp", L"SmoothMs",     mgpu::twarp::warp_smooth_ms());
        write_slot_flt(ini, L"FrameWarp", L"OverscanPct",  mgpu::twarp::warp_overscan_pct());
        write_slot_int(ini, L"FrameWarp", L"PresentVsync", mgpu::gpu1::present_vsync_enabled() ? 1 : 0);
        write_slot_int(ini, L"FrameWarp", L"Saved",        1);
    }
    if (sec == 0 || sec == 2)
    {
        write_slot_int(ini, L"Upscaler", L"XeSSEnabled",   mgpu::xess_g1::enabled() ? 1 : 0);
        write_slot_int(ini, L"Upscaler", L"XeSSQuality",   mgpu::xess_g1::quality_mode());
        write_slot_int(ini, L"Upscaler", L"Filter",        mgpu::twarp::upscale_filter());
        write_slot_flt(ini, L"Upscaler", L"RCAS",          mgpu::twarp::rcas_sharpness());
        write_slot_flt(ini, L"Upscaler", L"Clarity",       mgpu::twarp::clarity());
        write_slot_int(ini, L"Upscaler", L"MaxFps",        mgpu::twarp::max_fps());
        write_slot_flt(ini, L"Upscaler", L"HudGuard",      mgpu::fgfsr::hud_guard());
        write_slot_int(ini, L"Upscaler", L"Saved",         1);
    }
    if (sec == 0 || sec == 1)
    {
        write_slot_int(ini, L"FrameGen", L"EngineMode",    mgpu::fgfsr::engine_mode());
        write_slot_int(ini, L"FrameGen", L"RifeScaleMode", mgpu::rife_v425::scale_mode());
        write_slot_int(ini, L"FrameGen", L"XeSSFGInterp",  (int)mgpu::fg_xess3::num_interp());
        write_slot_int(ini, L"FrameGen", L"EngineMvAuto",  mgpu::fgfsr::engine_mv_auto() ? 1 : 0);
        write_slot_int(ini, L"FrameGen", L"SoftmaxSplat",  mgpu::fgfsr::softmax_splat() ? 1 : 0);
        write_slot_int(ini, L"FrameGen", L"TemporalCache", mgpu::fgfsr::temporal_cache() ? 1 : 0);
        write_slot_int(ini, L"FrameGen", L"ExtrapMode",    mgpu::fgfsr::extrap_mode() ? 1 : 0);
        write_slot_int(ini, L"FrameGen", L"SF3Enabled",    mgpu::sf3_dp4a::enabled() ? 1 : 0);
        write_slot_flt(ini, L"FrameGen", L"SF3Strength",   mgpu::sf3_dp4a::strength());
        write_slot_int(ini, L"FrameGen", L"MenuGuard",     mgpu::fg::menu_guard_enabled() ? 1 : 0);
        write_slot_int(ini, L"FrameGen", L"Saved",         1);
    }
    mgpu::diag::info("[MGPU][SLOT] Saved user settings slot to mgpu_user_slot.ini.");
}

bool load_user_slot(int sec)
{
    wchar_t ini[MAX_PATH] = {};
    if (!get_slot_ini_path(ini)) return false;
    bool loaded_any = false;
    if ((sec == 0 || sec == 3) && read_slot_int(ini, L"FrameWarp", L"Saved", 0) != 0)
    {
        mgpu::twarp::set_warp_enabled(read_slot_int(ini, L"FrameWarp", L"Enabled", 0) != 0);
        mgpu::twarp::set_warp_auto_menu_pause(read_slot_int(ini, L"FrameWarp", L"AutoPause", 1) != 0);
        mgpu::twarp::set_warp_invert_x(read_slot_int(ini, L"FrameWarp", L"InvertX", 0) != 0);
        mgpu::twarp::set_warp_invert_y(read_slot_int(ini, L"FrameWarp", L"InvertY", 0) != 0);
        mgpu::twarp::set_warp_sens_x(read_slot_flt(ini, L"FrameWarp", L"SensX", 0.35f));
        mgpu::twarp::set_warp_sens_y(read_slot_flt(ini, L"FrameWarp", L"SensY", 0.35f));
        mgpu::twarp::set_warp_tau_ms(read_slot_flt(ini, L"FrameWarp", L"TauMs", 45.0f));
        mgpu::twarp::set_warp_max_px(read_slot_flt(ini, L"FrameWarp", L"MaxShiftPx", 96.0f));
        mgpu::twarp::set_warp_smooth_ms(read_slot_flt(ini, L"FrameWarp", L"SmoothMs", 3.0f));
        mgpu::twarp::set_warp_overscan_pct(read_slot_flt(ini, L"FrameWarp", L"OverscanPct", 1.5f));
        mgpu::gpu1::set_present_vsync(read_slot_int(ini, L"FrameWarp", L"PresentVsync", 1) != 0);
        loaded_any = true;
    }
    if ((sec == 0 || sec == 2) && read_slot_int(ini, L"Upscaler", L"Saved", 0) != 0)
    {
        const bool want_xess = (read_slot_int(ini, L"Upscaler", L"XeSSEnabled", 0) != 0);
        mgpu::xess_g1::set_quality_mode(read_slot_int(ini, L"Upscaler", L"XeSSQuality", 3));
        if (want_xess && mgpu::sf3_dp4a::enabled())
            mgpu::sf3_dp4a::set_enabled(false);
        mgpu::xess_g1::set_enabled(want_xess);
        mgpu::twarp::set_upscale_filter(read_slot_int(ini, L"Upscaler", L"Filter", 1));
        mgpu::twarp::set_rcas_sharpness(read_slot_flt(ini, L"Upscaler", L"RCAS", 0.40f));
        mgpu::twarp::set_clarity(read_slot_flt(ini, L"Upscaler", L"Clarity", 0.20f));
        mgpu::twarp::set_max_fps(read_slot_int(ini, L"Upscaler", L"MaxFps", 174));
        mgpu::fgfsr::set_hud_guard(read_slot_flt(ini, L"Upscaler", L"HudGuard", 1.00f));
        loaded_any = true;
    }
    if ((sec == 0 || sec == 1) && read_slot_int(ini, L"FrameGen", L"Saved", 0) != 0)
    {
        const int want_em = read_slot_int(ini, L"FrameGen", L"EngineMode", mgpu::rife_v425::ready() ? 2 : 0);
        mgpu::fgfsr::set_engine_mode(want_em);
        mgpu::rife_v425::set_scale_mode(read_slot_int(ini, L"FrameGen", L"RifeScaleMode", 0));
        mgpu::fg_xess3::set_num_interp((uint32_t)read_slot_int(ini, L"FrameGen", L"XeSSFGInterp", 1));
        mgpu::fgfsr::set_engine_mv_auto(read_slot_int(ini, L"FrameGen", L"EngineMvAuto", 1) != 0);
        mgpu::fgfsr::set_softmax_splat(read_slot_int(ini, L"FrameGen", L"SoftmaxSplat", 1) != 0);
        mgpu::fgfsr::set_temporal_cache(read_slot_int(ini, L"FrameGen", L"TemporalCache", 1) != 0);
        mgpu::fgfsr::set_extrap_mode(read_slot_int(ini, L"FrameGen", L"ExtrapMode", 0) != 0);
        const bool want_sf3 = (read_slot_int(ini, L"FrameGen", L"SF3Enabled", 1) != 0);
        if ((want_em == 2 || (want_em == 0 && want_sf3)) && mgpu::xess_g1::enabled())
            mgpu::xess_g1::set_enabled(false);
        mgpu::sf3_dp4a::set_enabled(want_sf3);
        mgpu::sf3_dp4a::set_strength(read_slot_flt(ini, L"FrameGen", L"SF3Strength", 1.00f));
        mgpu::fg::set_menu_guard_enabled(read_slot_int(ini, L"FrameGen", L"MenuGuard", 1) != 0);
        loaded_any = true;
    }
    if (loaded_any)
        mgpu::diag::info("[MGPU][SLOT] Loaded user settings slot from mgpu_user_slot.ini.");
    return loaded_any;
}

void reset_defaults_section(int sec) // 0=ALL, 1=FG/Model, 2=Upscaler, 3=FrameWarp
{
    if (sec == 0 || sec == 3)
    {
        mgpu::twarp::set_warp_strength(1.00f);
        mgpu::twarp::set_warp_sens_x(0.35f);
        mgpu::twarp::set_warp_sens_y(0.35f);
        mgpu::twarp::set_warp_tau_ms(45.0f);
        mgpu::twarp::set_warp_max_px(96.0f);
        mgpu::twarp::set_warp_smooth_ms(3.0f);
        mgpu::twarp::set_warp_overscan_pct(1.5f);
        mgpu::twarp::set_warp_auto_menu_pause(true);
        mgpu::twarp::set_warp_invert_x(false);
        mgpu::twarp::set_warp_invert_y(false);
    }
    if (sec == 0 || sec == 2)
    {
        mgpu::xess_g1::set_enabled(false);
        mgpu::twarp::set_upscale_filter(1); // Sharp Lanczos-3
        mgpu::twarp::set_rcas_sharpness(0.40f);
        mgpu::twarp::set_clarity(0.20f);
        mgpu::twarp::set_max_fps(174);
        mgpu::fgfsr::set_hud_guard(1.00f);
        if (g_sf3_paused_by_xess.exchange(false, std::memory_order_relaxed) ||
            (mgpu::sf3_dp4a::ready() && !mgpu::sf3_dp4a::enabled()))
        {
            mgpu::sf3_dp4a::set_enabled(true);
            mgpu::diag::info("[MGPU][SF3] Auto-restored StatFusion v3.3 Split-DP4a -> ON (best FrameGen quality).");
        }
    }
    if (sec == 0 || sec == 1)
    {
        mgpu::fgfsr::set_engine_mode(mgpu::rife_v425::ready() ? 2 : 0);
        mgpu::rife_v425::set_scale_mode(0); // Fast (640x368, 215-286 FPS cap @ 6x)
        mgpu::fg_xess3::set_num_interp(1u);
        mgpu::fgfsr::set_engine_mv_auto(true);
        mgpu::fgfsr::set_softmax_splat(true);
        mgpu::fgfsr::set_temporal_cache(true);
        mgpu::fgfsr::set_extrap_mode(false);
        if (mgpu::xess_g1::enabled()) mgpu::xess_g1::set_enabled(false);
        mgpu::sf3_dp4a::set_enabled(true);
        mgpu::sf3_dp4a::set_strength(1.00f);
        mgpu::fg::set_menu_guard_enabled(true);
    }
    mgpu::diag::info("[MGPU][SLOT] Reset settings section to best defaults.");
}

// v0.7.3: Direct hit-test UI input state (100% immune to Dear ImGui 1.92.5 NewFrame() ClearActiveID()!).
// Written every frame by feed_input() and consumed directly by Num 0 buttons, checkboxes, and draggable sliders.
float    g_ui_mx             = -10000.0f;
float    g_ui_my             = -10000.0f;
bool     g_ui_lmb_down       = false;
bool     g_ui_lmb_click      = false;
bool     g_ui_click_consumed = false;
uint32_t g_ui_drag_id        = 0u;
char     g_ui_last_action[128] = "Ready - drag any bar or click any button";

// R293: the last time the host's reshade_overlay event fired (GetTickCount64).
std::atomic<unsigned long long> g_host_drawn_ms{0};
std::atomic<int> g_guard_said{0};
constexpr unsigned long long GUARD_BLOCK_MS   = 250;    // drawn this recently: block the game's input
constexpr unsigned long long GUARD_RELEASE_MS = 2000;   // not drawn this long: the panel is gone

// The pointer as ReShade tracks it on the GAME runtime (it survives raw input
// with RIDEV_NOLEGACY; GetCursorPos does not). One atomic each, so the game
// thread (writer) and the bridge thread (reader) cannot tear a pair apart.
std::atomic<unsigned long long> g_pos{0};    // (float x << 32) | float y
std::atomic<unsigned long long> g_disp{0};   // the game runtime's DisplaySize, same packing
std::atomic<unsigned> g_btn{0};              // bit0 L, bit1 R, bit2 M, bit3 = position valid
std::atomic<int>    g_wheel_x100{0};         // accumulated wheel delta * 100
std::atomic<void *> g_bridge_hwnd{nullptr};  // GPU-1 bridge overlay window for Gpu1Upscale=1
std::atomic<uint32_t> g_reshade_hk{0};       // secondary hotkey bits from game runtime->is_key_pressed()

// v0.7.4: Direct native Win32 mouse stream from bridge_wndproc (0..2559, 0..1439 exact 1:1 pixels + SetCapture drag!).
// Completely immune to WH_MOUSE_LL hook timeouts, ReShade block_input_next_frame, and game 1080p window offsets!
std::atomic<int>       g_bw_x{-1};
std::atomic<int>       g_bw_y{-1};
std::atomic<unsigned>  g_bw_btn{0};
std::atomic<unsigned>  g_bw_edge{0};
std::atomic<ULONGLONG> g_bw_last_ms{0};

void update_window_passthrough()
{
    const bool interactive = (g_live.load(std::memory_order_relaxed) != 0) ||
                             g_warp_menu.load(std::memory_order_relaxed) ||
                             g_help_menu.load(std::memory_order_relaxed);
    if (interactive)
        g_host_drawn_ms.store(GetTickCount64(), std::memory_order_relaxed);
    if (mgpu::gpu1::gpu1_upscale_mode() && !mgpu::gpu1::dcomp_overlay_mode())
    {
        HWND bh = (HWND)g_bridge_hwnd.load(std::memory_order_relaxed);
        if (bh != nullptr && IsWindow(bh))
        {
            const bool make_opaque = interactive && mgpu::gpu1::bridge_output_active();
            LONG_PTR ex = GetWindowLongPtrW(bh, GWL_EXSTYLE);
            LONG_PTR nx = make_opaque
                ? (ex & ~(WS_EX_TRANSPARENT | WS_EX_LAYERED))
                : (ex | WS_EX_TRANSPARENT | WS_EX_LAYERED);
            if (nx != ex)
            {
                SetWindowLongPtrW(bh, GWL_EXSTYLE, nx);
                SetWindowPos(bh, nullptr, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
            }
        }
    }
}

inline unsigned long long pack2(float a, float b)
{
    unsigned ua = 0, ub = 0;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    return ((unsigned long long)ua << 32) | (unsigned long long)ub;
}
inline void unpack2(unsigned long long v, float &a, float &b)
{
    const unsigned ua = (unsigned)(v >> 32), ub = (unsigned)(v & 0xFFFFFFFFu);
    memcpy(&a, &ua, 4);
    memcpy(&b, &ub, 4);
}

#if defined(MGPU_HAVE_IMGUI)
// ---- the input feed ------------------------------------------------------------
// The GPU 1 runtime's ImGuiIO is written by nobody: ReShade feeds input only
// into a runtime that has a window, and a composition swapchain has none. So
// its io fields are free, and writing them is the panel's input path. The
// ImGui event API is not in the add-on function table; the plain fields are
// declared in imgui.h and need no import. ImGui derives clicks from them at
// the next NewFrame (one frame of latency).
//
// The pointer is normalised over the GAME runtime's display and scaled into
// this runtime's display, so the two may differ in size. GetCursorPos is the
// fallback only (frozen under raw input).
void feed_input(reshade::api::effect_runtime *runtime)
{
    // Every exit carries a reason; a change of reason is logged at once.
    static const char *last_why = "(nothing yet)";
    const char *why = "ok";

    do
    {
        if (runtime == nullptr) { why = "no runtime"; break; }
        if (!mgpu::gpu1::dcomp_overlay_mode() && !mgpu::gpu1::gpu1_upscale_mode())
        { why = "DcompOverlay and Gpu1Upscale off"; break; }
        const bool interactive = (g_live.load(std::memory_order_relaxed) != 0) ||
                                 g_warp_menu.load(std::memory_order_relaxed) ||
                                 g_help_menu.load(std::memory_order_relaxed);
        static bool   s_prev_down[3] = { false, false, false };
        static float  s_down_dur[3]  = { -1.0f, -1.0f, -1.0f };
        static bool   s_down_own[3]  = { false, false, false };
        static ImVec2 s_prev_pos(-FLT_MAX, -FLT_MAX);
        static POINT  s_prev_desk_p{ -99999, -99999 };
        static float  s_prev_gx = -99999.0f, s_prev_gy = -99999.0f;
        static float  s_virt_x = -1.0f, s_virt_y = -1.0f;
        static ULONGLONG s_last_desk_ms = 0ull;
        static ULONGLONG s_last_game_ms = 0ull;
        static ULONGLONG s_last_raw_ms  = 0ull;
        static int    s_active_src = 0; // 0=desk, 1=game_io, 2=raw_virt
        if (!interactive)
        {
            s_virt_x = -1.0f;
            s_virt_y = -1.0f;
            s_prev_desk_p = POINT{ -99999, -99999 };
            s_prev_gx = -99999.0f; s_prev_gy = -99999.0f;
            s_last_desk_ms = s_last_game_ms = s_last_raw_ms = 0ull;
            s_active_src = 0;
            g_ui_lmb_down = false;
            g_ui_lmb_click = false;
            g_ui_drag_id = 0u;
            // Drain stale latched edges while menu is closed so opening Num 0 NEVER fires a bogus click #1!
            int _dx, _dy, _lx, _ly; unsigned _lb;
            (void)mgpu::twarp::get_ll_mouse(_lx, _ly, _lb, _dx, _dy);
            g_bw_btn.store(0u, std::memory_order_relaxed);
            g_bw_edge.store(0u, std::memory_order_relaxed);
            g_bw_last_ms.store(0ull, std::memory_order_relaxed);
            // PP4: nothing else writes this runtime's io, and this event keeps its
            // ImGui frames running with the panel closed, so ImGui's pointer stayed
            // on the picture where the panel last had it.
            if (is_host((void *)runtime) || (void *)runtime == g_gpu1_rt.load(std::memory_order_relaxed))
            {
                ImGuiIO &cio = ImGui::GetIO();
                cio.MouseDrawCursor = false;
                for (int b = 0; b < 3; ++b)
                {
                    cio.MouseDown[b] = false;
                    cio.MouseClicked[b] = false;
                    cio.MouseReleased[b] = false;
                    cio.MouseClickedCount[b] = 0u;
                    cio.MouseDownDurationPrev[b] = -1.0f;
                    cio.MouseDownDuration[b] = -1.0f;
                    cio.MouseDownOwned[b] = false;
                    cio.MouseDownOwnedUnlessPopupClose[b] = false;
                    ImGuiKeyData &kd = cio.KeysData[(ImGuiKey_MouseLeft + b) - ImGuiKey_NamedKey_BEGIN];
                    kd.Down = false;
                    kd.DownDurationPrev = -1.0f;
                    kd.DownDuration = -1.0f;
                    kd.AnalogValue = 0.0f;
                    s_prev_down[b] = false;
                    s_down_dur[b] = -1.0f;
                    s_down_own[b] = false;
                }
                s_prev_pos = ImVec2(-FLT_MAX, -FLT_MAX);
            }
            why = "panel not live";
            break;
        }

        void *host = g_host.load(std::memory_order_relaxed);
        if (host == nullptr) host = g_windowless.load(std::memory_order_relaxed);
        if (host == nullptr) host = g_gpu1_rt.load(std::memory_order_relaxed);
        // R298: the game runtime calls in every frame while the panel is open.
        // Its reason never changes, but it shared last_why with the host, so
        // the two alternated and every call logged a CHANGED line (86% of an
        // FC6 log). It returns here without logging; nothing else differs.
        if ((void *)runtime != host) return;

        // R293: the host is drawing the panel now.
        g_host_drawn_ms.store(GetTickCount64(), std::memory_order_relaxed);

        ImGuiIO &io = ImGui::GetIO();

        const unsigned btn = g_btn.load(std::memory_order_relaxed);
        float gx = 0.0f, gy = 0.0f, gdw = 0.0f, gdh = 0.0f;
        unpack2(g_pos.load(std::memory_order_relaxed), gx, gy);
        unpack2(g_disp.load(std::memory_order_relaxed), gdw, gdh);
        const bool gx_sane = std::isfinite(gx) && std::isfinite(gy) &&
                             gx >= -512.0f && gx <= gdw + 512.0f &&
                             gy >= -512.0f && gy <= gdh + 512.0f;
        const bool from_game = (btn & 8u) != 0u && gdw > 0.0f && gdh > 0.0f && gx_sane;

        const bool upscale_direct = mgpu::gpu1::gpu1_upscale_mode() && !mgpu::gpu1::dcomp_overlay_mode();
        float u = 0.0f, v = 0.0f;
        float want_x = 0.0f, want_y = 0.0f;
        const char *src_name = "WH_MOUSE_LL desktop (1:1)";

        // Read native bridge_hwnd Win32 WM_MOUSEMOVE/WM_LBUTTON* stream (exact 1:1 2560x1440 pixels, SetCapture drag!).
        const ULONGLONG now_ms = GetTickCount64();
        const ULONGLONG bw_ms  = g_bw_last_ms.load(std::memory_order_acquire);
        const bool have_bw     = (bw_ms != 0ull && (now_ms - bw_ms) < 5000ull);
        const int  bw_x        = g_bw_x.load(std::memory_order_relaxed);
        const int  bw_y        = g_bw_y.load(std::memory_order_relaxed);
        const unsigned bw_live = g_bw_btn.load(std::memory_order_acquire) & 7u;
        const unsigned bw_edge = g_bw_edge.exchange(0u, std::memory_order_acq_rel) & 7u;

        // Also read real OS cursor via GetCursorPos (never relies on stale WH_MOUSE_LL!) + WH_MOUSE_LL fallback
        int ll_x = 0, ll_y = 0, ll_dx = 0, ll_dy = 0;
        unsigned ll_btn = 0u;
        (void)mgpu::twarp::get_ll_mouse(ll_x, ll_y, ll_btn, ll_dx, ll_dy);
        POINT desk_p{};
        bool have_desk_p = (GetCursorPos(&desk_p) != FALSE);

        // Combine direct bridge_hwnd Win32 buttons + WH_MOUSE_LL + game runtime buttons!
        const unsigned ll_live = ll_btn & 7u;
        const unsigned ll_edge = (ll_btn >> 4) & 7u;
        const bool ldown = ((bw_live & 1u) != 0u) || ((ll_live & 1u) != 0u) || ((btn & 1u) != 0u) ||
                           ((((bw_edge | ll_edge) & 1u) != 0u) && !s_prev_down[0]);
        const bool rdown = ((bw_live & 2u) != 0u) || ((ll_live & 2u) != 0u) || ((btn & 2u) != 0u) ||
                           ((((bw_edge | ll_edge) & 2u) != 0u) && !s_prev_down[1]);
        const bool mdown = ((bw_live & 4u) != 0u) || ((ll_live & 4u) != 0u) || ((btn & 4u) != 0u) ||
                           ((((bw_edge | ll_edge) & 4u) != 0u) && !s_prev_down[2]);

        const bool desk_moved = have_desk_p && (s_prev_desk_p.x != -99999) &&
                                (desk_p.x != s_prev_desk_p.x || desk_p.y != s_prev_desk_p.y);
        const bool game_moved = from_game && (s_prev_gx > -90000.0f) &&
                                (std::fabs(gx - s_prev_gx) > 0.25f || std::fabs(gy - s_prev_gy) > 0.25f);
        const bool raw_moved  = (ll_dx != 0 || ll_dy != 0);
        if (have_desk_p) s_prev_desk_p = desk_p;
        if (from_game)   { s_prev_gx = gx; s_prev_gy = gy; }

        if (desk_moved) s_last_desk_ms = now_ms;
        if (game_moved) s_last_game_ms = now_ms;
        if (raw_moved)  s_last_raw_ms  = now_ms;

        // v0.7.4 Priority #1: Direct native Win32 WM_MOUSEMOVE/WM_LBUTTON* from bridge_hwnd (0 px offset, 0 dropped clicks!).
        if (have_bw && bw_x >= 0 && bw_y >= 0)
        {
            src_name = "bridge_hwnd Win32 (1:1)";
            HWND bh = (HWND)g_bridge_hwnd.load(std::memory_order_relaxed);
            RECT rc{};
            int cw = (int)io.DisplaySize.x, ch = (int)io.DisplaySize.y;
            if (bh != nullptr && GetClientRect(bh, &rc) != FALSE && rc.right > rc.left && rc.bottom > rc.top)
            {
                cw = rc.right - rc.left;
                ch = rc.bottom - rc.top;
            }
            u = (cw > 0) ? ((float)bw_x / (float)cw) : 0.5f;
            v = (ch > 0) ? ((float)bw_y / (float)ch) : 0.5f;
            if (u < 0.0f) u = 0.0f; else if (u > 1.0f) u = 1.0f;
            if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
            want_x = u * io.DisplaySize.x;
            want_y = v * io.DisplaySize.y;
            s_virt_x = want_x; s_virt_y = want_y;
        }
        else
        {
            if (desk_moved)
                s_active_src = 0;
            else if (game_moved && (now_ms - s_last_desk_ms) > 250ull)
                s_active_src = 1;
            else if (raw_moved && (now_ms - s_last_desk_ms) > 250ull && (now_ms - s_last_game_ms) > 1500ull)
                s_active_src = 2;
            else if (!have_desk_p && from_game)
                s_active_src = 1;

            if (s_active_src == 1 && from_game)
            {
                src_name = "game runtime io (sanitized)";
                u = gx / gdw;
                v = gy / gdh;
                if (u < 0.0f) u = 0.0f; else if (u > 1.0f) u = 1.0f;
                if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
                want_x = u * io.DisplaySize.x;
                want_y = v * io.DisplaySize.y;
                s_virt_x = want_x; s_virt_y = want_y;
            }
            else if (s_active_src == 2)
            {
                src_name = "RawInput/LL virtual cursor";
                if (s_virt_x < 0.0f || s_virt_y < 0.0f)
                {
                    s_virt_x = io.DisplaySize.x * 0.5f;
                    s_virt_y = io.DisplaySize.y * 0.5f;
                }
                s_virt_x += (float)ll_dx;
                s_virt_y += (float)ll_dy;
                if (s_virt_x < 0.0f) s_virt_x = 0.0f; else if (s_virt_x > io.DisplaySize.x) s_virt_x = io.DisplaySize.x;
                if (s_virt_y < 0.0f) s_virt_y = 0.0f; else if (s_virt_y > io.DisplaySize.y) s_virt_y = io.DisplaySize.y;
                want_x = s_virt_x;
                want_y = s_virt_y;
                u = (io.DisplaySize.x > 0.0f) ? (want_x / io.DisplaySize.x) : 0.5f;
                v = (io.DisplaySize.y > 0.0f) ? (want_y / io.DisplaySize.y) : 0.5f;
            }
            else
            {
                src_name = "GetCursorPos desktop (1:1)";
                HWND hwnd = upscale_direct
                    ? (HWND)g_bridge_hwnd.load(std::memory_order_relaxed)
                    : nullptr;
                if (hwnd == nullptr)
                    hwnd = (HWND)mgpu::gpu1::dcomp_game_hwnd();
                if (hwnd == nullptr) { why = "no game window recorded (desktop fallback)"; break; }
                RECT rc{};
                if (GetClientRect(hwnd, &rc) == FALSE) { why = "GetClientRect failed"; break; }
                const int cw = rc.right - rc.left, ch = rc.bottom - rc.top;
                if (cw <= 0 || ch <= 0) { why = "game client is empty"; break; }
                POINT tl{rc.left, rc.top};
                if (ClientToScreen(hwnd, &tl) == FALSE) { why = "ClientToScreen failed"; break; }
                if (!have_desk_p) { why = "GetCursorPos failed"; break; }
                u = (float)(desk_p.x - tl.x) / (float)cw;
                v = (float)(desk_p.y - tl.y) / (float)ch;
                if (u < 0.0f) u = 0.0f; else if (u > 1.0f) u = 1.0f;
                if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
                want_x = u * io.DisplaySize.x;
                want_y = v * io.DisplaySize.y;
                s_virt_x = want_x; s_virt_y = want_y;
            }
        }

        // Feed probe every 120 fed frames: what ImGui had before this write,
        // and whether it thinks the pointer is over its UI.
        if ((g_probe.fetch_add(1, std::memory_order_relaxed) % 120) == 0)
        {
            char pr[560];
            snprintf(pr, sizeof pr,
                     "[MGPU][R294] feed probe: src=%s write pos=(%.0f,%.0f) L=%d R=%d | read back "
                     "before this write: pos=(%.0f,%.0f) valid=%d L=%d | cursor=%d wantCapture=%d | "
                     "game io pos=(%.0f,%.0f) disp=(%.0f,%.0f) | norm=(%.3f,%.3f)",
                     src_name,
                     (double)want_x, (double)want_y, (int)ldown, (int)rdown,
                     (double)io.MousePos.x, (double)io.MousePos.y,
                     (int)(io.MousePos.x != -FLT_MAX && io.MousePos.y != -FLT_MAX),
                     (int)io.MouseDown[0], (int)io.MouseDrawCursor, (int)io.WantCaptureMouse,
                     (double)gx, (double)gy, (double)gdw, (double)gdh, (double)u, (double)v);
            mgpu::diag::info(pr);
        }

        // v0.7.6: True pre-NewFrame() Dear ImGui 1.92.5 input feeding for ReShade's built-in Home UI!
        // Because on_reshade_overlay runs AFTER ImGui::NewFrame() & draw_gui_home(), whatever we write
        // to io.MousePos, io.MouseDown[b], io.MouseDownDuration[b], and io.KeysData[] is consumed by
        // NEXT frame's ImGui::NewFrame() right before draw_gui_home():
        //   - Click edge (d && !pd): set Down=true AND DownDuration=-1.0f -> next NewFrame() computes
        //     DownDuration=0.0f and MouseClicked[b]=TRUE!
        //   - Held (d && pd): keep Down=true and leave DownDuration >= 0.0f untouched -> next NewFrame()
        //     advances DownDuration+=dt for native dragging & sliders!
        //   - Release edge (!d && pd): set Down=false and keep DownDuration >= 0.0f -> next NewFrame()
        //     computes DownDurationPrev>=0.0f and MouseReleased[b]=TRUE (triggers Checkboxes & Buttons)!
        const ImVec2 new_pos(want_x, want_y);
        if (io.MousePosPrev.x == -FLT_MAX || io.MousePosPrev.y == -FLT_MAX)
            io.MousePosPrev = new_pos;
        io.MousePos = new_pos;
        s_prev_pos  = new_pos;
        // For our own Num 0 menu we render a zero-lag foreground cursor at exact (g_ui_mx, g_ui_my);
        // keep ImGui's MouseDrawCursor on when ReShade's own Home panel (g_live != 0) is open.
        io.MouseDrawCursor = (g_live.load(std::memory_order_relaxed) != 0);

        // Publish exact direct-hit UI state for Num 0 (100% immune to ImGui::NewFrame() ClearActiveID!)
        g_ui_mx             = want_x;
        g_ui_my             = want_y;
        g_ui_lmb_click      = (ldown && !s_prev_down[0]);
        g_ui_lmb_down       = ldown;
        g_ui_click_consumed = false;
        if (!ldown) g_ui_drag_id = 0u;

        const bool bdown[3] = { ldown, rdown, mdown };
        static unsigned s_click_logs = 0u;
        for (int b = 0; b < 3; ++b)
        {
            const bool d        = bdown[b];
            const bool pd       = s_prev_down[b];
            const bool clicked  = d && !pd;
            const bool released = !d && pd;

            ImGuiKeyData &kd = io.KeysData[(ImGuiKey_MouseLeft + b) - ImGuiKey_NamedKey_BEGIN];

            if (clicked)
            {
                io.MouseDown[b]         = true;
                io.MouseDownDuration[b] = -1.0f;
                kd.Down                 = true;
                kd.DownDuration         = -1.0f;
                kd.AnalogValue          = 1.0f;
                if (b == 0 && s_click_logs < 12u)
                {
                    ++s_click_logs;
                    char cm[220];
                    snprintf(cm, sizeof cm,
                             "[MGPU][R294] ImGui 1.92.5 LMB CLICK #%u at (%.0f,%.0f) disp=(%.0f,%.0f) wantCapture=%d src=%s",
                             s_click_logs, (double)want_x, (double)want_y,
                             (double)io.DisplaySize.x, (double)io.DisplaySize.y,
                             (int)io.WantCaptureMouse, src_name);
                    mgpu::diag::info(cm);
                }
            }
            else if (d && pd)
            {
                io.MouseDown[b] = true;
                if (io.MouseDownDuration[b] < 0.0f) io.MouseDownDuration[b] = 0.0f;
                kd.Down        = true;
                if (kd.DownDuration < 0.0f) kd.DownDuration = 0.0f;
                kd.AnalogValue = 1.0f;
            }
            else if (released)
            {
                io.MouseDown[b] = false;
                if (io.MouseDownDuration[b] < 0.0f) io.MouseDownDuration[b] = 0.0f;
                kd.Down        = false;
                if (kd.DownDuration < 0.0f) kd.DownDuration = 0.0f;
                kd.AnalogValue = 0.0f;
            }
            else
            {
                io.MouseDown[b] = false;
                kd.Down         = false;
                kd.AnalogValue  = 0.0f;
            }

            s_prev_down[b] = d;
            s_down_dur[b]  = kd.DownDuration;
            s_down_own[b]  = io.MouseDownOwned[b];
        }
        {
            const int w100 = g_wheel_x100.exchange(0, std::memory_order_relaxed);
            if (w100 != 0)
            {
                const float wy = (float)w100 / 100.0f;
                io.MouseWheel += wy;
                ImGuiKeyData &kw = io.KeysData[ImGuiKey_MouseWheelY - ImGuiKey_NamedKey_BEGIN];
                kw.Down = true;
                kw.DownDuration = 0.0f;
                kw.AnalogValue = wy;
            }
        }
        io.KeyCtrl  = (GetAsyncKeyState(VK_CONTROL) & 0x8000) != 0;
        io.KeyShift = (GetAsyncKeyState(VK_SHIFT)   & 0x8000) != 0;
        io.KeyAlt   = (GetAsyncKeyState(VK_MENU)    & 0x8000) != 0;
        io.KeySuper = false;

        why = src_name;
    } while (0);

    static int beat = 0;
    if (why != last_why || (++beat % 600) == 0)
    {
        char pr[640];
        snprintf(pr, sizeof pr,
                 "[MGPU][R294] feed: %s%s | live=%d host=%p runtime=%p | io pos=(%.0f,%.0f) "
                 "cursor=%d wantCapture=%d down0=%d",
                 why, (why != last_why) ? "  <- CHANGED" : "",
                 g_live.load(std::memory_order_relaxed),
                 g_host.load(std::memory_order_relaxed), (void *)runtime,
                 (double)ImGui::GetIO().MousePos.x, (double)ImGui::GetIO().MousePos.y,
                 (int)ImGui::GetIO().MouseDrawCursor, (int)ImGui::GetIO().WantCaptureMouse,
                 (int)ImGui::GetIO().MouseDown[0]);
        mgpu::diag::info(pr);
        last_why = why;
    }
}

void poll_numpad_fg_and_draw_toast(reshade::api::effect_runtime *runtime)
{
    if (runtime == nullptr) return;
    void *rt = (void *)runtime;
    const bool bridge_on = mgpu::gpu1::bridge_output_active();
    const bool draw_on_game = (!bridge_on && mgpu::gpu1::gpu1_upscale_mode() && !mgpu::gpu1::dcomp_overlay_mode());
    if (draw_on_game)
    {
        if (rt != g_game.load(std::memory_order_relaxed)) return;
    }
    else
    {
        if (rt == g_game.load(std::memory_order_relaxed)) return;
        if (!is_host(rt) && rt != g_gpu1_rt.load(std::memory_order_relaxed)) return;
    }

    const unsigned long long now = GetTickCount64();

    // When drawing interactive menus directly on the game runtime (standby mode before pressing ','),
    // feed direct-hit pointer state from the game runtime's ImGuiIO & ReShade button state.
    if (draw_on_game && (g_warp_menu.load(std::memory_order_relaxed) || g_help_menu.load(std::memory_order_relaxed)))
    {
        g_host_drawn_ms.store(now, std::memory_order_relaxed);
        ImGuiIO &gio = ImGui::GetIO();
        static bool s_g_prev_lmb = false;
        const bool lmb_now = gio.MouseDown[0] || runtime->is_mouse_button_down(0) ||
                             ((GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0);
        g_ui_mx = gio.MousePos.x;
        g_ui_my = gio.MousePos.y;
        g_ui_lmb_click = (lmb_now && !s_g_prev_lmb);
        if (g_ui_lmb_click) g_ui_click_consumed = false;
        g_ui_lmb_down = lmb_now;
        if (!lmb_now) g_ui_drag_id = 0u;
        s_g_prev_lmb = lmb_now;
    }

    // v1.1.1: Reliable delayed Welcome & Quick-Keys banner!
    // Old logic fired on frame 1 (black splash screen) and expired before Witcher 3's menu loaded.
    // Now wait until >= 6s AND >= 180 game frames at >= 640x360, then display for 15 seconds —
    // AND show an 8-second welcome banner once on GPU 1 runtime when ',' brings the bridge live!
    {
        ImGuiIO &wio = ImGui::GetIO();
        const bool big_screen = (wio.DisplaySize.x >= 640.0f && wio.DisplaySize.y >= 360.0f);
        if (draw_on_game && big_screen)
        {
            unsigned long long first_ms = g_first_overlay_ms.load(std::memory_order_relaxed);
            if (first_ms == 0ull)
            {
                unsigned long long exp = 0ull;
                g_first_overlay_ms.compare_exchange_strong(exp, now, std::memory_order_acq_rel);
                first_ms = g_first_overlay_ms.load(std::memory_order_relaxed);
            }
            const uint32_t gframes = g_game_overlay_frames.fetch_add(1u, std::memory_order_relaxed) + 1u;
            if (!g_startup_toast_shown.load(std::memory_order_relaxed) &&
                (now - first_ms) >= 6000ull && gframes >= 180u)
            {
                if (!g_startup_toast_shown.exchange(true, std::memory_order_relaxed))
                {
                    g_startup_toast_active.store(true, std::memory_order_relaxed);
                    g_toast_until_ms.store(now + 15000ull, std::memory_order_relaxed);
                    mgpu::diag::info("[MGPU][UI] Startup Welcome & Instructions banner displayed (15s on game screen).");
                }
            }
        }
        else if (!draw_on_game && big_screen && !g_bridge_welcome_shown.exchange(true, std::memory_order_relaxed))
        {
            g_startup_toast_active.store(true, std::memory_order_relaxed);
            g_toast_until_ms.store(now + 8000ull, std::memory_order_relaxed);
            mgpu::diag::info("[MGPU][UI] Welcome & Quick-Keys banner displayed on GPU 1 fullscreen runtime (8s).");
        }
    }

    // Consume BOTH passive WH_KEYBOARD_LL edges AND ReShade native runtime->is_key_pressed() edges
    // with 150ms per-key debounce so a tap triggers exactly once even if both paths see it!
    const uint32_t raw_hk = mgpu::twarp::consume_hotkey_mask() |
                            g_reshade_hk.exchange(0u, std::memory_order_acq_rel);
    static unsigned long long s_last_hk_ms[15]{};
    uint32_t hk = 0u;
    if (raw_hk != 0u)
    {
        for (unsigned bit_i = 0u; bit_i < 15u; ++bit_i)
        {
            const uint32_t m = (1u << bit_i);
            if ((raw_hk & m) && (now - s_last_hk_ms[bit_i] >= 150ull))
            {
                s_last_hk_ms[bit_i] = now;
                hk |= m;
            }
        }
    }

    bool changed = false;
    if (hk & mgpu::twarp::HK_BRIDGE_TOGGLE)
    {
        const bool bon = mgpu::gpu1::toggle_bridge_output();
        update_window_passthrough();
        g_startup_toast_active.store(false, std::memory_order_relaxed);
        g_toast_until_ms.store(now + 4500ull, std::memory_order_relaxed);
        changed = true;
        (void)bon;
    }
    if (hk & mgpu::twarp::HK_NUM_DIV) { mgpu::fg::hotkey_set_target(true);  changed = true; }
    if (hk & mgpu::twarp::HK_NUM_MUL) { mgpu::fg::hotkey_set_target(false); changed = true; }
    if (hk & mgpu::twarp::HK_NUM_ADD) { mgpu::fg::hotkey_step_mult(+1);     changed = true; }
    if (hk & mgpu::twarp::HK_NUM_SUB) { mgpu::fg::hotkey_step_mult(-1);     changed = true; }
    if (hk & mgpu::twarp::HK_NUM_9)
    {
        const bool on9 = !g_fps_hud.load(std::memory_order_relaxed);
        g_fps_hud.store(on9, std::memory_order_relaxed);
        mgpu::diag::info(on9 ? "[MGPU][HOTKEY] FPS HUD (Num 9) -> ON." : "[MGPU][HOTKEY] FPS HUD (Num 9) -> OFF.");
        changed = true;
    }
    if (hk & mgpu::twarp::HK_NUM_7)
    {
        if (mgpu::sf3_dp4a::ready())
        {
            const bool on7 = !mgpu::sf3_dp4a::enabled();
            if (on7 && mgpu::xess_g1::enabled())
            {
                mgpu::xess_g1::set_enabled(false);
                mgpu::diag::info("[MGPU][XESS] Auto-disabled XeSS 3.0 DP4a for StatFusion v3.3 DP4a (prevents GTX 1060 deadlock).");
            }
            mgpu::sf3_dp4a::set_enabled(on7);
            mgpu::diag::info(on7 ? "[MGPU][HOTKEY] StatFusion v3.0 Split-DP4a (Num 7) -> ON."
                                 : "[MGPU][HOTKEY] StatFusion v3.0 Split-DP4a (Num 7) -> OFF (v0.9.3 FlowGen A/B).");
        }
        else
        {
            const bool on7 = !mgpu::dp4a_refiner::enabled();
            mgpu::dp4a_refiner::set_enabled(on7);
            mgpu::diag::info(on7 ? "[MGPU][HOTKEY] DP4a Neural Refiner (Num 7) -> ON." : "[MGPU][HOTKEY] DP4a Neural Refiner (Num 7) -> OFF.");
        }
        changed = true;
    }
    if (hk & mgpu::twarp::HK_NUM_5)
    {
        mgpu::dataset_rec::trigger_manual_burst("manual_N5", 6u);
        mgpu::diag::info("[MGPU][HOTKEY] Dataset Quadruplet Burst (Num 5) triggered (6 real frames).");
    }
    if (hk & mgpu::twarp::HK_NUM_2)
    {
        (void)mgpu::dataset_rec::toggle_auto_burst(5000u, 6u, "auto_N2");
    }
    if (hk & mgpu::twarp::HK_NUM_6)
    {
        const bool on6 = !g_lat_hud.load(std::memory_order_relaxed);
        g_lat_hud.store(on6, std::memory_order_relaxed);
        mgpu::diag::info(on6 ? "[MGPU][HOTKEY] Latency & FrameWarp HUD (Num 6) -> ON." : "[MGPU][HOTKEY] Latency & FrameWarp HUD (Num 6) -> OFF.");
        changed = true;
    }
    if (hk & mgpu::twarp::HK_NUM_3)
    {
        (void)mgpu::twarp::toggle_warp();
        changed = true;
    }
    if (hk & mgpu::twarp::HK_NUM_1)
    {
        const bool open1 = !g_help_menu.load(std::memory_order_relaxed);
        g_help_menu.store(open1, std::memory_order_relaxed);
        if (open1) g_warp_menu.store(false, std::memory_order_relaxed);
        update_window_passthrough();
        mgpu::diag::info(open1 ? "[MGPU][HOTKEY] In-Game Guide & Model Training README (Num 1) -> OPEN."
                               : "[MGPU][HOTKEY] In-Game Guide & Model Training README (Num 1) -> CLOSED.");
    }
    if (hk & mgpu::twarp::HK_PGDN)
    {
        if (!draw_on_game)
        {
            const bool want = (g_live.load(std::memory_order_relaxed) == 0);
            if (want)
            {
                g_warp_menu.store(false, std::memory_order_relaxed);
                g_help_menu.store(false, std::memory_order_relaxed);
                note_opened_on((void *)runtime, true);
                set_live(true);
                runtime->open_overlay(true, reshade::api::input_source::keyboard);
                mgpu::diag::info("[MGPU][HOTKEY] ReShade GTX 1060 (GPU 1) Overlay [PgDn] -> OPEN.");
            }
            else
            {
                set_live(false);
                runtime->open_overlay(false, reshade::api::input_source::keyboard);
                mgpu::diag::info("[MGPU][HOTKEY] ReShade GTX 1060 (GPU 1) Overlay [PgDn] -> CLOSED.");
            }
        }
        else
        {
            mgpu::diag::info("[MGPU][HOTKEY] ReShade GTX 1060 [PgDn] pressed in Standby -> press [,] first to activate GPU 1 bridge.");
            g_startup_toast_active.store(false, std::memory_order_relaxed);
            g_toast_until_ms.store(now + 3500ull, std::memory_order_relaxed);
        }
    }
    if (hk & mgpu::twarp::HK_NUM_0)
    {
        const bool open0 = !g_warp_menu.load(std::memory_order_relaxed);
        g_warp_menu.store(open0, std::memory_order_relaxed);
        if (open0) g_help_menu.store(false, std::memory_order_relaxed);
        update_window_passthrough();
        mgpu::diag::info(open0 ? "[MGPU][HOTKEY] DualGPU Flow Control Panel (Num 0) -> OPEN."
                               : "[MGPU][HOTKEY] DualGPU Flow Control Panel (Num 0) -> CLOSED.");
    }
    if (hk & mgpu::twarp::HK_ESCAPE)
    {
        bool closed_any = false;
        if (g_warp_menu.exchange(false, std::memory_order_relaxed)) closed_any = true;
        if (g_help_menu.exchange(false, std::memory_order_relaxed)) closed_any = true;
        if (closed_any)
        {
            update_window_passthrough();
            mgpu::diag::info("[MGPU][HOTKEY] DualGPU Flow Menu/Guide -> CLOSED (ESC).");
        }
        if (g_live.load(std::memory_order_relaxed) != 0)
            runtime->open_overlay(false, reshade::api::input_source::keyboard);
    }

    if (changed && !(hk & mgpu::twarp::HK_BRIDGE_TOGGLE))
    {
        g_startup_toast_active.store(false, std::memory_order_relaxed);
        g_toast_until_ms.store(now + 3500ull, std::memory_order_relaxed);
    }

    ImGuiIO &io = ImGui::GetIO();
    if (io.DisplaySize.x < 100.0f || io.DisplaySize.y < 100.0f) return;

    const bool igpu_mode = mgpu::fg::live_igpu_mode();
    const unsigned mult  = mgpu::fg::live_mult();
    const bool fg_armed  = mgpu::fg::on();
    const bool warp_on   = mgpu::twarp::warp_enabled();
    const float hud_g    = mgpu::fgfsr::hud_guard();
    const ImGuiWindowFlags hud_flags =
        ImGuiWindowFlags_NoInputs |
        ImGuiWindowFlags_NoDecoration |
        ImGuiWindowFlags_AlwaysAutoResize |
        ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoFocusOnAppearing |
        ImGuiWindowFlags_NoNav |
        ImGuiWindowFlags_NoMove;

    mgpu::twarp::stats_snapshot st{};
    const bool need_stats = g_fps_hud.load(std::memory_order_relaxed) ||
                            g_lat_hud.load(std::memory_order_relaxed) ||
                            g_warp_menu.load(std::memory_order_relaxed);
    if (need_stats)
        mgpu::twarp::get_stats(st);

    // 1. Auto-fading Welcome Hero Card (centered, larger, wider, uplifting) OR compact top-center hotkey Toast
    const unsigned long long until = g_toast_until_ms.load(std::memory_order_relaxed);
    if (until > now)
    {
        auto clampf = [](float v, float lo, float hi) -> float { return (v < lo) ? lo : ((v > hi) ? hi : v); };
        const unsigned long long rem = until - now;
        const float fade = (rem < 900ull) ? ((float)rem / 900.0f) : 1.0f;
        const bool is_startup = g_startup_toast_active.load(std::memory_order_relaxed);
        ImVec4 accent = is_startup
            ? ImVec4(0.22f, 0.62f, 1.00f, fade)
            : (igpu_mode
                ? ImVec4(1.00f, 0.72f, 0.22f, fade)
                : ((fg_armed && mult >= 2u)
                    ? ImVec4(0.28f, 0.95f, 0.62f, fade)
                    : ImVec4(0.88f, 0.88f, 0.92f, fade)));

        if (is_startup)
        {
            const float sw = clampf(io.DisplaySize.x * 0.76f, 800.0f, 1180.0f);
            ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
            ImGui::SetNextWindowSize(ImVec2(sw, 0.0f), ImGuiCond_Always);
            ImGui::SetNextWindowBgAlpha(0.95f * fade);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(36.0f, 28.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 2.5f);
            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.02f, 0.05f, 0.13f, 0.95f * fade));
            ImGui::PushStyleColor(ImGuiCol_Border, accent);
        }
        else
        {
            ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, 20.0f), ImGuiCond_Always, ImVec2(0.5f, 0.0f));
            ImGui::SetNextWindowBgAlpha(0.84f * fade);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16.0f, 10.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.5f);
            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.06f, 0.08f, 0.11f, 0.92f * fade));
            ImGui::PushStyleColor(ImGuiCol_Border, accent);
        }

        if (ImGui::Begin("##mgpu_fg_hud_toast", nullptr, hud_flags))
        {
            const bool b_act = mgpu::gpu1::bridge_output_active();
            if (is_startup)
            {
                ImGui::PushTextWrapPos(0.0f);
                ImFont *hf = ImGui::GetFont();
                const float bsz = (ImGui::GetFontSize() > 8.0f) ? ImGui::GetFontSize() : 16.0f;

                // Iconic big electric-blue mbridge-style hero title
                ImGui::PushFont(hf, bsz * 2.05f);
                ImGui::TextColored(ImVec4(0.28f, 0.72f, 1.00f, fade), "DUALGPU FLOW");
                ImGui::PopFont();
                ImGui::SameLine();
                ImGui::PushFont(hf, bsz * 1.22f);
                ImGui::TextColored(ImVec4(0.58f, 0.85f, 1.00f, fade), "  v1.3.3  //  RIFE + XESS 3.0");
                ImGui::PopFont();

                ImGui::PushFont(hf, bsz * 1.22f);
                ImGui::TextColored(ImVec4(0.38f, 0.78f, 1.00f, fade),
                                   "Unleash Your Second GPU  --  Train & Evolve Your Own Custom AI FrameGen Model!");
                ImGui::PopFont();
                ImGui::Spacing();

                // Animated mbridge-style sweeping glowing blue scanner / loading bar
                {
                    const ImVec2 bp = ImGui::GetCursorScreenPos();
                    const float bw = ImGui::GetContentRegionAvail().x;
                    const float bh = 9.0f;
                    ImDrawList *dl = ImGui::GetWindowDrawList();
                    const int fa = (int)(fade * 255.0f);
                    dl->AddRectFilled(bp, ImVec2(bp.x + bw, bp.y + bh), IM_COL32(10, 28, 66, (fa * 235) / 255), 4.0f);
                    const float phase = (float)(now % 2200ull) / 2200.0f;
                    const float seg_w = bw * 0.28f;
                    const float center_x = bp.x + (bw + seg_w) * phase - seg_w * 0.5f;
                    for (int k = -2; k <= 2; ++k)
                    {
                        const float sw_k = seg_w * (1.0f - (float)std::abs(k) * 0.20f);
                        float x0 = center_x - sw_k * 0.5f;
                        float x1 = center_x + sw_k * 0.5f;
                        if (x0 < bp.x) x0 = bp.x;
                        if (x1 > bp.x + bw) x1 = bp.x + bw;
                        if (x1 > x0)
                        {
                            const int a = (int)((fade * (240.0f - (float)std::abs(k) * 42.0f)));
                            const ImU32 col = (k == 0) ? IM_COL32(150, 224, 255, a) : IM_COL32(42, 138, 255, a);
                            dl->AddRectFilled(ImVec2(x0, bp.y), ImVec2(x1, bp.y + bh), col, 4.0f);
                        }
                    }
                    ImGui::Dummy(ImVec2(bw, bh + 8.0f));
                }

                ImGui::PushFont(hf, bsz * 1.18f);
                ImGui::TextColored(b_act ? ImVec4(0.32f, 0.96f, 0.72f, fade) : ImVec4(0.60f, 0.86f, 1.00f, fade),
                                   "STATUS: %s",
                                   b_act ? "ACTIVE  --  GPU 1 Fullscreen Bridge Live" : "STANDBY READY  --  Press [ , ] Anytime to Auto-Focus & Activate GPU 1");
                ImGui::PopFont();
                ImGui::Spacing();

                ImGui::PushFont(hf, bsz * 1.14f);
                ImGui::TextColored(ImVec4(0.92f, 0.96f, 1.00f, fade),
                                   "[ , ] / [Num ,]     Toggle Fullscreen Bridge & Upscale ON/OFF  (Auto-Focus Game)");
                ImGui::TextColored(ImVec4(0.92f, 0.96f, 1.00f, fade),
                                   "[Num 0]             Control Panel  (Default/Save Slots, XeSS 3.0, Lanczos-3, FrameWarp)");
                ImGui::TextColored(ImVec4(0.92f, 0.96f, 1.00f, fade),
                                   "[Num 1]             Full In-Game Guide, All Hotkeys & GPU Model Training README");
                ImGui::TextColored(ImVec4(0.76f, 0.88f, 1.00f, fade),
                                   "[Num + / -]         Step FrameGen 1x-6x   |   [Num 3] Smooth 3D Warp   |   [Num 9 / 6] FPS & Latency");
                ImGui::TextColored(ImVec4(0.76f, 0.88f, 1.00f, fade),
                                   "[Num 5 / 2]         Capture Live Training Datasets for Your GPU  (MGPU Neural Studio)");
                ImGui::PopFont();
                ImGui::Spacing();

                ImGui::PushFont(hf, bsz * 1.08f);
                ImGui::TextColored(ImVec4(0.38f, 0.78f, 1.00f, fade),
                                   "Repository:  github.com/ero/DualGPU-Flow");
                ImGui::PopFont();
                ImGui::Spacing();

                ImGui::TextColored(ImVec4(0.62f, 0.76f, 0.92f, fade),
                                   "Loading complete - press [ , ] to engage GPU 1 or [Num 1] anytime to open the complete guide.");
                ImGui::PopTextWrapPos();
            }
            else
            {
                const int out_h = (int)(io.DisplaySize.y + 0.5f);
                const int em_sp = mgpu::fgfsr::engine_mode();
                const bool xefg_act = (em_sp == 3) && mgpu::fg_xess3::available();
                const bool rife_act = (em_sp == 2) && mgpu::rife_v425::ready();
                const bool sf3_act  = (em_sp == 0) && mgpu::sf3_dp4a::ready() && mgpu::sf3_dp4a::enabled() && !mgpu::fgfsr::extrap_mode();
                const bool dp4a_act = rife_act || sf3_act || (mgpu::dp4a_refiner::ready() && mgpu::dp4a_refiner::enabled());
                const char *fg_lbl  = xefg_act ? "Intel XeSS-FG 3.0" : (rife_act ? "RIFE v4.25-lite" : ((em_sp == 1) ? "AMD FSR 3.1.6" : (sf3_act ? "StatFusion v3.3" : "NeuralWarp v0.9")));
                if (mgpu::fg::ingame_fg_conflict())
                    ImGui::TextColored(ImVec4(1.00f, 0.30f, 0.25f, fade), "[!] IN-GAME FG DETECTED -> GPU 1 FG BLOCKED! Turn OFF FSR/DLSS FG in game settings.");
                else if (!b_act)
                    ImGui::TextColored(ImVec4(1.00f, 0.78f, 0.28f, fade), "DUALGPU FLOW: STANDBY (Native GPU 0) - Press [,] to Auto-Focus & Upscale!");
                else if (igpu_mode)
                    ImGui::TextColored(accent, "FRAMEGEN: GPU 1 OFF (GPU 0 passthrough; use Num * / +/- for GPU 1 2x-6x)");
                else if (fg_armed && mult >= 2u)
                    ImGui::TextColored(accent, "FRAMEGEN: %s  %ux  ACTIVE  |  %s  |  DP4a: %s  |  HUD Guard: %s",
                                       fg_lbl,
                                       xefg_act ? mgpu::fg_xess3::effective_mult() : mult,
                                       xefg_act ? "XeLL+MV" : (rife_act ? "RGB-NN" : (mgpu::fgfsr::engine_mv_locked() ? "3D-MV" : "OptFlow")),
                                       xefg_act ? "XeFG3.0" : (rife_act ? "RIFE4.25" : (sf3_act ? "v3.3 Split" : (dp4a_act ? "ON" : "OFF"))),
                                       hud_g > 0.01f ? "ON" : "OFF");
                else
                    ImGui::TextColored(accent, "FRAMEGEN: GPU 1  OFF (1x passthrough)");

                const char *up_lbl = mgpu::xess_g1::enabled()
                    ? mgpu::xess_g1::quality_name()
                    : (mgpu::twarp::upscale_filter() == 1 ? "Lanczos-3" : "FSR EASU");
                ImGui::TextColored(ImVec4(0.86f, 0.91f, 0.96f, fade),
                                   "Bridge: %s  |  Upscale: %s%s %dp  |  Smooth Warp: %s  |  VRAM: %.0f MB",
                                   b_act ? "ON" : "STANDBY",
                                   mgpu::xess_g1::enabled() ? "XeSS " : "", up_lbl, out_h,
                                   warp_on ? (mgpu::twarp::cursor_showing() ? "PAUSED(menu)" : "ON") : "OFF",
                                   mgpu::twarp::last_vram_used_mb());

                ImGui::TextColored(ImVec4(0.60f, 0.67f, 0.75f, fade),
                                   "[,] Fullscreen  |  [Num +/-] 1x-6x  [9] FPS  [7] DP4a  [6] Lat  [3] Warp  [1] Guide  [0] Menu");
            }
        }
        ImGui::End();
        ImGui::PopStyleVar(3);
        ImGui::PopStyleColor(2);
    }

    // 1b. MGPU Neural Studio Capture Confirmation Toast & Live Auto-Capture Pill (bottom-center!)
    {
        const uint64_t saved_t = mgpu::dataset_rec::last_saved_ms();
        const bool auto_on = mgpu::dataset_rec::auto_active();
        const bool show_toast = (saved_t != 0ull && now >= saved_t && (now - saved_t) < 2600ull);
        if (show_toast || auto_on)
        {
            const float rfade = show_toast
                ? (((now - saved_t) > 2000ull) ? (1.0f - (float)(now - saved_t - 2000ull) / 600.0f) : 1.0f)
                : 0.85f;
            char rmsg[180] = "";
            if (show_toast)
                mgpu::dataset_rec::get_last_toast(rmsg, sizeof rmsg);
            if (rmsg[0] == '\0' && auto_on)
                snprintf(rmsg, sizeof rmsg, "AUTO-REC ACTIVE | Saved: %u | Num 2 = Stop", mgpu::dataset_rec::saved_count());
            if (rmsg[0] != '\0')
            {
                ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y - 44.0f), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
                ImGui::SetNextWindowBgAlpha(0.86f * rfade);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 7.0f);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 7.0f));
                ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.5f);
                ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.05f, 0.10f, 0.14f, 0.92f * rfade));
                ImGui::PushStyleColor(ImGuiCol_Border, auto_on ? ImVec4(0.22f, 0.98f, 0.64f, rfade) : ImVec4(0.20f, 0.88f, 1.00f, rfade));
                if (ImGui::Begin("##mgpu_rec_toast", nullptr, hud_flags))
                    ImGui::TextColored(auto_on ? ImVec4(0.35f, 0.98f, 0.72f, rfade) : ImVec4(0.35f, 0.94f, 1.00f, rfade), "[REC] %s", rmsg);
                ImGui::End();
                ImGui::PopStyleVar(3);
                ImGui::PopStyleColor(2);
            }
        }
    }

    // 2. FPS HUD (Numpad 9 — top-left)
    if (g_fps_hud.load(std::memory_order_relaxed))
    {
        ImVec4 fps_col = (st.output_fps >= 115.0)
            ? ImVec4(0.30f, 0.96f, 0.58f, 1.0f)
            : ((st.output_fps >= 58.0) ? ImVec4(0.35f, 0.85f, 1.00f, 1.0f) : ImVec4(1.00f, 0.72f, 0.25f, 1.0f));

        ImGui::SetNextWindowPos(ImVec2(18.0f, 18.0f), ImGuiCond_Always, ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowBgAlpha(0.78f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 7.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 8.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.2f);
        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.05f, 0.07f, 0.10f, 0.88f));
        ImGui::PushStyleColor(ImGuiCol_Border, fps_col);

        if (ImGui::Begin("##mgpu_fps_hud", nullptr, hud_flags))
        {
            const int out_h = (int)(io.DisplaySize.y + 0.5f);
            const int em_hud = mgpu::fgfsr::engine_mode();
            const bool xefg_act = (em_hud == 3) && mgpu::fg_xess3::available();
            const bool rife_act = (em_hud == 2) && mgpu::rife_v425::ready();
            const bool sf3_act  = (em_hud == 0) && mgpu::sf3_dp4a::ready() && mgpu::sf3_dp4a::enabled() && !mgpu::fgfsr::extrap_mode();
            const char *fg_lbl  = igpu_mode ? "OFF(GPU0)" : (xefg_act ? "XeSS-FG 3.0" : (rife_act ? "RIFE 4.25" : (em_hud == 1 ? "FSR 3.1" : (sf3_act ? "StatFusion v3" : "NeuralWarp"))));
            ImGui::TextColored(fps_col, "OUT (GPU 1): %.1f FPS  (%.1f ms)", st.output_fps, st.output_ft_ms);
            if (st.igpu_fg_active)
            {
                ImGui::TextColored(ImVec4(0.45f, 0.96f, 0.88f, 1.0f),
                                   "iGPU Base: %.1f -> iGPU FG: %.1f FPS (%.1fx)",
                                   st.igpu_base_fps, st.base_fps, st.igpu_fg_mult);
                ImGui::TextColored(ImVec4(0.86f, 0.90f, 0.95f, 1.0f),
                                   "2nd GPU FG: %s (req %ux, real %.1fx) | Tot %.1fx",
                                   fg_lbl, xefg_act ? mgpu::fg_xess3::effective_mult() : mult, st.actual_fg_mult, st.total_fg_mult);
            }
            else
            {
                ImGui::TextColored(ImVec4(0.86f, 0.90f, 0.95f, 1.0f),
                                   "iGPU Base: %.1f FPS  |  GPU 1 FG: %s (req %ux, real %.1fx)",
                                   st.igpu_base_fps, fg_lbl, xefg_act ? mgpu::fg_xess3::effective_mult() : mult, st.actual_fg_mult);
            }
            if (st.ingame_fg_conflict && em_hud == 1)
            {
                ImGui::TextColored(ImVec4(1.00f, 0.30f, 0.25f, 1.0f),
                                   "[!] IN-GAME FG BLOCKING FSR 3.1 - switch to RIFE 4.25 or disable in-game FG!");
            }
            ImGui::TextColored(ImVec4(0.68f, 0.76f, 0.84f, 1.0f),
                               "%s %dp  |  %s  |  Warp:%s (%.0fms)  |  VRAM: %.0f MB",
                               mgpu::xess_g1::enabled() ? "XeSS 3.0" : (mgpu::twarp::upscale_filter() == 1 ? "Lanczos-3" : "EASU"),
                               out_h,
                               xefg_act ? "XeLL+MV" : (rife_act ? "DP4a-RIFE" : (mgpu::fgfsr::engine_mv_locked() ? "3D-MV" : "OF")),
                               warp_on ? (st.warp_paused_menu ? "MENU" : "ON") : "OFF",
                               st.total_e2e_ms, st.vram_used_mb);
        }
        ImGui::End();
        ImGui::PopStyleVar(3);
        ImGui::PopStyleColor(2);
    }

    // 3. Latency & FrameWarp Stats HUD (Numpad 6 — top-right)
    if (g_lat_hud.load(std::memory_order_relaxed))
    {
        ImVec4 lat_border = warp_on ? ImVec4(0.32f, 0.86f, 1.00f, 1.0f) : ImVec4(0.78f, 0.68f, 0.35f, 1.0f);
        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 18.0f, 18.0f), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
        ImGui::SetNextWindowBgAlpha(0.82f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 7.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(13.0f, 9.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.2f);
        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.05f, 0.07f, 0.10f, 0.90f));
        ImGui::PushStyleColor(ImGuiCol_Border, lat_border);

        if (ImGui::Begin("##mgpu_lat_warp_hud", nullptr, hud_flags))
        {
            const int em_lat = mgpu::fgfsr::engine_mode();
            const bool xefg_act = (em_lat == 3) && mgpu::fg_xess3::available();
            const bool rife_act = (em_lat == 2) && mgpu::rife_v425::ready();
            const bool sf3_act  = (em_lat == 0) && mgpu::sf3_dp4a::ready() && mgpu::sf3_dp4a::enabled() && !mgpu::fgfsr::extrap_mode();
            const bool dp4a_act = rife_act || sf3_act || (mgpu::dp4a_refiner::ready() && mgpu::dp4a_refiner::enabled());
            const char *fg_lbl  = igpu_mode ? "OFF(GPU0)" : (xefg_act ? "XeSS-FG 3.0" : (rife_act ? "RIFE 4.25" : (em_lat == 1 ? "FSR 3.1" : (sf3_act ? "SF v3.3" : "NeuralWarp"))));
            ImGui::TextColored(lat_border, "DUAL-GPU 3-TIER FPS, LATENCY & FRAMEWARP");
            ImGui::Separator();
            if (st.igpu_fg_active)
            {
                ImGui::TextColored(ImVec4(0.45f, 0.96f, 0.88f, 1.0f),
                                   "iGPU Base / Out  : %5.1f -> %5.1f FPS (iGPU FG %.1fx)",
                                   st.igpu_base_fps, st.base_fps, st.igpu_fg_mult);
            }
            else
            {
                ImGui::TextColored(ImVec4(0.88f, 0.92f, 0.96f, 1.0f),
                                   "iGPU Base FPS    : %5.1f FPS (%s)",
                                   st.igpu_base_fps, st.has_igpu_base_hook ? "no iGPU FG" : "bridge in");
            }
            ImGui::TextColored(ImVec4(0.35f, 0.96f, 0.62f, 1.0f),
                               "2nd GPU Out      : %5.1f FPS (%s req %ux / real %.1fx)",
                               st.output_fps, fg_lbl, mult, st.actual_fg_mult);
            ImGui::Separator();
            const double f0_ms = (st.igpu_base_fps > 1.0) ? (1000.0 / st.igpu_base_fps) : 0.0;
            ImGui::TextColored(ImVec4(0.88f, 0.92f, 0.96f, 1.0f), "GPU 0 Base / Q   : %5.1f / %5.1f ms", f0_ms, st.render780m_ms);
            ImGui::TextColored(ImVec4(0.88f, 0.92f, 0.96f, 1.0f), "PCIe/USB4 Bridge : %6.2f ms", st.usb4_copy_ms);
            ImGui::TextColored(ImVec4(0.88f, 0.92f, 0.96f, 1.0f), "GPU 1 FG (%ux)    : %6.2f ms", mult, st.gtx1060_fg_ms);
            ImGui::TextColored(ImVec4(0.88f, 0.92f, 0.96f, 1.0f), "%s+Warp : %6.2f ms",
                               mgpu::xess_g1::enabled() ? "XeSS Out  " : (mgpu::twarp::upscale_filter() == 1 ? "Lanczos   " : "FSR EASU  "),
                               st.upscale_warp_ms);
            ImGui::TextColored(ImVec4(0.88f, 0.92f, 0.96f, 1.0f), "GPU 1 Present    : %6.2f ms", st.present_ms);
            ImGui::TextColored(ImVec4(1.00f, 0.88f, 0.45f, 1.0f), "Total Pipeline   : %6.2f ms", st.total_e2e_ms);
            ImGui::Separator();
            if (xefg_act)
            {
                ImGui::TextColored(ImVec4(0.45f, 0.90f, 1.00f, 1.0f),
                                   "Engine: Intel XeSS-FG 3.0.2 (2x Proxy + XeLL | rc=%d)",
                                   mgpu::fg_xess3::last_result());
            }
            else if (rife_act)
            {
                ImGui::TextColored(ImVec4(0.75f, 0.92f, 1.00f, 1.0f),
                                   "Engine: RIFE v4.25-lite DP4a (%s, HDR-safe)",
                                   mgpu::rife_v425::scale_mode_label(mgpu::rife_v425::scale_mode()));
            }
            else
            {
                ImGui::TextColored(ImVec4(0.75f, 0.92f, 1.00f, 1.0f),
                                   "MVs: %s | Softmax: %s | Cache: %s | DP4a: %s",
                                   mgpu::fgfsr::engine_mv_locked() ? "3D-LOCKED" : "OptFlow",
                                   mgpu::fgfsr::softmax_splat() ? "ON" : "OFF",
                                   mgpu::fgfsr::temporal_cache() ? "ON" : "OFF",
                                   sf3_act ? "SF3.0" : (dp4a_act ? "ON" : "OFF"));
            }
            ImGui::TextColored(warp_on ? (st.warp_paused_menu ? ImVec4(1.00f, 0.78f, 0.30f, 1.0f) : ImVec4(0.30f, 0.96f, 0.62f, 1.0f))
                                       : ImVec4(1.00f, 0.55f, 0.35f, 1.0f),
                               "Perspective Warp : %s (gain %.2f, cal %.2f px/cnt%s)",
                               warp_on ? (st.warp_paused_menu ? "PAUSED (menu)" : "ON") : "OFF",
                               mgpu::twarp::warp_strength(), st.warp_px_per_cnt, st.warp_auto_cal ? " AUTO" : " est");
            ImGui::TextColored(ImVec4(0.82f, 0.90f, 0.98f, 1.0f),
                               "Live Warp Shift  : dx %+5.1f  dy %+5.1f px  (pk %.1f / %.0f)",
                               st.warp_cur_px_x, st.warp_cur_px_y, st.warp_peak_px, mgpu::twarp::warp_max_px());
            ImGui::TextColored(warp_on ? ImVec4(0.35f, 0.95f, 0.85f, 1.0f) : ImVec4(0.65f, 0.68f, 0.72f, 1.0f),
                               "Pre-Warp Bypass  : %6.1f ms %s",
                               st.warp_saved_ms, (warp_on && !st.warp_paused_menu) ? "(pan feedback)" : "(paused/OFF)");
            if (st.ingame_fg_conflict && em_lat == 1)
            {
                ImGui::TextColored(ImVec4(1.00f, 0.30f, 0.25f, 1.0f),
                                   "[!] IN-GAME FG ACTIVE -> switch to RIFE 4.25 or disable in-game FG!");
            }
            ImGui::TextColored(ImVec4(0.76f, 0.84f, 0.92f, 1.0f),
                               "HUD Guard: %s (%.2f) | RCAS: %.2f | VRAM: %.0f / %.0f MB",
                               hud_g > 0.01f ? "ON" : "OFF", hud_g, mgpu::twarp::rcas_sharpness(), st.vram_used_mb, st.vram_budget_mb);
        }
        ImGui::End();
        ImGui::PopStyleVar(3);
        ImGui::PopStyleColor(2);
    }

    // 4. Interactive DualGPU Flow Control Panel (Numpad 0) & In-Game README Guide (Numpad 1)
    if (g_warp_menu.load(std::memory_order_relaxed) || g_help_menu.load(std::memory_order_relaxed))
    {
        const char *hov_title = nullptr;
        const char *hov_desc  = nullptr;
        auto set_hov = [&](const char *t, const char *d) {
            if (t != nullptr || d != nullptr) { hov_title = t; hov_desc = d; }
        };
        auto hit_rect = [](const ImVec2 &r0, const ImVec2 &r1) -> bool {
            return g_ui_mx >= r0.x && g_ui_mx <= r1.x && g_ui_my >= r0.y && g_ui_my <= r1.y;
        };
        auto ui_btn = [&](const char *label, bool active_hi, bool small_btn = false,
                          const char *h_title = nullptr, const char *h_desc = nullptr) -> bool {
            if (active_hi)
            {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.52f, 0.42f, 0.96f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.18f, 0.62f, 0.50f, 1.00f));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.22f, 0.72f, 0.58f, 1.00f));
            }
            else
            {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.18f, 0.25f, 0.92f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.30f, 0.42f, 0.98f));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.26f, 0.42f, 0.58f, 1.00f));
            }
            if (small_btn) (void)ImGui::SmallButton(label);
            else           (void)ImGui::Button(label);
            ImGui::PopStyleColor(3);

            const ImVec2 r0 = ImGui::GetItemRectMin();
            const ImVec2 r1 = ImGui::GetItemRectMax();
            const bool hov = hit_rect(r0, r1);
            if (hov)
            {
                ImGui::GetWindowDrawList()->AddRect(r0, r1, IM_COL32(95, 240, 255, 235), 3.0f, 0, 1.8f);
                set_hov(h_title, h_desc);
            }
            if (hov && g_ui_lmb_click && !g_ui_click_consumed)
            {
                g_ui_click_consumed = true;
                return true;
            }
            return false;
        };
        auto ui_check = [&](const char *label, bool &val,
                            const char *h_title = nullptr, const char *h_desc = nullptr) -> bool {
            bool disp = val;
            (void)ImGui::Checkbox(label, &disp);
            const ImVec2 r0 = ImGui::GetItemRectMin();
            const ImVec2 r1 = ImGui::GetItemRectMax();
            const bool hov = hit_rect(r0, r1);
            if (hov)
            {
                ImGui::GetWindowDrawList()->AddRect(ImVec2(r0.x - 2.0f, r0.y - 2.0f), ImVec2(r1.x + 2.0f, r1.y + 2.0f),
                                                    IM_COL32(95, 240, 255, 200), 3.0f, 0, 1.3f);
                set_hov(h_title, h_desc);
            }
            if (hov && g_ui_lmb_click && !g_ui_click_consumed)
            {
                g_ui_click_consumed = true;
                val = !val;
                return true;
            }
            return false;
        };
        auto ui_slider_f = [&](uint32_t drag_id, const char *label, float &val, float vmin, float vmax,
                               const char *fmt, float step, const char *id_suf,
                               const char *h_title = nullptr, const char *h_desc = nullptr) -> bool {
            bool changed_v = false;
            float frac = (vmax > vmin) ? ((val - vmin) / (vmax - vmin)) : 0.0f;
            if (frac < 0.0f) frac = 0.0f; else if (frac > 1.0f) frac = 1.0f;
            char ov[48];
            snprintf(ov, sizeof ov, fmt, (double)val);
            ImGui::PushStyleColor(ImGuiCol_PlotHistogram,
                                  (g_ui_drag_id == drag_id) ? ImVec4(0.30f, 0.92f, 0.72f, 0.95f)
                                                            : ImVec4(0.22f, 0.62f, 0.85f, 0.90f));
            ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.11f, 0.14f, 0.20f, 0.95f));
            ImGui::ProgressBar(frac, ImVec2(240.0f, 22.0f), ov);
            ImGui::PopStyleColor(2);
            const ImVec2 s0 = ImGui::GetItemRectMin();
            const ImVec2 s1 = ImGui::GetItemRectMax();
            const bool hov = hit_rect(s0, s1);
            ImDrawList *dl = ImGui::GetWindowDrawList();
            // Draw crisp grab handle knob at current value
            const float kx = s0.x + frac * (s1.x - s0.x);
            dl->AddRectFilled(ImVec2(kx - 4.0f, s0.y - 1.0f), ImVec2(kx + 4.0f, s1.y + 1.0f),
                              (g_ui_drag_id == drag_id) ? IM_COL32(255, 255, 255, 255) : IM_COL32(190, 245, 255, 235), 2.0f);
            if (hov || g_ui_drag_id == drag_id)
            {
                dl->AddRect(s0, s1, IM_COL32(95, 240, 255, 235), 3.0f, 0, 1.6f);
                set_hov(h_title, h_desc);
            }
            if (hov && g_ui_lmb_click && !g_ui_click_consumed)
            {
                g_ui_drag_id = drag_id;
                g_ui_click_consumed = true;
            }
            if (g_ui_drag_id == drag_id && g_ui_lmb_down)
            {
                float t = (g_ui_mx - s0.x) / ((s1.x - s0.x > 1.0f) ? (s1.x - s0.x) : 1.0f);
                if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
                float nv = vmin + t * (vmax - vmin);
                // Snap cleanly to 0.01 (or 1.0 for pixel ranges)
                if (step >= 1.0f) nv = std::floor(nv + 0.5f);
                else              nv = std::floor(nv * 100.0f + 0.5f) * 0.01f;
                if (std::fabs(nv - val) > 1e-4f) { val = nv; changed_v = true; }
            }
            char bm[24], bp[24];
            snprintf(bm, sizeof bm, " - ##m%s", id_suf);
            snprintf(bp, sizeof bp, " + ##p%s", id_suf);
            ImGui::SameLine();
            if (ui_btn(bm, false, true, h_title, h_desc)) { val -= step; if (val < vmin) val = vmin; changed_v = true; }
            ImGui::SameLine();
            if (ui_btn(bp, false, true, h_title, h_desc)) { val += step; if (val > vmax) val = vmax; changed_v = true; }
            ImGui::SameLine();
            ImGui::TextUnformatted(label);
            if (hit_rect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()))
                set_hov(h_title, h_desc);
            return changed_v;
        };
        auto ui_slider_i = [&](uint32_t drag_id, const char *label, int &val, int vmin, int vmax,
                               int step, const char *id_suf,
                               const char *h_title = nullptr, const char *h_desc = nullptr) -> bool {
            float fv = (float)val;
            bool ch = ui_slider_f(drag_id, label, fv, (float)vmin, (float)vmax, "%.0f", (float)step, id_suf, h_title, h_desc);
            if (ch) val = (int)std::floor(fv + 0.5f);
            return ch;
        };

        if (g_help_menu.load(std::memory_order_relaxed))
        {
            auto clampf = [](float v, float lo, float hi) -> float { return (v < lo) ? lo : ((v > hi) ? hi : v); };
            const float gw = clampf(io.DisplaySize.x * 0.80f, 680.0f, 1020.0f);
            const float gh = clampf(io.DisplaySize.y * 0.78f, 440.0f, 780.0f);
            ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f),
                                    ImGuiCond_Always, ImVec2(0.5f, 0.5f));
            ImGui::SetNextWindowSize(ImVec2(gw, gh), ImGuiCond_Always);
            ImGui::SetNextWindowBgAlpha(0.95f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 10.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(20.0f, 16.0f));
            ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.05f, 0.07f, 0.11f, 0.97f));
            ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.26f, 0.94f, 0.78f, 0.95f));
            if (ImGui::Begin("DualGPU Flow v1.1.8  //  In-Game README & GPU Model Guide [Num 1 / ESC]", nullptr,
                             ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove))
            {
                const int tab = g_help_tab.load(std::memory_order_relaxed);
                if (ui_btn(tab == 0 ? "[ 1. Hotkeys & Quick Start ]" : "  1. Hotkeys & Quick Start  ", tab == 0))
                    g_help_tab.store(0, std::memory_order_relaxed);
                ImGui::SameLine();
                if (ui_btn(tab == 1 ? "[ 2. Train Your GPU Model ]" : "  2. Train Your GPU Model  ", tab == 1))
                    g_help_tab.store(1, std::memory_order_relaxed);
                ImGui::SameLine();
                if (ui_btn(tab == 2 ? "[ 3. Smooth FrameWarp Guide ]" : "  3. Smooth FrameWarp Guide  ", tab == 2))
                    g_help_tab.store(2, std::memory_order_relaxed);
                ImGui::Separator();

                ImGui::BeginChild("##guide_scroll", ImVec2(0.0f, -48.0f), true);
                ImFont *gf = ImGui::GetFont();
                const float gbsz = (ImGui::GetFontSize() > 8.0f) ? ImGui::GetFontSize() : 16.0f;
                ImGui::PushFont(gf, gbsz * 1.08f);
                ImGui::PushTextWrapPos(0.0f);

                if (tab == 0)
                {
                    ImGui::TextColored(ImVec4(0.32f, 0.96f, 0.78f, 1.0f), "QUICK START & FULL HOTKEY CHEATSHEET");
                    ImGui::Spacing();
                    ImGui::TextWrapped("• [ , ] / [Num ,]   Toggle Fullscreen Bridge & Upscale ON/OFF (default STANDBY; auto-focuses game window and arms GPU 1 immediately).");
                    ImGui::TextWrapped("• [Num 0]           Open/Close DualGPU Flow Control Panel (works in BOTH Standby and Active fullscreen modes).");
                    ImGui::TextWrapped("• [Num 1]           Open/Close this In-Game README & GPU Model Training Guide.");
                    ImGui::TextWrapped("• [Num +] / [-]     Step GPU 1 FrameGen Multiplier: 1x (OFF) -> 2x -> 3x -> 4x -> 5x -> 6x.");
                    ImGui::TextWrapped("• [Num *] / [/]     GPU 1 FrameGen ON (*) vs GPU 0 Passthrough (/).");
                    ImGui::TextWrapped("• [Num 3]           Toggle Smooth 3D FrameWarp (leaky-integrator raw mouse, zero WM_INPUT theft).");
                    ImGui::TextWrapped("• [Num 7]           A/B Toggle StatFusion-DP4a v3.3 Split-Network vs FlowGen v0.9.3.");
                    ImGui::TextWrapped("• [Num 9] / [6]     FPS Counter HUD (Num 9)  |  Dual-GPU Latency & FrameWarp HUD (Num 6).");
                    ImGui::TextWrapped("• [Num 5] / [2]     Record 6-frame Training Burst (Num 5)  |  Auto-Record every 5s (Num 2).");
                    ImGui::TextWrapped("• [Ins] OptiScaler/AMDNR  |  [Home] AMDNR ON/OFF  |  [End] iGPU FG ON/OFF  |  [Ctrl+Home] ReShade iGPU  |  [PgDn] ReShade GTX  |  [Del] NoExcuse.");
                    ImGui::Spacing();
                    ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.45f, 1.0f),
                                       "Tip: Default startup leaves Fullscreen & FG OFF so LSFG 4 / native play runs cleanly with 100%% GPU 1 headroom.");
                }
                else if (tab == 1)
                {
                    ImGui::TextColored(ImVec4(0.32f, 0.96f, 0.78f, 1.0f), "TRAIN & UPGRADE YOUR OWN FRAMEGEN MODEL FOR YOUR GPU");
                    ImGui::Spacing();
                    ImGui::TextWrapped("Repository: github.com/ero/DualGPU-Flow");
                    ImGui::Spacing();
                    ImGui::TextColored(ImVec4(0.45f, 0.88f, 1.00f, 1.0f), "Step 1: Capture Real In-Game Training Quadruplets (RGB + 3D Depth + 3D MVs)");
                    ImGui::TextWrapped("• Play challenging scenes (fast camera turns, close pedestrians, foliage, dark interiors).");
                    ImGui::TextWrapped("• Press [Num 5] for a 6-frame burst OR [Num 2] for auto-capture every 5 seconds.");
                    ImGui::TextWrapped("• Captures save zero-stall to:  %USERPROFILE%\\MGPU_Datasets\\<GameName>\\");
                    ImGui::Spacing();
                    ImGui::TextColored(ImVec4(0.45f, 0.88f, 1.00f, 1.0f), "Step 2: Launch MGPU Neural Studio (GUI) or CLI Trainer");
                    ImGui::TextColored(ImVec4(0.95f, 0.90f, 0.55f, 1.0f), "  cd <path-to-DualGPU-Flow>");
                    ImGui::TextColored(ImVec4(0.95f, 0.90f, 0.55f, 1.0f), "  tools\\.venv_cuda\\Scripts\\python.exe tools\\mgpu_neural_studio.py");
                    ImGui::TextWrapped("  (CLI alternative: tools\\.venv_cuda\\Scripts\\python.exe tools\\train_statfusion_v3.py)");
                    ImGui::Spacing();
                    ImGui::TextColored(ImVec4(0.45f, 0.88f, 1.00f, 1.0f), "Step 3: Deploy & A/B Compare Live");
                    ImGui::TextWrapped("• Studio exports INT8 DP4a weights: mgpu_statfusion_v3_dp4a.bin");
                    ImGui::TextWrapped("• Copy beside nvngx.dll_mgpu_bridge.addon64 (or mgpu_bridge.addon64 for Cyberpunk).");
                    ImGui::TextWrapped("• Relaunch game and press [Num 7] to A/B compare your new custom model live!");
                }
                else
                {
                    ImGui::TextColored(ImVec4(0.32f, 0.96f, 0.78f, 1.0f), "SMOOTH 3D PERSPECTIVE FRAMEWARP TUNING GUIDE");
                    ImGui::Spacing();
                    ImGui::TextWrapped("DualGPU Flow v1.1.2 uses wobble-free leaky-integrator physics (exp(-dt/tau) + radial tanh soft-clamp + pinhole 3D rotation + 4-frame temporal border fill), fed passively by GetRawInputData (zero WM_INPUT theft!) and protected by in_3d_gameplay() so FrameWarp NEVER pauses while moving in 3D!");
                    ImGui::Spacing();
                    ImGui::TextWrapped("• Sens X / Sens Y (default 0.35): Match your mouse DPI & in-game sensitivity (~10 seconds once per game).");
                    ImGui::TextWrapped("• Latency Decay Tau (default 45 ms): Typical 35-65 ms (higher for lower base FPS).");
                    ImGui::TextWrapped("• Micro-Smoothing (default 3 ms): 0 ms = rawest response; 3-5 ms = silky smooth.");
                    ImGui::TextWrapped("• Overscan (default 1.5%%): Hides thin exposed border strips during normal turns.");
                    ImGui::TextWrapped("• Max Shift (default 96 px): Smooth radial tanh cap prevents hard border walls.");
                    ImGui::Spacing();
                    ImGui::TextWrapped("Edit persistently in mgpu.ini: FrameWarpSensX/Y, FrameWarpTauMs, FrameWarpSmoothMs, FrameWarpOverscanPct");
                }

                ImGui::PopTextWrapPos();
                ImGui::PopFont();
                ImGui::EndChild();

                ImGui::Spacing();
                if (ui_btn("  Open Control Panel [Num 0]  ", false))
                {
                    g_help_menu.store(false, std::memory_order_relaxed);
                    g_warp_menu.store(true, std::memory_order_relaxed);
                }
                ImGui::SameLine();
                if (ui_btn("  Close Guide [Num 1 / ESC]  ", false))
                {
                    g_help_menu.store(false, std::memory_order_relaxed);
                    update_window_passthrough();
                }
            }
            ImGui::End();
            ImGui::PopStyleVar(2);
            ImGui::PopStyleColor(2);
        }

        if (g_warp_menu.load(std::memory_order_relaxed))
        {
        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f),
                                ImGuiCond_Always, ImVec2(0.5f, 0.5f));
        ImGui::SetNextWindowBgAlpha(0.93f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 9.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16.0f, 13.0f));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.06f, 0.08f, 0.12f, 0.96f));
        ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.30f, 0.86f, 1.00f, 0.95f));

        bool open_flag = true;
        if (ImGui::Begin("DualGPU Flow v1.1.8 Control Panel [Num 0 / ESC]", nullptr,
                         ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove))
        {
            const bool br_on = mgpu::gpu1::bridge_output_active();
            if (ui_btn(br_on ? "[ Fullscreen Bridge & Upscale: ON  (,) ]" : "  Fullscreen Bridge & Upscale: STANDBY  (,)  ", br_on, false,
                       "Fullscreen Bridge & Upscale [ , ]",
                       "Turns GPU 1 fullscreen output, upscaling, FrameGen and FrameWarp ON/OFF. Default startup is STANDBY so LSFG 4 / native play runs cleanly. Recommended: press [ , ] when ready."))
            {
                const bool nb = mgpu::gpu1::toggle_bridge_output();
                update_window_passthrough();
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Fullscreen Bridge (,) -> %s", nb ? "ON (auto-focus)" : "STANDBY");
            }
            ImGui::SameLine();
            if (ui_btn("  Guide & Train Model [Num 1]  ", false, false,
                       "In-Game README & Model Training Guide",
                       "Opens the full scrollable guide covering all hotkeys, Smooth 3D FrameWarp tuning, and how to capture datasets & train your own custom DP4a FrameGen model."))
            {
                g_warp_menu.store(false, std::memory_order_relaxed);
                g_help_menu.store(true, std::memory_order_relaxed);
                update_window_passthrough();
            }
            const bool xess_req = mgpu::xess_g1::enabled();
            const int  flt     = mgpu::twarp::upscale_filter();
            const int  em      = mgpu::fgfsr::engine_mode();
            const bool rife_ok = mgpu::rife_v425::ready();
            const bool rife_on = rife_ok && em == 2 && !igpu_mode;
            const bool sf3_ok  = mgpu::sf3_dp4a::ready();
            const bool sf3_on  = sf3_ok && mgpu::sf3_dp4a::enabled() && !mgpu::fgfsr::extrap_mode() && !igpu_mode && em == 0;
            const bool xefg_ok = mgpu::fg_xess3::available();
            const bool xefg_on = xefg_ok && em == 3 && !igpu_mode;
            const bool xess_on = xess_req && !sf3_on && !rife_on;
            const bool dp4a_ok = mgpu::dp4a_refiner::ready();
            const bool dp4a_on = dp4a_ok && mgpu::dp4a_refiner::enabled();
            const bool mv_lck  = mgpu::fgfsr::engine_mv_locked();
            // Live hardware confirmation strip right at the top of the menu
            ImGui::TextColored(ImVec4(0.32f, 0.96f, 0.72f, 1.0f),
                               "LIVE: %s%s (%.2f ms) | FG: %s %ux (%.1f ms) | %s | Warp:%s",
                               xess_on ? "XeSS " : "",
                               xess_on ? mgpu::xess_g1::quality_name() : "Lanczos-3",
                               st.upscale_warp_ms,
                               igpu_mode ? "OFF(1x)" : (xefg_on ? "XeSS-FG 3.0" : (rife_on ? "RIFE 4.25" : (em == 1 ? "FSR3.1" : (sf3_on ? "StatFusion v3" : "NeuralWarp")))),
                               igpu_mode ? 1u : (xefg_on ? mgpu::fg_xess3::effective_mult() : mult), st.gtx1060_fg_ms,
                               xefg_on ? "XeLL+MV" : (rife_on ? "DP4a-RIFE" : (mv_lck ? "3D-MV" : "OptFlow")),
                               warp_on ? "ON" : "OFF");
            // Global Profile Slot Bar
            if (ui_btn("  Reset ALL Defaults  ", false, true,
                       "Reset ALL Defaults",
                       "Restores best verified image quality settings: Sharp Lanczos-3 + StatFusion v3.3 Split-DP4a ON, RCAS 0.40, Clarity 0.20, Smooth 3D FrameWarp tuned defaults."))
            {
                reset_defaults_section(0);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "ALL settings reset to best defaults");
            }
            ImGui::SameLine();
            if (ui_btn("  Save User Slot  ", false, true,
                       "Save User Slot (mgpu_user_slot.ini)",
                       "Saves all current FrameWarp, Upscaler, RCAS/Clarity and FrameGen settings to mgpu_user_slot.ini beside the add-on so you can restore them anytime."))
            {
                save_user_slot(0);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Saved ALL settings to mgpu_user_slot.ini");
            }
            ImGui::SameLine();
            if (ui_btn("  Load User Slot  ", false, true,
                       "Load User Slot",
                       "Restores your previously saved custom settings from mgpu_user_slot.ini."))
            {
                const bool ok = load_user_slot(0);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, ok ? "Loaded ALL settings from user slot" : "No saved slot yet (click Save User Slot)");
            }
            ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.45f, 1.0f), "Last action: %s", g_ui_last_action);

            ImGui::SeparatorText("Stage 3: Smooth 3D FrameWarp (Isolated 1000Hz Helper)");
            if (ui_btn("Default##def3", false, true,
                       "Reset FrameWarp Defaults",
                       "Resets Sens X/Y=0.35, Tau=45 ms, MaxShift=96 px, Micro-Smooth=3.0 ms, Overscan=1.5%, Auto-Pause=ON.")) { reset_defaults_section(3); snprintf(g_ui_last_action, sizeof g_ui_last_action, "FrameWarp reset to best defaults"); }
            ImGui::SameLine();
            if (ui_btn("Save##sav3", false, true,
                       "Save FrameWarp Slot",
                       "Saves only your Stage 3 FrameWarp settings to mgpu_user_slot.ini.")) { save_user_slot(3); snprintf(g_ui_last_action, sizeof g_ui_last_action, "FrameWarp saved to slot"); }
            ImGui::SameLine();
            if (ui_btn("Load##ld3", false, true,
                       "Load FrameWarp Slot",
                       "Restores your saved Stage 3 FrameWarp settings from mgpu_user_slot.ini.")) { snprintf(g_ui_last_action, sizeof g_ui_last_action, load_user_slot(3) ? "FrameWarp loaded from slot" : "No saved FrameWarp slot yet"); }
            ImGui::SameLine();
            bool w_en = warp_on;
            if (ui_check("Enable Smooth 3D FrameWarp [Num 3]", w_en,
                         "Smooth 3D Perspective FrameWarp [Num 3]",
                         "Predictively rotates the final image using an isolated 1000 Hz RIDEV_INPUTSINK raw-mouse helper (zero WM_INPUT camera theft!) with 4-frame border history + clean mirror fallback."))
            {
                mgpu::twarp::set_warp_enabled(w_en);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Smooth FrameWarp -> %s", w_en ? "ON" : "OFF");
            }
            ImGui::SameLine();
            bool w_mp = mgpu::twarp::warp_auto_menu_pause();
            if (ui_check("Auto-Pause on OS Cursor", w_mp,
                         "Auto-Pause When OS Cursor Visible",
                         "Pauses FrameWarp in 2D inventory/pause menus while NEVER pausing during active 3D gameplay (protected by 3D engine MV & recenter detectors). Recommended: ON."))
            {
                mgpu::twarp::set_warp_auto_menu_pause(w_mp);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Cursor Auto-Pause -> %s", w_mp ? "ON" : "OFF");
            }
            bool w_ix = mgpu::twarp::warp_invert_x();
            if (ui_check("Invert X", w_ix,
                         "Invert Horizontal Warp",
                         "Flips left/right reprojection direction. Enable only if mouse panning feels reversed."))
            {
                mgpu::twarp::set_warp_invert_x(w_ix);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Warp Invert X -> %s", w_ix ? "ON" : "OFF");
            }
            ImGui::SameLine();
            bool w_iy = mgpu::twarp::warp_invert_y();
            if (ui_check("Invert Y", w_iy,
                         "Invert Vertical Warp",
                         "Flips up/down reprojection direction. Enable for inverted-Y mouse controls."))
            {
                mgpu::twarp::set_warp_invert_y(w_iy);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Warp Invert Y -> %s", w_iy ? "ON" : "OFF");
            }
            ImGui::SameLine();
            bool mb_on = !mgpu::gpu1::present_vsync_enabled();
            if (ui_check("Mailbox Low-Lag Present", mb_on,
                         "Mailbox Low-Lag Present (VSync OFF)",
                         "Uses Present(0,0) for lowest mouse-to-photon latency with VRR monitors (FreeSync/G-Sync). Turn OFF for strict FIFO VSync tear-free pacing."))
            {
                mgpu::gpu1::set_present_vsync(!mb_on);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Present Mode -> %s",
                         mb_on ? "Mailbox Present(0,0) Low-Lag" : "VSync FIFO Present(1,0)");
            }
            float w_sx = mgpu::twarp::warp_sens_x();
            if (ui_slider_f(1u, "Sens X (px/count)", w_sx, 0.02f, 2.50f, "%.2f", 0.02f, "wsx",
                            "Horizontal Sensitivity (px/count)",
                            "Matches horizontal warp shift to your mouse DPI & in-game sensitivity. Too high = rubber-band overshoot; too low = weak response. Recommended: 0.25-0.50 (default 0.35)."))
            {
                mgpu::twarp::set_warp_sens_x(w_sx);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Warp Sens X -> %.2f px/cnt", (double)w_sx);
            }
            float w_sy = mgpu::twarp::warp_sens_y();
            if (ui_slider_f(9u, "Sens Y (px/count)", w_sy, 0.02f, 2.50f, "%.2f", 0.02f, "wsy",
                            "Vertical Sensitivity (px/count)",
                            "Matches vertical warp shift to your mouse DPI & in-game sensitivity. Recommended: same as Sens X (default 0.35)."))
            {
                mgpu::twarp::set_warp_sens_y(w_sy);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Warp Sens Y -> %.2f px/cnt", (double)w_sy);
            }
            float w_tau = mgpu::twarp::warp_tau_ms();
            if (ui_slider_f(10u, "Latency Decay Tau (ms)", w_tau, 10.0f, 140.0f, "%.0f ms", 5.0f, "wt",
                            "Latency Decay Window (Tau ms)",
                            "Controls how quickly the predictive shift relaxes back to center as the real GPU 0 frame arrives. Recommended: 35-65 ms (higher for lower base FPS, default 45 ms)."))
            {
                mgpu::twarp::set_warp_tau_ms(w_tau);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Warp Decay Tau -> %.0f ms", (double)w_tau);
            }
            float w_max = mgpu::twarp::warp_max_px();
            if (ui_slider_f(2u, "Max Shift (px, tanh cap)", w_max, 16.0f, 240.0f, "%.0f px", 8.0f, "wm",
                            "Max Warp Shift (Radial tanh Cap)",
                            "Soft upper limit in pixels for camera reprojection during fast flicks. Prevents hard border walls. Recommended: 64-120 px (default 96 px)."))
            {
                mgpu::twarp::set_warp_max_px(w_max);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Warp Max Shift -> %.0f px", (double)w_max);
            }
            float w_sm = mgpu::twarp::warp_smooth_ms();
            if (ui_slider_f(11u, "Micro-Smoothing (ms)", w_sm, 0.0f, 20.0f, "%.1f ms", 0.5f, "wsm",
                            "Micro-Jitter Smoothing (ms)",
                            "Light exponential filter that removes sensor jitter without wobble. 0 ms = rawest response; 3-5 ms = silky smooth (default 3.0 ms)."))
            {
                mgpu::twarp::set_warp_smooth_ms(w_sm);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Warp Micro-Smoothing -> %.1f ms", (double)w_sm);
            }
            float w_os = mgpu::twarp::warp_overscan_pct();
            if (ui_slider_f(12u, "Overscan Zoom (%)", w_os, 0.0f, 5.0f, "%.1f%%", 0.1f, "wos",
                            "Border Overscan Zoom (%)",
                            "Subtle zoom applied ONLY while FrameWarp is active to hide thin disocclusion edges during normal turns. Recommended: 1.0-2.0% (default 1.5%)."))
            {
                mgpu::twarp::set_warp_overscan_pct(w_os);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Warp Overscan -> %.1f%%", (double)w_os);
            }
            ImGui::TextDisabled("Live Shift: (%+.1f, %+.1f) px | Peak %.1f px | Tau %.0f ms | Overscan %.2f%%",
                                st.warp_cur_px_x, st.warp_cur_px_y, st.warp_peak_px,
                                (double)mgpu::twarp::warp_tau_ms(),
                                (double)(mgpu::twarp::warp_active_overscan() * 100.0f));

            ImGui::SeparatorText("Stage 2: GPU 1 Output Upscaler, Quality, Sharpness & VRR Cap");
            if (ui_btn("Default##def2", false, true,
                       "Reset Upscaler Defaults",
                       "Restores Sharp Lanczos-3 (re-enables StatFusion v3.3 DP4a FG!), RCAS 0.40, Clarity 0.20, MaxFPS 174, HUD Guard 1.00.")) { reset_defaults_section(2); snprintf(g_ui_last_action, sizeof g_ui_last_action, "Upscaler reset to best defaults"); }
            ImGui::SameLine();
            if (ui_btn("Save##sav2", false, true,
                       "Save Upscaler Slot",
                       "Saves only your Stage 2 Upscaler, RCAS/Clarity and VRR settings to mgpu_user_slot.ini.")) { save_user_slot(2); snprintf(g_ui_last_action, sizeof g_ui_last_action, "Upscaler saved to slot"); }
            ImGui::SameLine();
            if (ui_btn("Load##ld2", false, true,
                       "Load Upscaler Slot",
                       "Restores your saved Stage 2 Upscaler settings from mgpu_user_slot.ini.")) { snprintf(g_ui_last_action, sizeof g_ui_last_action, load_user_slot(2) ? "Upscaler loaded from slot" : "No saved Upscaler slot yet"); }
            if (ui_btn(!xess_on ? "[ Sharp Lanczos-3 (Crisp) ]" : "  Sharp Lanczos-3 (Crisp)  ", !xess_on, false,
                       "Sharp Lanczos-3 (16-tap, RECOMMENDED)",
                       "Crisp, zero-latency spatial upscaler on GPU 1. Keeps StatFusion v3.3 Split-DP4a AI FrameGen ACTIVE at full quality (automatically restores SF3 when leaving XeSS!)."))
            {
                if (xess_req) mgpu::xess_g1::set_enabled(false);
                if (flt != 1) mgpu::twarp::set_upscale_filter(1);
                bool restored_sf3 = false;
                if (g_sf3_paused_by_xess.exchange(false, std::memory_order_relaxed) ||
                    (mgpu::sf3_dp4a::ready() && !mgpu::sf3_dp4a::enabled()))
                {
                    mgpu::sf3_dp4a::set_enabled(true);
                    mgpu::diag::info("[MGPU][SF3] Auto-restored StatFusion v3.3 Split-DP4a -> ON (best FrameGen quality).");
                    restored_sf3 = true;
                }
                snprintf(g_ui_last_action, sizeof g_ui_last_action,
                         restored_sf3 ? "Upscaler -> Sharp Lanczos-3 (StatFusion v3.3 AUTO-RESTORED!)"
                                      : "Upscaler -> Sharp Lanczos-3 (Crisp 16-tap)");
            }
            ImGui::SameLine();
            if (ui_btn(xess_on ? "[ Intel XeSS 3.0 DP4a ]" : "  Intel XeSS 3.0 DP4a  ", xess_on, false,
                       "Intel XeSS-SR 3.0.2 DP4a (GPU 1 Neural Upscaler)",
                       "Uses Intel's XeSS 3.0.2 DP4a neural upscaler on GTX 1060. Compatible with Engine 3 (XeSS-FG 3.0.2) on the same queue! Pauses RIFE/StatFusion DP4a async FG to prevent 0x193 deadlock."))
            {
                if (em != 3 && mgpu::sf3_dp4a::enabled())
                {
                    g_sf3_paused_by_xess.store(true, std::memory_order_relaxed);
                    mgpu::sf3_dp4a::set_enabled(false);
                    mgpu::diag::info("[MGPU][XESS] Auto-switched StatFusion DP4a -> OFF so Intel XeSS 3.0 DP4a runs deadlock-free on GTX 1060.");
                }
                if (!xess_req) mgpu::xess_g1::set_enabled(true);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Upscaler -> Intel XeSS 3.0 DP4a (%s)", mgpu::xess_g1::quality_name());
            }

            if (xess_on)
            {
                UINT xi_w = 0, xi_h = 0, xo_w = 0, xo_h = 0;
                mgpu::xess_g1::input_output_res(xi_w, xi_h, xo_w, xo_h);
                if (em == 3)
                    ImGui::TextColored(ImVec4(0.35f, 0.96f, 0.72f, 1.0f),
                                       "[OK] XeSS-SR 3.0.2 DP4a (%ux%u -> %ux%u, q=%d) active with XeSS-FG 3.0.2 on S.queue.",
                                       xi_w, xi_h, xo_w, xo_h, mgpu::xess_g1::active_quality_code());
                else
                    ImGui::TextColored(ImVec4(1.00f, 0.72f, 0.28f, 1.0f),
                                       "[!] XeSS 3.0 DP4a pauses async DP4a FG (RIFE/SF3) (%ux%u -> %ux%u, q=%d). Use XeSS-FG 3.0 or Lanczos-3!",
                                       xi_w, xi_h, xo_w, xo_h, mgpu::xess_g1::active_quality_code());
            }

            {
                const int qm = mgpu::xess_g1::quality_mode();
                static const char *const kQNames[5] = { "Auto", "UQ+", "UltraQ", "Quality", "Balanced" };
                ImGui::TextDisabled("XeSS Network Profile (fixed input res; game/OptiScaler sets render scale):");
                for (int qi = 0; qi < 5; ++qi)
                {
                    ImGui::SameLine();
                    char ql[32];
                    snprintf(ql, sizeof ql, (xess_on && qm == qi) ? "[%s]##xq%d" : " %s ##xq%d", kQNames[qi], qi);
                    if (ui_btn(ql, xess_on && qm == qi, true,
                               "XeSS 3.0 Network Weight Profile",
                               "Selects internal XeSS 3.0.2 weights on GPU 1. Stage 2 uses a fixed input resolution from GPU 0, so change game/OptiScaler res for real scaling."))
                    {
                        if (em != 3 && mgpu::sf3_dp4a::enabled())
                        {
                            g_sf3_paused_by_xess.store(true, std::memory_order_relaxed);
                            mgpu::sf3_dp4a::set_enabled(false);
                        }
                        if (qm != qi) mgpu::xess_g1::set_quality_mode(qi);
                        if (!xess_req) mgpu::xess_g1::set_enabled(true);
                        snprintf(g_ui_last_action, sizeof g_ui_last_action, "XeSS 3.0 Profile -> %s", kQNames[qi]);
                    }
                }
            }
            float rcas = mgpu::twarp::rcas_sharpness();
            if (ui_slider_f(3u, "RCAS Sharpness", rcas, 0.00f, 1.00f, "%.2f", 0.05f, "rc",
                            "RCAS Edge Sharpness (HDR10 PQ & SDR)",
                            "Contrast-adaptive sharpening on fine textures and edges. Fixed in v1.1.4 to be clearly visible in both HDR10 PQ and SDR without black halos or dots. Recommended: 0.30-0.55 (default 0.40)."))
            {
                mgpu::twarp::set_rcas_sharpness(rcas);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "RCAS Sharpness -> %.2f", (double)rcas);
            }
            float clar = mgpu::twarp::clarity();
            if (ui_slider_f(4u, "Detail Clarity (Crispness)", clar, 0.00f, 0.60f, "%.2f", 0.05f, "cl",
                            "Detail Clarity / Micro-Contrast",
                            "Adds mid-frequency local pop and crispness to stonework, armor, foliage and hair in both HDR10 PQ and SDR. Recommended: 0.15-0.30 (default 0.20)."))
            {
                mgpu::twarp::set_clarity(clar);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Detail Clarity -> %.2f", (double)clar);
            }
            ImGui::TextDisabled("Stage 1 base render scale (FSR 4 Quality/NativeAA): Game Settings or [Ins] OptiScaler.");
            int mfps = mgpu::twarp::max_fps();
            if (ui_slider_i(5u, "VRR Max FPS Cap (0=off)", mfps, 0, 240, 6, "mf",
                            "VRR Max FPS Cap",
                            "Limits GPU 1 output FPS just under monitor refresh rate to stay inside FreeSync/G-Sync VRR range with zero tearing/latency spike. Recommended: 174 for 180 Hz."))
            {
                mgpu::twarp::set_max_fps(mfps);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Max FPS -> %d", mfps);
            }
            ImGui::SameLine();
            if (ui_btn("120##mf120", mfps == 120, true, "Cap 120 FPS", "Quick preset: 120 FPS cap (smooth even pacing for lower base FPS).")) { mgpu::twarp::set_max_fps(120); snprintf(g_ui_last_action, sizeof g_ui_last_action, "Max FPS -> 120"); }
            ImGui::SameLine();
            if (ui_btn("174##mf174", mfps == 174, true, "Cap 174 FPS", "Quick preset: 174 FPS cap (optimal sweet spot for 180 Hz FreeSync/G-Sync).")) { mgpu::twarp::set_max_fps(174); snprintf(g_ui_last_action, sizeof g_ui_last_action, "Max FPS -> 174"); }
            ImGui::SameLine();
            if (ui_btn("236##mf236", mfps == 236, true, "Cap 236 FPS", "Quick preset: 236 FPS cap (optimal sweet spot for 240 Hz VRR).")) { mgpu::twarp::set_max_fps(236); snprintf(g_ui_last_action, sizeof g_ui_last_action, "Max FPS -> 236"); }

            float hg = hud_g;
            bool hg_on = (hg > 0.01f);
            if (ui_check("Static-HUD Anti-Flicker Guard (locks HUD text/minimap)", hg_on,
                         "Static-HUD Anti-Flicker Guard",
                         "Detects static UI elements (minimap, health bars, subtitles) and locks them to the real frame so FrameGen does not warp or smear HUD text. Recommended: ON."))
            {
                mgpu::fgfsr::set_hud_guard(hg_on ? 1.0f : 0.0f);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "HUD Guard -> %s", hg_on ? "ON (1.00)" : "OFF");
            }
            if (ui_slider_f(6u, "HUD Guard Strength", hg, 0.00f, 1.50f, "%.2f", 0.10f, "hg",
                            "HUD Guard Strength",
                            "Controls how aggressively static UI regions bypass motion warping. Recommended: 1.00 (raise to 1.2-1.5 if subtitles shimmer)."))
            {
                mgpu::fgfsr::set_hud_guard(hg);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "HUD Guard -> %.2f", (double)hg);
            }

            ImGui::SeparatorText("Stage 1: FrameGen Model Settings (GPU 1 1x-6x | Default: RIFE v4.25-lite)");
            if (ui_btn("Default##def1", false, true,
                       "Reset FrameGen Defaults",
                       "Restores default FrameGen engine: RIFE v4.25-lite SM 6.4 DP4a (Fast 640x368, 2x-6x, zero MV/Depth required). Falls back to StatFusion v3 if weights missing.")) { reset_defaults_section(1); snprintf(g_ui_last_action, sizeof g_ui_last_action, "FrameGen reset to default (RIFE v4.25-lite)"); }
            ImGui::SameLine();
            if (ui_btn("Save##sav1", false, true,
                       "Save FrameGen Slot",
                       "Saves only your Stage 1 FrameGen & DP4a model settings to mgpu_user_slot.ini.")) { save_user_slot(1); snprintf(g_ui_last_action, sizeof g_ui_last_action, "FrameGen & Model saved to slot"); }
            ImGui::SameLine();
            if (ui_btn("Load##ld1", false, true,
                       "Load FrameGen Slot",
                       "Restores your saved Stage 1 FrameGen & DP4a settings from mgpu_user_slot.ini.")) { snprintf(g_ui_last_action, sizeof g_ui_last_action, load_user_slot(1) ? "FrameGen & Model loaded from slot" : "No saved FrameGen slot yet"); }
            if (st.ingame_fg_conflict && em == 1)
                ImGui::TextColored(ImVec4(1.00f, 0.30f, 0.25f, 1.0f), "[!] IN-GAME FG BLOCKING FSR 3.1 - switch to RIFE v4.25-lite or disable in-game FG!");

            static bool g_xefg_ui_open = false;
            if (rife_ok)
            {
                if (ui_btn(em == 2 ? "[ RIFE v4.25-lite (DP4a 2x-6x) ]" : "  RIFE v4.25-lite (DP4a 2x-6x)  ", em == 2 && !g_xefg_ui_open, false,
                           "RIFE v4.25-lite SM 6.4 DP4a (DEFAULT)",
                           "Native Pascal INT8 DP4a Split-Network RIFE v4.25-lite (59 layers, 44.3 dB parity vs FP32). Works universally 2x-6x with ZERO game MVs or Depth needed (compatible with NoExcuse-FG on iGPU!)."))
                {
                    g_xefg_ui_open = false;
                    if (mgpu::xess_g1::enabled()) mgpu::xess_g1::set_enabled(false);
                    if (em != 2) mgpu::fgfsr::set_engine_mode(2);
                    snprintf(g_ui_last_action, sizeof g_ui_last_action, "FG Engine -> RIFE v4.25-lite DP4a (2x-6x)");
                }
                ImGui::SameLine();
            }
            if (ui_btn(em == 0 ? "[ NeuralWarp + SF v3.0 ]" : "  NeuralWarp + SF v3.0  ", em == 0 && !g_xefg_ui_open, false,
                       "NeuralWarp + StatFusion v3.3 (Gold Standard v1.1.8)",
                       "Our custom Pascal-optimized hybrid FrameGen pipeline combining 3D engine MVs, Softmax Splatting, 4-frame BG Cache, and INT8 DP4a neural refinement. Best when game exposes 3D MVs & Depth."))
            {
                g_xefg_ui_open = false;
                if (em != 0) mgpu::fgfsr::set_engine_mode(0);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "FG Engine -> MGPU NeuralWarp + StatFusion v3.0");
            }
            if (mgpu::fgfsr::fsr_available())
            {
                ImGui::SameLine();
                if (ui_btn(em == 1 ? "[ FSR 3.1.6 ]" : "  FSR 3.1.6  ", em == 1 && !g_xefg_ui_open, false,
                           "AMD FSR 3.1.6 Legacy",
                           "Legacy FidelityFX optical-flow fallback (requires game MVs & Depth). Keep on RIFE v4.25-lite or NeuralWarp for best quality & 2x-6x."))
                {
                    g_xefg_ui_open = false;
                    if (em != 1) mgpu::fgfsr::set_engine_mode(1);
                    snprintf(g_ui_last_action, sizeof g_ui_last_action, "FG Engine -> AMD FSR 3.1.6 Legacy");
                }
            }
            const bool xefg_dlls = mgpu::fg_xess3::dlls_present();
            if (xefg_ok || xefg_dlls)
            {
                ImGui::SameLine();
                const uint32_t xe_max = (xefg_ok ? mgpu::fg_xess3::max_interp() : 1u) + 1u;
                const bool xe_sel = (xefg_ok && em == 3) || (!xefg_ok && g_xefg_ui_open);
                char xe_lbl[64];
                snprintf(xe_lbl, sizeof xe_lbl,
                         xe_sel ? ((xe_max >= 3u) ? "[ Intel XeSS-FG 3.0 (2x-%ux) ]" : "[ Intel XeSS-FG 3.0 (2x) ]")
                                : ((xe_max >= 3u) ? "  Intel XeSS-FG 3.0 (2x-%ux)  " : "  Intel XeSS-FG 3.0 (2x)  "),
                         xe_max);
                if (ui_btn(xe_lbl, xe_sel, false,
                           "Intel XeSS-FG 3.0.2 (Official Proxy SwapChain + XeLL)",
                           "Native SM 6.4 DP4a Intel XeSS-FG (libxess_fg 1.3.1 + libxell 1.3.2) on GTX 1060! Requires 3D MVs + Depth & HWND swapchain wrap (one-click toggle in mgpu.ini + restart)."))
                {
                    if (xefg_ok)
                    {
                        g_xefg_ui_open = true;
                        if (em != 3) mgpu::fgfsr::set_engine_mode(3);
                        snprintf(g_ui_last_action, sizeof g_ui_last_action, "FG Engine -> Intel XeSS-FG 3.0.2 (%ux + XeLL)", mgpu::fg_xess3::effective_mult());
                    }
                    else
                    {
                        g_xefg_ui_open = !g_xefg_ui_open;
                        snprintf(g_ui_last_action, sizeof g_ui_last_action,
                                 g_xefg_ui_open ? "XeSS-FG 3.0 options opened (click Enable & Restart Game)"
                                                : "XeSS-FG 3.0 options closed");
                    }
                }
            }
            if ((em == 3 && xefg_ok) || (xefg_dlls && g_xefg_ui_open))
            {
                const uint32_t xe_max_i = xefg_ok ? mgpu::fg_xess3::max_interp() : 1u;
                const uint32_t xe_cur_i = xefg_ok ? mgpu::fg_xess3::num_interp() : 1u;
                ImGui::TextDisabled("XeSS-FG Multiplier (official SDK API, GPU max=%ux):", xe_max_i + 1u);
                for (uint32_t mi = 1u; mi <= 3u; ++mi)
                {
                    ImGui::SameLine();
                    const bool sup = (mi <= xe_max_i);
                    const bool act = (xe_cur_i == mi);
                    char mlbl[32];
                    if (sup)
                        snprintf(mlbl, sizeof mlbl, act ? "[%ux]##xfm%u" : " %ux ##xfm%u", mi + 1u, mi);
                    else
                        snprintf(mlbl, sizeof mlbl, " %ux (lock) ##xfm%u", mi + 1u, mi);
                    if (!sup) ImGui::PushStyleVar(ImGuiStyleVar_Alpha, 0.45f);
                    const char *tip = sup
                        ? "Sets official XeSS-FG multiplier via xefgSwapChainSetNumInterpolatedFrames()."
                        : "Locked to 2x by Intel libxess_fg.dll on non-Intel GPUs (maxSupportedInterpolations=1). Automatically unlocks on Intel Arc or MFG-capable runtime.";
                    if (ui_btn(mlbl, act && sup, true, "XeSS-FG Multiplier", tip) && sup && xefg_ok)
                    {
                        mgpu::fg_xess3::set_num_interp(mi);
                        snprintf(g_ui_last_action, sizeof g_ui_last_action, "XeSS-FG Multiplier -> %ux (%u interpolated)", mi + 1u, mi);
                    }
                    if (!sup) ImGui::PopStyleVar();
                }
                if (xefg_ok)
                {
                    if (!mgpu::fg_xess3::format_supported())
                        ImGui::TextColored(ImVec4(1.00f, 0.35f, 0.25f, 1.0f),
                                           "[!] XeSS-FG 3.0 does not support scRGB FP16 HDR. Switch to HDR10 PQ or SDR!");
                    else if (igpu_mode || mult <= 1u)
                        ImGui::TextColored(ImVec4(1.00f, 0.78f, 0.28f, 1.0f),
                                           "XeSS-FG 3.0 (%ux) STANDBY — press [Num *] or [Num +] to enable.", xe_cur_i + 1u);
                    else if (mgpu::fg_xess3::missing_inputs())
                        ImGui::TextColored(ImVec4(1.00f, 0.72f, 0.28f, 1.0f),
                                           "[!] XeSS-FG 3.0 waiting for 3D MVs + Depth (disable in-game FG or use RIFE v4.25-lite).");
                    else
                        ImGui::TextColored(ImVec4(0.35f, 0.96f, 0.72f, 1.0f),
                                           "XeSS-FG 3.0 ACTIVE (%ux + XeLL 1.3.2 | maxInterp=%u | rc=%d | HDR10 PQ OK)",
                                           xe_cur_i + 1u, xe_max_i, mgpu::fg_xess3::last_result());
                    if (ui_btn("Switch Back to Fast DComp (RIFE, Next Launch)##xefg_off", false, true,
                               "Return to DirectComposition (RIFE Default)",
                               "Sets XeSSFGWrap=0 and FGBackend=rife in mgpu.ini so the next game launch uses the zero-overhead DirectComposition swapchain."))
                    {
                        mgpu::fg_xess3::set_ini_wrap_mode(false, false, 2u);
                        snprintf(g_ui_last_action, sizeof g_ui_last_action, "Saved XeSSFGWrap=0, FGBackend=rife — restart game to apply");
                    }
                }
                else
                {
                    const bool wrap_req = mgpu::fg_xess3::ini_wrap_requested();
                    if (wrap_req)
                    {
                        ImGui::TextColored(ImVec4(0.35f, 0.96f, 0.72f, 1.0f),
                                           "[SAVED] XeSSFGWrap=1 & FGBackend=xess written to mgpu.ini — restart game to activate!");
                        ImGui::SameLine();
                        if (ui_btn("Cancel / Keep Fast DComp##xefg_cancel", false, true,
                                   "Keep Fast DirectComposition (RIFE)",
                                   "Reverts mgpu.ini back to XeSSFGWrap=0 and FGBackend=rife."))
                        {
                            mgpu::fg_xess3::set_ini_wrap_mode(false, false, 2u);
                            g_xefg_ui_open = false;
                            snprintf(g_ui_last_action, sizeof g_ui_last_action, "Reverted mgpu.ini -> XeSSFGWrap=0 (Fast DComp RIFE)");
                        }
                    }
                    else
                    {
                        ImGui::TextColored(ImVec4(1.00f, 0.80f, 0.32f, 1.0f),
                                           "Requires HWND swapchain wrap (disabled by default to keep RIFE DirectComposition fast).");
                        if (ui_btn("  Enable XeSS-FG 3.0 in mgpu.ini (Restart Game)  ##xefg_en", false, false,
                                   "Enable XeSS-FG 3.0 Proxy SwapChain",
                                   "Writes XeSSFGWrap=1, FGBackend=xess, FGMulti=2 into mgpu.ini beside the addon. Restart the game to activate Intel XeSS-FG 3.0.2!"))
                        {
                            mgpu::fg_xess3::set_ini_wrap_mode(true, true, 2u);
                            snprintf(g_ui_last_action, sizeof g_ui_last_action, "Saved XeSSFGWrap=1, FGBackend=xess, FGMulti=2 — RESTART game!");
                        }
                        ImGui::SameLine();
                        if (ui_btn("Close##xefg_close", false, true, "Close XeSS-FG Options", "Hides this panel and keeps RIFE/StatFusion active."))
                        {
                            g_xefg_ui_open = false;
                        }
                    }
                }
            }
            if (em == 2 && rife_ok)
            {
                const int rsm = mgpu::rife_v425::scale_mode();
                ImGui::TextColored(ImVec4(0.35f, 0.96f, 0.72f, 1.0f),
                                   "RIFE v4.25-lite SmoothQuant v2 Preset (zero-stall live switch | HDR10 PQ safe):");
                static const char *const kRifeLbl[3] = { "Turbo 4-Blk (960p)", "Turbo 4-Blk HQ (720p)", "Full 5-Blk (Heavy)" };
                static const char *const kRifeTip[3] = {
                    "Turbo 4-Blk 960x544 (DEFAULT): skips heavy block4 -> ~2.5-3x faster & +0.29 dB sharper than 5-blk FP32! SmoothQuant INT8 HDR-safe.",
                    "Turbo 4-Blk HQ 1280x720: higher-res 4-block pyramid for crisper distant thin details without block4 wobble.",
                    "Full 5-Blk 960x544: runs all 5 IFBlocks (heavier, best for A/B comparison at 2x-3x)."
                };
                for (int ri = 0; ri < 3; ++ri)
                {
                    if (ri > 0) ImGui::SameLine();
                    char rbl[64];
                    snprintf(rbl, sizeof rbl, (rsm == ri) ? "[%s]##rf%d" : " %s ##rf%d", kRifeLbl[ri], ri);
                    if (ui_btn(rbl, rsm == ri, true, kRifeLbl[ri], kRifeTip[ri]))
                    {
                        mgpu::rife_v425::set_scale_mode(ri);
                        snprintf(g_ui_last_action, sizeof g_ui_last_action, "RIFE Preset -> %s", mgpu::rife_v425::scale_mode_label(ri));
                    }
                }
            }
            // v0.9.0 Live A/B Pipeline Controls (Briedis 3D MVs, Niklaus Softmax Splat, Reflex-2 Cache, Wu Extrap, DP4a Refiner)
            if (em == 0)
            {
                bool emv = mgpu::fgfsr::engine_mv_auto();
                char emv_lbl[64];
                snprintf(emv_lbl, sizeof emv_lbl, "3D Engine MVs (%s)##emv", mv_lck ? "LOCKED" : (emv ? "Auto" : "OF-Only"));
                if (ui_check(emv_lbl, emv,
                             "3D Engine Motion Vectors (Auto)",
                             "Uses real per-pixel 3D motion vectors straight from the game engine (photometrically verified before locking). Dramatically reduces ghosting on hair, weapons & NPCs. Recommended: ON."))
                {
                    mgpu::fgfsr::set_engine_mv_auto(emv);
                    snprintf(g_ui_last_action, sizeof g_ui_last_action, "3D Engine MVs -> %s", emv ? "Auto (Photometric Calib)" : "Force Optical Flow");
                }
                ImGui::SameLine();
                bool smx = mgpu::fgfsr::softmax_splat();
                if (ui_check("Softmax Splat (Niklaus)##smx", smx,
                             "Softmax Splatting (Niklaus PhD)",
                             "Replaces hard winner-take-all forward splatting with smooth depth-weighted Softmax blending, removing blocky stair-step edges on moving silhouettes. Recommended: ON."))
                {
                    mgpu::fgfsr::set_softmax_splat(smx);
                    snprintf(g_ui_last_action, sizeof g_ui_last_action, "Softmax Splatting -> %s", smx ? "ON (Niklaus)" : "OFF (Hard Z)");
                }
                bool tca = mgpu::fgfsr::temporal_cache();
                if (ui_check("4-Frame Temporal BG Cache##tca", tca,
                             "4-Frame Temporal Background Cache",
                             "Caches real revealed background pixels from recent frames so disocclusion gaps behind moving characters/objects fill with real scene pixels instead of smudges. Recommended: ON."))
                {
                    mgpu::fgfsr::set_temporal_cache(tca);
                    snprintf(g_ui_last_action, sizeof g_ui_last_action, "Temporal BG Cache -> %s", tca ? "ON (Reflex-2)" : "OFF");
                }
                ImGui::SameLine();
                bool ext = mgpu::fgfsr::extrap_mode();
                if (ui_check("Predictive Extrapolation##ext", ext,
                             "Predictive Extrapolation (Experimental)",
                             "Predicts ahead without waiting for the next real frame for lowest latency, but produces more disocclusion artifacts and disables StatFusion v3.3. Recommended: OFF (use Interp + FrameWarp)."))
                {
                    mgpu::fgfsr::set_extrap_mode(ext);
                    snprintf(g_ui_last_action, sizeof g_ui_last_action, "FG Mode -> %s", ext ? "Extrapolation (Low Lag)" : "Interp + FrameWarp");
                }
                bool sf3_en = mgpu::sf3_dp4a::enabled();
                char sf3_lbl[80];
                snprintf(sf3_lbl, sizeof sf3_lbl, "StatFusion v3.0 Split-DP4a (%s) [Num 7]##sf3", sf3_ok ? "SM6.4 INT8" : "no weights");
                if (ui_check(sf3_lbl, sf3_en,
                             "StatFusion v3.3 Split-DP4a AI Model [Num 7]",
                             "Pascal INT8 DP4a Split-Network AI FrameGen (1x encoder + fast 3x3 decoder). Removes ghosting & tears; pauses XeSS while ON. Recommended: ON."))
                {
                    if (sf3_en)
                    {
                        g_sf3_paused_by_xess.store(false, std::memory_order_relaxed);
                        if (mgpu::xess_g1::enabled()) mgpu::xess_g1::set_enabled(false);
                    }
                    mgpu::sf3_dp4a::set_enabled(sf3_en);
                    snprintf(g_ui_last_action, sizeof g_ui_last_action, "StatFusion v3.3 Split-DP4a -> %s", sf3_en ? "ON (best quality, Lanczos-3)" : "OFF (v0.9.3 A/B)");
                }
                if (sf3_ok && sf3_en)
                {
                    float s3str = mgpu::sf3_dp4a::strength();
                    if (ui_slider_f(8u, "StatFusion v3.0 Adaptive 3x3 Strength", s3str, 0.00f, 1.50f, "%.2f", 0.10f, "s3",
                                    "StatFusion v3.3 Adaptive 3x3 Strength",
                                    "Controls the strength of the neural 3x3 Softmax edge-refinement & de-ghosting kernel. Recommended: 1.00 (0.00 = raw warp only, 1.00 = full trained AI output)."))
                    {
                        mgpu::sf3_dp4a::set_strength(s3str);
                        snprintf(g_ui_last_action, sizeof g_ui_last_action, "StatFusion v3.3 3x3 Strength -> %.2f", (double)s3str);
                    }
                }
                if (!sf3_on)
                {
                    bool dpn = mgpu::dp4a_refiner::enabled();
                    char dpn_lbl[64];
                    snprintf(dpn_lbl, sizeof dpn_lbl, "v0.9.3 DP4a Refiner (%s)##dpn", dp4a_ok ? "SM6.4 INT8" : "no weights");
                    if (ui_check(dpn_lbl, dpn,
                                 "Legacy v0.9.3 DP4a Refiner",
                                 "Earlier single-pass DP4a refiner used only when StatFusion v3.3 is OFF (e.g. A/B testing or XeSS mode)."))
                    {
                        mgpu::dp4a_refiner::set_enabled(dpn);
                        snprintf(g_ui_last_action, sizeof g_ui_last_action, "v0.9.3 DP4a Refiner -> %s", dpn ? "ON" : "OFF");
                    }
                    if (dp4a_ok && dpn)
                    {
                        float dstr = mgpu::dp4a_refiner::strength();
                        if (ui_slider_f(7u, "v0.9.3 DP4a Refiner Strength", dstr, 0.00f, 1.50f, "%.2f", 0.10f, "ds",
                                        "Legacy v0.9.3 Refiner Strength",
                                        "Blend weight for the legacy v0.9.3 DP4a refiner when StatFusion v3.3 is OFF."))
                        {
                            mgpu::dp4a_refiner::set_strength(dstr);
                            snprintf(g_ui_last_action, sizeof g_ui_last_action, "v0.9.3 DP4a Refiner Strength -> %.2f", (double)dstr);
                        }
                    }
                }
            }
            if (ui_btn(igpu_mode ? "  GPU 1 FG [Num *]  " : "[ GPU 1 FG ACTIVE ]", !igpu_mode, false,
                       "Enable GPU 1 FrameGen [Num *]",
                       "Offloads 2x-6x FrameGen compute entirely onto your second GPU (GTX 1060), keeping 100% of GPU 0 (780M) free for rendering the game."))
            {
                mgpu::fg::hotkey_set_target(false);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "FG Target -> GPU 1 (Offload)");
            }
            ImGui::SameLine();
            if (ui_btn(igpu_mode ? "[ GPU 1 FG OFF (GPU 0) ]" : " GPU 1 FG OFF [Num /] ", igpu_mode, false,
                       "Bypass GPU 1 FrameGen [Num /]",
                       "Disables GPU 1 FrameGen (1x passthrough) while keeping upscaling, sharpening and ReShade active. Useful when testing LSFG 4 externally."))
            {
                mgpu::fg::hotkey_set_target(true);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "FG Target -> OFF (GPU 0 passthrough)");
            }

            for (unsigned m = 1u; m <= 6u; ++m)
            {
                if (m > 1u) ImGui::SameLine();
                char lbl[24];
                if (m == 1u) snprintf(lbl, sizeof lbl, (mult == 1u) ? "[1x OFF]##fg1" : " 1x OFF ##fg1");
                else         snprintf(lbl, sizeof lbl, (mult == m)  ? "[ %ux ]##fg%u" : "  %ux  ##fg%u", m, m);
                if (ui_btn(lbl, mult == m, false,
                           "FrameGen Multiplier [Num + / -]",
                           "Sets total output frames per real GPU 0 frame (1x = OFF, 2x = +1 gen, 6x = +5 gen). Higher multipliers boost smoothness; StatFusion v3.3 keeps marginal cost tiny."))
                {
                    mgpu::fg::hotkey_step_mult((int)m - (int)mult);
                    snprintf(g_ui_last_action, sizeof g_ui_last_action, "GPU 1 FG Multiplier -> %ux", m);
                }
            }

            ImGui::SeparatorText("Live HUD Overlays & 2D Menu Guard");
            bool mg_on = mgpu::fg::menu_guard_enabled();
            if (ui_check("MenuGuard (auto-bypass FG only when no 3D MVs)", mg_on,
                         "2D Menu Guard",
                         "Bypasses heavy GPU 1 FrameGen only in true 2D pause/settings menus (where no 3D motion vectors exist), reducing GTX 1060 heat & preventing menu shimmer. Recommended: ON."))
            {
                mgpu::fg::set_menu_guard_enabled(mg_on);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "MenuGuard -> %s", mg_on ? "ON" : "OFF");
            }
            bool f_on = g_fps_hud.load(std::memory_order_relaxed);
            if (ui_check("FPS Counter [Num 9]", f_on,
                         "Live FPS & Model HUD [Num 9]",
                         "Shows real GPU 0 base FPS, GPU 1 output FPS, active FrameGen model (SF3 / NeuralWarp / FSR), actual multiplier, 3D-MV lock status & VRAM."))
            {
                g_fps_hud.store(f_on, std::memory_order_relaxed);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "FPS HUD -> %s", f_on ? "ON" : "OFF");
            }
            ImGui::SameLine();
            bool l_on = g_lat_hud.load(std::memory_order_relaxed);
            if (ui_check("Latency & FrameWarp Stats [Num 6]", l_on,
                         "Dual-GPU Latency & FrameWarp HUD [Num 6]",
                         "Displays per-stage timing breakdown (GPU 0 render, PCIe/USB4 bridge copy, GPU 1 FG, Lanczos/XeSS + Warp, Present) and live FrameWarp pixel shift."))
            {
                g_lat_hud.store(l_on, std::memory_order_relaxed);
                snprintf(g_ui_last_action, sizeof g_ui_last_action, "Latency HUD -> %s", l_on ? "ON" : "OFF");
            }

            // v1.1.6: Dedicated Interactive Hover Info Box (generous 118 px height, zero clipping, scrollable fallback!)
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_ChildBg, hov_title ? ImVec4(0.05f, 0.13f, 0.21f, 0.96f) : ImVec4(0.04f, 0.06f, 0.10f, 0.92f));
            ImGui::PushStyleColor(ImGuiCol_Border,  hov_title ? ImVec4(0.32f, 0.90f, 1.00f, 0.95f) : ImVec4(0.24f, 0.30f, 0.40f, 0.70f));
            ImGui::BeginChild("##mgpu_info_box", ImVec2(0.0f, 118.0f), true, 0);
            ImGui::PushTextWrapPos(0.0f);
            if (hov_title != nullptr || hov_desc != nullptr)
            {
                ImGui::TextColored(ImVec4(0.36f, 0.94f, 1.00f, 1.0f), "[INFO]  %s", hov_title ? hov_title : "");
                if (hov_desc != nullptr)
                    ImGui::TextColored(ImVec4(0.90f, 0.94f, 0.98f, 1.0f), "%s", hov_desc);
            }
            else
            {
                ImGui::TextColored(ImVec4(0.55f, 0.72f, 0.90f, 1.0f), "[INFO]  Hover over any setting, button or slider above to read what it does and its recommended value.");
                ImGui::TextDisabled("Nav: [Ins] OptiScaler/AMDNR | [Home] AMDNR ON/OFF | [End] iGPU FG ON/OFF | [Ctrl+Home] ReShade iGPU | [PgDn] ReShade GTX | [Del] NoExcuse");
            }
            ImGui::PopTextWrapPos();
            ImGui::EndChild();
            ImGui::PopStyleColor(2);

            ImGui::Spacing();
            if (ui_btn("  Close Menu [Num 0 / ESC]  ", false, false,
                       "Close Control Panel",
                       "Closes this panel and returns mouse & keyboard focus cleanly to the game window."))
                open_flag = false;
        }
        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor(2);
        if (!open_flag)
        {
            g_warp_menu.store(false, std::memory_order_relaxed);
            g_ui_drag_id = 0u;
            update_window_passthrough();
            mgpu::diag::info("[MGPU][HOTKEY] DualGPU Flow Control Panel -> CLOSED (UI button).");
        }
        }

        // Draw crisp zero-lag foreground cursor at the EXACT hit-test coordinate (g_ui_mx, g_ui_my)!
        if (g_ui_mx >= 0.0f && g_ui_my >= 0.0f)
        {
            ImDrawList *fdl = ImGui::GetForegroundDrawList();
            if (fdl != nullptr)
            {
                const ImVec2 p0(g_ui_mx, g_ui_my);
                const ImVec2 p1(g_ui_mx, g_ui_my + 18.0f);
                const ImVec2 p2(g_ui_mx + 13.0f, g_ui_my + 13.0f);
                fdl->AddTriangleFilled(p0, p1, p2, IM_COL32(10, 14, 22, 235));
                fdl->AddTriangle(p0, p1, p2, g_ui_lmb_down ? IM_COL32(80, 255, 170, 255) : IM_COL32(100, 240, 255, 255), 2.0f);
                fdl->AddCircleFilled(p0, 2.5f, IM_COL32(255, 255, 255, 255));
            }
        }
    }
}

// ---- the frame hook ------------------------------------------------------------
// reshade_overlay fires once per frame for every runtime whose overlay is open,
// after ReShade's overlay window loop - so it runs whatever tab is selected,
// with the ImGui context current. A registered overlay's own callback runs only
// while its tab is selected. Registered only with PanelOverPicture=1 (attach).
void on_reshade_overlay(reshade::api::effect_runtime *runtime)
{
    feed_input(runtime);
    poll_numpad_fg_and_draw_toast(runtime);

    // Harvest the GAME runtime's pointer. Registering this event keeps ReShade
    // feeding that runtime's ImGuiIO from its own raw-input tracking every
    // present, even though its overlay is refused.
    if ((void *)runtime == g_game.load(std::memory_order_relaxed))
    {
        ImGuiIO &gio = ImGui::GetIO();
        const float x = gio.MousePos.x, y = gio.MousePos.y;
        const float dw = gio.DisplaySize.x, dh = gio.DisplaySize.y;
        const bool ok = (std::isfinite(x) && std::isfinite(y) &&
                         x >= -4096.0f && x <= 16384.0f &&
                         y >= -4096.0f && y <= 16384.0f &&
                         dw > 0.0f && dh > 0.0f);
        if (ok)
        {
            g_pos.store(pack2(x, y), std::memory_order_relaxed);
            g_disp.store(pack2(dw, dh), std::memory_order_relaxed);
        }
        unsigned b = ok ? 8u : 0u;
        // Merge ImGui mouse buttons + ReShade native runtime buttons (0=L, 1=M, 2=R — unblocked by block_input_next_frame!)
        if (gio.MouseDown[0] || runtime->is_mouse_button_down(0)) b |= 1u;
        if (gio.MouseDown[1] || runtime->is_mouse_button_down(2)) b |= 2u;
        if (gio.MouseDown[2] || runtime->is_mouse_button_down(1)) b |= 4u;
        g_btn.store(b, std::memory_order_relaxed);
        if (gio.MouseWheel != 0.0f)
            add_wheel(gio.MouseWheel);

        // Harvest ReShade native key-press edges on game runtime as redundant backup to WH_KEYBOARD_LL
        uint32_t rhk = 0u;
        if (runtime->is_key_pressed(VK_DIVIDE))   rhk |= mgpu::twarp::HK_NUM_DIV;
        if (runtime->is_key_pressed(VK_MULTIPLY)) rhk |= mgpu::twarp::HK_NUM_MUL;
        if (runtime->is_key_pressed(VK_ADD))      rhk |= mgpu::twarp::HK_NUM_ADD;
        if (runtime->is_key_pressed(VK_SUBTRACT)) rhk |= mgpu::twarp::HK_NUM_SUB;
        if (runtime->is_key_pressed(VK_NUMPAD9))  rhk |= mgpu::twarp::HK_NUM_9;
        if (runtime->is_key_pressed(VK_NUMPAD7))  rhk |= mgpu::twarp::HK_NUM_7;
        if (runtime->is_key_pressed(VK_NUMPAD6))  rhk |= mgpu::twarp::HK_NUM_6;
        if (runtime->is_key_pressed(VK_NUMPAD5))  rhk |= mgpu::twarp::HK_NUM_5;
        if (runtime->is_key_pressed(VK_NUMPAD3))   rhk |= mgpu::twarp::HK_NUM_3;
        if (runtime->is_key_pressed(VK_NUMPAD2))   rhk |= mgpu::twarp::HK_NUM_2;
        if (runtime->is_key_pressed(VK_NUMPAD1))   rhk |= mgpu::twarp::HK_NUM_1;
        if (runtime->is_key_pressed(VK_OEM_COMMA)) rhk |= mgpu::twarp::HK_BRIDGE_TOGGLE;
        if (runtime->is_key_pressed(VK_DECIMAL))   rhk |= mgpu::twarp::HK_BRIDGE_TOGGLE;
        if (runtime->is_key_pressed(VK_NUMPAD0))   rhk |= mgpu::twarp::HK_NUM_0;
        if (runtime->is_key_pressed(VK_NEXT) && !runtime->is_key_down(VK_CONTROL)) rhk |= mgpu::twarp::HK_PGDN;
        if (runtime->is_key_pressed(VK_ESCAPE))   rhk |= mgpu::twarp::HK_ESCAPE;
        if (rhk != 0u)
            g_reshade_hk.fetch_or(rhk, std::memory_order_release);
    }
}
#endif   // MGPU_HAVE_IMGUI
}   // namespace

// THE COST, which is ReShade's: registering reshade_overlay makes
// has_addon_event<reshade_overlay>() true for the whole process, which turns off
// draw_gui's early-out, so every runtime runs an empty ImGui frame per present,
// panel closed or not (the contributor measured tens of microseconds; not yet
// measured here - PO-1). It is also what keeps block_input_next_frame()
// applying. That is why it is registered only with PanelOverPicture=1.
void attach(void *module)
{
    int v = -1;
    if (!g_key.compare_exchange_strong(v, read_key(module), std::memory_order_acq_rel)) return;
    if (g_key.load(std::memory_order_acquire) != 1) return;   // off: nothing registered, no line
#if defined(MGPU_HAVE_IMGUI)
    reshade::register_event<reshade::addon_event::reshade_overlay>(on_reshade_overlay);
    mgpu::diag::info("[MGPU][R292] PanelOverPicture=1: with DcompOverlay=1 an open panel is drawn by the "
                     "GPU 1 runtime over the live neural frame, and the game's input is blocked while it is "
                     "drawn (R293). Absent or 0: the shipped behaviour, and none of this code runs.");
#else
    mgpu::diag::warn("[MGPU][R292] PanelOverPicture=1, but this build has no ImGui: the key is ignored and "
                     "the shipped behaviour stays.");
#endif
}

bool on()
{
#if defined(MGPU_HAVE_IMGUI)
    return g_key.load(std::memory_order_acquire) == 1;
#else
    return false;
#endif
}

void note_runtime(reshade::api::effect_runtime *runtime, bool is_game)
{
    if (!on() || runtime == nullptr) return;
    if (is_game) { g_game.store(runtime, std::memory_order_relaxed); return; }
    g_gpu1_rt.store(runtime, std::memory_order_relaxed);
    if (runtime->get_hwnd() != nullptr) return;   // only the windowless chain is the neural picture
    g_windowless.store(runtime, std::memory_order_relaxed);
    if (g_said_host.exchange(1, std::memory_order_relaxed) == 0)
    {
        char l[300];
        snprintf(l, sizeof l,
                 "[MGPU][R294] live panel host = runtime %p: it has no window, so it is the composition "
                 "swapchain - the neural picture. The panel is opened and fed on this runtime.",
                 (void *)runtime);
        mgpu::diag::info(l);
    }
}

void runtime_destroyed(reshade::api::effect_runtime *runtime)
{
    if (!on() || runtime == nullptr) return;
    void *r = runtime;
    if (g_windowless.load(std::memory_order_relaxed) == r)
        g_windowless.store(nullptr, std::memory_order_relaxed);   // re-recorded by note_runtime
    if (g_gpu1_rt.load(std::memory_order_relaxed) == r)
        g_gpu1_rt.store(nullptr, std::memory_order_relaxed);
    if (g_host.load(std::memory_order_relaxed) == r)
    {
        g_host.store(nullptr, std::memory_order_relaxed);
        if (g_live.exchange(0, std::memory_order_relaxed) != 0)
            mgpu::diag::info("[MGPU][R294] the panel's host runtime is being destroyed (the neural chain was "
                             "re-armed or resized): the panel is dropped and the game's input is released. "
                             "The overlay key opens it again on the new runtime.");
    }
}

bool live() { return g_live.load(std::memory_order_relaxed) != 0; }

bool menu_interactive()
{
    return (g_live.load(std::memory_order_relaxed) != 0) ||
           g_warp_menu.load(std::memory_order_relaxed) ||
           g_help_menu.load(std::memory_order_relaxed);
}

void set_live(bool up)
{
    g_live.store(up ? 1 : 0, std::memory_order_relaxed);
    update_window_passthrough();
}

void *host_target(void *fallback)
{
    void *w = g_windowless.load(std::memory_order_relaxed);
    return (w != nullptr) ? w : fallback;
}

bool is_host(void *runtime)
{
    if (runtime == nullptr) return false;
    return runtime == g_host.load(std::memory_order_relaxed) ||
           runtime == g_windowless.load(std::memory_order_relaxed);
}

void note_opened_on(void *runtime, bool open)
{
    if (!on() || runtime == nullptr) return;
    if (open)
    {
        g_host.store(runtime, std::memory_order_relaxed);
        g_host_drawn_ms.store(GetTickCount64(), std::memory_order_relaxed);
    }
}

// R293. THE INPUT-RELEASE GUARD. The game's input is blocked only while the
// host runtime is actually drawing the panel. An overlay the player cannot see
// made games look frozen while they ran fine; blocking on a flag alone could
// bring that back (host not presenting, window covered, a close event that was
// missed). Drawn within GUARD_BLOCK_MS: block. Not drawn for GUARD_RELEASE_MS:
// the panel is treated as gone - the flag is cleared and the input released.
void block_game_input(reshade::api::effect_runtime *game_runtime)
{
    if (!on() || game_runtime == nullptr) return;
    if (!menu_interactive()) return;

    const unsigned long long now  = GetTickCount64();
    const unsigned long long last = g_host_drawn_ms.load(std::memory_order_relaxed);
    const unsigned long long age  = (now >= last) ? now - last : 0ull;

    if (age <= GUARD_BLOCK_MS)
    {
        game_runtime->block_input_next_frame();
        return;
    }
    if (age >= GUARD_RELEASE_MS)
    {
        const bool had_rs = (g_live.exchange(0, std::memory_order_relaxed) != 0);
        const bool had_wm = g_warp_menu.exchange(false, std::memory_order_relaxed);
        const bool had_hm = g_help_menu.exchange(false, std::memory_order_relaxed);
        if (had_rs || had_wm || had_hm)
        {
            update_window_passthrough();
            char l[300];
            snprintf(l, sizeof l,
                     "[MGPU][R293] the panel has not been drawn for %llu ms: the game's input is released "
                     "and the panel state is cleared. The overlay key opens it again.%s",
                     age, (g_guard_said.exchange(1, std::memory_order_relaxed) == 0) ? " (first time this run)" : "");
            mgpu::diag::warn(l);
        }
    }
}

void set_bridge_hwnd(void *hwnd)
{
    g_bridge_hwnd.store(hwnd, std::memory_order_relaxed);
}

void add_wheel(float delta)
{
    const int d = (int)(delta * 100.0f);
    if (d != 0)
        g_wheel_x100.fetch_add(d, std::memory_order_relaxed);
}

void note_bridge_mouse_move(int x, int y, unsigned btn_mask)
{
    g_bw_x.store(x, std::memory_order_relaxed);
    g_bw_y.store(y, std::memory_order_relaxed);
    g_bw_btn.store(btn_mask & 7u, std::memory_order_release);
    g_bw_last_ms.store(GetTickCount64(), std::memory_order_release);
}

void note_bridge_mouse_btn(int btn_idx, bool down, int x, int y)
{
    if (btn_idx < 0 || btn_idx > 2) return;
    const unsigned bit = 1u << (unsigned)btn_idx;
    g_bw_x.store(x, std::memory_order_relaxed);
    g_bw_y.store(y, std::memory_order_relaxed);
    if (down)
    {
        g_bw_btn.fetch_or(bit, std::memory_order_release);
        g_bw_edge.fetch_or(bit, std::memory_order_release);
    }
    else
    {
        g_bw_btn.fetch_and(~bit, std::memory_order_release);
    }
    g_bw_last_ms.store(GetTickCount64(), std::memory_order_release);
}

void note_bridge_mouse_capture_lost()
{
    g_bw_btn.store(0u, std::memory_order_release);
}
}   // namespace mgpu::live_panel

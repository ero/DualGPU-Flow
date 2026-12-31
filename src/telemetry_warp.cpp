#include "telemetry_warp.hpp"
#include "calibrator.hpp"
#include "diag.hpp"
#include "fg_gpu1.hpp"
#include "live_panel.hpp"

#include <windows.h>
#include <dxgi1_4.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace mgpu::twarp
{
namespace
{
std::atomic<bool>     g_inited{false};
std::atomic<bool>     g_warp_on{false};
std::atomic<bool>     g_telem_on{false};
std::atomic<bool>     g_stop{false};
std::atomic<int64_t>  g_mouse_dx{0};
std::atomic<int64_t>  g_mouse_dy{0};
std::atomic<int64_t>  g_raw_dx{0};
std::atomic<int64_t>  g_raw_dy{0};
std::atomic<int64_t>  g_cum_raw_x{0};
std::atomic<int64_t>  g_cum_raw_y{0};
std::atomic<int64_t>  g_cum_ll_x{0};
std::atomic<int64_t>  g_cum_ll_y{0};
std::atomic<int64_t>  g_raw_last_qpc{0};
std::atomic<bool>     g_raw_logged{false};

// v0.7.0: 256-slot lock-free GPU 0 frame capture mouse-stamp ring (True ASW / Reflex 2 Late Reprojection!)
struct cap_stamp
{
    std::atomic<uint64_t> frame{0};
    std::atomic<int64_t>  cx{0};
    std::atomic<int64_t>  cy{0};
    std::atomic<int64_t>  qpc{0};
};
cap_stamp             g_cap_ring[256];
std::atomic<uint64_t> g_pres_prev_f{0};
std::atomic<uint64_t> g_pres_curr_f{0};
std::atomic<float>    g_pres_phase_t{1.0f};
std::atomic<float>    g_auto_uv_per_cnt_x{0.90f / 2560.0f}; // default ~0.90 px/cnt @ 1440p until lag-correlated
std::atomic<float>    g_auto_uv_per_cnt_y{0.90f / 1440.0f};
std::atomic<uint32_t> g_auto_cal_samples{0};
std::atomic<float>    g_auto_px_disp{0.90f};
std::atomic<float>    g_est_lag_ms{65.0f};   // v0.9.5: online cross-correlated CPU-input -> GPU0-Present pipeline lag (ms)
std::atomic<bool>     g_lag_locked{false};
std::atomic<float>    g_warp_overscan{0.0f}; // v0.9.5: seamless 1.5% overscan margin ONLY when FrameWarp is active (0.0% when OFF/paused!)
std::atomic<bool>     g_cal_logged{false};
std::atomic<int64_t>  g_cursor_poll_qpc{0};

// v0.9.5: Lock-free 512-entry ~500 Hz timestamped mouse ring (>1.0s history) for exact lag-compensated reprojection!
struct mhist_slot
{
    std::atomic<int64_t> qpc{0};
    std::atomic<int64_t> cx{0};
    std::atomic<int64_t> cy{0};
};
mhist_slot            g_mhist[512];
std::atomic<uint64_t> g_mhist_wr{0};
std::atomic<int64_t>  g_mhist_last_qpc{0};
std::atomic_flag      g_mhist_lock = ATOMIC_FLAG_INIT;

struct corr_pair
{
    int64_t prev_qpc = 0;
    int64_t curr_qpc = 0;
    float   du = 0.0f;
    float   dv = 0.0f;
};
corr_pair             g_corr_ring[24];
uint32_t              g_corr_wr = 0;
uint32_t              g_corr_cnt = 0;

std::atomic<float>    g_warp_strength{1.00f}; // v1.1.0: master multiplier (1.0 = use SensX/SensY directly)
std::atomic<float>    g_warp_sens_x{0.35f};   // v1.1.0: LSFG-grade smooth raw-mouse sensitivity X (px/count)
std::atomic<float>    g_warp_sens_y{0.35f};   // v1.1.0: LSFG-grade smooth raw-mouse sensitivity Y (px/count)
std::atomic<float>    g_warp_tau_ms{45.0f};   // v1.1.0: leaky-integrator decay time constant (ms)
std::atomic<float>    g_warp_smooth_ms{3.0f}; // v1.1.0: micro-jitter smoothing time constant (ms)
std::atomic<float>    g_warp_overscan_pct{1.5f}; // v1.1.0: subtle border overscan zoom (%)
std::atomic<bool>     g_warp_invert_x{false};
std::atomic<bool>     g_warp_invert_y{false};
std::atomic<float>    g_warp_max_px{96.0f};   // v1.1.1: smooth radial tanh ceiling (16..360 px)
std::atomic<int64_t>  g_raw_check_dx{0};      // v1.1.1: fed passively from GetRawInputData/Buffer (zero WM_INPUT theft!)
std::atomic<int64_t>  g_raw_check_dy{0};

// v1.1.4: Isolated out-of-process 1000 Hz RIDEV_INPUTSINK helper (mgpu_rawmouse.exe)
constexpr uint32_t kShmMagic   = 0x4D47524Du; // 'MGRM'
constexpr uint32_t kShmVersion = 1u;
struct MgpuRawMouseShm
{
    uint32_t        magic;
    uint32_t        version;
    volatile LONG64 dx;
    volatile LONG64 dy;
    volatile LONG64 events;
    volatile LONG64 heartbeat_qpc;
    volatile LONG   helper_pid;
    volatile LONG   ready;
    volatile LONG   stop_req;
    volatile LONG   reserved;
};
std::mutex            g_shm_mu;
HANDLE                g_shm_map    = nullptr;
MgpuRawMouseShm      *g_shm_ptr    = nullptr;
HANDLE                g_helper_prc = nullptr;
std::atomic<bool>     g_helper_live_logged{false};
POINT                 g_last_poll_cur_pt{};
bool                  g_last_poll_cur_init = false;
float                 g_active_blend = 0.0f;
std::atomic<float>    g_rcas_sharp{0.40f};    // v1.1.4: crisp balanced single-stage RCAS (0.00..1.00, visible in HDR10 PQ & SDR)
std::atomic<float>    g_clarity{0.20f};       // v1.1.4: halo-free local micro-contrast clarity (0.00..0.60, visible in HDR10 PQ & SDR)
std::atomic<int>      g_upscale_filter{1};    // v0.7.2: 0 = FSR 1.0 EASU 12-tap, 1 = Sharp Lanczos-3 (crisp default)
std::atomic<int>      g_max_fps{174}; // 180 Hz FreeSync/G-Sync Compatible VRR sweet spot (0 = uncapped, 60..240)
std::atomic<bool>     g_cursor_vis{false};
std::atomic<uint64_t> g_recenter_win_ms{0ull};
std::atomic<uint32_t> g_recenter_win_cnt{0u};
std::atomic<uint64_t> g_recenter_active_until_ms{0ull};
std::atomic<bool>     g_warp_auto_menu_pause{true}; // v0.7.5: strict 2D software-menu auto-pause (toggleable in Num 0)
std::atomic<bool>     g_scene_menu_paused{false};
std::atomic<int>      g_static_scene_hits{0};
HANDLE                g_vrr_timer = nullptr;
LARGE_INTEGER         g_vrr_last{};
float                 g_smooth_px     = 0.0f;
float                 g_smooth_py     = 0.0f;
LARGE_INTEGER         g_warp_last_qpc{};
std::atomic<float>    g_live_px_x{0.0f};
std::atomic<float>    g_live_px_y{0.0f};
std::atomic<float>    g_live_peak_px{0.0f};
unsigned              g_vram_warn_mb  = 5300u;
unsigned              g_vram_crit_mb  = 5400u;
unsigned              g_fg_mult       = 1u;

std::thread           g_hook_thread;
std::atomic<DWORD>    g_hook_tid{0};
std::atomic<bool>     g_have_prev_pt{false};
std::atomic<LONG>     g_prev_x{0};
std::atomic<LONG>     g_prev_y{0};

// Passive OS-level keyboard & mouse state (immune to ReShade's block_input_next_frame hooks!)
std::atomic<uint32_t> g_hotkey_mask{0};
std::atomic<int>      g_ll_pt_x{0};
std::atomic<int>      g_ll_pt_y{0};
std::atomic<bool>     g_ll_pt_valid{false};
std::atomic<unsigned> g_ll_buttons{0};
std::atomic<unsigned> g_ll_btn_pressed{0};    // v0.7.1: latched press edges so fast <20ms clicks never drop in Num 0!
std::atomic<int>      g_menu_dx{0};
std::atomic<int>      g_menu_dy{0};
std::atomic<int>      g_menu_raw_dx{0};       // v0.7.2: 1000 Hz GetRawInputData deltas for Num 0 slider dragging when OS cursor is pinned
std::atomic<int>      g_menu_raw_dy{0};
bool                  g_kbd_down[256]{};

std::mutex            g_telem_mu;
IDXGIAdapter3        *g_gpu1_adapter = nullptr;
FILE                 *g_csv          = nullptr;
uint64_t              g_frame_count  = 0;
double                g_sum_uw_ms    = 0.0;
double                g_sum_pres_ms  = 0.0;
unsigned              g_sum_n        = 0;
double                g_sum_780m_ms  = 0.0;
double                g_sum_usb4_ms  = 0.0;
double                g_sum_g1fg_ms  = 0.0;
unsigned              g_sum_ls_n     = 0;
uint64_t              g_last_warn_f  = 0;
std::atomic<double>   g_last_vram_used_mb{0.0};
std::atomic<double>   g_last_vram_budget_mb{0.0};

// Fast 4Hz (~250ms) rolling HUD stats (runs even when TelemetryCsv=0)
LARGE_INTEGER         g_hud_qpc_prev{};
LARGE_INTEGER         g_hud_qpc_freq{};
unsigned              g_hud_frames    = 0;
unsigned              g_hud_pres_calls = 0;
unsigned long long    g_hud_prev_ho   = 0;
unsigned long long    g_hud_prev_real0 = 0;
double                g_hud_real0_ema  = 0.0;
double                g_hud_ho_ema     = 0.0;
unsigned              g_hud_real0_idle = 0;
double                g_hud_sum_uw    = 0.0;
double                g_hud_sum_pres  = 0.0;
double                g_hud_sum_780m  = 0.0;
double                g_hud_sum_usb4  = 0.0;
double                g_hud_sum_g1fg  = 0.0;
unsigned              g_hud_ls_n      = 0;
stats_snapshot        g_hud_stats{};

void record_mouse_hist(int64_t qpc, int64_t cx, int64_t cy)
{
    if (g_hud_qpc_freq.QuadPart <= 0) return;
    if (g_mhist_lock.test_and_set(std::memory_order_acquire)) return;
    const int64_t bucket_ticks = (g_hud_qpc_freq.QuadPart >= 500ll) ? (g_hud_qpc_freq.QuadPart / 500ll) : 1ll;
    const uint64_t wr = g_mhist_wr.load(std::memory_order_relaxed);
    const int64_t last_q = g_mhist_last_qpc.load(std::memory_order_relaxed);
    if (wr == 0ull || (qpc - last_q) >= bucket_ticks)
    {
        mhist_slot &sl = g_mhist[wr & 511ull];
        sl.cx.store(cx, std::memory_order_relaxed);
        sl.cy.store(cy, std::memory_order_relaxed);
        sl.qpc.store(qpc, std::memory_order_release);
        g_mhist_last_qpc.store(qpc, std::memory_order_relaxed);
        g_mhist_wr.store(wr + 1ull, std::memory_order_release);
    }
    else
    {
        mhist_slot &sl = g_mhist[(wr - 1ull) & 511ull];
        sl.cx.store(cx, std::memory_order_relaxed);
        sl.cy.store(cy, std::memory_order_relaxed);
        sl.qpc.store(qpc, std::memory_order_release);
    }
    g_mhist_lock.clear(std::memory_order_release);
}

bool sample_mouse_at_qpc(int64_t target_qpc, double &out_x, double &out_y)
{
    const uint64_t wr = g_mhist_wr.load(std::memory_order_acquire);
    if (wr == 0ull) return false;
    const uint64_t oldest = (wr > 496ull) ? (wr - 496ull) : 0ull;
    for (uint64_t k = wr; k > oldest; --k)
    {
        const uint64_t i0 = k - 1ull;
        const mhist_slot &s0 = g_mhist[i0 & 511ull];
        const int64_t q0 = s0.qpc.load(std::memory_order_acquire);
        if (q0 <= target_qpc)
        {
            const int64_t x0 = s0.cx.load(std::memory_order_relaxed);
            const int64_t y0 = s0.cy.load(std::memory_order_relaxed);
            if (i0 + 1ull < wr)
            {
                const mhist_slot &s1 = g_mhist[(i0 + 1ull) & 511ull];
                const int64_t q1 = s1.qpc.load(std::memory_order_acquire);
                const int64_t x1 = s1.cx.load(std::memory_order_relaxed);
                const int64_t y1 = s1.cy.load(std::memory_order_relaxed);
                if (q1 > q0)
                {
                    double frac = static_cast<double>(target_qpc - q0) / static_cast<double>(q1 - q0);
                    if (frac < 0.0) frac = 0.0;
                    if (frac > 1.0) frac = 1.0;
                    out_x = static_cast<double>(x0) + static_cast<double>(x1 - x0) * frac;
                    out_y = static_cast<double>(y0) + static_cast<double>(y1 - y0) * frac;
                    return true;
                }
            }
            out_x = static_cast<double>(x0);
            out_y = static_cast<double>(y0);
            return true;
        }
    }
    const mhist_slot &so = g_mhist[oldest & 511ull];
    out_x = static_cast<double>(so.cx.load(std::memory_order_relaxed));
    out_y = static_cast<double>(so.cy.load(std::memory_order_relaxed));
    return true;
}

std::wstring addon_dir()
{
    HMODULE hm = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&addon_dir), &hm) || !hm)
        return L".";
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(hm, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return L".";
    std::wstring s(buf, n);
    size_t pos = s.find_last_of(L"\\/");
    return (pos == std::wstring::npos) ? L"." : s.substr(0, pos);
}

bool read_ini_value(const std::wstring &ini_path, const char *key, std::string &out)
{
    FILE *f = nullptr;
    if (_wfopen_s(&f, ini_path.c_str(), L"rb") != 0 || !f) return false;
    char line[512];
    const size_t klen = std::strlen(key);
    bool found = false;
    while (std::fgets(line, sizeof line, f))
    {
        char *p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == ';' || *p == '#' || *p == '\0' || *p == '\r' || *p == '\n') continue;
        if (std::strncmp(p, key, klen) == 0 && (p[klen] == '=' || p[klen] == ' '))
        {
            char *eq = std::strchr(p + klen, '=');
            if (!eq) continue;
            ++eq;
            while (*eq == ' ' || *eq == '\t') ++eq;
            char *end = eq + std::strlen(eq);
            while (end > eq && (end[-1] == '\r' || end[-1] == '\n' || end[-1] == ' ' || end[-1] == '\t'))
                --end;
            out.assign(eq, static_cast<size_t>(end - eq));
            found = true;
            break;
        }
    }
    std::fclose(f);
    return found;
}

// Passive WH_MOUSE_LL observer: NEVER calls RegisterRawInputDevices (which is per-process
// and would hijack WM_INPUT from the game's camera!) and ALWAYS forwards via CallNextHookEx.
LRESULT CALLBACK mouse_ll_proc(int code, WPARAM wp, LPARAM lp)
{
    if (code == HC_ACTION)
    {
        const MSLLHOOKSTRUCT *ms = reinterpret_cast<const MSLLHOOKSTRUCT *>(lp);
        if (ms)
        {
            if (wp == WM_MOUSEMOVE)
            {
                g_ll_pt_x.store(static_cast<int>(ms->pt.x), std::memory_order_relaxed);
                g_ll_pt_y.store(static_cast<int>(ms->pt.y), std::memory_order_relaxed);
                g_ll_pt_valid.store(true, std::memory_order_relaxed);

                if (g_have_prev_pt.load(std::memory_order_relaxed))
                {
                    const LONG dx = ms->pt.x - g_prev_x.load(std::memory_order_relaxed);
                    const LONG dy = ms->pt.y - g_prev_y.load(std::memory_order_relaxed);
                    // Ignore synthetic cursor-recenter jumps from the game
                    if (dx > -240 && dx < 240 && dy > -240 && dy < 240)
                    {
                        if (!(ms->flags & LLMHF_INJECTED))
                        {
                            g_mouse_dx.fetch_add(dx, std::memory_order_relaxed);
                            g_mouse_dy.fetch_add(dy, std::memory_order_relaxed);
                            g_cum_ll_x.fetch_add(dx, std::memory_order_relaxed);
                            g_cum_ll_y.fetch_add(dy, std::memory_order_relaxed);
                        }
                        if (mgpu::live_panel::menu_interactive())
                        {
                            g_menu_dx.fetch_add(static_cast<int>(dx), std::memory_order_relaxed);
                            g_menu_dy.fetch_add(static_cast<int>(dy), std::memory_order_relaxed);
                        }
                    }
                }
                else
                {
                    g_have_prev_pt.store(true, std::memory_order_relaxed);
                }
                g_prev_x.store(ms->pt.x, std::memory_order_relaxed);
                g_prev_y.store(ms->pt.y, std::memory_order_relaxed);
            }
            else if (wp == WM_LBUTTONDOWN || wp == WM_LBUTTONUP ||
                     wp == WM_RBUTTONDOWN || wp == WM_RBUTTONUP ||
                     wp == WM_MBUTTONDOWN || wp == WM_MBUTTONUP)
            {
                g_ll_pt_x.store(static_cast<int>(ms->pt.x), std::memory_order_relaxed);
                g_ll_pt_y.store(static_cast<int>(ms->pt.y), std::memory_order_relaxed);
                g_ll_pt_valid.store(true, std::memory_order_relaxed);
                if (wp == WM_LBUTTONDOWN)      { g_ll_buttons.fetch_or(1u, std::memory_order_release); g_ll_btn_pressed.fetch_or(1u, std::memory_order_release); }
                else if (wp == WM_LBUTTONUP)   { g_ll_buttons.fetch_and(~1u, std::memory_order_release); }
                else if (wp == WM_RBUTTONDOWN) { g_ll_buttons.fetch_or(2u, std::memory_order_release); g_ll_btn_pressed.fetch_or(2u, std::memory_order_release); }
                else if (wp == WM_RBUTTONUP)   { g_ll_buttons.fetch_and(~2u, std::memory_order_release); }
                else if (wp == WM_MBUTTONDOWN) { g_ll_buttons.fetch_or(4u, std::memory_order_release); g_ll_btn_pressed.fetch_or(4u, std::memory_order_release); }
                else if (wp == WM_MBUTTONUP)   { g_ll_buttons.fetch_and(~4u, std::memory_order_release); }
            }
            else if (wp == WM_MOUSEWHEEL && mgpu::live_panel::menu_interactive())
            {
                const short delta = static_cast<short>(HIWORD(ms->mouseData));
                if (delta != 0)
                    mgpu::live_panel::add_wheel(static_cast<float>(delta) / 120.0f);
            }
        }
    }
    return CallNextHookEx(nullptr, code, wp, lp);
}

// Passive WH_KEYBOARD_LL observer: captures Numpad & ESC single-press edges BEFORE ReShade's
// block_input_next_frame() hook on GetAsyncKeyState() can zero them. Always calls CallNextHookEx.
LRESULT CALLBACK kbd_ll_proc(int code, WPARAM wp, LPARAM lp)
{
    if (code == HC_ACTION)
    {
        const KBDLLHOOKSTRUCT *kb = reinterpret_cast<const KBDLLHOOKSTRUCT *>(lp);
        if (kb && kb->vkCode < 256u)
        {
            const UINT vk = kb->vkCode;
            if (wp == WM_KEYUP || wp == WM_SYSKEYUP)
            {
                g_kbd_down[vk] = false;
            }
            else if (wp == WM_KEYDOWN || wp == WM_SYSKEYDOWN)
            {
                const bool edge = !g_kbd_down[vk];
                g_kbd_down[vk] = true;
                if (edge)
                {
                    uint32_t bit = 0u;
                    switch (vk)
                    {
                    case VK_DIVIDE:   bit = HK_NUM_DIV; break;
                    case VK_MULTIPLY: bit = HK_NUM_MUL; break;
                    case VK_ADD:      bit = HK_NUM_ADD; break;
                    case VK_SUBTRACT: bit = HK_NUM_SUB; break;
                    case VK_NUMPAD9:  bit = HK_NUM_9;   break;
                    case VK_NUMPAD7:  bit = HK_NUM_7;   break;
                    case VK_NUMPAD6:  bit = HK_NUM_6;   break;
                    case VK_NUMPAD5:  bit = HK_NUM_5;   break;
                    case VK_CLEAR:
                        if ((kb->flags & LLKHF_EXTENDED) == 0u)
                            bit = HK_NUM_5;
                        break;
                    case VK_NUMPAD3:  bit = HK_NUM_3;   break;
                    case VK_NUMPAD2:  bit = HK_NUM_2;   break;
                    case VK_NUMPAD1:  bit = HK_NUM_1;   break;
                    case VK_OEM_COMMA:
                    case VK_DECIMAL:  bit = HK_BRIDGE_TOGGLE; break;
                    case VK_NUMPAD0:  bit = HK_NUM_0;   break;
                    case VK_INSERT:
                        // Physical Numpad 0 with NumLock OFF lacks LLKHF_EXTENDED; real Nav Insert (OptiScaler) has LLKHF_EXTENDED!
                        if ((kb->flags & LLKHF_EXTENDED) == 0u)
                            bit = HK_NUM_0;
                        break;
                    case VK_NEXT:
                        // Plain Page Down opens/closes GPU 1 (GTX 1060) ReShade overlay; Ctrl+PgDn stays ReShade Next Preset!
                        if ((GetAsyncKeyState(VK_CONTROL) & 0x8000) == 0)
                            bit = HK_PGDN;
                        break;
                    case VK_ESCAPE:   bit = HK_ESCAPE;  break;
                    default: break;
                    }
                    if (bit != 0u)
                    {
                        HWND fg = GetForegroundWindow();
                        DWORD fg_pid = 0;
                        if (fg) GetWindowThreadProcessId(fg, &fg_pid);
                        const bool our_fg = (fg_pid == GetCurrentProcessId());
                        const bool close_menu = mgpu::live_panel::menu_interactive() &&
                                                (bit == HK_NUM_0 || bit == HK_ESCAPE || bit == HK_PGDN);
                        if (our_fg || close_menu)
                            g_hotkey_mask.fetch_or(bit, std::memory_order_release);
                    }
                }
            }
        }
    }
    return CallNextHookEx(nullptr, code, wp, lp);
}

void mouse_hook_thread_fn()
{
    // v1.1.1: ONLY install WH_KEYBOARD_LL here!
    // NEVER call RegisterRawInputDevices() inside the game process — Win32 raw-input registration
    // is PER-PROCESS, so RIDEV_INPUTSINK overwrote Witcher 3's own registration and stole WM_INPUT
    // mouse packets from the 3D camera! FrameWarp reads passively from menu_mouse.cpp's zero-hijack
    // GetRawInputData/GetRawInputBuffer observer instead.
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    g_hook_tid.store(GetCurrentThreadId(), std::memory_order_release);
    std::memset(g_kbd_down, 0, sizeof g_kbd_down);
    HMODULE hmod = nullptr;
    GetModuleHandleExW(
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(&mouse_hook_thread_fn), &hmod);
    HHOOK hh_kbd = SetWindowsHookExW(WH_KEYBOARD_LL, kbd_ll_proc, hmod, 0);
    const DWORD err_k = hh_kbd ? 0ul : GetLastError();
    {
        char hmsg[280];
        std::snprintf(hmsg, sizeof hmsg,
                      "[MGPU][HOOK] passive LL hooks: WH_KEYBOARD_LL=%s(err=%lu) | zero RegisterRawInputDevices hijack (using passive GetRawInputData observer)",
                      hh_kbd ? "OK" : "FAIL", (unsigned long)err_k);
        mgpu::diag::info(hmsg);
    }
    if (!hh_kbd)
    {
        g_hook_tid.store(0, std::memory_order_release);
        return;
    }

    MSG msg;
    while (!g_stop.load(std::memory_order_relaxed) && GetMessageW(&msg, nullptr, 0, 0) > 0)
    {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (hh_kbd) UnhookWindowsHookEx(hh_kbd);
    g_hook_tid.store(0, std::memory_order_release);
}

void stop_rawmouse_helper()
{
    std::lock_guard<std::mutex> lk(g_shm_mu);
    if (g_shm_ptr)
        InterlockedExchange(&g_shm_ptr->stop_req, 1);
    if (g_helper_prc)
    {
        if (WaitForSingleObject(g_helper_prc, 200) == WAIT_TIMEOUT)
            TerminateProcess(g_helper_prc, 0);
        CloseHandle(g_helper_prc);
        g_helper_prc = nullptr;
    }
    if (g_shm_ptr)
    {
        UnmapViewOfFile(g_shm_ptr);
        g_shm_ptr = nullptr;
    }
    if (g_shm_map)
    {
        CloseHandle(g_shm_map);
        g_shm_map = nullptr;
    }
    g_helper_live_logged.store(false, std::memory_order_relaxed);
}

void start_rawmouse_helper()
{
    std::lock_guard<std::mutex> lk(g_shm_mu);
    if (g_helper_prc != nullptr)
    {
        if (WaitForSingleObject(g_helper_prc, 0) == WAIT_TIMEOUT)
            return; // already alive
        CloseHandle(g_helper_prc);
        g_helper_prc = nullptr;
    }

    const DWORD my_pid = GetCurrentProcessId();
    if (!g_shm_map)
    {
        wchar_t shm_name[96] = {};
        _snwprintf_s(shm_name, _TRUNCATE, L"Local\\MGPU_RawMouse_%lu", static_cast<unsigned long>(my_pid));
        g_shm_map = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(MgpuRawMouseShm), shm_name);
        if (!g_shm_map)
        {
            mgpu::diag::warn("[MGPU][WARP] CreateFileMappingW failed for raw-mouse helper; using in-process GetRawInputData fallback.");
            return;
        }
        g_shm_ptr = reinterpret_cast<MgpuRawMouseShm *>(MapViewOfFile(g_shm_map, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(MgpuRawMouseShm)));
        if (!g_shm_ptr)
        {
            CloseHandle(g_shm_map);
            g_shm_map = nullptr;
            return;
        }
        std::memset(g_shm_ptr, 0, sizeof(MgpuRawMouseShm));
        g_shm_ptr->magic   = kShmMagic;
        g_shm_ptr->version = kShmVersion;
    }
    InterlockedExchange(&g_shm_ptr->stop_req, 0);
    InterlockedExchange(&g_shm_ptr->ready, 0);
    InterlockedExchange64(&g_shm_ptr->dx, 0);
    InterlockedExchange64(&g_shm_ptr->dy, 0);
    InterlockedExchange64(&g_shm_ptr->events, 0);

    const std::wstring adir = addon_dir();
    const std::wstring cands[2] = {
        adir + L"\\mgpu\\mgpu_rawmouse.exe",
        adir + L"\\mgpu_rawmouse.exe"
    };
    std::wstring exe_path;
    for (const auto &c : cands)
    {
        if (GetFileAttributesW(c.c_str()) != INVALID_FILE_ATTRIBUTES)
        {
            exe_path = c;
            break;
        }
    }
    if (exe_path.empty())
    {
        mgpu::diag::warn("[MGPU][WARP] mgpu_rawmouse.exe not found; using passive in-process GetRawInputData fallback.");
        return;
    }

    wchar_t cmd[MAX_PATH + 64] = {};
    _snwprintf_s(cmd, _TRUNCATE, L"\"%ls\" %lu", exe_path.c_str(), static_cast<unsigned long>(my_pid));
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (CreateProcessW(exe_path.c_str(), cmd, nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi))
    {
        CloseHandle(pi.hThread);
        g_helper_prc = pi.hProcess;
        char msg[260];
        std::snprintf(msg, sizeof msg,
                      "[MGPU][WARP] Spawned isolated 1000Hz RIDEV_INPUTSINK helper (PID=%lu, zero WM_INPUT hijack).",
                      static_cast<unsigned long>(pi.dwProcessId));
        mgpu::diag::info(msg);
    }
    else
    {
        char msg[220];
        std::snprintf(msg, sizeof msg,
                      "[MGPU][WARP] CreateProcessW failed for mgpu_rawmouse.exe (err=%lu); using fallback.",
                      static_cast<unsigned long>(GetLastError()));
        mgpu::diag::warn(msg);
    }
}
} // namespace

void init(ID3D12Device *gpu1_dev)
{
    if (g_inited.exchange(true)) return;

    const std::wstring dir = addon_dir();
    const std::wstring ini = dir + L"\\mgpu.ini";
    std::string val;

    if (read_ini_value(ini, "Gpu1FrameWarp", val) && std::atoi(val.c_str()) != 0)
        g_warp_on.store(true, std::memory_order_relaxed);
    if (read_ini_value(ini, "FrameWarpGain", val))
    {
        float v = static_cast<float>(std::atof(val.c_str()));
        if (v >= 0.0f && v <= 2.0f) g_warp_strength.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "FrameWarpSensX", val))
    {
        float v = static_cast<float>(std::atof(val.c_str()));
        if (v >= 0.02f && v <= 2.50f) g_warp_sens_x.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "FrameWarpSensY", val))
    {
        float v = static_cast<float>(std::atof(val.c_str()));
        if (v >= 0.02f && v <= 2.50f) g_warp_sens_y.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "FrameWarpTauMs", val))
    {
        float v = static_cast<float>(std::atof(val.c_str()));
        if (v >= 10.0f && v <= 140.0f) g_warp_tau_ms.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "FrameWarpSmoothMs", val))
    {
        float v = static_cast<float>(std::atof(val.c_str()));
        if (v >= 0.0f && v <= 20.0f) g_warp_smooth_ms.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "FrameWarpOverscanPct", val))
    {
        float v = static_cast<float>(std::atof(val.c_str()));
        if (v >= 0.0f && v <= 5.0f) g_warp_overscan_pct.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "FrameWarpInvertX", val))
        g_warp_invert_x.store(std::atoi(val.c_str()) != 0, std::memory_order_relaxed);
    if (read_ini_value(ini, "FrameWarpInvertY", val))
        g_warp_invert_y.store(std::atoi(val.c_str()) != 0, std::memory_order_relaxed);
    if (read_ini_value(ini, "FrameWarpMaxPx", val))
    {
        float v = static_cast<float>(std::atof(val.c_str()));
        if (v >= 16.0f && v <= 360.0f)
            g_warp_max_px.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "Gpu1Sharpness", val))
    {
        float v = static_cast<float>(std::atof(val.c_str()));
        if (v >= 0.0f && v <= 1.0f) g_rcas_sharp.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "Gpu1Clarity", val))
    {
        float v = static_cast<float>(std::atof(val.c_str()));
        if (v >= 0.0f && v <= 0.60f) g_clarity.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "Gpu1UpscaleFilter", val))
    {
        int v = std::atoi(val.c_str());
        if (v >= 0 && v <= 1) g_upscale_filter.store(v, std::memory_order_relaxed);
    }
    if (read_ini_value(ini, "MaxFps", val))
    {
        int v = std::atoi(val.c_str());
        if (v == 0 || (v >= 30 && v <= 360)) g_max_fps.store(v, std::memory_order_relaxed);
    }
    QueryPerformanceFrequency(&g_hud_qpc_freq);
    QueryPerformanceCounter(&g_hud_qpc_prev);
    g_vrr_last = g_hud_qpc_prev;
    g_hud_prev_ho = mgpu::fg::real_handoff_count();
    g_hud_prev_real0 = mgpu::calibrator::scene_captures() + mgpu::calibrator::contract_frame_counter();
    if (read_ini_value(ini, "TelemetryCsv", val) && std::atoi(val.c_str()) != 0)
        g_telem_on.store(true, std::memory_order_relaxed);
    if (read_ini_value(ini, "VramWarnMB", val))
    {
        int v = std::atoi(val.c_str());
        if (v >= 1024 && v <= 24576) g_vram_warn_mb = static_cast<unsigned>(v);
    }
    if (read_ini_value(ini, "VramCritMB", val))
    {
        int v = std::atoi(val.c_str());
        if (v >= 1024 && v <= 24576) g_vram_crit_mb = static_cast<unsigned>(v);
    }
    int fg_mode = 0;
    if (read_ini_value(ini, "FrameGen", val)) fg_mode = std::atoi(val.c_str());
    if (fg_mode > 0)
    {
        int fm = 2;
        if (read_ini_value(ini, "FGMulti", val)) fm = std::atoi(val.c_str());
        if (fm < 1) fm = 1;
        if (fm > 6) fm = 6;
        g_fg_mult = static_cast<unsigned>(fm);
    }
    else
    {
        g_fg_mult = 1u;
    }

    // Start passive WH_MOUSE_LL + WH_KEYBOARD_LL observer (warp deltas, ReShade wheel,
    // and unhooked Numpad/ESC/mouse input immune to ReShade block_input_next_frame)
    g_stop.store(false, std::memory_order_relaxed);
    g_hook_thread = std::thread(mouse_hook_thread_fn);
    start_rawmouse_helper();
    if (g_warp_on.load(std::memory_order_relaxed))
    {
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "[MGPU][WARP] Gpu1FrameWarp=1 active via 160Hz async SpaceWarp + lag-correlated GetRawInputData + 3.0%% overscan (strength=%.2f, maxPx=%.1f)",
                      g_warp_strength.load(std::memory_order_relaxed), g_warp_max_px.load(std::memory_order_relaxed));
        mgpu::diag::info(msg);
    }

    if (gpu1_dev != nullptr)
    {
        std::lock_guard<std::mutex> lk(g_telem_mu);
        LUID luid = gpu1_dev->GetAdapterLuid();
        IDXGIFactory4 *fac = nullptr;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&fac))) && fac)
        {
            IDXGIAdapter1 *ad1 = nullptr;
            if (SUCCEEDED(fac->EnumAdapterByLuid(luid, IID_PPV_ARGS(&ad1))) && ad1)
            {
                ad1->QueryInterface(IID_PPV_ARGS(&g_gpu1_adapter));
                ad1->Release();
            }
            fac->Release();
        }
        if (g_gpu1_adapter)
        {
            DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
            if (SUCCEEDED(g_gpu1_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi)))
            {
                g_last_vram_used_mb.store(static_cast<double>(vmi.CurrentUsage) / (1024.0 * 1024.0), std::memory_order_relaxed);
                g_last_vram_budget_mb.store(static_cast<double>(vmi.Budget) / (1024.0 * 1024.0), std::memory_order_relaxed);
            }
        }
        if (g_telem_on.load(std::memory_order_relaxed))
        {
            const std::wstring csv_path = dir + L"\\mgpu_telemetry.csv";
            if (_wfopen_s(&g_csv, csv_path.c_str(), L"wb") == 0 && g_csv)
            {
                std::fprintf(g_csv,
                             "frame,armed,gpu0_render_ms,bridge_dma_ms,gpu1_fg_work_ms,fg_mult,upscale_warp_ms,present_ms,e2e_m2p_ms,gpu1_vram_used_mb,gpu1_vram_budget_mb,vram_warn\n");
                std::fflush(g_csv);
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "[MGPU][TELEMETRY] TelemetryCsv=1 active -> mgpu_telemetry.csv (FGMulti=%u, VRAM warn>%uMB crit>%uMB)",
                              g_fg_mult, g_vram_warn_mb, g_vram_crit_mb);
                mgpu::diag::info(msg);
            }
        }
    }
}

void shutdown()
{
    if (!g_inited.exchange(false)) return;
    g_stop.store(true, std::memory_order_relaxed);
    DWORD tid = g_hook_tid.load(std::memory_order_acquire);
    if (tid != 0) PostThreadMessageW(tid, WM_QUIT, 0, 0);
    if (g_hook_thread.joinable()) g_hook_thread.join();
    stop_rawmouse_helper();

    std::lock_guard<std::mutex> lk(g_telem_mu);
    if (g_vrr_timer) { CloseHandle(g_vrr_timer); g_vrr_timer = nullptr; }
    if (g_csv) { std::fclose(g_csv); g_csv = nullptr; }
    if (g_gpu1_adapter) { g_gpu1_adapter->Release(); g_gpu1_adapter = nullptr; }
}

bool warp_enabled() { return g_warp_on.load(std::memory_order_relaxed); }

void set_warp_enabled(bool on)
{
    const bool prev = g_warp_on.exchange(on, std::memory_order_relaxed);
    if (on && !g_hook_thread.joinable())
    {
        g_stop.store(false, std::memory_order_relaxed);
        g_hook_thread = std::thread(mouse_hook_thread_fn);
    }
    if (on)
        start_rawmouse_helper();
    if (!on)
    {
        g_raw_dx.exchange(0, std::memory_order_relaxed);
        g_raw_dy.exchange(0, std::memory_order_relaxed);
        g_mouse_dx.exchange(0, std::memory_order_relaxed);
        g_mouse_dy.exchange(0, std::memory_order_relaxed);
        g_smooth_px = 0.0f;
        g_smooth_py = 0.0f;
        g_warp_last_qpc.QuadPart = 0;
        g_live_px_x.store(0.0f, std::memory_order_relaxed);
        g_live_px_y.store(0.0f, std::memory_order_relaxed);
    }
    if (prev != on)
    {
        char msg[180];
        std::snprintf(msg, sizeof msg, "[MGPU][HOTKEY] GTX 1060 FrameWarp -> %s (strength=%.2f, maxPx=%.0f).",
                      on ? "ON" : "OFF", g_warp_strength.load(std::memory_order_relaxed), g_warp_max_px.load(std::memory_order_relaxed));
        mgpu::diag::info(msg);
    }
}

bool toggle_warp()
{
    const bool nxt = !g_warp_on.load(std::memory_order_relaxed);
    set_warp_enabled(nxt);
    return nxt;
}

bool warp_auto_menu_pause() { return g_warp_auto_menu_pause.load(std::memory_order_relaxed); }
void set_warp_auto_menu_pause(bool on)
{
    g_warp_auto_menu_pause.store(on, std::memory_order_relaxed);
    if (!on)
    {
        g_static_scene_hits.store(0, std::memory_order_relaxed);
        g_scene_menu_paused.store(false, std::memory_order_relaxed);
    }
    mgpu::diag::info(on ? "[MGPU][UI] FrameWarp 2D software-menu auto-pause -> ON (strict 6-frame static guard)."
                        : "[MGPU][UI] FrameWarp 2D software-menu auto-pause -> OFF (always active during gameplay).");
}

float warp_strength() { return g_warp_strength.load(std::memory_order_relaxed); }
void  set_warp_strength(float v)
{
    if (v < 0.0f) v = 0.0f;
    if (v > 1.50f) v = 1.50f;
    g_warp_strength.store(v, std::memory_order_relaxed);
}

float warp_sens_x() { return g_warp_sens_x.load(std::memory_order_relaxed); }
void  set_warp_sens_x(float v)
{
    if (v < 0.02f) v = 0.02f;
    if (v > 2.50f) v = 2.50f;
    g_warp_sens_x.store(v, std::memory_order_relaxed);
}

float warp_sens_y() { return g_warp_sens_y.load(std::memory_order_relaxed); }
void  set_warp_sens_y(float v)
{
    if (v < 0.02f) v = 0.02f;
    if (v > 2.50f) v = 2.50f;
    g_warp_sens_y.store(v, std::memory_order_relaxed);
}

float warp_tau_ms() { return g_warp_tau_ms.load(std::memory_order_relaxed); }
void  set_warp_tau_ms(float v)
{
    if (v < 10.0f) v = 10.0f;
    if (v > 140.0f) v = 140.0f;
    g_warp_tau_ms.store(v, std::memory_order_relaxed);
}

float warp_smooth_ms() { return g_warp_smooth_ms.load(std::memory_order_relaxed); }
void  set_warp_smooth_ms(float v)
{
    if (v < 0.0f) v = 0.0f;
    if (v > 20.0f) v = 20.0f;
    g_warp_smooth_ms.store(v, std::memory_order_relaxed);
}

float warp_overscan_pct() { return g_warp_overscan_pct.load(std::memory_order_relaxed); }
void  set_warp_overscan_pct(float v)
{
    if (v < 0.0f) v = 0.0f;
    if (v > 5.0f) v = 5.0f;
    g_warp_overscan_pct.store(v, std::memory_order_relaxed);
}

bool  warp_invert_x() { return g_warp_invert_x.load(std::memory_order_relaxed); }
void  set_warp_invert_x(bool on) { g_warp_invert_x.store(on, std::memory_order_relaxed); }

bool  warp_invert_y() { return g_warp_invert_y.load(std::memory_order_relaxed); }
void  set_warp_invert_y(bool on) { g_warp_invert_y.store(on, std::memory_order_relaxed); }

float warp_max_px() { return g_warp_max_px.load(std::memory_order_relaxed); }
void  set_warp_max_px(float v)
{
    if (v < 16.0f) v = 16.0f;
    if (v > 360.0f) v = 360.0f;
    g_warp_max_px.store(v, std::memory_order_relaxed);
}

float rcas_sharpness() { return g_rcas_sharp.load(std::memory_order_relaxed); }
void  set_rcas_sharpness(float v)
{
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    const float prev = g_rcas_sharp.exchange(v, std::memory_order_relaxed);
    if (std::fabs(v - prev) >= 0.01f)
    {
        static ULONGLONG s_last_log = 0;
        const ULONGLONG now = GetTickCount64();
        if (now - s_last_log >= 250ull)
        {
            s_last_log = now;
            char m[120];
            std::snprintf(m, sizeof m, "[MGPU][UI] RCAS Sharpness -> %.2f", static_cast<double>(v));
            mgpu::diag::info(m);
        }
    }
}

float clarity() { return g_clarity.load(std::memory_order_relaxed); }
void  set_clarity(float v)
{
    if (v < 0.0f) v = 0.0f;
    if (v > 0.60f) v = 0.60f;
    const float prev = g_clarity.exchange(v, std::memory_order_relaxed);
    if (std::fabs(v - prev) >= 0.01f)
    {
        static ULONGLONG s_last_log = 0;
        const ULONGLONG now = GetTickCount64();
        if (now - s_last_log >= 250ull)
        {
            s_last_log = now;
            char m[120];
            std::snprintf(m, sizeof m, "[MGPU][UI] Detail Clarity -> %.2f", static_cast<double>(v));
            mgpu::diag::info(m);
        }
    }
}

int  upscale_filter() { return g_upscale_filter.load(std::memory_order_relaxed); }
void set_upscale_filter(int mode)
{
    if (mode < 0) mode = 0;
    if (mode > 1) mode = 1;
    const int prev = g_upscale_filter.exchange(mode, std::memory_order_relaxed);
    if (prev != mode)
        mgpu::diag::info(mode == 1 ? "[MGPU][UPSCALE] Stage 2 spatial filter -> Sharp Lanczos-3 (16-tap crisp)."
                                   : "[MGPU][UPSCALE] Stage 2 spatial filter -> AMD FSR 1.0 EASU (12-tap smooth).");
}

int  max_fps() { return g_max_fps.load(std::memory_order_relaxed); }
void set_max_fps(int fps)
{
    if (fps < 0) fps = 0;
    if (fps > 0 && fps < 30) fps = 30;
    if (fps > 360) fps = 360;
    g_max_fps.store(fps, std::memory_order_relaxed);
}

void pace_vrr_before_present()
{
    const int cap = g_max_fps.load(std::memory_order_relaxed);
    if (cap <= 0 || g_hud_qpc_freq.QuadPart <= 0) return;

    const double target_ticks = static_cast<double>(g_hud_qpc_freq.QuadPart) / static_cast<double>(cap);
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    const double elapsed = static_cast<double>(now.QuadPart - g_vrr_last.QuadPart);
    if (elapsed < target_ticks)
    {
        const double rem_ms = (target_ticks - elapsed) * 1000.0 / static_cast<double>(g_hud_qpc_freq.QuadPart);
        if (rem_ms > 0.6 && rem_ms < 50.0)
        {
            if (g_vrr_timer == nullptr)
            {
                g_vrr_timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
                if (g_vrr_timer == nullptr) g_vrr_timer = CreateWaitableTimerW(nullptr, TRUE, nullptr);
            }
            if (g_vrr_timer != nullptr)
            {
                LARGE_INTEGER due{};
                due.QuadPart = -static_cast<LONGLONG>((rem_ms - 0.35) * 10000.0);
                if (due.QuadPart < 0 && SetWaitableTimer(g_vrr_timer, &due, 0, nullptr, nullptr, FALSE))
                    WaitForSingleObject(g_vrr_timer, 50);
            }
        }
        // Short sub-ms spin finish for rock-solid VRR frametime precision
        for (;;)
        {
            QueryPerformanceCounter(&now);
            if (static_cast<double>(now.QuadPart - g_vrr_last.QuadPart) >= target_ticks) break;
            YieldProcessor();
        }
    }
    g_vrr_last = now;
}

bool  cursor_showing()      { return g_cursor_vis.load(std::memory_order_relaxed); }
bool  scene_menu_paused()   { return g_scene_menu_paused.load(std::memory_order_relaxed); }
bool  warp_active_now()
{
    const bool pause_cur = g_cursor_vis.load(std::memory_order_relaxed) &&
                           !mgpu::fg::in_3d_gameplay() &&
                           g_warp_auto_menu_pause.load(std::memory_order_relaxed);
    return g_warp_on.load(std::memory_order_relaxed) &&
           !pause_cur &&
           !g_scene_menu_paused.load(std::memory_order_relaxed) &&
           !mgpu::live_panel::menu_interactive();
}
float warp_active_overscan(){ return g_warp_overscan.load(std::memory_order_relaxed); }
float warp_est_lag_ms()     { return g_est_lag_ms.load(std::memory_order_relaxed); }
void  reset_frame_stamps()
{
    g_pres_prev_f.store(0ull, std::memory_order_relaxed);
    g_pres_curr_f.store(0ull, std::memory_order_relaxed);
    for (unsigned i = 0u; i < 256u; ++i)
        g_cap_ring[i].frame.store(0ull, std::memory_order_relaxed);
}

uint32_t consume_hotkey_mask()
{
    return g_hotkey_mask.exchange(0u, std::memory_order_acq_rel);
}

bool get_ll_mouse(int &out_scr_x, int &out_scr_y, unsigned &out_buttons, int &out_dx, int &out_dy)
{
    POINT pt{};
    const bool have_pt = (GetCursorPos(&pt) != FALSE);
    out_scr_x = have_pt ? static_cast<int>(pt.x) : g_ll_pt_x.load(std::memory_order_relaxed);
    out_scr_y = have_pt ? static_cast<int>(pt.y) : g_ll_pt_y.load(std::memory_order_relaxed);
    unsigned live_b = g_ll_buttons.load(std::memory_order_acquire) & 7u;
    if ((GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0) live_b |= 1u;
    if ((GetAsyncKeyState(VK_RBUTTON) & 0x8000) != 0) live_b |= 2u;
    if ((GetAsyncKeyState(VK_MBUTTON) & 0x8000) != 0) live_b |= 4u;
    const unsigned edge_b = g_ll_btn_pressed.exchange(0u, std::memory_order_acq_rel) & 7u;
    out_buttons = live_b | (edge_b << 4);
    const int ll_dx  = g_menu_dx.exchange(0, std::memory_order_relaxed);
    const int ll_dy  = g_menu_dy.exchange(0, std::memory_order_relaxed);
    const int raw_dx = g_menu_raw_dx.exchange(0, std::memory_order_relaxed);
    const int raw_dy = g_menu_raw_dy.exchange(0, std::memory_order_relaxed);
    out_dx = (raw_dx != 0 || raw_dy != 0) ? raw_dx : ll_dx;
    out_dy = (raw_dx != 0 || raw_dy != 0) ? raw_dy : ll_dy;
    return have_pt || g_ll_pt_valid.load(std::memory_order_relaxed);
}

bool telemetry_enabled() { return g_telem_on.load(std::memory_order_relaxed); }

void get_stats(stats_snapshot &out)
{
    std::lock_guard<std::mutex> lk(g_telem_mu);
    out = g_hud_stats;
    out.warp_cur_px_x      = g_live_px_x.load(std::memory_order_relaxed);
    out.warp_cur_px_y      = g_live_px_y.load(std::memory_order_relaxed);
    out.warp_peak_px       = g_live_peak_px.load(std::memory_order_relaxed);
    out.warp_px_per_cnt    = g_auto_px_disp.load(std::memory_order_relaxed);
    out.warp_lag_ms        = g_est_lag_ms.load(std::memory_order_relaxed);
    out.warp_auto_cal      = g_auto_cal_samples.load(std::memory_order_relaxed) >= 4u;
    out.warp_paused_menu   = (g_cursor_vis.load(std::memory_order_relaxed) && !mgpu::fg::in_3d_gameplay()) ||
                             g_scene_menu_paused.load(std::memory_order_relaxed) ||
                             mgpu::live_panel::menu_interactive();
    out.ingame_fg_conflict = mgpu::fg::ingame_fg_conflict();
    out.vram_used_mb       = g_last_vram_used_mb.load(std::memory_order_relaxed);
    out.vram_budget_mb     = g_last_vram_budget_mb.load(std::memory_order_relaxed);
}

void note_raw_mouse_delta(int64_t dx, int64_t dy)
{
    g_raw_dx.fetch_add(dx, std::memory_order_relaxed);
    g_raw_dy.fetch_add(dy, std::memory_order_relaxed);
    g_raw_check_dx.fetch_add(dx, std::memory_order_relaxed);
    g_raw_check_dy.fetch_add(dy, std::memory_order_relaxed);
    const int64_t cx = g_cum_raw_x.fetch_add(dx, std::memory_order_relaxed) + dx;
    const int64_t cy = g_cum_raw_y.fetch_add(dy, std::memory_order_relaxed) + dy;
    // v0.7.2: Feed 1000 Hz raw deltas into Num 0 menu virtual cursor so slider dragging never stalls when the game pins OS cursor!
    if (mgpu::live_panel::menu_interactive() && dx > -400 && dx < 400 && dy > -400 && dy < 400)
    {
        g_menu_raw_dx.fetch_add(static_cast<int>(dx), std::memory_order_relaxed);
        g_menu_raw_dy.fetch_add(static_cast<int>(dy), std::memory_order_relaxed);
    }
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    g_raw_last_qpc.store(now.QuadPart, std::memory_order_relaxed);
    record_mouse_hist(now.QuadPart, cx, cy);
    if (!g_raw_logged.exchange(true, std::memory_order_relaxed))
        mgpu::diag::info("[MGPU][WARP] Passive GetRawInputData/Buffer observer LIVE (true 1000Hz relative hardware mouse deltas, lag-correlated perspective reprojection, zero WM_INPUT hijack).");
}

void note_cursor_recenter(int x, int y)
{
    g_prev_x.store(static_cast<LONG>(x), std::memory_order_relaxed);
    g_prev_y.store(static_cast<LONG>(y), std::memory_order_relaxed);
    g_have_prev_pt.store(true, std::memory_order_relaxed);

    // v1.0.2: Track per-frame 3D mouse-look SetCursorPos recentering bursts.
    // A 2D pause/settings menu calls SetCursorPos at most once when opening;
    // 4+ recenter calls within 250 ms is unambiguous 3D camera mouse-look!
    const uint64_t now_ms = GetTickCount64();
    const uint64_t win_ms = g_recenter_win_ms.load(std::memory_order_relaxed);
    if (win_ms == 0ull || (now_ms - win_ms) > 250ull)
    {
        g_recenter_win_ms.store(now_ms, std::memory_order_relaxed);
        g_recenter_win_cnt.store(1u, std::memory_order_relaxed);
    }
    else
    {
        const uint32_t cnt = g_recenter_win_cnt.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (cnt >= 4u)
            g_recenter_active_until_ms.store(now_ms + 300ull, std::memory_order_relaxed);
    }
}

void stamp_frame_mouse(uint64_t frame_id)
{
    if (frame_id == 0ull) return;
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    const int64_t raw_qpc = g_raw_last_qpc.load(std::memory_order_relaxed);
    const bool use_raw = (raw_qpc != 0 && g_hud_qpc_freq.QuadPart > 0 &&
                          (now.QuadPart - raw_qpc) < g_hud_qpc_freq.QuadPart * 2ll);
    const int64_t cx = use_raw ? g_cum_raw_x.load(std::memory_order_relaxed) : g_cum_ll_x.load(std::memory_order_relaxed);
    const int64_t cy = use_raw ? g_cum_raw_y.load(std::memory_order_relaxed) : g_cum_ll_y.load(std::memory_order_relaxed);
    cap_stamp &st = g_cap_ring[frame_id & 255ull];
    st.cx.store(cx, std::memory_order_relaxed);
    st.cy.store(cy, std::memory_order_relaxed);
    st.qpc.store(now.QuadPart, std::memory_order_relaxed);
    st.frame.store(frame_id, std::memory_order_release);
    record_mouse_hist(now.QuadPart, cx, cy);
}

void set_present_frame_phase(uint64_t prev_frame_id, uint64_t curr_frame_id, float phase_t)
{
    if (phase_t < 0.0f) phase_t = 0.0f;
    if (phase_t > 1.75f) phase_t = 1.75f; // v0.9.3: supports Curr-first Predictive Extrapolation (t = 1.0..1.72) without double-warping!
    g_pres_prev_f.store(prev_frame_id, std::memory_order_relaxed);
    g_pres_curr_f.store(curr_frame_id, std::memory_order_relaxed);
    g_pres_phase_t.store(phase_t, std::memory_order_release);
}

void note_camera_flow(uint64_t /*prev_frame_id*/, uint64_t /*curr_frame_id*/,
                      float /*cam_dx_src_px*/, float /*cam_dy_src_px*/, float /*conf*/,
                      float /*src_w*/, float /*src_h*/)
{
    // v1.1.1: Disabled spurious 10-static-frame auto-pause & old auto-calibrator feedback loop.
    // Smooth FrameWarp uses pure zero-hijack GetRawInputData + leaky integrator (zero wobble, zero false pauses).
    g_scene_menu_paused.store(false, std::memory_order_relaxed);
    g_static_scene_hits.store(0, std::memory_order_relaxed);
}

float warp_auto_px_per_cnt() { return g_auto_px_disp.load(std::memory_order_relaxed); }
bool  warp_auto_calibrated() { return g_auto_cal_samples.load(std::memory_order_relaxed) >= 4u; }

void consume_warp_uv(float dst_w, float dst_h, float &out_du, float &out_dv)
{
    warp_pose_out wp{};
    consume_warp_pose(dst_w, dst_h, wp);
    out_du = wp.du;
    out_dv = wp.dv;
}

void consume_warp_pose(float dst_w, float dst_h, warp_pose_out &out)
{
    out = warp_pose_out{};

    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);

    // Poll GetCursorInfo at 33 Hz (~30 ms) + active RawInput 3D mouse-look recenter detection (Witcher 3 fix!)
    bool cvis = g_cursor_vis.load(std::memory_order_relaxed);
    const int64_t last_cp = g_cursor_poll_qpc.load(std::memory_order_relaxed);
    if (last_cp == 0 || g_hud_qpc_freq.QuadPart <= 0 ||
        (now.QuadPart - last_cp) * 33ll >= g_hud_qpc_freq.QuadPart)
    {
        g_cursor_poll_qpc.store(now.QuadPart, std::memory_order_relaxed);
        CURSORINFO ci{};
        ci.cbSize = sizeof(ci);
        const bool raw_os_cur = (GetCursorInfo(&ci) != FALSE) &&
                                ((ci.flags & CURSOR_SHOWING) != 0) &&
                                (ci.hCursor != nullptr);

        // Drain raw mouse movement seen since last 33 Hz cursor poll (from passive GetRawInputData observer)
        const int64_t cdx = g_raw_check_dx.exchange(0, std::memory_order_relaxed);
        const int64_t cdy = g_raw_check_dy.exchange(0, std::memory_order_relaxed);
        const uint64_t now_ms = GetTickCount64();
        if (!g_last_poll_cur_init)
        {
            g_last_poll_cur_pt = ci.ptScreenPos;
            g_last_poll_cur_init = true;
        }
        else
        {
            const int64_t rmag = std::abs(cdx) + std::abs(cdy);
            const LONG mx = std::abs(ci.ptScreenPos.x - g_last_poll_cur_pt.x);
            const LONG my = std::abs(ci.ptScreenPos.y - g_last_poll_cur_pt.y);
            // If raw hardware mouse moved >= 2 counts while OS cursor stayed pinned within <= 2 px,
            // game is doing active 3D mouse-look even if CURSOR_SHOWING stays set (Witcher 3 fix!).
            if (rmag >= 2 && mx <= 2 && my <= 2)
                g_recenter_active_until_ms.store(now_ms + 1500ull, std::memory_order_relaxed);
            g_last_poll_cur_pt = ci.ptScreenPos;
        }

        const bool mouselook_recenter = (now_ms < g_recenter_active_until_ms.load(std::memory_order_relaxed));
        cvis = raw_os_cur && !mouselook_recenter;
        g_cursor_vis.store(cvis, std::memory_order_relaxed);
    }

    // Compute frame dt (clamped to [0.5 ms, 50 ms])
    float dt = 0.008f;
    if (g_warp_last_qpc.QuadPart != 0 && g_hud_qpc_freq.QuadPart > 0)
    {
        dt = static_cast<float>(now.QuadPart - g_warp_last_qpc.QuadPart) /
             static_cast<float>(g_hud_qpc_freq.QuadPart);
        if (dt < 0.0005f) dt = 0.0005f;
        if (dt > 0.050f)  dt = 0.050f;
    }
    g_warp_last_qpc = now;

    // Drain isolated 1000 Hz RIDEV_INPUTSINK helper (preferred) OR passive GetRawInputData fallback
    int64_t hdx = 0, hdy = 0;
    bool using_helper = false;
    if (g_shm_ptr != nullptr && InterlockedCompareExchange(&g_shm_ptr->ready, 0, 0) != 0)
    {
        const int64_t hb = InterlockedCompareExchange64(&g_shm_ptr->heartbeat_qpc, 0, 0);
        if (hb != 0 && g_hud_qpc_freq.QuadPart > 0 &&
            (now.QuadPart - hb) < g_hud_qpc_freq.QuadPart * 2ll)
        {
            using_helper = true;
            hdx = InterlockedExchange64(&g_shm_ptr->dx, 0);
            hdy = InterlockedExchange64(&g_shm_ptr->dy, 0);
            if (!g_helper_live_logged.exchange(true, std::memory_order_relaxed))
                mgpu::diag::info("[MGPU][WARP] Isolated 1000Hz RIDEV_INPUTSINK stream ACTIVE (LSFG-identical async mouse, zero camera theft).");
        }
    }
    // Always drain in-process accumulators so switching sources never dumps stale bursts
    const int64_t rdx   = g_raw_dx.exchange(0, std::memory_order_relaxed);
    const int64_t rdy   = g_raw_dy.exchange(0, std::memory_order_relaxed);
    g_mouse_dx.exchange(0, std::memory_order_relaxed);
    g_mouse_dy.exchange(0, std::memory_order_relaxed);
    const int64_t eff_dx = using_helper ? hdx : rdx;
    const int64_t eff_dy = using_helper ? hdy : rdy;
    if (using_helper && (hdx != 0 || hdy != 0))
    {
        g_raw_check_dx.fetch_add(hdx, std::memory_order_relaxed);
        g_raw_check_dy.fetch_add(hdy, std::memory_order_relaxed);
    }

    const float sens_x    = g_warp_sens_x.load(std::memory_order_relaxed);
    const float sens_y    = g_warp_sens_y.load(std::memory_order_relaxed);
    const float gain      = g_warp_strength.load(std::memory_order_relaxed);
    const float tau_ms    = g_warp_tau_ms.load(std::memory_order_relaxed);
    const float smooth_ms = g_warp_smooth_ms.load(std::memory_order_relaxed);
    const float max_px    = g_warp_max_px.load(std::memory_order_relaxed);
    const float os_pct    = g_warp_overscan_pct.load(std::memory_order_relaxed);
    const bool  inv_x     = g_warp_invert_x.load(std::memory_order_relaxed);
    const bool  inv_y     = g_warp_invert_y.load(std::memory_order_relaxed);

    g_auto_px_disp.store(sens_x * gain, std::memory_order_relaxed);
    g_est_lag_ms.store(tau_ms, std::memory_order_relaxed);

    static float s_raw_off_x = 0.0f;
    static float s_raw_off_y = 0.0f;
    static float s_overscan_cur = 0.0f;

    const bool in_3d = mgpu::fg::in_3d_gameplay();
    const bool pause_cur = cvis && !in_3d && g_warp_auto_menu_pause.load(std::memory_order_relaxed);
    const bool want_active = g_warp_on.load(std::memory_order_relaxed) &&
                             dst_w > 1.0f && dst_h > 1.0f &&
                             !pause_cur &&
                             !g_scene_menu_paused.load(std::memory_order_relaxed) &&
                             !mgpu::live_panel::menu_interactive();

    // Smooth 60 ms activation ramp
    const float blend_step = dt / 0.060f;
    if (want_active) g_active_blend = std::min(1.0f, g_active_blend + blend_step);
    else             g_active_blend = std::max(0.0f, g_active_blend - blend_step);

    // Smooth overscan zoom (0% when OFF/paused)
    const float target_os = want_active ? (os_pct * 0.01f) : 0.0f;
    s_overscan_cur += (target_os - s_overscan_cur) * (1.0f - std::exp(-dt / 0.060f));
    if (s_overscan_cur < 0.0001f) s_overscan_cur = 0.0f;
    g_warp_overscan.store(s_overscan_cur, std::memory_order_relaxed);

    // v1.1.4: Wobble-free LSFG-grade leaky-integrator predictive offset fed by isolated 1000 Hz helper
    static float s_pose_u = 0.0f;
    static float s_pose_v = 0.0f;
    if (want_active)
    {
        const int64_t dx = eff_dx;
        const int64_t dy = eff_dy;
        const float tau_s = std::clamp(tau_ms, 5.0f, 250.0f) * 0.001f;
        const float decay = std::exp(-dt / tau_s);
        const float sx = (inv_x ? -1.0f : 1.0f) * sens_x * gain;
        const float sy = (inv_y ? -1.0f : 1.0f) * sens_y * gain;
        s_raw_off_x = s_raw_off_x * decay + static_cast<float>(dx) * sx;
        s_raw_off_y = s_raw_off_y * decay + static_cast<float>(dy) * sy;
        if (dst_w > 1.0f && dst_h > 1.0f)
        {
            s_pose_u += (static_cast<float>(dx) * sx) / dst_w;
            s_pose_v += (static_cast<float>(dy) * sy) / dst_h;
            if (std::hypot(s_pose_u, s_pose_v) > 50.0f)
            {
                s_pose_u = 0.0f;
                s_pose_v = 0.0f;
            }
        }
    }
    else
    {
        const float rel_decay = std::exp(-dt / 0.035f);
        s_raw_off_x *= rel_decay;
        s_raw_off_y *= rel_decay;
        s_pose_u = 0.0f;
        s_pose_v = 0.0f;
    }

    // Smooth radial tanh soft-clamp (zero hard clipping wall)
    float clamped_x = 0.0f;
    float clamped_y = 0.0f;
    const float mag = std::hypot(s_raw_off_x, s_raw_off_y);
    if (mag > 1e-4f)
    {
        const float lim = std::clamp(max_px, 8.0f, 360.0f);
        const float soft_mag = lim * std::tanh(mag / lim);
        const float scale = soft_mag / mag;
        clamped_x = s_raw_off_x * scale;
        clamped_y = s_raw_off_y * scale;
    }

    // Optional micro-jitter smoothing
    if (smooth_ms <= 0.1f)
    {
        g_smooth_px = clamped_x;
        g_smooth_py = clamped_y;
    }
    else
    {
        const float alpha = 1.0f - std::exp(-dt / (smooth_ms * 0.001f));
        g_smooth_px += (clamped_x - g_smooth_px) * alpha;
        g_smooth_py += (clamped_y - g_smooth_py) * alpha;
    }

    const float px = g_smooth_px * g_active_blend;
    const float py = g_smooth_py * g_active_blend;
    g_live_px_x.store(px, std::memory_order_relaxed);
    g_live_px_y.store(py, std::memory_order_relaxed);
    const float out_mag = std::hypot(px, py);
    const float pk = g_live_peak_px.load(std::memory_order_relaxed);
    g_live_peak_px.store((out_mag > pk) ? out_mag : (pk * 0.985f), std::memory_order_relaxed);

    if (dst_w > 1.0f && dst_h > 1.0f)
    {
        out.du = px / dst_w;
        out.dv = py / dst_h;
    }
    out.pose_u = s_pose_u;
    out.pose_v = s_pose_v;
    out.frame_id = g_pres_curr_f.load(std::memory_order_relaxed);
    out.phase_t = g_pres_phase_t.load(std::memory_order_acquire);
    out.pose_valid = want_active;
}

void note_latsplit(double render780m_ms, double usb4_copy_ms, double gtx1060_work_ms)
{
    std::lock_guard<std::mutex> lk(g_telem_mu);
    g_hud_sum_780m += render780m_ms;
    g_hud_sum_usb4 += usb4_copy_ms;
    g_hud_sum_g1fg += gtx1060_work_ms;
    ++g_hud_ls_n;
    if (g_telem_on.load(std::memory_order_relaxed))
    {
        g_sum_780m_ms += render780m_ms;
        g_sum_usb4_ms += usb4_copy_ms;
        g_sum_g1fg_ms += gtx1060_work_ms;
        ++g_sum_ls_n;
    }
}

void record_frame(double upscale_warp_ms, double present_ms, bool armed, unsigned presented_frames)
{
    std::lock_guard<std::mutex> lk(g_telem_mu);
    const unsigned pf = (presented_frames >= 1u) ? presented_frames : 1u;
    g_frame_count += pf;

    // 1. Update live 4Hz (~250ms) HUD stats regardless of TelemetryCsv setting
    // v1.3.0: g_hud_frames accumulates real presented frames (2 per Present when XeSS-FG 3.0 is active),
    // while g_hud_pres_calls averages per-Present() submit times accurately.
    g_hud_frames += pf;
    ++g_hud_pres_calls;
    g_hud_sum_uw   += upscale_warp_ms;
    g_hud_sum_pres += present_ms;
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    if (g_hud_qpc_freq.QuadPart > 0)
    {
        const double dt_s = static_cast<double>(now.QuadPart - g_hud_qpc_prev.QuadPart) / static_cast<double>(g_hud_qpc_freq.QuadPart);
        if (dt_s >= 0.25 && g_hud_frames > 0u)
        {
            const double out_fps = static_cast<double>(g_hud_frames) / dt_s;
            const unsigned long long cur_ho = mgpu::fg::real_handoff_count();
            const unsigned long long d_ho = (cur_ho >= g_hud_prev_ho) ? (cur_ho - g_hud_prev_ho) : 0ull;
            g_hud_prev_ho = cur_ho;
            // Tier 2: GPU 0 -> GPU 1 handoffs/s (iGPU output after any iGPU FG)
            const double raw_ho_fps = (d_ho > 0ull) ? (static_cast<double>(d_ho) / dt_s) : out_fps;
            const double ema_a = std::clamp(dt_s / 0.70, 0.25, 1.0);
            if (g_hud_ho_ema < 0.1 || d_ho == 0ull) g_hud_ho_ema = raw_ho_fps;
            else g_hud_ho_ema += (raw_ho_fps - g_hud_ho_ema) * ema_a;
            const double real_base_fps = (d_ho > 0ull) ? g_hud_ho_ema : out_fps;

            // Tier 1: Real 3D frames rendered on iGPU BEFORE any iGPU FG (NoExcuse/FSR-FG/DLSS-G)
            const unsigned long long cur_real0 = mgpu::calibrator::scene_captures() + mgpu::calibrator::contract_frame_counter();
            const unsigned long long d_real0 = (cur_real0 >= g_hud_prev_real0) ? (cur_real0 - g_hud_prev_real0) : 0ull;
            g_hud_prev_real0 = cur_real0;
            if (d_real0 > 0ull)
            {
                const double raw_r0_fps = static_cast<double>(d_real0) / dt_s;
                if (g_hud_real0_ema < 0.1) g_hud_real0_ema = raw_r0_fps;
                else g_hud_real0_ema += (raw_r0_fps - g_hud_real0_ema) * ema_a;
                g_hud_real0_idle = 0u;
            }
            else if (g_hud_real0_idle < 40u)
            {
                ++g_hud_real0_idle;
            }
            const bool has_r0_hook = (cur_real0 > 0ull) && (g_hud_real0_ema > 0.5) && (g_hud_real0_idle < 12u);
            const double igpu_base = has_r0_hook ? g_hud_real0_ema : real_base_fps;
            const double igpu_mult = (has_r0_hook && igpu_base > 0.5) ? std::max(1.0, real_base_fps / igpu_base) : 1.0;
            const bool   igpu_fg_on = has_r0_hook && (igpu_mult >= 1.18);
            const double gpu1_mult  = (real_base_fps > 0.5) ? (out_fps / real_base_fps) : 1.0;
            const double tot_mult   = (igpu_base > 0.5) ? (out_fps / igpu_base) : gpu1_mult;

            g_hud_stats.output_fps         = out_fps;
            g_hud_stats.output_ft_ms       = (out_fps > 0.1) ? (1000.0 / out_fps) : 0.0;
            g_hud_stats.base_fps           = real_base_fps;
            g_hud_stats.actual_fg_mult     = gpu1_mult;
            g_hud_stats.igpu_base_fps      = igpu_base;
            g_hud_stats.igpu_fg_mult       = igpu_mult;
            g_hud_stats.total_fg_mult      = tot_mult;
            g_hud_stats.igpu_fg_active     = igpu_fg_on;
            g_hud_stats.has_igpu_base_hook = has_r0_hook;
            const double pc_div = (g_hud_pres_calls > 0u) ? static_cast<double>(g_hud_pres_calls) : static_cast<double>(g_hud_frames);
            g_hud_stats.upscale_warp_ms = g_hud_sum_uw / pc_div;
            g_hud_stats.present_ms      = g_hud_sum_pres / pc_div;
            if (g_hud_ls_n > 0u)
            {
                double r780 = g_hud_sum_780m / static_cast<double>(g_hud_ls_n);
                double u4   = g_hud_sum_usb4 / static_cast<double>(g_hud_ls_n);
                double g1fg = g_hud_sum_g1fg / static_cast<double>(g_hud_ls_n);
                if (r780 < 0.0) r780 = 0.0;
                if (u4   < 0.0) u4   = 0.0;
                if (g1fg < 0.0) g1fg = 0.0;
                g_hud_stats.render780m_ms = r780;
                g_hud_stats.usb4_copy_ms  = u4;
                g_hud_stats.gtx1060_fg_ms = g1fg;
                if (!g_lag_locked.load(std::memory_order_relaxed) && r780 > 10.0)
                {
                    float prior_lag = static_cast<float>(r780 * 0.78);
                    if (prior_lag < 25.0f) prior_lag = 25.0f;
                    if (prior_lag > 150.0f) prior_lag = 150.0f;
                    g_est_lag_ms.store(prior_lag, std::memory_order_relaxed);
                }
                g_hud_sum_780m = g_hud_sum_usb4 = g_hud_sum_g1fg = 0.0;
                g_hud_ls_n = 0;
            }
            g_hud_stats.total_e2e_ms = g_hud_stats.render780m_ms + g_hud_stats.usb4_copy_ms +
                                       g_hud_stats.gtx1060_fg_ms + g_hud_stats.upscale_warp_ms + g_hud_stats.present_ms;
            const bool warp_active_now = g_warp_on.load(std::memory_order_relaxed) &&
                                         !(g_cursor_vis.load(std::memory_order_relaxed) && !mgpu::fg::in_3d_gameplay()) &&
                                         !g_scene_menu_paused.load(std::memory_order_relaxed) &&
                                         !mgpu::live_panel::menu_interactive();
            g_hud_stats.warp_saved_ms = warp_active_now
                ? (g_hud_stats.render780m_ms + g_hud_stats.usb4_copy_ms + g_hud_stats.gtx1060_fg_ms)
                : 0.0;
            g_hud_frames = 0;
            g_hud_pres_calls = 0;
            g_hud_sum_uw = g_hud_sum_pres = 0.0;
            g_hud_qpc_prev = now;
        }
    }

    if (!g_telem_on.load(std::memory_order_relaxed)) return;
    g_sum_uw_ms   += upscale_warp_ms;
    g_sum_pres_ms += present_ms;
    ++g_sum_n;
    if (g_sum_n < 60u) return;

    const double avg_uw   = g_sum_uw_ms / static_cast<double>(g_sum_n);
    const double avg_pres = g_sum_pres_ms / static_cast<double>(g_sum_n);
    const double avg_780m = (g_sum_ls_n > 0u) ? (g_sum_780m_ms / static_cast<double>(g_sum_ls_n)) : (armed ? g_hud_stats.render780m_ms : 0.0);
    const double avg_usb4 = (g_sum_ls_n > 0u) ? (g_sum_usb4_ms / static_cast<double>(g_sum_ls_n)) : (armed ? g_hud_stats.usb4_copy_ms : 0.0);
    const double avg_g1fg = (g_sum_ls_n > 0u) ? (g_sum_g1fg_ms / static_cast<double>(g_sum_ls_n)) : (armed ? g_hud_stats.gtx1060_fg_ms : 0.0);
    const double avg_e2e  = avg_780m + avg_usb4 + avg_g1fg + avg_uw + avg_pres;

    g_sum_uw_ms = g_sum_pres_ms = 0.0;
    g_sum_780m_ms = g_sum_usb4_ms = g_sum_g1fg_ms = 0.0;
    g_sum_n = 0;
    g_sum_ls_n = 0;

    double vram_used_mb   = 0.0;
    double vram_budget_mb = 0.0;
    unsigned warn_level   = 0u;
    if (g_gpu1_adapter)
    {
        DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
        if (SUCCEEDED(g_gpu1_adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi)))
        {
            vram_used_mb   = static_cast<double>(vmi.CurrentUsage) / (1024.0 * 1024.0);
            vram_budget_mb = static_cast<double>(vmi.Budget)       / (1024.0 * 1024.0);
            g_last_vram_used_mb.store(vram_used_mb, std::memory_order_relaxed);
            g_last_vram_budget_mb.store(vram_budget_mb, std::memory_order_relaxed);
            if (vram_used_mb > static_cast<double>(g_vram_crit_mb))      warn_level = 2u;
            else if (vram_used_mb > static_cast<double>(g_vram_warn_mb)) warn_level = 1u;
        }
    }

    const unsigned active_fg_mult = mgpu::fg::live_igpu_mode() ? 1u : (mgpu::fg::on() ? mgpu::fg::live_mult() : g_fg_mult);
    if (g_csv)
    {
        std::fprintf(g_csv, "%llu,%u,%.3f,%.3f,%.3f,%u,%.3f,%.3f,%.3f,%.1f,%.1f,%u\n",
                     static_cast<unsigned long long>(g_frame_count),
                     armed ? 1u : 0u,
                     avg_780m, avg_usb4, avg_g1fg, active_fg_mult, avg_uw, avg_pres, avg_e2e,
                     vram_used_mb, vram_budget_mb, warn_level);
        std::fflush(g_csv);
    }

    if (warn_level > 0u && (g_frame_count - g_last_warn_f) >= 300u)
    {
        g_last_warn_f = g_frame_count;
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "[MGPU][VRAM-%s] GTX 1060 local VRAM %.1f MB (budget %.1f MB, ceiling %u MB) - consider lowering FGMulti or base res!",
                      (warn_level == 2u) ? "CRIT" : "WARN",
                      vram_used_mb, vram_budget_mb, g_vram_crit_mb);
        mgpu::diag::warn(msg);
    }
}

double last_vram_used_mb()   { return g_last_vram_used_mb.load(std::memory_order_relaxed); }
double last_vram_budget_mb() { return g_last_vram_budget_mb.load(std::memory_order_relaxed); }
} // namespace mgpu::twarp

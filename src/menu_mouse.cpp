#include "menu_mouse.hpp"
#include "diag.hpp"
#include "live_panel.hpp"
#include "telemetry_warp.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>

#if defined(MGPU_ALT_HOOKS)
#include "safetyhook.hpp"
#endif

namespace mgpu::menu_mouse
{
namespace
{
std::atomic<bool>  g_active{false};
std::atomic<bool>  g_rects_valid{false};
std::atomic<DWORD> g_bridge_tid{0};
std::atomic<HWND>  g_game_hwnd{nullptr};

// Packed rectangles (updated on bridge thread, read on game thread under atomic seq-lock)
std::atomic<uint32_t> g_seq{0};
RECT g_bridge_scr{};
RECT g_game_scr{};

#if defined(MGPU_ALT_HOOKS)
safetyhook::InlineHook g_hook_gcp{};
safetyhook::InlineHook g_hook_scp{};
safetyhook::InlineHook g_hook_grid{};
safetyhook::InlineHook g_hook_grib{};
std::atomic<bool>      g_installed{false};
LARGE_INTEGER          g_qpc_freq{};

bool read_rects_seqlock(RECT &br, RECT &gr)
{
    for (int tries = 0; tries < 4; ++tries)
    {
        const uint32_t s1 = g_seq.load(std::memory_order_acquire);
        if (s1 & 1u) continue;
        br = g_bridge_scr;
        gr = g_game_scr;
        if (g_seq.load(std::memory_order_acquire) == s1) return true;
    }
    return false;
}

BOOL WINAPI hooked_get_cursor_pos(LPPOINT lpPoint)
{
    const BOOL ok = g_hook_gcp.stdcall<BOOL>(lpPoint);
    if (!ok || lpPoint == nullptr) return ok;
    if (!g_active.load(std::memory_order_acquire)) return ok;
    if (GetCurrentThreadId() == g_bridge_tid.load(std::memory_order_relaxed)) return ok;

    RECT br{}, gr{};
    if (!read_rects_seqlock(br, gr)) return ok;

    const int bw = br.right - br.left;
    const int bh = br.bottom - br.top;
    const int gw = gr.right - gr.left;
    const int gh = gr.bottom - gr.top;
    if (bw <= 0 || bh <= 0 || gw <= 0 || gh <= 0) return ok;
    if (bw == gw && bh == gh && br.left == gr.left && br.top == gr.top) return ok;

    float u = static_cast<float>(lpPoint->x - br.left) / static_cast<float>(bw);
    float v = static_cast<float>(lpPoint->y - br.top)  / static_cast<float>(bh);
    if (u < 0.0f) u = 0.0f; else if (u > 1.0f) u = 1.0f;
    if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;

    lpPoint->x = gr.left + static_cast<LONG>(std::lroundf(u * static_cast<float>(gw - 1)));
    lpPoint->y = gr.top  + static_cast<LONG>(std::lroundf(v * static_cast<float>(gh - 1)));
    return ok;
}

// Reverse remap for SetCursorPos: when the game opens a menu or TAB radial wheel (CURSOR_SHOWING)
// and centers the cursor in its 1080p client rect (e.g. 960,540), map it to the exact 1440p
// bridge center (1280,720) so the radial wheel opens dead-center instead of pre-selecting top-left!
// In 3D gameplay (cursor hidden), SetCursorPos passes through untouched for native raw camera input.
BOOL WINAPI hooked_set_cursor_pos(int X, int Y)
{
    // v0.7.4: While our Num 0 menu is open, stop the game from pinning the Windows cursor back
    // to center so native 1:1 bridge_wndproc mouse movement & slider dragging work smoothly everywhere!
    if (mgpu::live_panel::menu_interactive() &&
        GetCurrentThreadId() != g_bridge_tid.load(std::memory_order_relaxed))
        return TRUE;

    if (g_rects_valid.load(std::memory_order_acquire) &&
        GetCurrentThreadId() != g_bridge_tid.load(std::memory_order_relaxed) &&
        !mgpu::live_panel::menu_interactive() &&
        mgpu::twarp::cursor_showing())
    {
        RECT br{}, gr{};
        if (read_rects_seqlock(br, gr))
        {
            const int bw = br.right - br.left;
            const int bh = br.bottom - br.top;
            const int gw = gr.right - gr.left;
            const int gh = gr.bottom - gr.top;
            if (bw > 0 && bh > 0 && gw > 0 && gh > 0 &&
                !(bw == gw && bh == gh && br.left == gr.left && br.top == gr.top) &&
                X >= gr.left && X <= gr.right && Y >= gr.top && Y <= gr.bottom)
            {
                float u = static_cast<float>(X - gr.left) / static_cast<float>(gw);
                float v = static_cast<float>(Y - gr.top)  / static_cast<float>(gh);
                if (u < 0.0f) u = 0.0f; else if (u > 1.0f) u = 1.0f;
                if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;
                X = br.left + static_cast<int>(std::lroundf(u * static_cast<float>(bw - 1)));
                Y = br.top  + static_cast<int>(std::lroundf(v * static_cast<float>(bh - 1)));
                // v0.7.6: Anti-buzz quantization deadzone (1440p -> 1080p -> 1440p rounding drift is +-1..2 px).
                // When a game polls GetCursorPos() and echoes it back via SetCursorPos(), skipping redundant
                // +-2 px micro-repositions eliminates cursor buzzing/vibration while keeping menu centering intact.
                POINT cur{};
                if (g_hook_gcp.stdcall<BOOL>(&cur) != FALSE &&
                    std::abs(X - cur.x) <= 2 && std::abs(Y - cur.y) <= 2)
                {
                    return TRUE;
                }
            }
        }
    }
    const BOOL ok = g_hook_scp.stdcall<BOOL>(X, Y);
    if (ok) mgpu::twarp::note_cursor_recenter(X, Y);
    return ok;
}

// Passive zero-hijack observer on user32!GetRawInputData: taps exact hardware relative mouse deltas
// that the game ITSELF reads (immune to ClipCursor / SetCursorPos recentering in FPS games!).
UINT WINAPI hooked_get_raw_input_data(HRAWINPUT hRawInput, UINT uiCommand, LPVOID pData, PUINT pcbSize, UINT cbSizeHeader)
{
    const UINT ret = g_hook_grid.stdcall<UINT>(hRawInput, uiCommand, pData, pcbSize, cbSizeHeader);
    if (uiCommand == RID_INPUT && pData != nullptr && ret != static_cast<UINT>(-1) && ret >= sizeof(RAWINPUTHEADER))
    {
        const RAWINPUT *ri = reinterpret_cast<const RAWINPUT *>(pData);
        if (ri->header.dwType == RIM_TYPEMOUSE && (ri->data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0)
        {
            const LONG dx = ri->data.mouse.lLastX;
            const LONG dy = ri->data.mouse.lLastY;
            if ((dx != 0 || dy != 0) && dx > -1600 && dx < 1600 && dy > -1600 && dy < 1600)
            {
                // Deduplicate ONLY if another overlay & the game read the exact same HRAWINPUT back-to-back.
                // Zero QueryPerformanceCounter syscall on 99.9% of distinct hardware packets!
                static thread_local HRAWINPUT t_last_h = nullptr;
                static thread_local LONG      t_last_dx = 0;
                static thread_local LONG      t_last_dy = 0;
                static thread_local LONGLONG  t_last_qpc = 0;
                bool is_dup = false;
                if (hRawInput == t_last_h && dx == t_last_dx && dy == t_last_dy)
                {
                    LARGE_INTEGER now{};
                    QueryPerformanceCounter(&now);
                    const LONGLONG dup_win = (g_qpc_freq.QuadPart > 0) ? (g_qpc_freq.QuadPart / 5000ll) : 2000ll;
                    is_dup = ((now.QuadPart - t_last_qpc) < dup_win);
                    if (!is_dup) t_last_qpc = now.QuadPart;
                }
                else
                {
                    t_last_h = hRawInput; t_last_dx = dx; t_last_dy = dy;
                    LARGE_INTEGER now{};
                    QueryPerformanceCounter(&now);
                    t_last_qpc = now.QuadPart;
                }
                if (!is_dup)
                    mgpu::twarp::note_raw_mouse_delta(dx, dy);
            }
        }
    }
    return ret;
}

// Passive zero-hijack observer on user32!GetRawInputBuffer (for engines using buffered WM_INPUT reads).
UINT WINAPI hooked_get_raw_input_buffer(PRAWINPUT pData, PUINT pcbSize, UINT cbSizeHeader)
{
    const UINT count = g_hook_grib.stdcall<UINT>(pData, pcbSize, cbSizeHeader);
    if (pData != nullptr && count != 0u && count != static_cast<UINT>(-1))
    {
        PRAWINPUT cur = pData;
        for (UINT i = 0; i < count && i < 64u; ++i)
        {
            if (cur->header.dwSize < sizeof(RAWINPUTHEADER)) break;
            if (cur->header.dwType == RIM_TYPEMOUSE && (cur->data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0)
            {
                const LONG dx = cur->data.mouse.lLastX;
                const LONG dy = cur->data.mouse.lLastY;
                if ((dx != 0 || dy != 0) && dx > -1600 && dx < 1600 && dy > -1600 && dy < 1600)
                    mgpu::twarp::note_raw_mouse_delta(dx, dy);
            }
            const uintptr_t next_addr = (reinterpret_cast<uintptr_t>(cur) + cur->header.dwSize + 7u) & ~static_cast<uintptr_t>(7u);
            cur = reinterpret_cast<PRAWINPUT>(next_addr);
        }
    }
    return count;
}
#endif
} // namespace

void install(DWORD bridge_tid)
{
    g_bridge_tid.store(bridge_tid, std::memory_order_relaxed);
#if defined(MGPU_ALT_HOOKS)
    if (g_installed.exchange(true)) return;
    QueryPerformanceFrequency(&g_qpc_freq);
    HMODULE u32 = GetModuleHandleW(L"user32.dll");
    void *fn_gcp  = u32 ? reinterpret_cast<void *>(GetProcAddress(u32, "GetCursorPos"))      : nullptr;
    void *fn_scp  = u32 ? reinterpret_cast<void *>(GetProcAddress(u32, "SetCursorPos"))      : nullptr;
    void *fn_grid = u32 ? reinterpret_cast<void *>(GetProcAddress(u32, "GetRawInputData"))   : nullptr;
    void *fn_grib = u32 ? reinterpret_cast<void *>(GetProcAddress(u32, "GetRawInputBuffer")) : nullptr;
    bool ok_gcp = false, ok_scp = false, ok_grid = false, ok_grib = false;
    if (fn_gcp)
    {
        auto h = safetyhook::InlineHook::create(fn_gcp, reinterpret_cast<void *>(&hooked_get_cursor_pos));
        if (h) { g_hook_gcp = std::move(*h); ok_gcp = true; }
    }
    if (fn_scp)
    {
        auto h = safetyhook::InlineHook::create(fn_scp, reinterpret_cast<void *>(&hooked_set_cursor_pos));
        if (h) { g_hook_scp = std::move(*h); ok_scp = true; }
    }
    if (fn_grid)
    {
        auto h = safetyhook::InlineHook::create(fn_grid, reinterpret_cast<void *>(&hooked_get_raw_input_data));
        if (h) { g_hook_grid = std::move(*h); ok_grid = true; }
    }
    if (fn_grib)
    {
        auto h = safetyhook::InlineHook::create(fn_grib, reinterpret_cast<void *>(&hooked_get_raw_input_buffer));
        if (h) { g_hook_grib = std::move(*h); ok_grib = true; }
    }
    if (ok_gcp)
    {
        char msg[280];
        std::snprintf(msg, sizeof msg,
                      "[MGPU][MOUSE] Cursor remap & passive Raw Input observer installed (GetCursorPos=OK, SetCursorPos=%s, GetRawInputData=%s, GetRawInputBuffer=%s).",
                      ok_scp ? "OK" : "OFF", ok_grid ? "OK" : "OFF", ok_grib ? "OK" : "OFF");
        mgpu::diag::info(msg);
        return;
    }
    mgpu::diag::warn("[MGPU][MOUSE] could not hook user32!GetCursorPos; menu clicks will rely on bridge_wndproc forwarding.");
#endif
}

void shutdown()
{
    g_active.store(false, std::memory_order_release);
    g_rects_valid.store(false, std::memory_order_release);
    g_game_hwnd.store(nullptr, std::memory_order_relaxed);
#if defined(MGPU_ALT_HOOKS)
    if (g_installed.exchange(false))
    {
        g_hook_gcp.reset();
        g_hook_scp.reset();
        g_hook_grid.reset();
        g_hook_grib.reset();
    }
#endif
}

void update_rects(HWND bridge_hwnd, HWND game_hwnd)
{
    if (bridge_hwnd == nullptr || game_hwnd == nullptr ||
        !IsWindow(bridge_hwnd) || !IsWindow(game_hwnd))
    {
        g_rects_valid.store(false, std::memory_order_release);
        return;
    }

    RECT bc{}, gc{};
    if (!GetClientRect(bridge_hwnd, &bc) || !GetClientRect(game_hwnd, &gc))
    {
        g_rects_valid.store(false, std::memory_order_release);
        return;
    }
    const int bw = bc.right - bc.left, bh = bc.bottom - bc.top;
    const int gw = gc.right - gc.left, gh = gc.bottom - gc.top;
    if (bw <= 0 || bh <= 0 || gw <= 0 || gh <= 0)
    {
        g_rects_valid.store(false, std::memory_order_release);
        return;
    }

    POINT btl{bc.left, bc.top}, gtl{gc.left, gc.top};
    if (!ClientToScreen(bridge_hwnd, &btl) || !ClientToScreen(game_hwnd, &gtl))
    {
        g_rects_valid.store(false, std::memory_order_release);
        return;
    }
    RECT bscr{btl.x, btl.y, btl.x + bw, btl.y + bh};
    RECT gscr{gtl.x, gtl.y, gtl.x + gw, gtl.y + gh};

    if (bw == gw && bh == gh && bscr.left == gscr.left && bscr.top == gscr.top)
    {
        g_rects_valid.store(false, std::memory_order_release);
        return;
    }

    const uint32_t s = g_seq.load(std::memory_order_relaxed);
    g_seq.store(s + 1u, std::memory_order_release);
    g_bridge_scr = bscr;
    g_game_scr   = gscr;
    g_seq.store(s + 2u, std::memory_order_release);
    g_game_hwnd.store(game_hwnd, std::memory_order_relaxed);
    g_rects_valid.store(true, std::memory_order_release);
}

void update(bool enable, HWND bridge_hwnd, HWND game_hwnd)
{
    if (!enable)
    {
        g_active.store(false, std::memory_order_release);
        return;
    }
    update_rects(bridge_hwnd, game_hwnd);
    g_active.store(g_rects_valid.load(std::memory_order_acquire), std::memory_order_release);
}

bool active()
{
    return g_active.load(std::memory_order_acquire);
}

bool map_bridge_to_game_client(int bx, int by, int &gx, int &gy, HWND &out_game_hwnd)
{
    if (!g_active.load(std::memory_order_acquire)) return false;
    HWND gh = g_game_hwnd.load(std::memory_order_relaxed);
    if (gh == nullptr || !IsWindow(gh)) return false;

    const int bw = g_bridge_scr.right - g_bridge_scr.left;
    const int bh = g_bridge_scr.bottom - g_bridge_scr.top;
    const int gw = g_game_scr.right - g_game_scr.left;
    const int gh_px = g_game_scr.bottom - g_game_scr.top;
    if (bw <= 0 || bh <= 0 || gw <= 0 || gh_px <= 0) return false;

    float u = static_cast<float>(bx) / static_cast<float>(bw);
    float v = static_cast<float>(by) / static_cast<float>(bh);
    if (u < 0.0f) u = 0.0f; else if (u > 1.0f) u = 1.0f;
    if (v < 0.0f) v = 0.0f; else if (v > 1.0f) v = 1.0f;

    gx = static_cast<int>(std::lroundf(u * static_cast<float>(gw - 1)));
    gy = static_cast<int>(std::lroundf(v * static_cast<float>(gh_px - 1)));
    out_game_hwnd = gh;
    return true;
}
} // namespace mgpu::menu_mouse

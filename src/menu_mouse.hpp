#pragma once

// MGPU Bridge — Exact 1440p (bridge_hwnd) <-> 1080p (game_hwnd) menu mouse remapper.
// Active ONLY when Gpu1Upscale=1, game is focused, OS cursor is visible (game/OptiScaler menus),
// and our own GPU 1 ImGui menus (Home / Numpad 0) are closed. Zero overhead in 3D gameplay.

#include <windows.h>

namespace mgpu::menu_mouse
{
void install(DWORD bridge_tid);
void shutdown();

// Update state every bridge loop tick (bridge thread only).
// update_rects keeps 1440p<->1080p rects fresh even while hidden so SetCursorPos centers TAB radial menu on frame 0.
void update_rects(HWND bridge_hwnd, HWND game_hwnd);
void update(bool enable, HWND bridge_hwnd, HWND game_hwnd);

// Returns true when menu mouse remapping is currently active.
bool active();

// Map a client-area coordinate (bx, by) on bridge_hwnd -> (gx, gy) on game_hwnd.
bool map_bridge_to_game_client(int bx, int by, int &gx, int &gy, HWND &out_game_hwnd);
}

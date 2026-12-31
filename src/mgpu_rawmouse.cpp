// DualGPU Flow — Isolated 1000 Hz Raw-Mouse Helper (mgpu_rawmouse.exe)
//
// Runs RIDEV_INPUTSINK in its OWN dedicated process so Win32 per-process raw-input
// registration NEVER overwrites the game's WM_INPUT camera listener (Witcher 3 /
// Cyberpunk / UE5 safe). Publishes zero-lock relative deltas to shared memory
// Local\MGPU_RawMouse_<parent_pid>, and auto-exits immediately (<1 ms) when the
// parent game process terminates.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#include <cstdint>
#include <cstdlib>
#include <cwchar>

namespace
{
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

MgpuRawMouseShm *g_shm = nullptr;

inline void update_heartbeat()
{
    if (!g_shm) return;
    LARGE_INTEGER qpc{};
    QueryPerformanceCounter(&qpc);
    InterlockedExchange64(&g_shm->heartbeat_qpc, qpc.QuadPart);
}

LRESULT CALLBACK raw_wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    if (msg == WM_INPUT && g_shm != nullptr)
    {
        alignas(8) uint8_t buf[128];
        UINT sz = sizeof(buf);
        if (GetRawInputData(reinterpret_cast<HRAWINPUT>(lp), RID_INPUT, buf, &sz, sizeof(RAWINPUTHEADER)) != static_cast<UINT>(-1))
        {
            const auto *raw = reinterpret_cast<const RAWINPUT *>(buf);
            if (raw->header.dwType == RIM_TYPEMOUSE && (raw->data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0)
            {
                const LONG lx = raw->data.mouse.lLastX;
                const LONG ly = raw->data.mouse.lLastY;
                if ((lx != 0 || ly != 0) && lx > -3200 && lx < 3200 && ly > -3200 && ly < 3200)
                {
                    InterlockedAdd64(&g_shm->dx, static_cast<LONG64>(lx));
                    InterlockedAdd64(&g_shm->dy, static_cast<LONG64>(ly));
                    InterlockedIncrement64(&g_shm->events);
                }
            }
            update_heartbeat();
        }
        return 0;
    }
    if (msg == WM_DESTROY)
    {
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}
} // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, LPWSTR, int)
{
    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv || argc < 2)
    {
        if (argv) LocalFree(argv);
        return 1;
    }
    const DWORD parent_pid = static_cast<DWORD>(std::wcstoul(argv[1], nullptr, 10));
    LocalFree(argv);
    if (parent_pid == 0)
        return 2;

    HANDLE hParent = OpenProcess(SYNCHRONIZE, FALSE, parent_pid);
    if (!hParent)
        return 3;

    wchar_t shm_name[96] = {};
    _snwprintf_s(shm_name, _TRUNCATE, L"Local\\MGPU_RawMouse_%lu", static_cast<unsigned long>(parent_pid));

    HANDLE hMap = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, shm_name);
    if (!hMap)
    {
        CloseHandle(hParent);
        return 4;
    }

    g_shm = reinterpret_cast<MgpuRawMouseShm *>(MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(MgpuRawMouseShm)));
    if (!g_shm || g_shm->magic != kShmMagic || g_shm->version != kShmVersion)
    {
        if (g_shm) UnmapViewOfFile(g_shm);
        CloseHandle(hMap);
        CloseHandle(hParent);
        return 5;
    }

    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);

    // Ensure message queue exists
    MSG peek{};
    PeekMessageW(&peek, nullptr, WM_USER, WM_USER, PM_NOREMOVE);

    static constexpr wchar_t kCls[] = L"DualGpuFlowRawMouseWnd";
    WNDCLASSEXW wc{};
    wc.cbSize        = sizeof(wc);
    wc.lpfnWndProc   = &raw_wnd_proc;
    wc.hInstance     = hInst;
    wc.lpszClassName = kCls;
    if (!RegisterClassExW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS)
    {
        UnmapViewOfFile(g_shm);
        CloseHandle(hMap);
        CloseHandle(hParent);
        return 6;
    }

    HWND hwnd = CreateWindowExW(0, kCls, L"DualGpuFlowRawMouse", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, hInst, nullptr);
    if (!hwnd)
    {
        UnregisterClassW(kCls, hInst);
        UnmapViewOfFile(g_shm);
        CloseHandle(hMap);
        CloseHandle(hParent);
        return 7;
    }

    RAWINPUTDEVICE rid{};
    rid.usUsagePage = 0x01; // HID_USAGE_PAGE_GENERIC
    rid.usUsage     = 0x02; // HID_USAGE_GENERIC_MOUSE
    rid.dwFlags     = RIDEV_INPUTSINK;
    rid.hwndTarget  = hwnd;

    const BOOL reg_ok = RegisterRawInputDevices(&rid, 1, sizeof(rid));
    InterlockedExchange(&g_shm->helper_pid, static_cast<LONG>(GetCurrentProcessId()));
    update_heartbeat();
    InterlockedExchange(&g_shm->ready, reg_ok ? 1 : 0);

    if (reg_ok)
    {
        while (InterlockedCompareExchange(&g_shm->stop_req, 0, 0) == 0)
        {
            const DWORD wr = MsgWaitForMultipleObjects(1, &hParent, FALSE, 200, QS_ALLINPUT);
            if (wr == WAIT_OBJECT_0 || wr == WAIT_FAILED)
                break; // Parent exited immediately -> zero orphan processes!

            if (wr == WAIT_OBJECT_0 + 1)
            {
                MSG msg{};
                while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
                {
                    if (msg.message == WM_QUIT)
                        goto cleanup;
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            update_heartbeat();
        }

cleanup:
        RAWINPUTDEVICE rid_rem{};
        rid_rem.usUsagePage = 0x01;
        rid_rem.usUsage     = 0x02;
        rid_rem.dwFlags     = RIDEV_REMOVE;
        rid_rem.hwndTarget  = nullptr;
        RegisterRawInputDevices(&rid_rem, 1, sizeof(rid_rem));
    }

    InterlockedExchange(&g_shm->ready, 0);
    DestroyWindow(hwnd);
    UnregisterClassW(kCls, hInst);
    UnmapViewOfFile(g_shm);
    CloseHandle(hMap);
    CloseHandle(hParent);
    return reg_ok ? 0 : 8;
}

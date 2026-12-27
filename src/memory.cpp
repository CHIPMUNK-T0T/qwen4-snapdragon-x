#include "memory.hpp"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <string_view>

namespace qwen4 {
FreeMemory free_memory() {
    MEMORYSTATUSEX s{};
    s.dwLength = sizeof s;
    GlobalMemoryStatusEx(&s);
    return { (int64_t) s.ullAvailPhys, (int64_t) s.ullAvailPageFile };
}
void drop_file_pages() {
    constexpr size_t STEP = (size_t) 1 << 30;
    MEMORY_BASIC_INFORMATION m;
    for (uint8_t * p = nullptr; VirtualQuery(p, &m, sizeof m) == sizeof m; p = (uint8_t *) m.BaseAddress + m.RegionSize) {
        wchar_t name[1024];
        if (m.State != MEM_COMMIT || m.Type != MEM_MAPPED) continue;
        const DWORD n = K32GetMappedFileNameW(GetCurrentProcess(), m.BaseAddress, name, 1024);
        if (!std::wstring_view(name, n).ends_with(L".gguf")) continue;
        for (size_t o = 0; o < m.RegionSize; o += STEP)
            VirtualUnlock((uint8_t *) m.BaseAddress + o, std::min(m.RegionSize - o, STEP));   // 固定していない範囲に使うと、ワーキングセットから外れる
    }
}
}

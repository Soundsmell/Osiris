#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <windows.h>

namespace osiris::hooks {

struct ReadableSectionRange {
    std::uintptr_t begin;
    std::uintptr_t end;
};

class ModuleSectionCache {
public:
    static ModuleSectionCache& get() noexcept {
        static ModuleSectionCache s_instance;
        return s_instance;
    }

    void initializeKnownModules() noexcept {
        if (m_initialized) {
            return;
        }
        m_count = 0u;
        HMODULE const modules[] = {
            GetModuleHandleW(nullptr),
            GetModuleHandleW(L"libcocos2d.dll"),
            GetModuleHandleW(L"cocos2d.dll"),
            GetModuleHandleW(L"libExtensions.dll"),
        };
        for (HMODULE mod : modules) {
            this->recordModuleSections(mod);
        }
        m_initialized = true;
    }

    [[nodiscard]] bool containsFast(void const* ptr, std::size_t bytes) const noexcept {
        auto const addr = reinterpret_cast<std::uintptr_t>(ptr);
        for (std::size_t i = 0u; i < m_count; ++i) {
            if (addr >= m_ranges[i].begin &&
                addr <= m_ranges[i].end &&
                (m_ranges[i].end - addr) >= bytes) {
                return true;
            }
        }
        return false;
    }

private:
    static constexpr std::size_t kMaxRanges = 48u;

    void recordModuleSections(HMODULE module) noexcept {
        if (!module || m_count >= kMaxRanges) {
            return;
        }
        auto const* base = reinterpret_cast<std::uint8_t const*>(module);
        auto const* dos = reinterpret_cast<IMAGE_DOS_HEADER const*>(base);
        if (dos->e_magic != IMAGE_DOS_SIGNATURE ||
            dos->e_lfanew <= 0 ||
            static_cast<DWORD>(dos->e_lfanew) > 4096u) {
            return;
        }
        auto const* nt = reinterpret_cast<IMAGE_NT_HEADERS64 const*>(base + dos->e_lfanew);
        if (nt->Signature != IMAGE_NT_SIGNATURE ||
            nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
            return;
        }

        IMAGE_SECTION_HEADER const* sec = IMAGE_FIRST_SECTION(nt);
        WORD const numSections = nt->FileHeader.NumberOfSections;
        DWORD const headersLimit = nt->OptionalHeader.SizeOfHeaders;
        auto const secBytesEnd = static_cast<std::size_t>(
            reinterpret_cast<std::uint8_t const*>(sec + numSections) - base
        );
        if (headersLimit != 0u && secBytesEnd > static_cast<std::size_t>(headersLimit)) {
            return;
        }
        std::uintptr_t const modBase = reinterpret_cast<std::uintptr_t>(base);

        for (WORD i = 0u; i < numSections && m_count < kMaxRanges; ++i) {
            if ((sec[i].Characteristics & IMAGE_SCN_MEM_READ) == 0u ||
                (sec[i].Characteristics & IMAGE_SCN_MEM_DISCARDABLE) != 0u) {
                continue;
            }
            DWORD const span = (sec[i].Misc.VirtualSize != 0u)
                ? sec[i].Misc.VirtualSize
                : sec[i].SizeOfRawData;
            if (span == 0u) {
                continue;
            }
            std::uintptr_t const start = modBase + static_cast<std::uintptr_t>(sec[i].VirtualAddress);
            m_ranges[m_count++] = ReadableSectionRange{ start, start + static_cast<std::uintptr_t>(span) };
        }
    }

    ReadableSectionRange m_ranges[kMaxRanges]{};
    std::size_t m_count{0u};
    bool m_initialized{false};
};

[[nodiscard]] inline void* resolveCocosExport(std::initializer_list<char const*> names) noexcept {
    HMODULE const modules[] = {
        GetModuleHandleW(L"libcocos2d.dll"),
        GetModuleHandleW(L"cocos2d.dll"),
        GetModuleHandleW(nullptr),
    };

    for (HMODULE module : modules) {
        if (!module) {
            continue;
        }
        for (char const* name : names) {
            if (auto* address = reinterpret_cast<void*>(GetProcAddress(module, name))) {
                return address;
            }
        }
    }
    return nullptr;
}

[[nodiscard]] inline bool isReadableCommittedRange(void const* ptr, std::size_t bytes) noexcept {
    if (!ptr || bytes == 0u) {
        return false;
    }
    // Zero-syscall fast path covering GeometryDash.exe, libcocos2d.dll and libExtensions.dll.
    if (ModuleSectionCache::get().containsFast(ptr, bytes)) {
        return true;
    }

    MEMORY_BASIC_INFORMATION mbi{};
    if (VirtualQuery(ptr, &mbi, sizeof(mbi)) == 0u) {
        return false;
    }
    if (mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0u) {
        return false;
    }
    constexpr DWORD kReadableMask =
        PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY |
        PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    if ((mbi.Protect & kReadableMask) == 0u) {
        return false;
    }
    auto const start = reinterpret_cast<std::uintptr_t>(ptr);
    auto const regionEnd = reinterpret_cast<std::uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
    return start <= regionEnd && (regionEnd - start) >= bytes;
}

// Unwraps an MSVC x64 PE import thunk (`FF 25 disp32` -> `JMP qword ptr [RIP+disp32]`,
// optionally preceded by `48` REX.W) without kernel syscalls for game/cocos modules.
[[nodiscard]] inline void const* unwrapPeImportThunk(void const* fn) noexcept {
    if (!isReadableCommittedRange(fn, 7u)) {
        return fn;
    }
    auto const* bytes = static_cast<std::uint8_t const*>(fn);
    std::size_t offset = 0u;
    if (bytes[0] == 0x48u && bytes[1] == 0xFFu && bytes[2] == 0x25u) {
        offset = 1u;
    } else if (bytes[0] == 0xFFu && bytes[1] == 0x25u) {
        offset = 0u;
    } else {
        return fn;
    }

    std::int32_t disp = 0;
    std::memcpy(&disp, bytes + offset + 2u, sizeof(disp));
    auto const* iatSlot = reinterpret_cast<void const* const*>(bytes + offset + 6u + disp);
    if (!isReadableCommittedRange(iatSlot, sizeof(void*))) {
        return fn;
    }
    void const* target = *iatSlot;
    return target ? target : fn;
}

[[nodiscard]] inline bool looksLikeDetourJump(void const* fn) noexcept {
    if (!isReadableCommittedRange(fn, 8u)) {
        return true;
    }
    auto const* bytes = static_cast<std::uint8_t const*>(fn);
    if (bytes[0] == 0xE9u || bytes[0] == 0xEBu || bytes[0] == 0xCCu) {
        return true;
    }
    if (bytes[0] == 0xFFu && bytes[1] == 0x25u) {
        return true;
    }
    if (bytes[0] == 0x48u && bytes[1] == 0xFFu && bytes[2] == 0x25u) {
        return true;
    }
    if ((bytes[0] == 0x48u && bytes[1] == 0xB8u) ||
        (bytes[0] == 0x49u && bytes[1] == 0xBBu)) {
        return true;
    }
    return false;
}

[[nodiscard]] inline bool doesRel32JumpTargetMatch(
    void const* stub,
    void const* expectedTarget
) noexcept {
    if (!expectedTarget || !isReadableCommittedRange(stub, 8u)) {
        return false;
    }
    auto const* bytes = static_cast<std::uint8_t const*>(stub);
    if (bytes[0] != 0xE9u) {
        return false;
    }
    std::int32_t disp = 0;
    std::memcpy(&disp, bytes + 1u, sizeof(disp));
    void const* target = bytes + 5u + disp;
    return target == expectedTarget;
}

[[nodiscard]] inline std::uint64_t readPrologue8(void const* fn) noexcept {
    if (!isReadableCommittedRange(fn, 8u)) {
        return 0u;
    }
    std::uint64_t val = 0u;
    std::memcpy(&val, fn, sizeof(val));
    return val;
}

} // namespace osiris::hooks

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace osiris::config {

// Immutable, single-word latched snapshot for the currently running attempt.
struct OsirisSnapshot {
    std::uint64_t raw{0};

    [[nodiscard]] constexpr bool anyActive() const noexcept {
        return (raw & 0x9Full) != 0ull;
    }
    // Vanilla-parity visibility cache (no visual change, no gameplay hooks): Max FPS + Ultra.
    [[nodiscard]] constexpr bool fastVisibility() const noexcept {
        return (raw & (1ull << 7)) != 0ull;
    }
    [[nodiscard]] constexpr bool cleanSpriteSkip() const noexcept {
        return (raw & (1ull << 0)) != 0ull;
    }
    [[nodiscard]] constexpr bool fastDirtyTransform() const noexcept {
        return (raw & (1ull << 1)) != 0ull;
    }
    [[nodiscard]] constexpr bool vboRingStreaming() const noexcept {
        return (raw & (1ull << 2)) != 0ull;
    }
    [[nodiscard]] constexpr bool gpuQuadCulling() const noexcept {
        return (raw & (1ull << 3)) != 0ull;
    }
    [[nodiscard]] constexpr bool ultraMode() const noexcept {
        return (raw & (1ull << 4)) != 0ull;
    }
    [[nodiscard]] constexpr bool ultraSkipZeroOpacity() const noexcept {
        return ultraMode() && ((raw & (1ull << 5)) != 0ull);
    }
    [[nodiscard]] constexpr bool ultraPruneGlow() const noexcept {
        return ultraMode() && ((raw & (1ull << 6)) != 0ull);
    }
    [[nodiscard]] constexpr std::size_t vramBudgetMiB() const noexcept {
        std::size_t const mib = static_cast<std::size_t>((raw >> 16u) & 0xFFFFull);
        return (mib == 0u) ? 256u : mib;
    }
    [[nodiscard]] constexpr std::size_t vramBudgetBytes() const noexcept {
        return vramBudgetMiB() * 1024ull * 1024ull;
    }

    [[nodiscard]] static constexpr OsirisSnapshot pack(
        bool cleanSpriteSkip,
        bool fastDirtyTransform,
        bool vboRingStreaming,
        bool gpuQuadCulling,
        bool ultraMode,
        std::size_t budgetMiB = 256u,
        bool ultraSkipZeroOpacity = false,
        bool ultraPruneGlow = false,
        bool fastVisibility = false
    ) noexcept {
        std::size_t const clampedMiB = (budgetMiB < 64u) ? 64u : ((budgetMiB > 1024u) ? 1024u : budgetMiB);
        std::uint64_t bits = static_cast<std::uint64_t>(clampedMiB & 0xFFFFu) << 16u;
        if (fastVisibility) {
            bits |= (1ull << 7);
        }
        if (cleanSpriteSkip) {
            bits |= (1ull << 0);
        }
        if (fastDirtyTransform) {
            bits |= (1ull << 1);
        }
        if (vboRingStreaming) {
            bits |= (1ull << 2);
        }
        if (gpuQuadCulling) {
            bits |= (1ull << 3);
        }
        if (ultraMode) {
            bits |= (1ull << 4);
            if (ultraSkipZeroOpacity) {
                bits |= (1ull << 5);
            }
            if (ultraPruneGlow) {
                bits |= (1ull << 6);
            }
        }
        return OsirisSnapshot{ bits };
    }

    [[nodiscard]] constexpr bool operator==(OsirisSnapshot const& other) const noexcept {
        return raw == other.raw;
    }
    [[nodiscard]] constexpr bool operator!=(OsirisSnapshot const& other) const noexcept {
        return raw != other.raw;
    }
};

class OsirisConfig {
public:
    static OsirisConfig& get() noexcept;

    void initialize();

    [[nodiscard]] OsirisSnapshot snapshot() const noexcept {
        return OsirisSnapshot{ m_activeBits.load(std::memory_order_relaxed) };
    }

    [[nodiscard]] bool isActive() const noexcept {
        return snapshot().anyActive();
    }

    void latchPendingSettings() noexcept;

private:
    constexpr OsirisConfig() noexcept = default;

    void refreshPendingFromMod();

    static OsirisConfig s_instance;

    std::atomic<std::uint64_t> m_activeBits{0ull};
    std::atomic<std::uint64_t> m_pendingBits{0ull};
    std::atomic<bool> m_dirty{true};
};

inline OsirisConfig OsirisConfig::s_instance{};

inline OsirisConfig& OsirisConfig::get() noexcept {
    return s_instance;
}

} // namespace osiris::config

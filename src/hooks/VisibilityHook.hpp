#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

class PlayLayer;

namespace osiris::vis {

struct Rgb8 {
    std::uint8_t r{255u};
    std::uint8_t g{255u};
    std::uint8_t b{255u};
};

// Reproduces `GameToolbox::transformColor(bg, {0.0f, -0.20f, +0.20f})` used by
// `PlayLayer::updateVisibility` (`0x1403af56f..0x1403af5c0`) for default LBG glow tint.
[[nodiscard]] inline Rgb8 transformLightBgHsv(Rgb8 bg) noexcept {
    float const r = static_cast<float>(bg.r) / 255.0f;
    float const g = static_cast<float>(bg.g) / 255.0f;
    float const b = static_cast<float>(bg.b) / 255.0f;

    float const maxC = std::max({ r, g, b });
    float const minC = std::min({ r, g, b });
    float const delta = maxC - minC;

    float h = 0.0f;
    if (delta > 1.0e-6f) {
        if (maxC == r) {
            h = 60.0f * ((g - b) / delta);
            if (h < 0.0f) {
                h += 360.0f;
            }
        } else if (maxC == g) {
            h = 60.0f * (2.0f + (b - r) / delta);
        } else {
            h = 60.0f * (4.0f + (r - g) / delta);
        }
    }

    float const s = std::clamp((maxC > 1.0e-6f) ? (delta / maxC - 0.20f) : -0.20f, 0.0f, 1.0f);
    float const v = std::clamp(maxC + 0.20f, 0.0f, 1.0f);

    float const c = v * s;
    float const hh = h / 60.0f;
    float const mod2 = hh - 2.0f * std::floor(hh * 0.5f);
    float const x = c * (1.0f - std::fabs(mod2 - 1.0f));
    float const m = v - c;

    float rr = 0.0f;
    float gg = 0.0f;
    float bb = 0.0f;
    if (hh < 1.0f) {
        rr = c; gg = x; bb = 0.0f;
    } else if (hh < 2.0f) {
        rr = x; gg = c; bb = 0.0f;
    } else if (hh < 3.0f) {
        rr = 0.0f; gg = c; bb = x;
    } else if (hh < 4.0f) {
        rr = 0.0f; gg = x; bb = c;
    } else if (hh < 5.0f) {
        rr = x; gg = 0.0f; bb = c;
    } else {
        rr = c; gg = 0.0f; bb = x;
    }

    auto const toU8 = [](float f) noexcept -> std::uint8_t {
        long const rounded = std::lround(std::clamp(f, 0.0f, 1.0f) * 255.0f);
        return static_cast<std::uint8_t>(std::clamp(rounded, 0l, 255l));
    };
    return Rgb8{ toU8(rr + m), toU8(gg + m), toU8(bb + m) };
}

[[nodiscard]] constexpr bool shouldSkipObjectColorWrite(
    Rgb8 next,
    Rgb8 currentReal,
    std::uint16_t colorType,
    bool customGlowColor,
    bool hasGlowSprite,
    Rgb8 glowReal,
    bool hasParticleUseObjectColor = false,
    bool hasAnimatedChild = false
) noexcept {
    if (next.r != currentReal.r || next.g != currentReal.g || next.b != currentReal.b) {
        return false;
    }
    if ((next.r | next.g | next.b) == 0u || colorType == 1u) {
        return false;
    }
    if (hasParticleUseObjectColor || hasAnimatedChild) {
        return false;
    }
    if (!customGlowColor && hasGlowSprite) {
        if (glowReal.r != next.r || glowReal.g != next.g || glowReal.b != next.b) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] constexpr bool shouldSkipChildColorWrite(
    Rgb8 next,
    Rgb8 childReal,
    std::uint16_t childColorType,
    bool childHasChildren
) noexcept {
    if (childHasChildren || childColorType == 1u) {
        return false;
    }
    if ((next.r | next.g | next.b) == 0u) {
        return false;
    }
    return next.r == childReal.r && next.g == childReal.g && next.b == childReal.b;
}

[[nodiscard]] constexpr bool shouldSkipGlowColorWrite(
    Rgb8 next,
    Rgb8 glowReal,
    bool glowHasChildren
) noexcept {
    return !glowHasChildren &&
           next.r == glowReal.r &&
           next.g == glowReal.g &&
           next.b == glowReal.b;
}

inline void computeExpectedUniformOpacityBytes(
    float opacityMod,
    float opacityMod2,
    float baseColorOpacity,
    float detailColorOpacity,
    bool isObjectBlack,
    bool blackChildLocked,
    bool hasBlackChild,
    bool isColorSpriteBlack,
    bool detailColorLocked,
    bool hasBlackDetail,
    std::uint8_t& outMainByte,
    std::uint8_t& outDetailByte,
    std::uint8_t& outGlowByte
) noexcept {
    std::uint8_t const baseIn = (opacityMod > 0.0f)
        ? static_cast<std::uint8_t>(255.0f * opacityMod)
        : 255u;
    float mainF = static_cast<float>(baseIn) * baseColorOpacity;
    if (hasBlackChild && blackChildLocked) {
        mainF = 0.0f;
    }
    (void)isObjectBlack;
    outMainByte = static_cast<std::uint8_t>(mainF);

    float glowF = mainF;
    if (opacityMod2 != 0.0f) {
        glowF *= opacityMod2;
    }
    outGlowByte = static_cast<std::uint8_t>(glowF);

    float detailF = static_cast<float>(baseIn) * detailColorOpacity;
    if (hasBlackDetail && detailColorLocked) {
        detailF = 0.0f;
    }
    (void)isColorSpriteBlack;
    outDetailByte = static_cast<std::uint8_t>(detailF);
}

[[nodiscard]] constexpr bool shouldSkipUniformOpacityWrite(
    std::uint8_t expectedMain,
    std::uint8_t currentMainReal,
    bool mainHasChildren,
    bool hasColorSprite,
    bool colorSpriteLocked,
    std::uint8_t expectedDetail,
    std::uint8_t currentDetailReal,
    bool detailHasChildren,
    bool hasGlowSprite,
    std::uint8_t expectedGlow,
    std::uint8_t currentGlowReal,
    bool glowHasChildren,
    bool hasParticles,
    bool hasOpaqueEffect
) noexcept {
    if (hasParticles || hasOpaqueEffect || mainHasChildren) {
        return false;
    }
    if (currentMainReal != expectedMain) {
        return false;
    }
    if (hasColorSprite && !colorSpriteLocked) {
        if (detailHasChildren || currentDetailReal != expectedDetail) {
            return false;
        }
    }
    if (hasGlowSprite) {
        if (glowHasChildren || currentGlowReal != expectedGlow) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] constexpr float computeChannelActionOpacityExact(float rawActionOpacity) noexcept {
    int const raw = static_cast<int>(rawActionOpacity);
    std::uint8_t const b = static_cast<std::uint8_t>(raw);
    // Matches GeometryDash.exe 0x1403af87e..0x1403af88d (.rdata 0x1406229a4 = 0.004f = 1/250).
    return (b < 0xFAu) ? (static_cast<float>(b) * 0.004f) : 1.0f;
}

struct FrameStatsSummary {
    unsigned long long frames{0ull};
    double avgFps{0.0};
    double p50Ms{0.0};
    double p99Ms{0.0};
    double onePercentLowFps{0.0};
    double maxSpikeMs{0.0};
};

// Lightweight fixed-footprint (16 KiB) frame-time ring buffer for p50 / p99 (1% Low) / Max reporting.
class FrameTimeRecorder {
public:
    static constexpr std::size_t kMaxSamples = 8192u;

    void reset() noexcept {
        m_writeIdx = 0u;
        m_validSamples = 0u;
        m_totalFrames = 0ull;
        m_totalMs = 0.0;
        m_maxMs = 0.0;
    }

    void recordFrameMs(double frameMs) noexcept {
        if (!(frameMs > 0.0) || !std::isfinite(frameMs)) {
            return;
        }
        ++m_totalFrames;
        m_totalMs += frameMs;
        if (frameMs > m_maxMs) {
            m_maxMs = frameMs;
        }
        long const q = std::lround(frameMs * 100.0);
        auto const quantized = static_cast<std::uint16_t>(std::clamp(q, 0l, 65535l));
        m_samples[m_writeIdx] = quantized;
        m_writeIdx = (m_writeIdx + 1u) % kMaxSamples;
        if (m_validSamples < kMaxSamples) {
            ++m_validSamples;
        }
    }

    [[nodiscard]] FrameStatsSummary summarize() const {
        FrameStatsSummary out{};
        if (m_validSamples == 0u || m_totalFrames == 0ull) {
            return out;
        }
        std::vector<std::uint16_t> sorted;
        sorted.resize(m_validSamples);
        for (std::size_t i = 0u; i < m_validSamples; ++i) {
            sorted[i] = m_samples[i];
        }
        std::sort(sorted.begin(), sorted.end());

        std::size_t const n = sorted.size();
        std::size_t const p50Idx = (n - 1u) / 2u;
        std::size_t const p99Idx = std::min(n - 1u, (n * 99u) / 100u);

        double const avgMs = m_totalMs / static_cast<double>(m_totalFrames);
        out.frames = m_totalFrames;
        out.avgFps = (avgMs > 0.0) ? (1000.0 / avgMs) : 0.0;
        out.p50Ms = static_cast<double>(sorted[p50Idx]) / 100.0;
        out.p99Ms = static_cast<double>(sorted[p99Idx]) / 100.0;
        out.onePercentLowFps = (out.p99Ms > 0.0) ? (1000.0 / out.p99Ms) : 0.0;
        out.maxSpikeMs = m_maxMs;
        return out;
    }

private:
    std::array<std::uint16_t, kMaxSamples> m_samples{};
    std::size_t m_writeIdx{0u};
    std::size_t m_validSamples{0u};
    unsigned long long m_totalFrames{0ull};
    double m_totalMs{0.0};
    double m_maxMs{0.0};
};

} // namespace osiris::vis

namespace osiris::hooks {

void syncVisibilityHooks(bool enableFastVis) noexcept;
void setFrameProfilerLevelActive(bool active) noexcept;
[[nodiscard]] bool isFrameProfilerLevelActive() noexcept;
void resetFrameProfilerWindow(unsigned int warmupFrames = 2u) noexcept;
void notifyBatchFrameTick(unsigned int directorTotalFrames) noexcept;
[[nodiscard]] osiris::vis::FrameStatsSummary consumeAndResetFrameStats() noexcept;
void resetVisibilityTelemetry() noexcept;

[[nodiscard]] unsigned long long visFastObjectCount() noexcept;
[[nodiscard]] unsigned long long visSlowFallbackObjectCount() noexcept;
[[nodiscard]] unsigned long long visColorSkipCount() noexcept;
[[nodiscard]] unsigned long long visChildColorSkipCount() noexcept;
[[nodiscard]] unsigned long long visGlowColorSkipCount() noexcept;
[[nodiscard]] unsigned long long visOpacitySkipCount() noexcept;
[[nodiscard]] unsigned long long visZeroAlphaSkipCount() noexcept;

} // namespace osiris::hooks

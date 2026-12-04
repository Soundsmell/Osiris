#pragma once

#include "config/OsirisConfig.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

class PlayLayer;

namespace cocos2d {
    class CCTextureAtlas;
}

namespace osiris::gpu {

struct LevelTextureDemand {
    std::uint32_t totalQuads{0u};
    std::uint32_t peakWindowQuads{0u};
};

// Pure static level pre-allocation sizing rule (shared with host unit tests).
// Keeps completely unused sheets at their minimal vanilla capacity while
// sizing used sheets directly to their peak 16-section (1,600-unit) window
// demand clamped safely within the 16,384-quad GLushort index ceiling.
[[nodiscard]] constexpr unsigned int computeStaticPrewarmCapacity(
    unsigned int currentCap,
    unsigned int initialActiveQuads,
    LevelTextureDemand demand,
    unsigned int totalLevelObjects,
    unsigned int maxCapacity = 16384u
) noexcept {
    unsigned int const effectiveMax = (maxCapacity < 16384u) ? maxCapacity : 16384u;
    if (effectiveMax <= currentCap) {
        return currentCap;
    }
    if (demand.totalQuads == 0u && initialActiveQuads == 0u) {
        return currentCap;
    }

    unsigned int densityFloor = 0u;
    if (demand.totalQuads > 0u) {
        if (totalLevelObjects >= 15000u) {
            densityFloor = (demand.totalQuads >= 128u)
                ? std::max(512u, std::min(demand.totalQuads, 2048u))
                : demand.totalQuads;
        } else if (totalLevelObjects >= 2000u) {
            densityFloor = std::min(demand.totalQuads, 1024u);
        } else {
            unsigned int const base =
                (demand.totalQuads > initialActiveQuads) ? demand.totalQuads : initialActiveQuads;
            densityFloor = std::min(base, 256u);
        }
    }

    unsigned int windowTarget = demand.peakWindowQuads + (demand.peakWindowQuads >> 2u);
    if (demand.totalQuads > 0u) {
        unsigned int const maxReasonable = std::max(demand.totalQuads, initialActiveQuads * 2u);
        if (windowTarget > maxReasonable) {
            windowTarget = maxReasonable;
        }
    }

    unsigned int desired = std::max(
        initialActiveQuads * 2u,
        std::max(windowTarget, densityFloor)
    );
    if (desired < 64u) {
        desired = 64u;
    }

    unsigned int pow2 = std::bit_ceil(desired);
    if (pow2 == 0u || pow2 > effectiveMax) {
        pow2 = effectiveMax;
    }
    return (pow2 > currentCap) ? pow2 : currentCap;
}

// Records the main/render thread ID at mod startup so capacity promotion never
// touches non-render threads.
void initializeMainThread() noexcept;

// Pre-registers and pre-warms `PlayLayer::m_batchNodes` atlases at
// `PlayLayer::setupHasCompleted()` (before Frame 1 of gameplay) so dense
// sections do not trigger cascades of +33% `realloc` + `glBufferData` stalls.
void prewarmPlayLayerBatches(PlayLayer* playLayer, config::OsirisSnapshot policy) noexcept;

// Returns true when `prewarmPlayLayerBatches` is actively executing an
// internal capacity pre-warm resize on the main/render thread.
[[nodiscard]] bool isPrewarmResizeActive() noexcept;

// Computes a power-of-two promoted quad capacity (clamped to the 16,384-quad
// `GLushort` index ceiling and user memory budget) when an active gameplay
// `CCTextureAtlas` grows via `resizeCapacity()`.
[[nodiscard]] unsigned int computePromotedCapacity(
    cocos2d::CCTextureAtlas* atlas,
    unsigned int requestedCapacity,
    bool isPrewarm = false
) noexcept;

// Updates extra pre-allocated byte accounting after `CCTextureAtlas::resizeCapacity`
// succeeds. `preResizeCapacity` must be captured before `resizeCapacity` runs so
// newly tracked buckets retain vanilla's true pre-promotion baseline.
void commitAtlasResize(
    cocos2d::CCTextureAtlas* atlas,
    unsigned int preResizeCapacity,
    unsigned int vanillaRequestedCapacity,
    unsigned int actualCapacity,
    bool isPrewarm = false
) noexcept;

// Removes an atlas from pre-allocation tracking right before
// `CCTextureAtlas::~CCTextureAtlas()` destroys it.
void releaseAtlasTracking(cocos2d::CCTextureAtlas* atlas) noexcept;

// Synchronises policy flags at Attempt-Latch boundaries.
void syncResourcePolicy(config::OsirisSnapshot policy) noexcept;

// Lock-free telemetry for attempt-boundary logging.
void resetPromotionTelemetry() noexcept;
[[nodiscard]] unsigned long long promotionCount() noexcept;
[[nodiscard]] unsigned long long prewarmPromotionCount() noexcept;
[[nodiscard]] unsigned long long midRunPromotionCount() noexcept;
[[nodiscard]] unsigned long long budgetSkipCount() noexcept;
[[nodiscard]] std::size_t trackedAtlasCount() noexcept;
[[nodiscard]] std::size_t extraPreallocatedBytes() noexcept;

} // namespace osiris::gpu

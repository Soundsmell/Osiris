#pragma once

#include "config/OsirisConfig.hpp"
#include "hooks/BatchTransformMath.hpp"

#include <cstddef>
#include <cstdint>

namespace cocos2d {
class CCGLProgram;
class CCTextureAtlas;
struct _ccBlendFunc;
using ccBlendFunc = _ccBlendFunc;
} // namespace cocos2d

namespace osiris::gpu {

inline constexpr unsigned int kGpuRingSliceCount = 4u;
inline constexpr std::uint32_t kPersistentRingSliceCount = 4u;
inline constexpr std::uint32_t kPersistentRingQuadAlign = 16u; // 16 * 96B = 1536B (256B aligned for SSBO)
inline constexpr unsigned int kCullThreadsPerGroup = 256u;
inline constexpr unsigned int kCullQuadsPerThread = 4u;
inline constexpr unsigned int kCullWorkgroupQuads = kCullThreadsPerGroup * kCullQuadsPerThread; // 1,024

[[nodiscard]] constexpr std::uint32_t alignPersistentRingQuads(std::uint32_t quads) noexcept {
    std::uint32_t const rem = quads % kPersistentRingQuadAlign;
    return (rem == 0u) ? quads : (quads + (kPersistentRingQuadAlign - rem));
}

enum class RingDrawSource : std::uint8_t {
    AtlasVbo = 0,         // m_pBuffersVBO[0] is authoritative and up-to-date
    PersistentRing = 1,   // Draw directly from persistent ring at ringQuadOffset
    SyncAtlasVboOnce = 2, // Ring slice expired while static; glBufferSubData m_pBuffersVBO[0] once
};

struct AtlasRingResidency {
    std::uint64_t ringEpoch{0ull}; // 0 = resident in m_pBuffersVBO[0]
    std::uint32_t ringQuadOffset{0u};
    std::uint32_t uploadedQuads{0u};
};

[[nodiscard]] constexpr RingDrawSource classifyStaticAtlasResidency(
    AtlasRingResidency const& res,
    std::uint64_t currentRingEpoch,
    std::uint32_t ringSliceCount,
    std::uint32_t requiredQuads
) noexcept {
    if (res.ringEpoch == 0ull || ringSliceCount == 0u) {
        return RingDrawSource::AtlasVbo;
    }
    std::uint64_t const minLiveEpoch = (currentRingEpoch >= ringSliceCount)
        ? (currentRingEpoch - (ringSliceCount - 1u))
        : 1ull;
    if (res.ringEpoch >= minLiveEpoch && res.uploadedQuads >= requiredQuads) {
        return RingDrawSource::PersistentRing;
    }
    return RingDrawSource::SyncAtlasVboOnce;
}

[[nodiscard]] constexpr unsigned int computeCoarsenedCullGroups(
    unsigned int totalQuads
) noexcept {
    return (totalQuads + (kCullWorkgroupQuads - 1u)) / kCullWorkgroupQuads;
}

// Pure classification & multi-slice ring helpers (shared with host unit tests):
// 0 = frustum + zero-area culling only (safe for any blend mode or stencil/depth pass)
// 1 = also cull quads where all 4 vertex RGBA words == 0x00000000
// 2 = also cull quads where all 4 vertex alpha bytes == 0x00
[[nodiscard]] constexpr unsigned int classifyBlendCullMode(
    unsigned int srcBlend,
    unsigned int dstBlend
) noexcept {
    constexpr unsigned int kGlOne = 0x0001u;
    constexpr unsigned int kGlSrcAlpha = 0x0302u;
    constexpr unsigned int kGlOneMinusSrcAlpha = 0x0303u;

    if (srcBlend == kGlSrcAlpha &&
        (dstBlend == kGlOneMinusSrcAlpha || dstBlend == kGlOne)) {
        return 2u;
    }
    if (srcBlend == kGlOne &&
        (dstBlend == kGlOneMinusSrcAlpha || dstBlend == kGlOne)) {
        return 1u;
    }
    return 0u;
}

struct GpuRingCursor {
    unsigned int activeSlice{0u};
    unsigned int quadInSlice{0u};
    unsigned int cmdInSlice{0u};
};

struct GpuRingReservation {
    unsigned int activeSlice{0u};
    unsigned int prevSlice{0u};
    unsigned int baseQuadOffset{0u};
    unsigned int baseCmdOffset{0u};
    GpuRingCursor nextCursor{};
    bool switchedSlice{false};
};

[[nodiscard]] constexpr bool planMultiSliceGpuRing(
    unsigned int alignedQuads,
    unsigned int numGroups,
    unsigned int sliceQuads,
    unsigned int sliceCmds,
    GpuRingCursor const& current,
    GpuRingReservation& outReservation
) noexcept {
    if (alignedQuads > sliceQuads || numGroups > sliceCmds) {
        return false;
    }

    unsigned int const prevSlice = current.activeSlice % kGpuRingSliceCount;
    unsigned int targetSlice = prevSlice;
    unsigned int targetQuadInSlice = current.quadInSlice;
    unsigned int targetCmdInSlice = current.cmdInSlice;
    bool switched = false;

    if (targetQuadInSlice + alignedQuads > sliceQuads ||
        targetCmdInSlice + numGroups > sliceCmds) {
        targetSlice = (prevSlice + 1u) % kGpuRingSliceCount;
        targetQuadInSlice = 0u;
        targetCmdInSlice = 0u;
        switched = true;
    }

    outReservation.activeSlice = targetSlice;
    outReservation.prevSlice = prevSlice;
    outReservation.baseQuadOffset = targetSlice * sliceQuads + targetQuadInSlice;
    outReservation.baseCmdOffset = targetSlice * sliceCmds + targetCmdInSlice;
    outReservation.nextCursor = GpuRingCursor{
        targetSlice,
        targetQuadInSlice + alignedQuads,
        targetCmdInSlice + numGroups
    };
    outReservation.switchedSlice = switched;
    return true;
}

void initializeGpuCullThread() noexcept;
void refreshGpuCullBaseline() noexcept;
void syncGpuCullResourcePolicy(config::OsirisSnapshot policy) noexcept;
void notifyBeforeAtlasResize(cocos2d::CCTextureAtlas* atlas) noexcept;
void releaseAtlasRingState(cocos2d::CCTextureAtlas* atlas) noexcept;

[[nodiscard]] bool uploadAtlasDirtySpans(
    cocos2d::CCTextureAtlas* atlas,
    math::DirtySpan const* spans,
    std::size_t spanCount
) noexcept;

[[nodiscard]] bool streamOrphanedFullAtlasUpload(
    cocos2d::CCTextureAtlas* atlas
) noexcept;

[[nodiscard]] bool tryDrawCulledAtlas(
    cocos2d::CCTextureAtlas* atlas,
    cocos2d::CCGLProgram* program,
    cocos2d::ccBlendFunc const& blendFunc,
    config::OsirisSnapshot policy
) noexcept;

[[nodiscard]] bool tryDrawBatchFastRing(
    cocos2d::CCTextureAtlas* atlas,
    bool wasAtlasDirty,
    unsigned int prevTotalQuads,
    math::DirtySpanTracker const& spanTracker,
    cocos2d::CCGLProgram* program,
    config::OsirisSnapshot policy
) noexcept;

[[nodiscard]] unsigned long long gpuCulledDrawCount() noexcept;
[[nodiscard]] unsigned long long spanAtlasUploadCount() noexcept;
[[nodiscard]] unsigned long long orphanedAtlasUploadCount() noexcept;
[[nodiscard]] unsigned long long persistentRingStreamCount() noexcept;
[[nodiscard]] unsigned long long persistentRingStaticDrawCount() noexcept;
[[nodiscard]] unsigned long long persistentRingBytes() noexcept;
[[nodiscard]] unsigned long long vbo3RotationCount() noexcept;
[[nodiscard]] unsigned long long staticSyncCount() noexcept;
[[nodiscard]] unsigned long long ringFenceSkipCount() noexcept;
[[nodiscard]] std::size_t extraGpuCullBytes() noexcept;

} // namespace osiris::gpu

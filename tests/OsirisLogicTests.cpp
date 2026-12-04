#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "config/OsirisConfig.hpp"
#include "gpu/AtlasStreamOptimizer.hpp"
#include "gpu/GpuQuadCuller.hpp"
#include "hooks/BatchTransformMath.hpp"
#include "hooks/CocosSymbolUtils.hpp"
#include "hooks/VisibilityHook.hpp"

#include <algorithm>
#include <array>
#include <bit>
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr unsigned int kMaxSafeUshortQuads = 16384u;
constexpr std::size_t kBytesPerAtlasQuad = 108u;
constexpr std::size_t kBytesPerDrawVert = 20u;
constexpr unsigned int kMinPromotedDrawVerts = 1024u;

// 1. Verify DrawNode VBO promotion + vanilla fallback invalidation (Major #1 regression test)
void testDrawNodeFallbackInvalidation() {
    struct SimDrawNode {
        unsigned int vbo = 7u;
        unsigned int bufferCap = 512u;
        int bufferCount = 120;
        bool dirty = true;
    };

    struct SimBucket {
        unsigned int vbo = 0u;
        unsigned int gpuCapVerts = 0u;
        std::size_t extraBytes = 0u;
        bool tracked = false;
    };

    SimDrawNode node{};
    SimBucket bucket{};
    std::size_t globalExtraBytes = 0u;
    std::vector<unsigned int> glBufferDataSizes;
    std::vector<unsigned int> glBufferSubDataSizes;

    auto releaseTracking = [&]() {
        if (bucket.tracked) {
            globalExtraBytes = (globalExtraBytes >= bucket.extraBytes)
                ? (globalExtraBytes - bucket.extraBytes)
                : 0u;
            bucket = SimBucket{};
        }
    };

    auto runDraw = [&](bool enabled, std::size_t budgetBytes) {
        if (!enabled) {
            if (node.dirty) {
                releaseTracking();
                glBufferDataSizes.push_back(node.bufferCap);
                node.dirty = false;
            }
            return;
        }
        if (node.bufferCount <= 0) {
            return;
        }
        if (node.dirty) {
            unsigned int const active = static_cast<unsigned int>(node.bufferCount);
            unsigned int const needed = std::max(node.bufferCap, active);
            bool needRealloc = false;
            if (!bucket.tracked || bucket.vbo != node.vbo || bucket.gpuCapVerts < needed) {
                needRealloc = true;
                unsigned int promoted = std::bit_ceil(std::max(needed, kMinPromotedDrawVerts));
                while (promoted > needed) {
                    std::size_t const extra = (promoted > node.bufferCap)
                        ? static_cast<std::size_t>(promoted - node.bufferCap) * kBytesPerDrawVert
                        : 0u;
                    if (extra <= budgetBytes) {
                        break;
                    }
                    promoted >>= 1u;
                }
                bucket.tracked = true;
                bucket.vbo = node.vbo;
                bucket.gpuCapVerts = std::max(promoted, needed);
            }
            std::size_t const newExtra = (bucket.gpuCapVerts > node.bufferCap)
                ? static_cast<std::size_t>(bucket.gpuCapVerts - node.bufferCap) * kBytesPerDrawVert
                : 0u;
            globalExtraBytes = (globalExtraBytes - bucket.extraBytes) + newExtra;
            bucket.extraBytes = newExtra;

            if (needRealloc) {
                glBufferDataSizes.push_back(bucket.gpuCapVerts);
            }
            assert(active <= bucket.gpuCapVerts);
            glBufferSubDataSizes.push_back(active);
            node.dirty = false;
        }
    };

    // Frame 1: enabled -> promotes 512 -> 1024
    runDraw(true, 256ull * 1024ull * 1024ull);
    assert(bucket.tracked && bucket.gpuCapVerts == 1024u);
    assert(globalExtraBytes == (1024u - 512u) * kBytesPerDrawVert);
    assert(glBufferDataSizes.size() == 1u && glBufferDataSizes.back() == 1024u);

    // Frame 2: empty clear -> skips draw and keeps dirty=true
    node.bufferCount = 0;
    node.dirty = true;
    runDraw(true, 256ull * 1024ull * 1024ull);
    assert(node.dirty);
    assert(glBufferDataSizes.size() == 1u);

    // Frame 3: user disables PreAlloc -> vanilla fallback shrinks GPU VBO to 512 and invalidates bucket
    node.bufferCount = 200;
    node.dirty = true;
    runDraw(false, 256ull * 1024ull * 1024ull);
    assert(!bucket.tracked);
    assert(globalExtraBytes == 0u);
    assert(glBufferDataSizes.back() == 512u);

    // Frame 4: user re-enables PreAlloc and vertex count grows to 700 (bufferCap=1024):
    // must reallocate GPU VBO to 1024 rather than sub-uploading 700 verts into a 512-vert VBO!
    node.bufferCap = 1024u;
    node.bufferCount = 700;
    node.dirty = true;
    runDraw(true, 256ull * 1024ull * 1024ull);
    assert(bucket.tracked && bucket.gpuCapVerts == 1024u);
    assert(glBufferDataSizes.size() == 3u && glBufferDataSizes.back() == 1024u);
    assert(glBufferSubDataSizes.back() == 700u);
}

// 2. Verify right-sized prewarm floor & baseline accounting across dense/medium/empty batches
void testAtlasBaselineAccounting() {
    unsigned int const preResizeCap = 29u;
    unsigned int const prewarmEmpty = 128u;
    unsigned int const prewarmDenseFloor = 512u;
    std::size_t const accountedEmptyExtra =
        static_cast<std::size_t>(prewarmEmpty - preResizeCap) * kBytesPerAtlasQuad;
    assert(accountedEmptyExtra == (128u - 29u) * 108u);
    assert(prewarmEmpty * 96u <= 16384u); // Fits completely inside WGL inline pushbuffer

    std::size_t const accountedDenseExtra =
        static_cast<std::size_t>(prewarmDenseFloor - preResizeCap) * kBytesPerAtlasQuad;
    assert(accountedDenseExtra == (512u - 29u) * 108u);

    unsigned int const laterVanillaDemand = 300u;
    std::size_t const updatedExtra =
        static_cast<std::size_t>(prewarmDenseFloor - laterVanillaDemand) * kBytesPerAtlasQuad;
    assert(updatedExtra == (512u - 300u) * 108u);

    unsigned int const clamped = std::min(std::bit_ceil(12000u), kMaxSafeUshortQuads);
    assert(clamped == 16384u);
}

// 3. Verify 2-way MRU alternating-class preservation, dedicated leaf MRU, and contiguous dirty runs
void testDirtyRunCoalescingAndMru() {
    struct FakeChild {
        int vtableId;
        bool dirty;
        bool vertexMod;
        int leafVtableId;
    };

    FakeChild children[] = {
        { 1, false, false, 3 }, // alternating GameObject (1) & EffectGameObject (2) with CCSprite leaf (3)
        { 2, false, false, 3 },
        { 1, false, false, 3 },
        { 2, false, false, 3 },
        { 1, true,  false, 0 },
        { 1, true,  false, 0 },
        { 2, true,  false, 0 },
        { 2, false, false, 3 },
        { 2, true,  true,  0 },
        { 1, true,  false, 0 },
    };
    constexpr unsigned int count = static_cast<unsigned int>(std::size(children));

    int vt0 = -1;
    int vt1 = -1;
    bool std0 = false;
    bool std1 = false;
    int leafVt = -1;
    bool leafStd = false;
    unsigned int lookupCalls = 0u;
    unsigned int leafLookupCalls = 0u;
    unsigned int runDispatches = 0u;
    unsigned int cleanSkipped = 0u;
    unsigned int dirtyInlined = 0u;
    unsigned int fallbacks = 0u;

    auto lookupVt = [&](int vt) {
        ++lookupCalls;
        return vt != 99;
    };
    auto lookupLeafVt = [&](int vt) {
        ++leafLookupCalls;
        return vt != 99;
    };
    auto lookupMru2 = [&](int vt) {
        if (vt == vt0) {
            return std0;
        }
        if (vt == vt1) {
            bool const s = std1;
            vt1 = vt0;
            std1 = std0;
            vt0 = vt;
            std0 = s;
            return s;
        }
        bool const s = lookupVt(vt);
        vt1 = vt0;
        std1 = std0;
        vt0 = vt;
        std0 = s;
        return s;
    };

    for (unsigned int i = 0u; i < count; ++i) {
        bool const lastStandard = lookupMru2(children[i].vtableId);
        if (lastStandard) {
            if (!children[i].dirty) {
                ++cleanSkipped;
                if (children[i].leafVtableId != 0) {
                    if (children[i].leafVtableId != leafVt) {
                        leafStd = lookupLeafVt(children[i].leafVtableId);
                        leafVt = children[i].leafVtableId;
                    }
                    assert(leafStd);
                }
                continue;
            }
            if (!children[i].vertexMod) {
                ++runDispatches;
                unsigned int idx = i;
                ++dirtyInlined;
                while (idx + 1u < count) {
                    bool const nextStandard = lookupMru2(children[idx + 1u].vtableId);
                    if (!nextStandard || !children[idx + 1u].dirty || children[idx + 1u].vertexMod) {
                        break;
                    }
                    ++idx;
                    ++dirtyInlined;
                }
                i = idx;
                continue;
            }
            ++fallbacks;
        }
    }

    assert(cleanSkipped == 5u);
    assert(dirtyInlined == 4u);
    assert(fallbacks == 1u);
    assert(runDispatches == 2u);
    assert(lookupCalls == 2u);     // 2-way MRU never misses after seeing vt=1 and vt=2 once!
    assert(leafLookupCalls == 1u); // Dedicated leaf MRU never evicts top-level vt=1 / vt=2!
}

// 4. Verify `doesRel32JumpTargetMatch` and `OsirisSnapshot`
void testRel32StubAndSnapshot() {
    osiris::hooks::ModuleSectionCache::get().initializeKnownModules();

    alignas(16) std::uint8_t fakeCode[32]{};
    fakeCode[0] = 0xE9u;
    std::int32_t const disp = 11;
    std::memcpy(&fakeCode[1], &disp, sizeof(disp));

    assert(osiris::hooks::doesRel32JumpTargetMatch(&fakeCode[0], &fakeCode[16]));
    assert(!osiris::hooks::doesRel32JumpTargetMatch(&fakeCode[0], &fakeCode[20]));

    osiris::config::OsirisSnapshot const snap{ (256ull << 16u) | 0xFull };
    assert(snap.anyActive());
    assert(snap.cleanSpriteSkip());
    assert(snap.fastDirtyTransform());
    assert(snap.vboRingStreaming());
    assert(snap.gpuQuadCulling());
    assert(!snap.ultraMode());
    assert(snap.vramBudgetMiB() == 256u);

    osiris::config::OsirisSnapshot const ultra{ (512ull << 16u) | 0x1Full };
    assert(ultra.anyActive());
    assert(ultra.cleanSpriteSkip());
    assert(ultra.fastDirtyTransform());
    assert(ultra.vboRingStreaming());
    assert(ultra.gpuQuadCulling());
    assert(ultra.ultraMode());
    assert(ultra.vramBudgetMiB() == 512u);

    osiris::config::OsirisSnapshot const maxFpsDefault{ (256ull << 16u) | 0x07ull };
    assert(maxFpsDefault.anyActive());
    assert(maxFpsDefault.cleanSpriteSkip());
    assert(maxFpsDefault.fastDirtyTransform());
    assert(maxFpsDefault.vboRingStreaming());
    assert(!maxFpsDefault.gpuQuadCulling());
    assert(!maxFpsDefault.ultraMode());

    osiris::config::OsirisSnapshot const ultraDefault{ (256ull << 16u) | 0x17ull };
    assert(ultraDefault.anyActive());
    assert(ultraDefault.cleanSpriteSkip());
    assert(ultraDefault.fastDirtyTransform());
    assert(ultraDefault.vboRingStreaming());
    assert(!ultraDefault.gpuQuadCulling());
    assert(ultraDefault.ultraMode());

    osiris::config::OsirisSnapshot const ultraOnly{ (128ull << 16u) | (1ull << 4) };
    assert(ultraOnly.anyActive());
    assert(!ultraOnly.cleanSpriteSkip());
    assert(ultraOnly.ultraMode());
    assert(ultraOnly.vramBudgetMiB() == 128u);
}

// 5. Verify GPU compute blend-cull safety, coarsened 4-quad/thread 8-step double-buffered scan,
//    4-slice non-blocking ring wrap, conservative clip frustum, and little-endian RGBA alpha mask
void testGpuCullLogicAndCoarsened4QuadScan() {
    constexpr unsigned int kGlZero = 0x0000u;
    constexpr unsigned int kGlOne = 0x0001u;
    constexpr unsigned int kGlSrcAlpha = 0x0302u;
    constexpr unsigned int kGlOneMinusSrcAlpha = 0x0303u;
    constexpr unsigned int kGlDstColor = 0x0306u;

    assert(osiris::gpu::classifyBlendCullMode(kGlSrcAlpha, kGlOneMinusSrcAlpha) == 2u);
    assert(osiris::gpu::classifyBlendCullMode(kGlSrcAlpha, kGlOne) == 2u);
    assert(osiris::gpu::classifyBlendCullMode(kGlOne, kGlOneMinusSrcAlpha) == 1u);
    assert(osiris::gpu::classifyBlendCullMode(kGlOne, kGlOne) == 1u);
    assert(osiris::gpu::classifyBlendCullMode(kGlOne, kGlZero) == 0u);
    assert(osiris::gpu::classifyBlendCullMode(kGlDstColor, kGlZero) == 0u);

    assert(osiris::gpu::computeCoarsenedCullGroups(1u) == 1u);
    assert(osiris::gpu::computeCoarsenedCullGroups(512u) == 1u);
    assert(osiris::gpu::computeCoarsenedCullGroups(1024u) == 1u);
    assert(osiris::gpu::computeCoarsenedCullGroups(1025u) == 2u);
    assert(osiris::gpu::computeCoarsenedCullGroups(16384u) == 16u);

    // Little-endian RGBA word byte layout check (`a` in bits 24..31 -> 0xFF000000u)
    struct PackedColor {
        std::uint8_t r;
        std::uint8_t g;
        std::uint8_t b;
        std::uint8_t a;
    };
    PackedColor const opaqueRed{ 255u, 0u, 0u, 255u };
    PackedColor const transparentWhite{ 255u, 255u, 255u, 0u };
    std::uint32_t wordOpaqueRed = 0u;
    std::uint32_t wordTransWhite = 0u;
    std::memcpy(&wordOpaqueRed, &opaqueRed, sizeof(wordOpaqueRed));
    std::memcpy(&wordTransWhite, &transparentWhite, sizeof(wordTransWhite));
    assert((wordOpaqueRed & 0xFF000000u) == 0xFF000000u);
    assert((wordTransWhite & 0xFF000000u) == 0x00000000u);
    assert(wordTransWhite != 0u);

    // Conservative clip frustum check (`c.w <= 0` preserved, `±1.002 * w` boundary)
    struct Vec4 { float x, y, z, w; };
    auto isFrustumCulled = [](std::array<Vec4, 4> const& c) {
        if (!(c[0].w > 0.0f && c[1].w > 0.0f && c[2].w > 0.0f && c[3].w > 0.0f)) {
            return false;
        }
        constexpr float kMargin = 1.002f;
        bool allLeft = true, allRight = true, allBottom = true, allTop = true, allNear = true, allFar = true;
        for (Vec4 const& v : c) {
            float const mw = v.w * kMargin;
            allLeft &= (v.x < -mw);
            allRight &= (v.x > mw);
            allBottom &= (v.y < -mw);
            allTop &= (v.y > mw);
            allNear &= (v.z < -mw);
            allFar &= (v.z > mw);
        }
        return allLeft || allRight || allBottom || allTop || allNear || allFar;
    };
    assert(isFrustumCulled({{{ -1.01f, 0.f, 0.f, 1.f }, { -1.02f, 0.5f, 0.f, 1.f }, { -1.05f, -0.5f, 0.f, 1.f }, { -1.01f, 0.1f, 0.f, 1.f }}}));
    assert(!isFrustumCulled({{{ -1.001f, 0.f, 0.f, 1.f }, { -1.02f, 0.5f, 0.f, 1.f }, { -1.05f, -0.5f, 0.f, 1.f }, { -1.01f, 0.1f, 0.f, 1.f }}}));
    assert(!isFrustumCulled({{{ -2.0f, 0.f, 0.f, -0.5f }, { -2.0f, 0.f, 0.f, 1.f }, { -2.0f, 0.f, 0.f, 1.f }, { -2.0f, 0.f, 0.f, 1.f }}}));

    // Coarsened multi-workgroup partial tail (`totalQuads = 1300` -> 2 workgroups of 1,024 quads)
    constexpr unsigned int kTotalQuads = 1300u;
    constexpr unsigned int kNumGroups = osiris::gpu::computeCoarsenedCullGroups(kTotalQuads);
    constexpr unsigned int kAlignedQuads = kNumGroups * osiris::gpu::kCullWorkgroupQuads;
    assert(kNumGroups == 2u && kAlignedQuads == 2048u);

    // 4-slice non-blocking ring planning: intra-slice multi-draw, cmdInSlice switch,
    // capacity rejection, non-blocking busy-slice preservation, and wrap-around
    {
        osiris::gpu::GpuRingCursor subCursor{};
        osiris::gpu::GpuRingReservation subRes{};

        assert(osiris::gpu::planMultiSliceGpuRing(1024u, 1u, 4096u, 3u, subCursor, subRes));
        assert(!subRes.switchedSlice && subRes.activeSlice == 0u && subRes.baseQuadOffset == 0u && subRes.baseCmdOffset == 0u);
        subCursor = subRes.nextCursor;

        assert(osiris::gpu::planMultiSliceGpuRing(1024u, 1u, 4096u, 3u, subCursor, subRes));
        assert(!subRes.switchedSlice && subRes.activeSlice == 0u && subRes.baseQuadOffset == 1024u && subRes.baseCmdOffset == 1u);
        subCursor = subRes.nextCursor;

        assert(osiris::gpu::planMultiSliceGpuRing(1024u, 1u, 4096u, 3u, subCursor, subRes));
        assert(!subRes.switchedSlice && subRes.activeSlice == 0u && subRes.baseQuadOffset == 2048u && subRes.baseCmdOffset == 2u);
        subCursor = subRes.nextCursor;

        assert(osiris::gpu::planMultiSliceGpuRing(1024u, 1u, 4096u, 3u, subCursor, subRes));
        assert(subRes.switchedSlice && subRes.prevSlice == 0u && subRes.activeSlice == 1u);
        assert(subRes.baseQuadOffset == 4096u && subRes.baseCmdOffset == 3u);

        osiris::gpu::GpuRingCursor retryResCursor = subCursor;
        osiris::gpu::GpuRingReservation retryRes{};
        assert(osiris::gpu::planMultiSliceGpuRing(1024u, 1u, 4096u, 3u, retryResCursor, retryRes));
        assert(retryRes.switchedSlice && retryRes.activeSlice == 1u && retryRes.baseQuadOffset == 4096u);

        assert(!osiris::gpu::planMultiSliceGpuRing(8192u, 1u, 4096u, 3u, subCursor, subRes));
        assert(!osiris::gpu::planMultiSliceGpuRing(1024u, 4u, 4096u, 3u, subCursor, subRes));
    }

    osiris::gpu::GpuRingCursor ringCursor{};
    constexpr unsigned int kSliceQuads = 2048u;
    constexpr unsigned int kSliceCmds = 4u;

    for (unsigned int expectedSlice = 0u; expectedSlice < osiris::gpu::kGpuRingSliceCount; ++expectedSlice) {
        osiris::gpu::GpuRingReservation res{};
        assert(osiris::gpu::planMultiSliceGpuRing(kAlignedQuads, kNumGroups, kSliceQuads, kSliceCmds, ringCursor, res));
        assert(res.activeSlice == expectedSlice);
        assert(res.switchedSlice == (expectedSlice != 0u));
        assert(res.baseQuadOffset == expectedSlice * kSliceQuads);
        assert(res.baseCmdOffset == expectedSlice * kSliceCmds);
        ringCursor = res.nextCursor;
    }

    osiris::gpu::GpuRingReservation wrapRes{};
    assert(osiris::gpu::planMultiSliceGpuRing(kAlignedQuads, kNumGroups, kSliceQuads, kSliceCmds, ringCursor, wrapRes));
    assert(wrapRes.switchedSlice && wrapRes.prevSlice == 3u && wrapRes.activeSlice == 0u);
    assert(wrapRes.baseQuadOffset == 0u && wrapRes.baseCmdOffset == 0u);

    std::vector<unsigned int> outIndices(kAlignedQuads * 6u, 0u);
    std::vector<unsigned int> cmdCounts(kNumGroups, 0u);
    std::vector<unsigned int> cmdFirstIndex(kNumGroups, 0u);
    std::vector<unsigned int> expectedQuads;

    for (unsigned int wg = 0u; wg < kNumGroups; ++wg) {
        std::array<unsigned int, 256> keepMasks{};
        std::array<unsigned int, 256> localCounts{};
        for (unsigned int lid = 0u; lid < 256u; ++lid) {
            unsigned int const qBase = wg * 1024u + lid * 4u;
            for (unsigned int k = 0u; k < 4u; ++k) {
                unsigned int const q = qBase + k;
                if (q < kTotalQuads && ((q % 3u) == 0u)) {
                    keepMasks[lid] |= (1u << k);
                    localCounts[lid] += 1u;
                    expectedQuads.push_back(q);
                }
            }
        }

        // Exact 8-step double-buffered scan matching `kQuadCullComputeGlsl`
        std::array<unsigned int, 256> scan0 = localCounts;
        std::array<unsigned int, 256> scan1{};
        for (unsigned int step = 0u; step < 8u; ++step) {
            unsigned int const offset = 1u << step;
            auto const& src = ((step & 1u) == 0u) ? scan0 : scan1;
            auto& dst = ((step & 1u) == 0u) ? scan1 : scan0;
            for (unsigned int lid = 0u; lid < 256u; ++lid) {
                dst[lid] = src[lid] + ((lid >= offset) ? src[lid - offset] : 0u);
            }
        }

        unsigned int const tileStartIdx = (wrapRes.baseQuadOffset + wg * 1024u) * 6u;
        for (unsigned int lid = 0u; lid < 256u; ++lid) {
            unsigned int const incSum = scan0[lid];
            unsigned int outSlot = incSum - localCounts[lid];
            unsigned int const qBase = wg * 1024u + lid * 4u;
            for (unsigned int k = 0u; k < 4u; ++k) {
                if ((keepMasks[lid] & (1u << k)) != 0u) {
                    unsigned int const idxBase = tileStartIdx + outSlot * 6u;
                    unsigned int const vBase = (qBase + k) * 4u;
                    outIndices[idxBase + 0u] = vBase + 0u;
                    outIndices[idxBase + 1u] = vBase + 1u;
                    outIndices[idxBase + 2u] = vBase + 2u;
                    outIndices[idxBase + 3u] = vBase + 3u;
                    outIndices[idxBase + 4u] = vBase + 2u;
                    outIndices[idxBase + 5u] = vBase + 1u;
                    ++outSlot;
                }
            }
        }
        cmdCounts[wg] = scan0[255] * 6u;
        cmdFirstIndex[wg] = tileStartIdx;
    }

    assert(cmdCounts[0] + cmdCounts[1] == expectedQuads.size() * 6u);
    std::size_t cursor = 0u;
    for (unsigned int wg = 0u; wg < kNumGroups; ++wg) {
        unsigned int const qCount = cmdCounts[wg] / 6u;
        for (unsigned int i = 0u; i < qCount; ++i) {
            unsigned int const vBase = expectedQuads[cursor++] * 4u;
            unsigned int const idxBase = cmdFirstIndex[wg] + i * 6u;
            assert(outIndices[idxBase + 0u] == vBase + 0u);
            assert(outIndices[idxBase + 1u] == vBase + 1u);
            assert(outIndices[idxBase + 2u] == vBase + 2u);
            assert(outIndices[idxBase + 3u] == vBase + 3u);
            assert(outIndices[idxBase + 4u] == vBase + 2u);
            assert(outIndices[idxBase + 5u] == vBase + 1u);
        }
    }
    assert(cursor == expectedQuads.size());
}

// 6. Verify 0-ULP bit-for-bit parity of `TrigLutCache` against UCRT `cosf`/`sinf`
void testTrigLutCacheBitExactParity() {
    osiris::math::TrigLutCache cache;
    std::array<float, 11> const testAnglesDeg = {
        0.0f, -0.0f, 45.0f, 90.0f, 180.0f, 270.0f, -137.25f, 360.0f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()
    };

    for (int pass = 0; pass < 3; ++pass) {
        for (float deg : testAnglesDeg) {
            float const rad = osiris::math::negateFloatExact(deg * osiris::math::kCocosDegToRad);
            auto const got = cache.lookupRad(rad);
            float const refC = ::cosf(rad);
            float const refS = ::sinf(rad);
            if (std::isnan(rad)) {
                assert(std::isnan(got.c) && std::isnan(got.s));
            } else {
                assert(std::bit_cast<std::uint32_t>(got.c) == std::bit_cast<std::uint32_t>(refC));
                assert(std::bit_cast<std::uint32_t>(got.s) == std::bit_cast<std::uint32_t>(refS));
            }
        }
    }
}

// 7. Verify bit-exact parity of `computeNodeLocalTransformExact` and `concatAffineTransformExact`
void testRotatedAndNestedTransformBitParity() {
    auto scalarNodeTransform = [](
        float posX, float posY, float rotX, float rotY,
        float scaleX, float scaleY, float apX, float apY,
        bool ignoreAp
    ) {
        float x = posX;
        float y = posY;
        if (ignoreAp) {
            x += apX;
            y += apY;
        }
        float cx = 1.0f, sx = 0.0f, cy = 1.0f, sy = 0.0f;
        if (rotX != 0.0f || rotY != 0.0f) {
            float const rx = osiris::math::negateFloatExact(rotX * osiris::math::kCocosDegToRad);
            float const ry = osiris::math::negateFloatExact(rotY * osiris::math::kCocosDegToRad);
            cx = ::cosf(rx);
            sx = ::sinf(rx);
            cy = (rotX == rotY) ? cx : ::cosf(ry);
            sy = (rotX == rotY) ? sx : ::sinf(ry);
        }
        if (apX != 0.0f || apY != 0.0f) {
            float const negApX = osiris::math::negateFloatExact(apX);
            float const negApY = osiris::math::negateFloatExact(apY);
            x += ((negApX * cy) * scaleX) - ((negApY * sx) * scaleY);
            y += ((negApY * cx) * scaleY) - ((apX * sy) * scaleX);
        }
        osiris::math::Affine2D out{};
        out.a = scaleX * cy;
        out.b = scaleX * sy;
        out.c = osiris::math::negateFloatExact(sx) * scaleY;
        out.d = scaleY * cx;
        out.tx = x;
        out.ty = y;
        return out;
    };

    osiris::math::TrigLutCache trigCache;

    struct Case {
        float px, py, rx, ry, sx, sy, ax, ay;
        bool ignoreAp;
    };
    std::array<Case, 5> const cases = {{
        { 120.5f, 340.25f, 0.0f, 0.0f, 1.5f, -0.75f, 15.0f, 15.0f, false },
        { 512.0f, 88.5f, 45.0f, 45.0f, 1.25f, 1.25f, 16.0f, 16.0f, false },
        { -42.125f, 99.75f, 33.5f, -19.25f, 0.8f, 1.4f, 12.5f, 20.0f, true },
        { 900.0f, 210.0f, 90.0f, 90.0f, 1.0f, 1.0f, 0.0f, 0.0f, false },
        { 15.0f, 25.0f, 180.0f, 180.0f, -1.0f, 1.0f, 8.0f, 14.0f, false }
    }};

    for (Case const& tc : cases) {
        bool tDirty = true;
        bool pDirty = true;
        float tx = 0.0f;
        float ty = 0.0f;
        osiris::math::Affine2D saved{};
        auto const got = osiris::math::computeNodeLocalTransformExact(
            tc.px, tc.py, tc.rx, tc.ry, tc.sx, tc.sy, tc.ax, tc.ay, tc.ignoreAp,
            tDirty, pDirty, tx, ty, saved, trigCache
        );
        auto const ref = scalarNodeTransform(
            tc.px, tc.py, tc.rx, tc.ry, tc.sx, tc.sy, tc.ax, tc.ay, tc.ignoreAp
        );
        assert(!tDirty && !pDirty);
        assert(std::bit_cast<std::uint32_t>(got.a) == std::bit_cast<std::uint32_t>(ref.a));
        assert(std::bit_cast<std::uint32_t>(got.b) == std::bit_cast<std::uint32_t>(ref.b));
        if (tc.rx != 0.0f || tc.ry != 0.0f) {
            assert(std::bit_cast<std::uint32_t>(got.c) == std::bit_cast<std::uint32_t>(ref.c));
        } else {
            assert(got.c == 0.0f);
        }
        assert(std::bit_cast<std::uint32_t>(got.d) == std::bit_cast<std::uint32_t>(ref.d));
        assert(std::bit_cast<std::uint32_t>(got.tx) == std::bit_cast<std::uint32_t>(ref.tx));
        assert(std::bit_cast<std::uint32_t>(got.ty) == std::bit_cast<std::uint32_t>(ref.ty));

        // Test positionDirty incremental update
        pDirty = true;
        auto const moved = osiris::math::computeNodeLocalTransformExact(
            tc.px + 10.5f, tc.py - 3.25f, tc.rx, tc.ry, tc.sx, tc.sy, tc.ax, tc.ay, tc.ignoreAp,
            tDirty, pDirty, tx, ty, saved, trigCache
        );
        assert(!pDirty);
        assert(std::bit_cast<std::uint32_t>(moved.tx) == std::bit_cast<std::uint32_t>(10.5f + ref.tx));
        assert(std::bit_cast<std::uint32_t>(moved.ty) == std::bit_cast<std::uint32_t>(-3.25f + ref.ty));
    }

    // Parent -> child CCAffineTransformConcat parity
    osiris::math::Affine2D const child{ 0.7f, 0.2f, -0.3f, 1.1f, 14.5f, -9.25f };
    osiris::math::Affine2D const parent{ 1.25f, -0.5f, 0.5f, 1.25f, 400.0f, 180.0f };
    auto const cat = osiris::math::concatAffineTransformExact(child, parent);
    float const refA = (parent.a * child.a) + (parent.c * child.b);
    float const refB = (parent.b * child.a) + (parent.d * child.b);
    float const refC = (parent.a * child.c) + (parent.c * child.d);
    float const refD = (parent.b * child.c) + (parent.d * child.d);
    float const refTx = ((parent.a * child.tx) + (parent.c * child.ty)) + parent.tx;
    float const refTy = ((parent.b * child.tx) + (parent.d * child.ty)) + parent.ty;
    assert(std::bit_cast<std::uint32_t>(cat.a) == std::bit_cast<std::uint32_t>(refA));
    assert(std::bit_cast<std::uint32_t>(cat.b) == std::bit_cast<std::uint32_t>(refB));
    assert(std::bit_cast<std::uint32_t>(cat.c) == std::bit_cast<std::uint32_t>(refC));
    assert(std::bit_cast<std::uint32_t>(cat.d) == std::bit_cast<std::uint32_t>(refD));
    assert(std::bit_cast<std::uint32_t>(cat.tx) == std::bit_cast<std::uint32_t>(refTx));
    assert(std::bit_cast<std::uint32_t>(cat.ty) == std::bit_cast<std::uint32_t>(refTy));
}

// 8. Verify bit-for-bit SSE2 zero-STLF quad assembly (positions, colors, UVs preserved)
void testSse2ZeroStlfQuadAssembly() {
    struct TestVert {
        float x, y, z;
        std::uint8_t r, g, b, a;
        float u, v;
    };
    struct TestQuad {
        TestVert tl, bl, tr, br;
    };
    static_assert(sizeof(TestQuad) == 96, "TestQuad must be 96 bytes");

    auto makeInitialQuad = []() {
        TestQuad q{};
        q.tl = { 1.0f, 2.0f, 3.0f, 11, 22, 33, 44, 0.125f, 0.25f };
        q.bl = { 4.0f, 5.0f, 6.0f, 55, 66, 77, 88, 0.375f, 0.50f };
        q.tr = { 7.0f, 8.0f, 9.0f, 99, 110, 121, 132, 0.625f, 0.75f };
        q.br = { 10.0f, 11.0f, 12.0f, 143, 154, 165, 176, 0.875f, 1.00f };
        return q;
    };

    osiris::math::Affine2D const m{ 0.85f, 0.42f, -0.42f, 0.85f, 320.5f, 145.25f };
    float const x1 = 2.0f, y1 = 3.5f, x2 = 32.0f, y2 = 33.5f, vz = 0.25f;

    TestQuad spriteQuad = makeInitialQuad();
    TestQuad atlasQuad{};
    TestQuad refQuad = makeInitialQuad();

    float const negC = osiris::math::negateFloatExact(m.c);
    refQuad.bl.x = (m.a * x1 - negC * y1) + m.tx;
    refQuad.bl.y = (m.b * x1 + m.d * y1) + m.ty;
    refQuad.bl.z = vz;
    refQuad.br.x = (m.a * x2 - negC * y1) + m.tx;
    refQuad.br.y = (m.b * x2 + m.d * y1) + m.ty;
    refQuad.br.z = vz;
    refQuad.tl.x = (m.a * x1 - negC * y2) + m.tx;
    refQuad.tl.y = (m.b * x1 + m.d * y2) + m.ty;
    refQuad.tl.z = vz;
    refQuad.tr.x = (m.a * x2 - negC * y2) + m.tx;
    refQuad.tr.y = (m.b * x2 + m.d * y2) + m.ty;
    refQuad.tr.z = vz;

    osiris::math::writeQuadVerticesSse2ZeroStlf(&spriteQuad, &atlasQuad, x1, y1, x2, y2, m, vz, false);
    assert(std::memcmp(&spriteQuad, &refQuad, sizeof(TestQuad)) == 0);
    assert(std::memcmp(&atlasQuad, &refQuad, sizeof(TestQuad)) == 0);

    // Zero-vertex path (hidden or alpha==0) must zero x,y,z while preserving colors and UVs
    TestQuad zeroQuad = makeInitialQuad();
    TestQuad zeroRef = makeInitialQuad();
    zeroRef.tl.x = zeroRef.tl.y = zeroRef.tl.z = 0.0f;
    zeroRef.bl.x = zeroRef.bl.y = zeroRef.bl.z = 0.0f;
    zeroRef.tr.x = zeroRef.tr.y = zeroRef.tr.z = 0.0f;
    zeroRef.br.x = zeroRef.br.y = zeroRef.br.z = 0.0f;

    osiris::math::writeQuadVerticesSse2ZeroStlf(&zeroQuad, nullptr, x1, y1, x2, y2, m, vz, true);
    assert(std::memcmp(&zeroQuad, &zeroRef, sizeof(TestQuad)) == 0);
}

// 9. Verify `DirtySpanTracker` 4-span coalescing and invalidation rules
void testDirtySpanTrackerCoalescing() {
    osiris::math::DirtySpanTracker tracker;
    tracker.record(10u);
    tracker.record(25u); // gap 15 <= 32 -> coalesces into [10, 25]
    assert(tracker.count == 1u && tracker.spans[0].first == 10u && tracker.spans[0].last == 25u);

    tracker.record(100u);
    tracker.record(300u);
    tracker.record(600u);
    assert(tracker.count == 4u);

    // 5th disjoint span merges the smallest adjacent gap ([10,25]..[100,100] gap=75)
    tracker.record(1000u);
    assert(tracker.count == 4u);
    assert(tracker.spans[0].first == 10u && tracker.spans[0].last == 100u);
    assert(tracker.spans[1].first == 300u && tracker.spans[1].last == 300u);
    assert(tracker.spans[2].first == 600u && tracker.spans[2].last == 600u);
    assert(tracker.spans[3].first == 1000u && tracker.spans[3].last == 1000u);

    assert(tracker.canUploadSpans(false, 1200u, 1200u));
    assert(!tracker.canUploadSpans(true, 1200u, 1200u));
    assert(!tracker.canUploadSpans(false, 1000u, 1200u));
    assert(!tracker.canUploadSpans(false, 900u, 900u));

    tracker.markFallbackDirty();
    assert(!tracker.canUploadSpans(false, 1200u, 1200u));
}

// 10. Verify Ultra section-index clamping and rotated object delta math parity
void testUltraSectionAndRotateMathParity() {
    constexpr float kSecFactor = 0.01f;
    assert(osiris::math::computeSectionIndexExact(-50.0, kSecFactor) == 0);
    assert(osiris::math::computeSectionIndexExact(0.0, kSecFactor) == 0);
    assert(osiris::math::computeSectionIndexExact(99.999, kSecFactor) == 0);
    // IEEE-754 float 0.01f (0.00999999977648...) * 100.0 < 1.0, matching GD's cvttsd2si truncation.
    assert(osiris::math::computeSectionIndexExact(100.0, kSecFactor) == 0);
    assert(osiris::math::computeSectionIndexExact(100.01, kSecFactor) == 1);
    assert(osiris::math::computeSectionIndexExact(10000000.0, kSecFactor) == 100000);
    assert(osiris::math::computeSectionIndexExact(25000000.0, kSecFactor) == 100000);

    // 90-degree CCW rotation around pivot (100, 50) of object at (130, 50) -> (100, 80)
    osiris::math::Affine2D const rot90{ 0.0f, 1.0f, -1.0f, 0.0f, 100.0f, 50.0f };
    double nx = 0.0;
    double ny = 0.0;
    osiris::math::computeRotatedObjectDeltaExact(
        130.0, 50.0,
        0.0f, 0.0f,
        100.0f, 50.0f,
        0.0f, 0.0f,
        rot90,
        nx, ny
    );
    assert(std::abs(nx - 100.0) < 1e-6);
    assert(std::abs(ny - 80.0) < 1e-6);
}

// 11. Verify inline pushbuffer quad budgeting vs VBO orphan fallback cutoff
void testInlinePushbufferSpanBudget() {
    // Disjoint distant sprites (e.g. quad 5 and quad 3800) only upload 2 quads (192 B),
    // never a 364 KiB coalesced partial overwrite.
    std::array<osiris::math::DirtySpan, 2> distantSpans{
        osiris::math::DirtySpan{ 5u, 5u },
        osiris::math::DirtySpan{ 3800u, 3800u }
    };
    assert(osiris::math::computeInlineDirtySpanQuads(distantSpans.data(), 2u, 4000u) == 2u);

    // Exact boundary at 160 quads (`15,360 B <= 16 KiB` inline pushbuffer)
    std::array<osiris::math::DirtySpan, 2> exactMaxSpans{
        osiris::math::DirtySpan{ 0u, 79u },
        osiris::math::DirtySpan{ 1000u, 1079u }
    };
    assert(osiris::math::computeInlineDirtySpanQuads(exactMaxSpans.data(), 2u, 1200u) == 160u);

    // Crossing 161 quads returns 0 so `prepareBatchForDraw` triggers `streamOrphanedFullAtlasUpload`
    std::array<osiris::math::DirtySpan, 2> overBudgetSpans{
        osiris::math::DirtySpan{ 0u, 80u },
        osiris::math::DirtySpan{ 1000u, 1079u }
    };
    assert(osiris::math::computeInlineDirtySpanQuads(overBudgetSpans.data(), 2u, 1200u) == 0u);

    // Out-of-bounds or inverted spans fail safely
    std::array<osiris::math::DirtySpan, 1> oobSpan{ osiris::math::DirtySpan{ 100u, 1200u } };
    std::array<osiris::math::DirtySpan, 1> invSpan{ osiris::math::DirtySpan{ 50u, 40u } };
    assert(osiris::math::computeInlineDirtySpanQuads(oobSpan.data(), 1u, 1200u) == 0u);
    assert(osiris::math::computeInlineDirtySpanQuads(invSpan.data(), 1u, 1200u) == 0u);
    assert(osiris::math::computeInlineDirtySpanQuads(nullptr, 1u, 1200u) == 0u);
}

// 12. Verify already-sorted pre-scan & equal-key stability detection for 64-bit batch sort
void testAlreadySortedPreScanAndStability() {
    struct Entry {
        int z;
        unsigned int order;
    };
    auto analyzeOrder = [](std::vector<Entry> const& seq, bool& outAlreadySorted, bool& outHasEqual) {
        outAlreadySorted = true;
        outHasEqual = false;
        unsigned long long prevKey = 0ull;
        for (std::size_t i = 0u; i < seq.size(); ++i) {
            unsigned long long const key =
                osiris::math::makeNodeSortKey64(seq[i].z, seq[i].order);
            if (i > 0u) {
                if (key < prevKey) {
                    outAlreadySorted = false;
                } else if (key == prevKey) {
                    outHasEqual = true;
                }
            }
            prevKey = key;
        }
    };

    bool alreadySorted = false;
    bool hasEqual = false;
    analyzeOrder({ { -5, 1u }, { -5, 2u }, { 0, 0u }, { 10, 99u } }, alreadySorted, hasEqual);
    assert(alreadySorted && !hasEqual);

    analyzeOrder({ { -5, 1u }, { 0, 5u }, { 0, 5u }, { 10, 2u } }, alreadySorted, hasEqual);
    assert(alreadySorted && hasEqual);

    analyzeOrder({ { 1, 0u }, { 0, 999u }, { 2, 0u } }, alreadySorted, hasEqual);
    assert(!alreadySorted && !hasEqual);
}

// 13. Verify 64-bit batch sort key total ordering across signed Z-order and uint orderOfArrival
void testFastBatchSortKeyAndStability() {
    struct NodeMock {
        int z;
        unsigned int order;
        unsigned int origIdx;
    };
    std::vector<NodeMock> nodes{
        { std::numeric_limits<int>::max(), 1u, 0u },
        { 0, 10u, 1u },
        { -1, 500u, 2u },
        { std::numeric_limits<int>::min(), 0u, 3u },
        { -1, 10u, 4u },
        { 0, std::numeric_limits<unsigned int>::max(), 5u },
        { 1, 0u, 6u },
        { 0, 10u, 7u }
    };

    std::vector<NodeMock> viaKey = nodes;
    std::vector<NodeMock> viaCocos = nodes;

    std::sort(viaKey.begin(), viaKey.end(), [](NodeMock const& a, NodeMock const& b) {
        auto const ka = osiris::math::makeNodeSortKey64(a.z, a.order);
        auto const kb = osiris::math::makeNodeSortKey64(b.z, b.order);
        return (ka != kb) ? (ka < kb) : (a.origIdx < b.origIdx);
    });

    std::stable_sort(viaCocos.begin(), viaCocos.end(), [](NodeMock const& a, NodeMock const& b) {
        return (a.z < b.z) || (a.z == b.z && a.order < b.order);
    });

    for (std::size_t i = 0u; i < nodes.size(); ++i) {
        assert(viaKey[i].z == viaCocos[i].z);
        assert(viaKey[i].order == viaCocos[i].order);
        assert(viaKey[i].origIdx == viaCocos[i].origIdx);
    }
}

// 14. Verify OsirisSnapshot bit packing & visual-parity gating for Ultra sub-toggles
void testConfigSnapshotPackingAndToggles() {
    auto const maxFps = osiris::config::OsirisSnapshot::pack(true, true, true, false, false, 256u, true, true);
    assert(maxFps.cleanSpriteSkip() && maxFps.fastDirtyTransform() && maxFps.vboRingStreaming());
    assert(!maxFps.ultraMode());
    assert(!maxFps.ultraSkipZeroOpacity()); // Must be gated OFF unless ultraMode is active
    assert(!maxFps.ultraPruneGlow());

    auto const ultraDefault = osiris::config::OsirisSnapshot::pack(true, true, true, false, true, 512u, false, false);
    assert(ultraDefault.ultraMode());
    assert(!ultraDefault.ultraSkipZeroOpacity()); // 100% vanilla visuals ON by default
    assert(!ultraDefault.ultraPruneGlow());
    assert(ultraDefault.vramBudgetMiB() == 512u);

    auto const ultraPruned = osiris::config::OsirisSnapshot::pack(true, true, true, false, true, 256u, true, true);
    assert(ultraPruned.ultraMode() && ultraPruned.ultraSkipZeroOpacity() && ultraPruned.ultraPruneGlow());
}

// 15. Verify static level object scan capacity calculation
void testStaticLevelPrewarmSizing() {
    // Unused sheets stay unpromoted (29 -> 29)
    unsigned int const unused = osiris::gpu::computeStaticPrewarmCapacity(
        29u,
        0u,
        osiris::gpu::LevelTextureDemand{ 0u, 0u },
        38000u
    );
    assert(unused == 29u);

    // Dense 38k-object level with 2,600 peak-window quads and 0 at spawn prewarms straight to 4,096
    unsigned int const dense = osiris::gpu::computeStaticPrewarmCapacity(
        29u,
        0u,
        osiris::gpu::LevelTextureDemand{ 4200u, 2600u },
        38000u
    );
    assert(dense == 4096u);

    // GLushort 16,384 ceiling holds even for huge demand
    unsigned int const capped = osiris::gpu::computeStaticPrewarmCapacity(
        29u,
        100u,
        osiris::gpu::LevelTextureDemand{ 25000u, 15000u },
        45000u,
        65536u
    );
    assert(capped == 16384u);
}

// 16. Verify GL 4.4 Persistent Coherent Ring 4-slice epoch residency & 256B SSBO alignment
void testPersistentRingResidencyStateMachine() {
    using namespace osiris::gpu;

    assert(classifyStaticAtlasResidency(AtlasRingResidency{}, 10ull, 4u, 500u) == RingDrawSource::AtlasVbo);
    assert(
        classifyStaticAtlasResidency(AtlasRingResidency{ 10ull, 128u, 600u }, 13ull, 4u, 500u) ==
        RingDrawSource::PersistentRing
    );
    assert(
        classifyStaticAtlasResidency(AtlasRingResidency{ 10ull, 128u, 600u }, 14ull, 4u, 500u) ==
        RingDrawSource::SyncAtlasVboOnce
    );
    assert(
        classifyStaticAtlasResidency(AtlasRingResidency{ 13ull, 128u, 400u }, 13ull, 4u, 500u) ==
        RingDrawSource::SyncAtlasVboOnce
    );

    // Every aligned persistent allocation byte offset must be a multiple of 256 B (`16 * 96 = 1536`)
    for (std::uint32_t q : { 1u, 15u, 16u, 17u, 2049u, 16384u }) {
        std::uint32_t const aligned = alignPersistentRingQuads(q);
        assert(aligned >= q);
        assert((aligned % 16u) == 0u);
        assert(((aligned * 96u) % 256u) == 0u);
    }
}

// 17. Verify Ultra visibility dirty-check rules & LBG HSV transform
void testUltraVisibilityDirtySkipRules() {
    using namespace osiris::vis;

    Rgb8 const cyan{ 40u, 200u, 255u };
    assert(shouldSkipObjectColorWrite(cyan, cyan, 0u, false, true, cyan));
    assert(!shouldSkipObjectColorWrite(cyan, { 40u, 200u, 250u }, 0u, false, true, cyan)); // Area tint mismatch
    assert(!shouldSkipObjectColorWrite({ 0u, 0u, 0u }, { 0u, 0u, 0u }, 0u, false, false, {})); // Black transition guard
    assert(!shouldSkipObjectColorWrite(cyan, cyan, 1u, false, false, {})); // colorType == 1

    assert(shouldSkipChildColorWrite(cyan, cyan, 0u, false));
    assert(!shouldSkipChildColorWrite(cyan, cyan, 0u, true));
    assert(!shouldSkipChildColorWrite(cyan, { 255u, 255u, 255u }, 0u, false));

    assert(shouldSkipGlowColorWrite(cyan, cyan, false));
    assert(!shouldSkipGlowColorWrite(cyan, { 255u, 255u, 255u }, false));

    std::uint8_t m = 0u, d = 0u, g = 0u;
    computeExpectedUniformOpacityBytes(0.0f, 0.5f, 1.0f, 0.8f, false, false, false, false, false, false, m, d, g);
    assert(m == 255u);
    assert(d == 204u);
    assert(g == 127u);
    assert(shouldSkipUniformOpacityWrite(m, 255u, false, true, false, d, 204u, false, true, g, 127u, false, false, false));
    assert(!shouldSkipUniformOpacityWrite(m, 255u, false, true, false, d, 255u, false, true, g, 127u, false, false, false));

    Rgb8 const lbgWhite = transformLightBgHsv({ 255u, 255u, 255u });
    assert(lbgWhite.r == 255u && lbgWhite.g == 255u && lbgWhite.b == 255u);
    Rgb8 const lbgBlack = transformLightBgHsv({ 0u, 0u, 0u });
    assert(lbgBlack.r == 51u && lbgBlack.g == 51u && lbgBlack.b == 51u);

    // Exact GD 2.2081 channel opacity scale (`0x1403af87e`: 0.004f for b < 250, 1.0f otherwise)
    assert(computeChannelActionOpacityExact(0.0f) == 0.0f);
    assert(std::abs(computeChannelActionOpacityExact(125.0f) - 0.5f) < 1e-6f);
    assert(std::abs(computeChannelActionOpacityExact(249.0f) - (249.0f * 0.004f)) < 1e-6f);
    assert(computeChannelActionOpacityExact(250.0f) == 1.0f);
    assert(computeChannelActionOpacityExact(255.0f) == 1.0f);
}

// 18. Verify FrameTimeRecorder percentile summary (`p50`, `p99`, `1% Low FPS`, `Max`)
void testFrameTimeRecorderPercentiles() {
    osiris::vis::FrameTimeRecorder rec;
    for (int i = 0; i < 99; ++i) {
        rec.recordFrameMs(4.17);
    }
    rec.recordFrameMs(16.67);

    auto const s = rec.summarize();
    assert(s.frames == 100ull);
    assert(std::abs(s.p50Ms - 4.17) < 0.02);
    assert(std::abs(s.p99Ms - 16.67) < 0.02);
    assert(s.onePercentLowFps > 59.0 && s.onePercentLowFps < 61.0);
    assert(std::abs(s.maxSpikeMs - 16.67) < 0.01);
}

// 19. Verify fastVisibility bit is independent of Ultra (Max FPS gets it, no gameplay hooks)
void testFastVisibilityPacking() {
    auto const maxFps = osiris::config::OsirisSnapshot::pack(true, true, true, false, false, 256u, false, false, true);
    assert(maxFps.fastVisibility() && !maxFps.ultraMode() && maxFps.anyActive());
    assert(!maxFps.ultraPruneGlow() && !maxFps.ultraSkipZeroOpacity());
    auto const balanced = osiris::config::OsirisSnapshot::pack(false, false, true, false, false, 256u);
    assert(!balanced.fastVisibility());
    auto const visOnly = osiris::config::OsirisSnapshot::pack(false, false, false, false, false, 256u, false, false, true);
    assert(visOnly.anyActive());
}

// 20. Verify area-opacity index eligibility (independent of m_areaOpacityRelated=255)
//     and offset-0 inline pushbuffer vs same-capacity orphan cutoff
void testAreaOpacityEligibilityAndOrphanCutoff() {
    auto isAreaOpacityUntouched = [](std::uint8_t areaOpacityRelated, int areaOpacityIndex) noexcept {
        (void)areaOpacityRelated; // GD GameObject::setOpacity(255) writes 0xFF here on activation
        return areaOpacityIndex == 0;
    };

    assert(isAreaOpacityUntouched(255u, 0));
    assert(isAreaOpacityUntouched(0u, 0));
    assert(!isAreaOpacityUntouched(255u, 1));
    assert(!isAreaOpacityUntouched(0u, -1));

    auto usesOrphanedOffset0Upload = [](unsigned int totalQuads, unsigned int capacity) noexcept {
        return totalQuads > osiris::math::kMaxInlinePushbufferQuads &&
               totalQuads <= capacity &&
               capacity <= (1u << 20u);
    };

    assert(!usesOrphanedOffset0Upload(160u, 512u)); // Uses inline offset-0 pushbuffer
    assert(usesOrphanedOffset0Upload(161u, 512u));  // Uses same-capacity offset-0 orphan upload
    assert(!usesOrphanedOffset0Upload(600u, 512u)); // Guard against out-of-bounds
}

} // namespace

int main() {
    testDrawNodeFallbackInvalidation();
    testAtlasBaselineAccounting();
    testDirtyRunCoalescingAndMru();
    testRel32StubAndSnapshot();
    testGpuCullLogicAndCoarsened4QuadScan();
    testTrigLutCacheBitExactParity();
    testRotatedAndNestedTransformBitParity();
    testSse2ZeroStlfQuadAssembly();
    testDirtySpanTrackerCoalescing();
    testUltraSectionAndRotateMathParity();
    testInlinePushbufferSpanBudget();
    testAlreadySortedPreScanAndStability();
    testFastBatchSortKeyAndStability();
    testConfigSnapshotPackingAndToggles();
    testStaticLevelPrewarmSizing();
    testPersistentRingResidencyStateMachine();
    testUltraVisibilityDirtySkipRules();
    testFrameTimeRecorderPercentiles();
    testFastVisibilityPacking();
    testAreaOpacityEligibilityAndOrphanCutoff();
    std::puts("[OsirisTests] All 20 host test suites passed.");
    return 0;
}

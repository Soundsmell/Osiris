#include "hooks/DrawNodeHook.hpp"
#include "hooks/CocosSymbolUtils.hpp"
#include "config/OsirisConfig.hpp"
#include "gpu/AtlasStreamOptimizer.hpp"
#include "gpu/GpuQuadCuller.hpp"

#include <Geode/Geode.hpp>
#include <Geode/loader/Hook.hpp>
#include <Geode/loader/Priority.hpp>
#include <Geode/cocos/draw_nodes/CCDrawNode.h>

#include <windows.h>
#include <GL/gl.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using namespace geode::prelude;

namespace {

// Pin `CCDrawNode` layout against shipped Win64 `libcocos2d.dll` disassembly
// (`0x180011e60`, `0x180011ee0`, `0x180011fe0`, `0x180015260`, `0x180015570`).
static_assert(offsetof(cocos2d::CCDrawNode, m_uVao) == 0x158, "unexpected CCDrawNode::m_uVao");
static_assert(offsetof(cocos2d::CCDrawNode, m_uVbo) == 0x15C, "unexpected CCDrawNode::m_uVbo");
static_assert(offsetof(cocos2d::CCDrawNode, m_uBufferCapacity) == 0x160, "unexpected CCDrawNode::m_uBufferCapacity");
static_assert(offsetof(cocos2d::CCDrawNode, m_nBufferCount) == 0x164, "unexpected CCDrawNode::m_nBufferCount");
static_assert(offsetof(cocos2d::CCDrawNode, m_pBuffer) == 0x168, "unexpected CCDrawNode::m_pBuffer");
static_assert(offsetof(cocos2d::CCDrawNode, m_sBlendFunc) == 0x170, "unexpected CCDrawNode::m_sBlendFunc");
static_assert(offsetof(cocos2d::CCDrawNode, m_bDirty) == 0x178, "unexpected CCDrawNode::m_bDirty");
static_assert(sizeof(cocos2d::ccV2F_C4B_T2F) == 20, "unexpected ccV2F_C4B_T2F stride");

constexpr char const* kDrawNodeDrawExport = "?draw@CCDrawNode@cocos2d@@UEAAXXZ";
constexpr char const* kDrawNodeDtorExport = "??1CCDrawNode@cocos2d@@UEAA@XZ";
constexpr char const* kDrawNodeDtorExportAlt = "??1CCDrawNode@cocos2d@@QEAA@XZ";
constexpr char const* kDrawNodeRenderExport = "?render@CCDrawNode@cocos2d@@AEAAXXZ";

constexpr GLenum kGlArrayBuffer = 0x8892u;
constexpr GLenum kGlDynamicDraw = 0x88E8u;

constexpr unsigned int kMinPromotedDrawVerts = 1024u;
constexpr unsigned int kMaxSafeDrawVerts = 4194304u;
constexpr std::size_t kBytesPerDrawVert = sizeof(cocos2d::ccV2F_C4B_T2F);
constexpr std::size_t kInitialTableCapacity = 64u;
static_assert(
    (kInitialTableCapacity & (kInitialTableCapacity - 1u)) == 0u,
    "kInitialTableCapacity must be power of two"
);

using DrawNodeDrawFn = void (*)(cocos2d::CCDrawNode*);
using DrawNodeDestroyFn = void (*)(cocos2d::CCDrawNode*);
using PfnGlBindBuffer = void (APIENTRY*)(GLenum, GLuint);
using PfnGlBufferData = void (APIENTRY*)(GLenum, std::ptrdiff_t, void const*, GLenum);
using PfnGlBufferSubData = void (APIENTRY*)(GLenum, std::ptrdiff_t, std::ptrdiff_t, void const*);

struct DrawNodeTrackBucket {
    cocos2d::CCDrawNode* key;
    HGLRC context;
    GLuint vbo;
    unsigned int gpuCapacityVerts;
    std::size_t accountedExtraBytes;
};

class SrwLockGuard {
public:
    explicit SrwLockGuard(SRWLOCK& lock) noexcept : m_lock(lock) {
        AcquireSRWLockExclusive(&m_lock);
    }
    ~SrwLockGuard() noexcept {
        ReleaseSRWLockExclusive(&m_lock);
    }
    SrwLockGuard(SrwLockGuard const&) = delete;
    SrwLockGuard& operator=(SrwLockGuard const&) = delete;

private:
    SRWLOCK& m_lock;
};

SRWLOCK g_lock = SRWLOCK_INIT;
DrawNodeTrackBucket* g_buckets = nullptr;
std::size_t g_bucketCap = 0u;
std::size_t g_bucketCount = 0u;
std::size_t g_extraBytes = 0u;
void const* g_mainTeb = nullptr;

HGLRC g_resolvedGlContext = nullptr;
PfnGlBindBuffer g_glBindBuffer = nullptr;
PfnGlBufferData g_glBufferData = nullptr;
PfnGlBufferSubData g_glBufferSubData = nullptr;

DrawNodeDrawFn g_drawNodeDraw = nullptr;
DrawNodeDestroyFn g_destroyDrawNode = nullptr;
void const* g_drawNodeRenderAddr = nullptr;
std::uint64_t g_expectedRenderPrologue = 0u;
bool g_renderBaselineValid = false;
bool g_hooksInstalled = false;

std::atomic<bool> g_cachedRenderUnhooked{false};
std::atomic<unsigned long long> g_skippedEmptyDraws{0ull};
std::atomic<unsigned long long> g_streamedUploads{0ull};
std::atomic<std::size_t> g_extraBytesAtomic{0u};

[[nodiscard]] bool isValidWglProc( PROC proc ) noexcept {
    auto const addr = reinterpret_cast<std::uintptr_t>(proc);
    return addr > 3u && addr != UINTPTR_MAX;
}

[[nodiscard]] std::size_t hashDrawNodePtr(cocos2d::CCDrawNode const* ptr) noexcept {
    std::uintptr_t const v = reinterpret_cast<std::uintptr_t>(ptr);
    return static_cast<std::size_t>((v * 11400714819323198485ull) >> 32u);
}

[[nodiscard]] DrawNodeTrackBucket* findBucketLocked(
    cocos2d::CCDrawNode* key,
    std::size_t* outIndex = nullptr
) noexcept {
    if (!g_buckets || g_bucketCap == 0u) {
        return nullptr;
    }
    std::size_t const mask = g_bucketCap - 1u;
    std::size_t idx = hashDrawNodePtr(key) & mask;
    for (;;) {
        DrawNodeTrackBucket& b = g_buckets[idx];
        if (b.key == key) {
            if (outIndex) {
                *outIndex = idx;
            }
            return &b;
        }
        if (b.key == nullptr) {
            return nullptr;
        }
        idx = (idx + 1u) & mask;
    }
}

[[nodiscard]] bool growTableLocked(std::size_t newCap) noexcept {
    auto* newBuckets = static_cast<DrawNodeTrackBucket*>(
        std::calloc(newCap, sizeof(DrawNodeTrackBucket))
    );
    if (!newBuckets) {
        return false;
    }

    std::size_t const mask = newCap - 1u;
    for (std::size_t i = 0u; i < g_bucketCap; ++i) {
        if (g_buckets[i].key == nullptr) {
            continue;
        }
        std::size_t idx = hashDrawNodePtr(g_buckets[i].key) & mask;
        while (newBuckets[idx].key != nullptr) {
            idx = (idx + 1u) & mask;
        }
        newBuckets[idx] = g_buckets[i];
    }

    std::free(g_buckets);
    g_buckets = newBuckets;
    g_bucketCap = newCap;
    return true;
}

[[nodiscard]] DrawNodeTrackBucket* findOrInsertBucketLocked(cocos2d::CCDrawNode* key) noexcept {
    if (DrawNodeTrackBucket* existing = findBucketLocked(key)) {
        return existing;
    }
    if (g_bucketCap == 0u) {
        if (!growTableLocked(kInitialTableCapacity)) {
            return nullptr;
        }
    } else if ((g_bucketCount + 1u) * 2u > g_bucketCap) {
        if (!growTableLocked(g_bucketCap * 2u)) {
            return nullptr;
        }
    }

    std::size_t const mask = g_bucketCap - 1u;
    std::size_t idx = hashDrawNodePtr(key) & mask;
    while (g_buckets[idx].key != nullptr) {
        if (g_buckets[idx].key == key) {
            return &g_buckets[idx];
        }
        idx = (idx + 1u) & mask;
    }

    DrawNodeTrackBucket& b = g_buckets[idx];
    b = DrawNodeTrackBucket{};
    b.key = key;
    ++g_bucketCount;
    return &b;
}

void eraseBucketAtLocked(std::size_t index) noexcept {
    std::size_t const mask = g_bucketCap - 1u;
    std::size_t i = index;
    std::size_t j = i;
    for (;;) {
        j = (j + 1u) & mask;
        if (g_buckets[j].key == nullptr) {
            break;
        }
        std::size_t const natural = hashDrawNodePtr(g_buckets[j].key) & mask;
        if (((j - natural) & mask) >= ((j - i) & mask)) {
            g_buckets[i] = g_buckets[j];
            i = j;
        }
    }
    g_buckets[i] = DrawNodeTrackBucket{};
    if (g_bucketCount > 0u) {
        --g_bucketCount;
    }
}

void updateExtraBytesLocked(
    DrawNodeTrackBucket& b,
    unsigned int vanillaCapVerts,
    unsigned int gpuCapVerts
) noexcept {
    std::size_t const newExtra = (gpuCapVerts > vanillaCapVerts)
        ? static_cast<std::size_t>(gpuCapVerts - vanillaCapVerts) * kBytesPerDrawVert
        : 0u;
    if (newExtra == b.accountedExtraBytes) {
        return;
    }
    if (newExtra > b.accountedExtraBytes) {
        g_extraBytes += (newExtra - b.accountedExtraBytes);
    } else {
        std::size_t const delta = b.accountedExtraBytes - newExtra;
        g_extraBytes = (g_extraBytes >= delta) ? (g_extraBytes - delta) : 0u;
    }
    b.accountedExtraBytes = newExtra;
    g_extraBytesAtomic.store(g_extraBytes, std::memory_order_relaxed);
}

[[nodiscard]] bool ensureGlBufferProcsForContext(HGLRC ctx) noexcept {
    if (ctx == g_resolvedGlContext && g_glBindBuffer && g_glBufferData && g_glBufferSubData) {
        return true;
    }
    PROC const rawBind = wglGetProcAddress("glBindBuffer");
    PROC const rawData = wglGetProcAddress("glBufferData");
    PROC const rawSubData = wglGetProcAddress("glBufferSubData");
    if (!isValidWglProc(rawBind) || !isValidWglProc(rawData) || !isValidWglProc(rawSubData)) {
        return false;
    }
    g_glBindBuffer = reinterpret_cast<PfnGlBindBuffer>(rawBind);
    g_glBufferData = reinterpret_cast<PfnGlBufferData>(rawData);
    g_glBufferSubData = reinterpret_cast<PfnGlBufferSubData>(rawSubData);
    g_resolvedGlContext = ctx;
    return true;
}

void refreshDrawNodeIntegrityImpl() noexcept {
    if (!g_hooksInstalled || !g_renderBaselineValid) {
        g_cachedRenderUnhooked.store(false, std::memory_order_relaxed);
        return;
    }
    bool const ok =
        osiris::hooks::readPrologue8(g_drawNodeRenderAddr) == g_expectedRenderPrologue;
    g_cachedRenderUnhooked.store(ok, std::memory_order_relaxed);
}

void releaseDrawNodeTracking(cocos2d::CCDrawNode* node) noexcept {
    if (!node) {
        return;
    }
    SrwLockGuard guard(g_lock);
    std::size_t idx = 0u;
    DrawNodeTrackBucket* bucket = findBucketLocked(node, &idx);
    if (!bucket) {
        return;
    }
    if (bucket->accountedExtraBytes != 0u) {
        g_extraBytes = (g_extraBytes >= bucket->accountedExtraBytes)
            ? (g_extraBytes - bucket->accountedExtraBytes)
            : 0u;
        g_extraBytesAtomic.store(g_extraBytes, std::memory_order_relaxed);
    }
    eraseBucketAtLocked(idx);
}

void fallbackToVanillaDrawNodeDraw(cocos2d::CCDrawNode* node) {
    // If `node->m_bDirty` is still set, vanilla `CCDrawNode::render` (`0x180015570`)
    // will reallocate `node->m_uVbo` to `node->m_uBufferCapacity * 20` bytes with
    // `GL_STREAM_DRAW`, invalidating any larger promoted `gpuCapacityVerts` we
    // previously recorded. Drop tracking first so a later re-enable never calls
    // `glBufferSubData` beyond the shrunk VBO size.
    if (node->m_bDirty) {
        releaseDrawNodeTracking(node);
    }
    g_drawNodeDraw(node);
}

void GEODE_CDECL_CALL onDrawNodeDraw(cocos2d::CCDrawNode* node) {
    if (!node) {
        return;
    }

    auto const cfg = osiris::config::OsirisConfig::get().snapshot();
    if (!cfg.vboRingStreaming() ||
        !g_cachedRenderUnhooked.load(std::memory_order_relaxed)) {
        fallbackToVanillaDrawNodeDraw(node);
        return;
    }

    // Vanilla `CCDrawNode::draw` (`0x180012080`) + `render` (`0x180015570`) binds
    // shaders, reallocates `m_uBufferCapacity * 20` bytes via `glBufferData(...,
    // GL_STREAM_DRAW)`, and issues `glDrawArrays(GL_TRIANGLES, 0, 0)` even when
    // cleared (`m_nBufferCount == 0`). Returning early draws the exact same 0
    // triangles while keeping `m_bDirty` intact for future non-empty frames.
    int const activeVertsSigned = node->m_nBufferCount;
    if (activeVertsSigned <= 0) {
        g_skippedEmptyDraws.store(
            g_skippedEmptyDraws.load(std::memory_order_relaxed) + 1ull,
            std::memory_order_relaxed
        );
        return;
    }

    if (node->m_bDirty) {
        unsigned int const activeVerts = static_cast<unsigned int>(activeVertsSigned);
        unsigned int const vanillaCapVerts = node->m_uBufferCapacity;
        unsigned int const neededVerts =
            (vanillaCapVerts > activeVerts) ? vanillaCapVerts : activeVerts;

        if (node->m_uVbo == 0u ||
            node->m_pBuffer == nullptr ||
            neededVerts > kMaxSafeDrawVerts ||
            (g_mainTeb != nullptr && NtCurrentTeb() != g_mainTeb)) {
            fallbackToVanillaDrawNodeDraw(node);
            return;
        }

        HGLRC const curCtx = wglGetCurrentContext();
        if (curCtx == nullptr || !ensureGlBufferProcsForContext(curCtx)) {
            fallbackToVanillaDrawNodeDraw(node);
            return;
        }

        std::size_t const atlasExtraBytes =
            osiris::gpu::extraPreallocatedBytes() + osiris::gpu::extraGpuCullBytes();
        bool needRealloc = false;
        bool bucketAllocFailed = false;
        unsigned int targetCapVerts = neededVerts;

        {
            SrwLockGuard guard(g_lock);
            DrawNodeTrackBucket* bucket = findOrInsertBucketLocked(node);
            if (!bucket) {
                bucketAllocFailed = true;
            } else if (bucket->context != curCtx ||
                       bucket->vbo != node->m_uVbo ||
                       bucket->gpuCapacityVerts < neededVerts) {
                needRealloc = true;
                unsigned int const floorTarget =
                    (neededVerts < kMinPromotedDrawVerts)
                        ? kMinPromotedDrawVerts
                        : neededVerts;
                unsigned int promoted = std::bit_ceil(floorTarget);
                if (promoted == 0u || promoted > kMaxSafeDrawVerts) {
                    promoted = kMaxSafeDrawVerts;
                }

                std::size_t const curBucketExtra = bucket->accountedExtraBytes;
                std::size_t const drawBaseExtra = (g_extraBytes >= curBucketExtra)
                    ? (g_extraBytes - curBucketExtra)
                    : 0u;
                std::size_t const combinedBaseExtra = drawBaseExtra + atlasExtraBytes;
                std::size_t const budgetBytes = cfg.vramBudgetBytes();

                while (promoted > neededVerts) {
                    std::size_t const candExtra = (promoted > vanillaCapVerts)
                        ? static_cast<std::size_t>(promoted - vanillaCapVerts) * kBytesPerDrawVert
                        : 0u;
                    if (combinedBaseExtra + candExtra <= budgetBytes) {
                        break;
                    }
                    promoted >>= 1u;
                }
                targetCapVerts = std::max(promoted, neededVerts);
                bucket->context = curCtx;
                bucket->vbo = node->m_uVbo;
                bucket->gpuCapacityVerts = targetCapVerts;
                updateExtraBytesLocked(*bucket, vanillaCapVerts, targetCapVerts);
            } else {
                targetCapVerts = bucket->gpuCapacityVerts;
                updateExtraBytesLocked(*bucket, vanillaCapVerts, targetCapVerts);
            }
        }

        if (bucketAllocFailed) {
            g_drawNodeDraw(node);
            return;
        }

        g_glBindBuffer(kGlArrayBuffer, node->m_uVbo);
        if (needRealloc) {
            auto const allocBytes =
                static_cast<std::ptrdiff_t>(targetCapVerts) *
                static_cast<std::ptrdiff_t>(kBytesPerDrawVert);
            g_glBufferData(kGlArrayBuffer, allocBytes, nullptr, kGlDynamicDraw);
        }
        auto const activeBytes =
            static_cast<std::ptrdiff_t>(activeVerts) *
            static_cast<std::ptrdiff_t>(kBytesPerDrawVert);
        g_glBufferSubData(kGlArrayBuffer, 0, activeBytes, node->m_pBuffer);
        g_glBindBuffer(kGlArrayBuffer, 0u);

        node->m_bDirty = false;
        g_streamedUploads.store(
            g_streamedUploads.load(std::memory_order_relaxed) + 1ull,
            std::memory_order_relaxed
        );
    }

    g_drawNodeDraw(node);
}

void GEODE_CDECL_CALL onDestroyDrawNode(cocos2d::CCDrawNode* node) {
    releaseDrawNodeTracking(node);
    g_destroyDrawNode(node);
}

} // namespace

namespace osiris::hooks {

void installDrawNodeHook() {
    if (g_hooksInstalled) {
        return;
    }

    g_mainTeb = NtCurrentTeb();
    ModuleSectionCache::get().initializeKnownModules();

    auto* drawAddr = resolveCocosExport({ kDrawNodeDrawExport });
    auto* dtorAddr = resolveCocosExport({ kDrawNodeDtorExport, kDrawNodeDtorExportAlt });
    auto* renderAddr = resolveCocosExport({ kDrawNodeRenderExport });

    if (!drawAddr || !dtorAddr || !renderAddr) {
        log::warn(
            "[Osiris] Required CCDrawNode exports unavailable (draw={}, ~CCDrawNode={}, render={}); "
            "CCDrawNode VBO streaming is off.",
            drawAddr,
            dtorAddr,
            renderAddr
        );
        return;
    }

    if (looksLikeDetourJump(renderAddr)) {
        log::warn(
            "[Osiris] CCDrawNode::render is already hooked; CCDrawNode VBO streaming stays off."
        );
        return;
    }

    g_drawNodeDraw = reinterpret_cast<DrawNodeDrawFn>(drawAddr);
    g_destroyDrawNode = reinterpret_cast<DrawNodeDestroyFn>(dtorAddr);
    g_drawNodeRenderAddr = renderAddr;
    g_expectedRenderPrologue = readPrologue8(renderAddr);
    g_renderBaselineValid = (g_expectedRenderPrologue != 0u);

    auto dtorHook = Hook::create(
        dtorAddr,
        &onDestroyDrawNode,
        "cocos2d::CCDrawNode::~CCDrawNode",
        tulip::hook::TulipConvention::Thiscall,
        tulip::hook::HookMetadata{ .m_priority = Priority::VeryEarly }
    );

    auto dtorRes = Mod::get()->claimHook(dtorHook);
    if (!dtorRes) {
        log::warn("[Osiris] Could not install ~CCDrawNode hook: {}", dtorRes.unwrapErr());
        return;
    }
    Hook* claimedDtorHook = dtorRes.unwrap();

    auto drawHook = Hook::create(
        drawAddr,
        &onDrawNodeDraw,
        "cocos2d::CCDrawNode::draw",
        tulip::hook::TulipConvention::Thiscall,
        tulip::hook::HookMetadata{ .m_priority = Priority::Replace }
    );

    if (auto drawRes = Mod::get()->claimHook(drawHook); !drawRes) {
        (void)Mod::get()->disownHook(claimedDtorHook);
        log::warn("[Osiris] Could not install CCDrawNode::draw hook: {}", drawRes.unwrapErr());
        return;
    }

    g_hooksInstalled = true;
    refreshDrawNodeIntegrityImpl();
    log::info(
        "[Osiris] CCDrawNode persistent VBO streamer installed (draw={}, ~CCDrawNode={}).",
        drawAddr,
        dtorAddr
    );
}

void refreshDrawNodeTargetIntegrity() noexcept {
    refreshDrawNodeIntegrityImpl();
}

void syncDrawNodeResourcePolicy(config::OsirisSnapshot policy) noexcept {
    if (policy.vboRingStreaming()) {
        return;
    }
    SrwLockGuard guard(g_lock);
    if (g_buckets && g_bucketCap != 0u) {
        std::memset(g_buckets, 0, g_bucketCap * sizeof(DrawNodeTrackBucket));
    }
    g_bucketCount = 0u;
    g_extraBytes = 0u;
    g_extraBytesAtomic.store(0u, std::memory_order_relaxed);
}

unsigned long long skippedEmptyDrawNodeCount() noexcept {
    return g_skippedEmptyDraws.load(std::memory_order_relaxed);
}

unsigned long long streamedDrawNodeUploadCount() noexcept {
    return g_streamedUploads.load(std::memory_order_relaxed);
}

std::size_t extraDrawNodePreallocatedBytes() noexcept {
    return g_extraBytesAtomic.load(std::memory_order_relaxed);
}

} // namespace osiris::hooks

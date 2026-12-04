#include "gpu/AtlasStreamOptimizer.hpp"
#include "gpu/GpuQuadCuller.hpp"
#include "hooks/DrawNodeHook.hpp"

#include <Geode/Geode.hpp>
#include <Geode/binding/GameObject.hpp>
#include <Geode/binding/PlayLayer.hpp>
#include <Geode/cocos/base_nodes/CCNode.h>
#include <Geode/cocos/cocoa/CCArray.h>
#include <Geode/cocos/label_nodes/CCLabelBMFont.h>
#include <Geode/cocos/sprite_nodes/CCSprite.h>
#include <Geode/cocos/sprite_nodes/CCSpriteBatchNode.h>
#include <Geode/cocos/support/data_support/ccCArray.h>
#include <Geode/cocos/textures/CCTexture2D.h>
#include <Geode/cocos/textures/CCTextureAtlas.h>

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace geode::prelude;

namespace osiris::gpu {
namespace {

// `CCTextureAtlas` indexes 4 vertices per quad using 16-bit `GL_UNSIGNED_SHORT`
// (`libcocos2d.dll` `0x1800a6dc8`, `0x1800a642e`), so `16384 * 4 = 65536` is
// the exact maximum quad capacity before 16-bit vertex index wrap-around.
constexpr unsigned int kMaxSafeUshortQuads = 16384u;
constexpr unsigned int kMinGameplayGrowthTrigger = 16u;
constexpr unsigned int kBaseGameplayFloorQuads = 256u;
constexpr unsigned int kMediumLevelFloorQuads = 1024u;
constexpr unsigned int kDenseLevelFloorQuads = 2048u;
constexpr int kMaxScanSections = 4096;
constexpr std::size_t kSlidingWindowSections = 16u;

constexpr std::size_t kInitialTableCapacity = 256u;
static_assert(
    (kInitialTableCapacity & (kInitialTableCapacity - 1u)) == 0u,
    "kInitialTableCapacity must be a power of two"
);

static_assert(
    sizeof(cocos2d::ccV3F_C4B_T2F_Quad) == 96,
    "unexpected ccV3F_C4B_T2F_Quad layout"
);
static_assert(
    offsetof(cocos2d::CCTextureAtlas, m_uTotalQuads) == 0x4C,
    "unexpected CCTextureAtlas::m_uTotalQuads offset"
);
static_assert(
    offsetof(cocos2d::CCTextureAtlas, m_uCapacity) == 0x50,
    "unexpected CCTextureAtlas::m_uCapacity offset"
);

// Combined per-quad GPU + CPU backing footprint (`96B` quad + `12B` 6xGLushort indices).
constexpr std::size_t kBytesPerAtlasQuad =
    sizeof(cocos2d::ccV3F_C4B_T2F_Quad) + (6u * sizeof(GLushort));

struct AtlasTrackBucket {
    cocos2d::CCTextureAtlas* key;
    unsigned int floorQuads;
    unsigned int vanillaDemandQuads;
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

// POD / C-heap globals guarded by SRWLOCK_INIT so destructor hooks firing
// during CRT process teardown never touch destroyed C++ objects.
SRWLOCK g_lock = SRWLOCK_INIT;
AtlasTrackBucket* g_buckets = nullptr;
std::size_t g_bucketCap = 0u;
std::size_t g_bucketCount = 0u;
std::size_t g_extraBytes = 0u;
void const* g_mainTeb = nullptr;

std::atomic<unsigned long long> g_prewarmPromotions{0ull};
std::atomic<unsigned long long> g_midRunPromotions{0ull};
std::atomic<unsigned long long> g_budgetSkips{0ull};
std::atomic<std::size_t> g_trackedAtlasesAtomic{0u};
std::atomic<std::size_t> g_extraBytesAtomic{0u};
thread_local bool t_inPrewarmResize = false;

class ScopedPrewarmGuard {
public:
    ScopedPrewarmGuard() noexcept : m_prev(t_inPrewarmResize) {
        t_inPrewarmResize = true;
    }
    ~ScopedPrewarmGuard() noexcept {
        t_inPrewarmResize = m_prev;
    }
    ScopedPrewarmGuard(ScopedPrewarmGuard const&) = delete;
    ScopedPrewarmGuard& operator=(ScopedPrewarmGuard const&) = delete;

private:
    bool m_prev;
};

[[nodiscard]] std::size_t hashAtlasPtr(cocos2d::CCTextureAtlas const* ptr) noexcept {
    std::uintptr_t const v = reinterpret_cast<std::uintptr_t>(ptr);
    return static_cast<std::size_t>((v * 11400714819323198485ull) >> 32u);
}

[[nodiscard]] AtlasTrackBucket* findBucketLocked(
    cocos2d::CCTextureAtlas* key,
    std::size_t* outIndex = nullptr
) noexcept {
    if (!g_buckets || g_bucketCap == 0u) {
        return nullptr;
    }
    std::size_t const mask = g_bucketCap - 1u;
    std::size_t idx = hashAtlasPtr(key) & mask;
    for (;;) {
        AtlasTrackBucket& b = g_buckets[idx];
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
    auto* newBuckets = static_cast<AtlasTrackBucket*>(
        std::calloc(newCap, sizeof(AtlasTrackBucket))
    );
    if (!newBuckets) {
        return false;
    }

    std::size_t const mask = newCap - 1u;
    for (std::size_t i = 0u; i < g_bucketCap; ++i) {
        if (g_buckets[i].key == nullptr) {
            continue;
        }
        std::size_t idx = hashAtlasPtr(g_buckets[i].key) & mask;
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

[[nodiscard]] AtlasTrackBucket* findOrInsertBucketLocked(
    cocos2d::CCTextureAtlas* key,
    unsigned int initialDemandQuads
) noexcept {
    if (AtlasTrackBucket* existing = findBucketLocked(key)) {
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
    std::size_t idx = hashAtlasPtr(key) & mask;
    while (g_buckets[idx].key != nullptr) {
        if (g_buckets[idx].key == key) {
            return &g_buckets[idx];
        }
        idx = (idx + 1u) & mask;
    }

    AtlasTrackBucket& b = g_buckets[idx];
    b = AtlasTrackBucket{};
    b.key = key;
    b.vanillaDemandQuads = initialDemandQuads;
    ++g_bucketCount;
    g_trackedAtlasesAtomic.store(g_bucketCount, std::memory_order_relaxed);
    return &b;
}

void updateBucketExtraAccountingLocked(
    AtlasTrackBucket& b,
    unsigned int actualCapacity
) noexcept {
    std::size_t const newExtra = (actualCapacity > b.vanillaDemandQuads)
        ? static_cast<std::size_t>(actualCapacity - b.vanillaDemandQuads) * kBytesPerAtlasQuad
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

void eraseBucketAtLocked(std::size_t index) noexcept {
    std::size_t const mask = g_bucketCap - 1u;
    std::size_t i = index;
    std::size_t j = i;
    for (;;) {
        j = (j + 1u) & mask;
        if (g_buckets[j].key == nullptr) {
            break;
        }
        std::size_t const natural = hashAtlasPtr(g_buckets[j].key) & mask;
        if (((j - natural) & mask) >= ((j - i) & mask)) {
            g_buckets[i] = g_buckets[j];
            i = j;
        }
    }
    g_buckets[i] = AtlasTrackBucket{};
    if (g_bucketCount > 0u) {
        --g_bucketCount;
    }
    g_trackedAtlasesAtomic.store(g_bucketCount, std::memory_order_relaxed);
}

[[nodiscard]] unsigned int selectLevelFloorQuads(unsigned int objectCount) noexcept {
    if (objectCount >= 15000u) {
        return kDenseLevelFloorQuads;
    }
    if (objectCount >= 2000u) {
        return kMediumLevelFloorQuads;
    }
    return kBaseGameplayFloorQuads;
}

void appendUniqueGameplayBatch(
    cocos2d::CCSpriteBatchNode* batch,
    std::vector<cocos2d::CCSpriteBatchNode*>& outBatches
) {
    if (!batch || !batch->getTextureAtlas()) {
        return;
    }
    if (geode::cast::typeinfo_cast<cocos2d::CCLabelBMFont*>(batch) != nullptr) {
        return;
    }
    if (std::find(outBatches.begin(), outBatches.end(), batch) == outBatches.end()) {
        outBatches.push_back(batch);
    }
}

void scanLayerBatchesShallow(
    cocos2d::CCNode* root,
    int depth,
    std::vector<cocos2d::CCSpriteBatchNode*>& outBatches
) {
    if (!root || depth > 6) {
        return;
    }
    cocos2d::CCArray* children = root->getChildren();
    if (!children || !children->data || children->data->num == 0u) {
        return;
    }

    unsigned int const count = children->data->num;
    cocos2d::CCObject** arr = children->data->arr;
    for (unsigned int i = 0u; i < count; ++i) {
        auto* obj = arr[i];
        if (!obj) {
            break;
        }
        if (auto* batch = geode::cast::typeinfo_cast<cocos2d::CCSpriteBatchNode*>(obj)) {
            appendUniqueGameplayBatch(batch, outBatches);
            continue;
        }
        // Skip sprites/GameObjects so container discovery never walks level objects.
        if (geode::cast::typeinfo_cast<cocos2d::CCSprite*>(obj) != nullptr) {
            continue;
        }
        if (depth < 6) {
            if (auto* childNode = geode::cast::typeinfo_cast<cocos2d::CCNode*>(obj)) {
                scanLayerBatchesShallow(childNode, depth + 1, outBatches);
            }
        }
    }
}

struct TextureScanEntry {
    cocos2d::CCTexture2D* tex{nullptr};
    LevelTextureDemand demand{};
    std::vector<std::uint16_t> sectionCounts{};
};

void recordTextureSectionHit(
    std::vector<TextureScanEntry>& entries,
    cocos2d::CCTexture2D* tex,
    int sec
) {
    if (!tex) {
        return;
    }
    TextureScanEntry* target = nullptr;
    for (TextureScanEntry& e : entries) {
        if (e.tex == tex) {
            target = &e;
            break;
        }
    }
    if (!target) {
        entries.push_back(TextureScanEntry{});
        target = &entries.back();
        target->tex = tex;
        target->sectionCounts.reserve(512u);
    }
    ++target->demand.totalQuads;
    auto const idx = static_cast<std::size_t>(sec);
    if (idx >= target->sectionCounts.size()) {
        target->sectionCounts.resize(idx + 1u, 0u);
    }
    if (target->sectionCounts[idx] < UINT16_MAX) {
        ++target->sectionCounts[idx];
    }
}

[[nodiscard]] cocos2d::CCTexture2D* findGlowBatchTexture(PlayLayer* pl) noexcept {
    cocos2d::CCSpriteBatchNode* const candidates[] = {
        pl->m_glowLayerB1,
        pl->m_glowLayerB2,
        pl->m_glowLayerB3,
        pl->m_glowLayerB4,
        pl->m_glowLayerB5,
        pl->m_glowLayerT1,
        pl->m_glowLayerT2,
        pl->m_glowLayerT3,
        pl->m_glowLayerT4
    };
    for (cocos2d::CCSpriteBatchNode* node : candidates) {
        if (node) {
            if (auto* atlas = node->getTextureAtlas(); atlas && atlas->m_pTexture) {
                return atlas->m_pTexture;
            }
            if (auto* tex = node->getTexture()) {
                return tex;
            }
        }
    }
    return nullptr;
}

[[nodiscard]] LevelTextureDemand lookupTextureDemand(
    std::vector<TextureScanEntry> const& entries,
    cocos2d::CCTexture2D* tex
) noexcept {
    if (!tex) {
        return {};
    }
    for (TextureScanEntry const& e : entries) {
        if (e.tex == tex) {
            return e.demand;
        }
    }
    return {};
}

} // namespace

void initializeMainThread() noexcept {
    g_mainTeb = NtCurrentTeb();
}

bool isPrewarmResizeActive() noexcept {
    return t_inPrewarmResize;
}

void prewarmPlayLayerBatches(PlayLayer* playLayer, config::OsirisSnapshot policy) noexcept {
    if (!playLayer || !policy.vboRingStreaming()) {
        return;
    }
    if (g_mainTeb != nullptr && NtCurrentTeb() != g_mainTeb) {
        return;
    }

    unsigned int objectCount = 0u;
    if (playLayer->m_objects && playLayer->m_objects->data) {
        objectCount = playLayer->m_objects->data->num;
    }
    unsigned int const floorQuads = selectLevelFloorQuads(objectCount);

    std::vector<cocos2d::CCSpriteBatchNode*> batches;
    batches.reserve(192u);

    if (cocos2d::CCArray* batchNodes = playLayer->m_batchNodes;
        batchNodes && batchNodes->data && batchNodes->data->num > 0u) {
        unsigned int const batchCount = batchNodes->data->num;
        cocos2d::CCObject** batchArr = batchNodes->data->arr;
        for (unsigned int i = 0u; i < batchCount; ++i) {
            auto* node = batchArr[i];
            if (!node) {
                break;
            }
            if (auto* batch = geode::cast::typeinfo_cast<cocos2d::CCSpriteBatchNode*>(node)) {
                appendUniqueGameplayBatch(batch, batches);
            }
        }
    }

    scanLayerBatchesShallow(playLayer->m_objectLayer, 0, batches);
    scanLayerBatchesShallow(playLayer->m_inShaderObjectLayer, 0, batches);
    scanLayerBatchesShallow(playLayer->m_aboveShaderObjectLayer, 0, batches);

    if (batches.empty()) {
        return;
    }

    // Static scan of all level objects once at setupHasCompleted() to compute per-texture
    // total demand and 16-section sliding-window peak density.
    std::vector<TextureScanEntry> texEntries;
    texEntries.reserve(16u);
    if (playLayer->m_objects && playLayer->m_objects->data && playLayer->m_objects->data->num > 0u) {
        cocos2d::CCTexture2D* const glowBatchTex = findGlowBatchTexture(playLayer);
        unsigned int const count = playLayer->m_objects->data->num;
        cocos2d::CCObject** arr = playLayer->m_objects->data->arr;
        for (unsigned int i = 0u; i < count; ++i) {
            auto* obj = static_cast<GameObject*>(arr[i]);
            if (!obj) {
                break;
            }
            int sec = static_cast<int>(obj->m_positionX * 0.01);
            sec = std::clamp(sec, 0, kMaxScanSections - 1);

            if (auto* mainTex = obj->getTexture()) {
                recordTextureSectionHit(texEntries, mainTex, sec);
            }
            if (obj->m_colorSprite) {
                if (auto* detailTex = obj->m_colorSprite->getTexture()) {
                    recordTextureSectionHit(texEntries, detailTex, sec);
                }
            }
            if (obj->m_glowSprite) {
                if (auto* glowTex = obj->m_glowSprite->getTexture()) {
                    recordTextureSectionHit(texEntries, glowTex, sec);
                }
            } else if (!obj->m_hasNoGlow && glowBatchTex != nullptr) {
                recordTextureSectionHit(texEntries, glowBatchTex, sec);
            }
        }

        for (TextureScanEntry& e : texEntries) {
            std::size_t const n = e.sectionCounts.size();
            std::uint32_t windowSum = 0u;
            std::uint32_t peak = 0u;
            for (std::size_t s = 0u; s < n; ++s) {
                windowSum += e.sectionCounts[s];
                if (s >= kSlidingWindowSections) {
                    windowSum -= e.sectionCounts[s - kSlidingWindowSections];
                }
                if (windowSum > peak) {
                    peak = windowSum;
                }
            }
            e.demand.peakWindowQuads = peak;
        }
    }

    // 1. Register every gameplay batch atlas and prioritize batches with initial quads
    //    or highest peak demand.
    {
        SrwLockGuard guard(g_lock);
        for (cocos2d::CCSpriteBatchNode* batch : batches) {
            cocos2d::CCTextureAtlas* atlas = batch->getTextureAtlas();
            if (!atlas) {
                continue;
            }
            cocos2d::CCTexture2D* tex = atlas->m_pTexture ? atlas->m_pTexture : batch->getTexture();
            LevelTextureDemand const demand = lookupTextureDemand(texEntries, tex);
            unsigned int const activeQuads = std::max(atlas->m_uTotalQuads, batch->getChildrenCount());
            if (AtlasTrackBucket* bucket = findOrInsertBucketLocked(atlas, atlas->m_uCapacity)) {
                if (demand.totalQuads > 0u || activeQuads > 0u) {
                    if (floorQuads > bucket->floorQuads) {
                        bucket->floorQuads = floorQuads;
                    }
                }
            }
        }
    }

    struct BatchPlanItem {
        cocos2d::CCSpriteBatchNode* batch;
        LevelTextureDemand demand;
        unsigned int activeQuads;
    };
    std::vector<BatchPlanItem> plan;
    plan.reserve(batches.size());
    for (cocos2d::CCSpriteBatchNode* batch : batches) {
        cocos2d::CCTextureAtlas* atlas = batch->getTextureAtlas();
        if (!atlas) {
            continue;
        }
        cocos2d::CCTexture2D* tex = atlas->m_pTexture ? atlas->m_pTexture : batch->getTexture();
        plan.push_back(BatchPlanItem{
            batch,
            lookupTextureDemand(texEntries, tex),
            std::max(atlas->m_uTotalQuads, batch->getChildrenCount())
        });
    }

    std::sort(plan.begin(), plan.end(), [](BatchPlanItem const& a, BatchPlanItem const& b) noexcept {
        bool const aActive = (a.activeQuads > 0u);
        bool const bActive = (b.activeQuads > 0u);
        if (aActive != bActive) {
            return aActive;
        }
        if (a.demand.peakWindowQuads != b.demand.peakWindowQuads) {
            return a.demand.peakWindowQuads > b.demand.peakWindowQuads;
        }
        return a.demand.totalQuads > b.demand.totalQuads;
    });

    std::size_t const budgetBytes = policy.vramBudgetBytes();
    for (BatchPlanItem const& item : plan) {
        cocos2d::CCTextureAtlas* atlas = item.batch->getTextureAtlas();
        if (!atlas) {
            continue;
        }
        unsigned int const cap = atlas->m_uCapacity;
        unsigned int targetCap = computeStaticPrewarmCapacity(
            cap,
            item.activeQuads,
            item.demand,
            objectCount,
            kMaxSafeUshortQuads
        );
        if (targetCap <= cap) {
            continue;
        }

        std::size_t const usedElsewhere =
            extraPreallocatedBytes() +
            osiris::hooks::extraDrawNodePreallocatedBytes() +
            extraGpuCullBytes();

        while (targetCap > cap) {
            std::size_t const addedBytes =
                static_cast<std::size_t>(targetCap - cap) * kBytesPerAtlasQuad;
            if (usedElsewhere + addedBytes <= budgetBytes) {
                break;
            }
            targetCap >>= 1u;
        }
        if (targetCap <= cap) {
            g_budgetSkips.store(
                g_budgetSkips.load(std::memory_order_relaxed) + 1ull,
                std::memory_order_relaxed
            );
            continue;
        }

        notifyBeforeAtlasResize(atlas);
        ScopedPrewarmGuard guard;
        (void)atlas->resizeCapacity(targetCap);
    }
}

unsigned int computePromotedCapacity(
    cocos2d::CCTextureAtlas* atlas,
    unsigned int requestedCapacity,
    bool isPrewarm
) noexcept {
    if (!atlas || requestedCapacity <= atlas->m_uCapacity) {
        return requestedCapacity;
    }
    if (!isPrewarm && requestedCapacity >= kMaxSafeUshortQuads) {
        return requestedCapacity;
    }

    config::OsirisSnapshot const cfg = config::OsirisConfig::get().snapshot();
    if (!cfg.vboRingStreaming()) {
        return requestedCapacity;
    }

    if (g_mainTeb != nullptr && NtCurrentTeb() != g_mainTeb) {
        return requestedCapacity;
    }

    bool const inPlayLayer = (PlayLayer::get() != nullptr);

    std::size_t const drawNodeAndCullExtraBytes =
        osiris::hooks::extraDrawNodePreallocatedBytes() + extraGpuCullBytes();

    SrwLockGuard guard(g_lock);
    AtlasTrackBucket const* bucket = findBucketLocked(atlas);

    unsigned int candidate = 0u;
    if (isPrewarm) {
        unsigned int const cappedReq =
            (requestedCapacity > kMaxSafeUshortQuads) ? kMaxSafeUshortQuads : requestedCapacity;
        candidate = std::bit_ceil(cappedReq);
        if (candidate == 0u || candidate > kMaxSafeUshortQuads) {
            candidate = kMaxSafeUshortQuads;
        }
        if (candidate <= atlas->m_uCapacity) {
            return atlas->m_uCapacity;
        }
    } else {
        unsigned int floorQuads = 0u;
        if (bucket && bucket->floorQuads != 0u) {
            floorQuads = bucket->floorQuads;
        } else if (inPlayLayer && requestedCapacity > kMinGameplayGrowthTrigger) {
            floorQuads = kBaseGameplayFloorQuads;
        } else {
            return requestedCapacity;
        }

        unsigned int const baseTarget =
            (requestedCapacity < floorQuads) ? floorQuads : requestedCapacity;
        candidate = std::bit_ceil(baseTarget);
        if (candidate == 0u || candidate > kMaxSafeUshortQuads) {
            candidate = kMaxSafeUshortQuads;
        }
        if (candidate <= requestedCapacity) {
            return requestedCapacity;
        }
    }

    std::size_t const currentBucketExtra = bucket ? bucket->accountedExtraBytes : 0u;
    std::size_t const atlasBaseExtra =
        (g_extraBytes >= currentBucketExtra) ? (g_extraBytes - currentBucketExtra) : 0u;
    std::size_t const baseTotalExtra = atlasBaseExtra + drawNodeAndCullExtraBytes;
    unsigned int const minAccepted = isPrewarm ? atlas->m_uCapacity : requestedCapacity;
    unsigned int const demandBaseline = isPrewarm
        ? (bucket ? bucket->vanillaDemandQuads : atlas->m_uCapacity)
        : ((bucket && bucket->vanillaDemandQuads > requestedCapacity)
            ? bucket->vanillaDemandQuads
            : requestedCapacity);
    std::size_t const budgetBytes = cfg.vramBudgetBytes();

    while (candidate > minAccepted) {
        std::size_t const candidateExtra = (candidate > demandBaseline)
            ? static_cast<std::size_t>(candidate - demandBaseline) * kBytesPerAtlasQuad
            : 0u;
        if (baseTotalExtra + candidateExtra <= budgetBytes) {
            return candidate;
        }
        candidate >>= 1u;
    }

    return minAccepted;
}

void commitAtlasResize(
    cocos2d::CCTextureAtlas* atlas,
    unsigned int preResizeCapacity,
    unsigned int vanillaRequestedCapacity,
    unsigned int actualCapacity,
    bool isPrewarm
) noexcept {
    if (!atlas) {
        return;
    }

    SrwLockGuard guard(g_lock);
    AtlasTrackBucket* bucket = (actualCapacity > vanillaRequestedCapacity)
        ? findOrInsertBucketLocked(atlas, preResizeCapacity)
        : findBucketLocked(atlas);
    if (!bucket) {
        return;
    }

    if (!isPrewarm) {
        if (vanillaRequestedCapacity > bucket->vanillaDemandQuads) {
            bucket->vanillaDemandQuads = vanillaRequestedCapacity;
        } else if (actualCapacity < bucket->vanillaDemandQuads) {
            bucket->vanillaDemandQuads = actualCapacity;
        }
    }
    updateBucketExtraAccountingLocked(*bucket, actualCapacity);

    if (actualCapacity > vanillaRequestedCapacity) {
        auto& counter = isPrewarm ? g_prewarmPromotions : g_midRunPromotions;
        counter.store(
            counter.load(std::memory_order_relaxed) + 1ull,
            std::memory_order_relaxed
        );
    }
}

void releaseAtlasTracking(cocos2d::CCTextureAtlas* atlas) noexcept {
    if (!atlas) {
        return;
    }

    releaseAtlasRingState(atlas);

    SrwLockGuard guard(g_lock);
    std::size_t idx = 0u;
    AtlasTrackBucket* bucket = findBucketLocked(atlas, &idx);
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

void syncResourcePolicy(config::OsirisSnapshot policy) noexcept {
    if (policy.vboRingStreaming()) {
        return;
    }
    SrwLockGuard guard(g_lock);
    if (!g_buckets || g_bucketCap == 0u) {
        return;
    }
    for (std::size_t i = 0u; i < g_bucketCap; ++i) {
        if (g_buckets[i].key != nullptr) {
            g_buckets[i].floorQuads = 0u;
        }
    }
}

void resetPromotionTelemetry() noexcept {
    g_prewarmPromotions.store(0ull, std::memory_order_relaxed);
    g_midRunPromotions.store(0ull, std::memory_order_relaxed);
    g_budgetSkips.store(0ull, std::memory_order_relaxed);
}

unsigned long long promotionCount() noexcept {
    return prewarmPromotionCount() + midRunPromotionCount();
}

unsigned long long prewarmPromotionCount() noexcept {
    return g_prewarmPromotions.load(std::memory_order_relaxed);
}

unsigned long long midRunPromotionCount() noexcept {
    return g_midRunPromotions.load(std::memory_order_relaxed);
}

unsigned long long budgetSkipCount() noexcept {
    return g_budgetSkips.load(std::memory_order_relaxed);
}

std::size_t trackedAtlasCount() noexcept {
    return g_trackedAtlasesAtomic.load(std::memory_order_relaxed);
}

std::size_t extraPreallocatedBytes() noexcept {
    return g_extraBytesAtomic.load(std::memory_order_relaxed);
}

} // namespace osiris::gpu

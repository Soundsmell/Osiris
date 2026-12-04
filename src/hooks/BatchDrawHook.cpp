#include "hooks/BatchDrawHook.hpp"
#include "hooks/BatchTransformMath.hpp"
#include "hooks/CocosSymbolUtils.hpp"
#include "hooks/VisibilityHook.hpp"
#include "config/OsirisConfig.hpp"
#include "gpu/GpuQuadCuller.hpp"

#include <Geode/Geode.hpp>
#include <Geode/loader/Hook.hpp>
#include <Geode/loader/Priority.hpp>
#include <Geode/cocos/CCDirector.h>
#include <Geode/cocos/base_nodes/CCNode.h>
#include <Geode/cocos/cocoa/CCAffineTransform.h>
#include <Geode/cocos/cocoa/CCArray.h>
#include <Geode/cocos/cocoa/CCObject.h>
#include <Geode/cocos/sprite_nodes/CCSprite.h>
#include <Geode/cocos/sprite_nodes/CCSpriteBatchNode.h>
#include <Geode/cocos/support/data_support/ccCArray.h>
#include <Geode/cocos/textures/CCTextureAtlas.h>

#include <Windows.h>
#include <xmmintrin.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace geode::prelude;

namespace {

// Pin every member offset accessed by the clean-skip, dirty-transform,
// and batch-sort/swap paths against shipped Win64 `libcocos2d.dll`.
static_assert(sizeof(osiris::math::Affine2D) == sizeof(cocos2d::CCAffineTransform), "unexpected Affine2D size");
static_assert(offsetof(cocos2d::CCAffineTransform, a) == offsetof(osiris::math::Affine2D, a), "CCAffineTransform::a");
static_assert(offsetof(cocos2d::CCAffineTransform, b) == offsetof(osiris::math::Affine2D, b), "CCAffineTransform::b");
static_assert(offsetof(cocos2d::CCAffineTransform, c) == offsetof(osiris::math::Affine2D, c), "CCAffineTransform::c");
static_assert(offsetof(cocos2d::CCAffineTransform, d) == offsetof(osiris::math::Affine2D, d), "CCAffineTransform::d");
static_assert(offsetof(cocos2d::CCAffineTransform, tx) == offsetof(osiris::math::Affine2D, tx), "CCAffineTransform::tx");
static_assert(offsetof(cocos2d::CCAffineTransform, ty) == offsetof(osiris::math::Affine2D, ty), "CCAffineTransform::ty");

static_assert(offsetof(cocos2d::CCObject, m_unknown2) == 0x28, "unexpected CCObject::m_unknown2");
static_assert(offsetof(cocos2d::CCObject, m_nZOrder) == 0x2C, "unexpected CCObject::m_nZOrder");
static_assert(offsetof(cocos2d::CCObject, m_uOrderOfArrival) == 0x30, "unexpected CCObject::m_uOrderOfArrival");

static_assert(offsetof(cocos2d::CCNode, m_fRotationX) == 0x38, "unexpected CCNode::m_fRotationX");
static_assert(offsetof(cocos2d::CCNode, m_fRotationY) == 0x3C, "unexpected CCNode::m_fRotationY");
static_assert(offsetof(cocos2d::CCNode, m_fScaleX) == 0x40, "unexpected CCNode::m_fScaleX");
static_assert(offsetof(cocos2d::CCNode, m_fScaleY) == 0x44, "unexpected CCNode::m_fScaleY");
static_assert(offsetof(cocos2d::CCNode, m_fVertexZ) == 0x48, "unexpected CCNode::m_fVertexZ");
static_assert(offsetof(cocos2d::CCNode, m_obPosition) == 0x4C, "unexpected CCNode::m_obPosition");
static_assert(offsetof(cocos2d::CCNode, m_fSkewX) == 0x54, "unexpected CCNode::m_fSkewX");
static_assert(offsetof(cocos2d::CCNode, m_fSkewY) == 0x58, "unexpected CCNode::m_fSkewY");
static_assert(offsetof(cocos2d::CCNode, m_obAnchorPointInPoints) == 0x5C, "unexpected CCNode::m_obAnchorPointInPoints");
static_assert(offsetof(cocos2d::CCNode, m_sTransform) == 0x8C, "unexpected CCNode::m_sTransform");
static_assert(offsetof(cocos2d::CCNode, m_pGrid) == 0xC8, "unexpected CCNode::m_pGrid");
static_assert(offsetof(cocos2d::CCNode, m_pChildren) == 0xD0, "unexpected CCNode::m_pChildren");
static_assert(offsetof(cocos2d::CCNode, m_pParent) == 0xD8, "unexpected CCNode::m_pParent");
static_assert(offsetof(cocos2d::CCNode, m_eGLServerState) == 0xF8, "unexpected CCNode::m_eGLServerState");
static_assert(offsetof(cocos2d::CCNode, m_bTransformDirty) == 0x111, "unexpected CCNode::m_bTransformDirty");
static_assert(offsetof(cocos2d::CCNode, m_bPositionDirty) == 0x112, "unexpected CCNode::m_bPositionDirty");
static_assert(offsetof(cocos2d::CCNode, m_fTransformX) == 0x114, "unexpected CCNode::m_fTransformX");
static_assert(offsetof(cocos2d::CCNode, m_fTransformY) == 0x118, "unexpected CCNode::m_fTransformY");
static_assert(offsetof(cocos2d::CCNode, m_bAdditionalTransformDirty) == 0x11D, "unexpected CCNode::m_bAdditionalTransformDirty");
static_assert(offsetof(cocos2d::CCNode, m_bVisible) == 0x11E, "unexpected CCNode::m_bVisible");
static_assert(offsetof(cocos2d::CCNode, m_bIgnoreAnchorPointForPosition) == 0x11F, "unexpected CCNode::m_bIgnoreAnchorPointForPosition");
static_assert(offsetof(cocos2d::CCNode, m_bReorderChildDirty) == 0x120, "unexpected CCNode::m_bReorderChildDirty");
static_assert(offsetof(cocos2d::CCNode, m_bUseChildIndex) == 0x138, "unexpected CCNode::m_bUseChildIndex");

static_assert(offsetof(cocos2d::CCArray, data) == 0x38, "unexpected CCArray::data");
static_assert(offsetof(cocos2d::ccArray, num) == 0x00, "unexpected ccArray::num");
static_assert(offsetof(cocos2d::ccArray, arr) == 0x10, "unexpected ccArray::arr");

static_assert(offsetof(cocos2d::CCSpriteBatchNode, m_pobTextureAtlas) == 0x148, "unexpected m_pobTextureAtlas");
static_assert(offsetof(cocos2d::CCSpriteBatchNode, m_blendFunc) == 0x150, "unexpected m_blendFunc");
static_assert(offsetof(cocos2d::CCSpriteBatchNode, m_pobDescendants) == 0x158, "unexpected m_pobDescendants");
static_assert(offsetof(cocos2d::CCSpriteBatchNode, m_bManualSortChildren) == 0x160, "unexpected m_bManualSortChildren");
static_assert(offsetof(cocos2d::CCSpriteBatchNode, m_bManualSortAllChildrenDirty) == 0x161, "unexpected m_bManualSortAllChildrenDirty");

static_assert(offsetof(cocos2d::CCSprite, _displayedOpacity) == 0x148, "unexpected _displayedOpacity");
static_assert(offsetof(cocos2d::CCSprite, _realOpacity) == 0x149, "unexpected _realOpacity");
static_assert(offsetof(cocos2d::CCSprite, m_pobTextureAtlas) == 0x160, "unexpected CCSprite::m_pobTextureAtlas");
static_assert(offsetof(cocos2d::CCSprite, m_uAtlasIndex) == 0x168, "unexpected CCSprite::m_uAtlasIndex");
static_assert(offsetof(cocos2d::CCSprite, m_pobBatchNode) == 0x170, "unexpected CCSprite::m_pobBatchNode");
static_assert(offsetof(cocos2d::CCSprite, m_bDirty) == 0x178, "unexpected CCSprite::m_bDirty");
static_assert(offsetof(cocos2d::CCSprite, m_bRecursiveDirty) == 0x179, "unexpected CCSprite::m_bRecursiveDirty");
static_assert(offsetof(cocos2d::CCSprite, m_bShouldBeHidden) == 0x17B, "unexpected CCSprite::m_bShouldBeHidden");
static_assert(offsetof(cocos2d::CCSprite, m_transformToBatch) == 0x17C, "unexpected CCSprite::m_transformToBatch");
static_assert(offsetof(cocos2d::CCSprite, m_obRect) == 0x1A8, "unexpected CCSprite::m_obRect");
static_assert(offsetof(cocos2d::CCSprite, m_obOffsetPosition) == 0x1BC, "unexpected CCSprite::m_obOffsetPosition");
static_assert(offsetof(cocos2d::CCSprite, m_sQuad) == 0x1CC, "unexpected CCSprite::m_sQuad");
static_assert(offsetof(cocos2d::CCSprite, m_bDontDraw) == 0x22F, "unexpected CCSprite::m_bDontDraw");
static_assert(offsetof(cocos2d::CCSprite, m_bUseVertexMod) == 0x230, "unexpected CCSprite::m_bUseVertexMod");

static_assert(offsetof(cocos2d::ccV3F_C4B_T2F_Quad, tl) == 0x00, "unexpected Quad::tl");
static_assert(offsetof(cocos2d::ccV3F_C4B_T2F_Quad, bl) == 0x18, "unexpected Quad::bl");
static_assert(offsetof(cocos2d::ccV3F_C4B_T2F_Quad, tr) == 0x30, "unexpected Quad::tr");
static_assert(offsetof(cocos2d::ccV3F_C4B_T2F_Quad, br) == 0x48, "unexpected Quad::br");

static_assert(offsetof(cocos2d::CCTextureAtlas, m_bDirty) == 0x48, "unexpected CCTextureAtlas::m_bDirty");
static_assert(offsetof(cocos2d::CCTextureAtlas, m_uTotalQuads) == 0x4C, "unexpected CCTextureAtlas::m_uTotalQuads");
static_assert(offsetof(cocos2d::CCTextureAtlas, m_uCapacity) == 0x50, "unexpected CCTextureAtlas::m_uCapacity");
static_assert(offsetof(cocos2d::CCTextureAtlas, m_pQuads) == 0x60, "unexpected CCTextureAtlas::m_pQuads");

constexpr char const* kBatchDrawExport = "?draw@CCSpriteBatchNode@cocos2d@@UEAAXXZ";
constexpr char const* kBatchSortExport = "?sortAllChildren@CCSpriteBatchNode@cocos2d@@UEAAXXZ";
constexpr char const* kTextureAtlasVtableExport = "??_7CCTextureAtlas@cocos2d@@6B@";

constexpr char const* kBatchSwapExport = "?swap@CCSpriteBatchNode@cocos2d@@AEAAXHH@Z";
constexpr char const* kBatchUpdateAtlasIndexExport =
    "?updateAtlasIndex@CCSpriteBatchNode@cocos2d@@AEAAXPEAVCCSprite@2@PEAH@Z";
constexpr char const* kNodeQsortWithIndexExport =
    "?qsortAllChildrenWithIndex@CCNode@cocos2d@@QEAAXXZ";
constexpr char const* kNodeSortWithIndexExport =
    "?sortAllChildrenWithIndex@CCNode@cocos2d@@QEAAXXZ";
constexpr char const* kNodeSortNoIndexExport =
    "?sortAllChildrenNoIndex@CCNode@cocos2d@@QEAAXXZ";
constexpr char const* kNodeGetChildrenExport =
    "?getChildren@CCNode@cocos2d@@UEAAPEAVCCArray@2@XZ";
constexpr char const* kSpriteSortAllChildrenExport =
    "?sortAllChildren@CCSprite@cocos2d@@UEAAXXZ";

constexpr char const* kSpriteVtableExport = "??_7CCSprite@cocos2d@@6BCCNode@1@@";
constexpr char const* kSpriteUpdateTransformExport = "?updateTransform@CCSprite@cocos2d@@UEAAXXZ";
constexpr char const* kSpriteIsDirtyExport = "?isDirty@CCSprite@cocos2d@@UEAA_NXZ";
constexpr char const* kSpriteSetDirtyExport = "?setDirty@CCSprite@cocos2d@@UEAAX_N@Z";
constexpr char const* kNodeToParentTransformExport =
    "?nodeToParentTransform@CCNode@cocos2d@@UEAA?BUCCAffineTransform@2@XZ";
constexpr char const* kAtlasUpdateQuadExport =
    "?updateQuad@CCTextureAtlas@cocos2d@@QEAAXPEAU_ccV3F_C4B_T2F_Quad@2@I@Z";
constexpr char const* kCcGlEnableExport = "?ccGLEnable@cocos2d@@YAXW4ccGLServerState@1@@Z";
constexpr char const* kProgramUseExport = "?use@CCGLProgram@cocos2d@@QEAAXXZ";
constexpr char const* kSetUniformsForBuiltinsExport =
    "?setUniformsForBuiltins@CCGLProgram@cocos2d@@QEAAXXZ";
constexpr char const* kNodeGetZOrderExport =
    "?getZOrder@CCNode@cocos2d@@UEAAHXZ";
constexpr char const* kNodeGetOrderOfArrivalExport =
    "?getOrderOfArrival@CCNode@cocos2d@@UEAAIXZ";
constexpr char const* kCcGlBlendFuncExport = "?ccGLBlendFunc@cocos2d@@YAXII@Z";
constexpr char const* kAtlasDrawQuadsExport = "?drawQuads@CCTextureAtlas@cocos2d@@QEAAXXZ";
constexpr char const* kAtlasDrawNumQuadsExport =
    "?drawNumberOfQuads@CCTextureAtlas@cocos2d@@QEAAXII@Z";

constexpr std::size_t kMaxVtableScanSlots = 160u;
constexpr std::size_t kVtableTableSize = 1024u;
constexpr std::size_t kMaxVtableEntries = 768u;
static_assert((kVtableTableSize & (kVtableTableSize - 1u)) == 0u, "kVtableTableSize must be power of two");

constexpr std::uint8_t kVtableFlagCleanSkip = 1u << 0;
constexpr std::uint8_t kVtableFlagInlineDirty = 1u << 1;
constexpr std::uint8_t kVtableFlagFastBatchSort = 1u << 2;

using BatchDrawFn = void (*)(cocos2d::CCSpriteBatchNode*);
using BatchSortFn = void (*)(cocos2d::CCSpriteBatchNode*);
using NodeSortHelperFn = void (*)(cocos2d::CCNode*);
using BatchSwapFn = void (*)(cocos2d::CCSpriteBatchNode*, int, int);
using BatchUpdateAtlasIndexFn = void (*)(cocos2d::CCSpriteBatchNode*, cocos2d::CCSprite*, int*);
using SpriteUpdateTransformFn = void (*)(cocos2d::CCSprite*);
using NodeToParentTransformFn = cocos2d::CCAffineTransform* (*)(
    cocos2d::CCNode*,
    cocos2d::CCAffineTransform*
);
using CcGlEnableFn = void (*)(cocos2d::ccGLServerState);
using ProgramMethodFn = void (*)(cocos2d::CCGLProgram*);
using CcGlBlendFuncFn = void (*)(GLenum, GLenum);
using AtlasDrawNumQuadsFn = void (*)(cocos2d::CCTextureAtlas*, unsigned int, unsigned int);

BatchDrawFn g_batchNodeDraw = nullptr;
BatchSortFn g_batchSortAllChildren = nullptr;

NodeSortHelperFn g_qsortWithIndexFn = nullptr;
NodeSortHelperFn g_sortNoIndexFn = nullptr;
BatchSwapFn g_batchSwapFn = nullptr;
BatchUpdateAtlasIndexFn g_batchUpdateAtlasIndexFn = nullptr;
SpriteUpdateTransformFn g_spriteUpdateTransformFn = nullptr;
NodeToParentTransformFn g_nodeToParentTransformFn = nullptr;
CcGlEnableFn g_ccGlEnableFn = nullptr;
ProgramMethodFn g_programUseFn = nullptr;
ProgramMethodFn g_setUniformsForBuiltinsFn = nullptr;
CcGlBlendFuncFn g_ccGlBlendFuncFn = nullptr;
AtlasDrawNumQuadsFn g_drawNumberOfQuadsFn = nullptr;

void const* g_mainTeb = nullptr;
void const* const* g_textureAtlasVtable = nullptr;
void const* g_spriteUpdateTransformAddr = nullptr;
void const* g_spriteIsDirtyAddr = nullptr;
void const* g_spriteSetDirtyAddr = nullptr;
void const* g_nodeToParentTransformAddr = nullptr;
void const* g_atlasUpdateQuadAddr = nullptr;
void const* g_atlasDrawQuadsAddr = nullptr;
void const* g_atlasDrawNumQuadsAddr = nullptr;

void const* g_nodeGetChildrenAddr = nullptr;
void const* g_spriteSortAllChildrenAddr = nullptr;
void const* g_nodeGetZOrderAddr = nullptr;
void const* g_nodeGetOrderOfArrivalAddr = nullptr;
void const* g_qsortWithIndexAddr = nullptr;
void const* g_sortWithIndexAddr = nullptr;
void const* g_sortNoIndexAddr = nullptr;
void const* g_batchSwapAddr = nullptr;
void const* g_batchUpdateAtlasIndexAddr = nullptr;

std::size_t g_slotUpdateTransform = 0u;
std::size_t g_slotNodeToParentTransform = 0u;
std::size_t g_slotIsDirty = 0u;
std::size_t g_slotSetDirty = 0u;
std::size_t g_slotGetChildren = 0u;
std::size_t g_slotSortAllChildren = 0u;
std::size_t g_slotGetZOrder = 0u;
std::size_t g_slotGetOrderOfArrival = 0u;

std::uint64_t g_expectedUpdateTransformPrologue = 0u;
std::uint64_t g_expectedIsDirtyPrologue = 0u;
std::uint64_t g_expectedSetDirtyPrologue = 0u;
std::uint64_t g_expectedNodeTransformPrologue = 0u;
std::uint64_t g_expectedAtlasUpdateQuadPrologue = 0u;
std::uint64_t g_expectedDrawQuadsPrologue = 0u;
std::uint64_t g_expectedDrawNumQuadsPrologue = 0u;

std::uint64_t g_expectedNodeGetChildrenPrologue = 0u;
std::uint64_t g_expectedSpriteSortAllChildrenPrologue = 0u;
std::uint64_t g_expectedQsortWithIndexPrologue = 0u;
std::uint64_t g_expectedSortWithIndexPrologue = 0u;
std::uint64_t g_expectedSortNoIndexPrologue = 0u;
std::uint64_t g_expectedBatchSwapPrologue = 0u;
std::uint64_t g_expectedBatchUpdateAtlasIndexPrologue = 0u;

bool g_inlineDirtyBaselineValid = false;
bool g_directDrawNumQuadsValid = false;
bool g_fastBatchSortBaselineValid = false;
bool g_fastSortKeyOrderValid = false;
bool g_sortHookInstalled = false;
bool g_hookInstalled = false;

// Split parallel arrays (`void const* const*` keys + `uint8_t` flags) prevent
// MSVC from loading 16-byte structs through XMM registers (`movups`/`psrldq`)
// and causing Skylake XMM<->GPR domain-crossing stalls on every sprite.
void const* const* g_vtableKeys[kVtableTableSize]{};
std::uint8_t g_vtableFlags[kVtableTableSize]{};
std::size_t g_vtableCount = 0u;
osiris::math::TrigLutCache g_trigCache{};
std::atomic<bool> g_vtableCacheResetRequested{false};

std::atomic<unsigned long long> g_skippedCleanSprites{0ull};
std::atomic<unsigned long long> g_inlinedDirtySprites{0ull};
std::atomic<unsigned long long> g_acceleratedBatchSorts{0ull};

std::atomic<bool> g_cachedCleanSkipTargetsUnhooked{false};
std::atomic<bool> g_cachedInlineDirtyTargetsUnhooked{false};
std::atomic<bool> g_cachedDirectAtlasDrawTargetsUnhooked{false};
std::atomic<bool> g_cachedBatchSortTargetsUnhooked{false};

[[nodiscard]] bool areCleanSkipTargetsUnhooked() noexcept {
    return osiris::hooks::readPrologue8(g_spriteUpdateTransformAddr) == g_expectedUpdateTransformPrologue &&
           osiris::hooks::readPrologue8(g_spriteIsDirtyAddr) == g_expectedIsDirtyPrologue;
}

[[nodiscard]] bool areInlineDirtyTargetsUnhooked() noexcept {
    if (!g_inlineDirtyBaselineValid) {
        return false;
    }
    return osiris::hooks::readPrologue8(g_nodeToParentTransformAddr) == g_expectedNodeTransformPrologue &&
           osiris::hooks::readPrologue8(g_spriteSetDirtyAddr) == g_expectedSetDirtyPrologue &&
           osiris::hooks::readPrologue8(g_atlasUpdateQuadAddr) == g_expectedAtlasUpdateQuadPrologue;
}

[[nodiscard]] bool areDirectAtlasDrawTargetsUnhooked() noexcept {
    if (!g_directDrawNumQuadsValid) {
        return false;
    }
    return osiris::hooks::readPrologue8(g_atlasDrawQuadsAddr) == g_expectedDrawQuadsPrologue &&
           osiris::hooks::readPrologue8(g_atlasDrawNumQuadsAddr) == g_expectedDrawNumQuadsPrologue;
}

[[nodiscard]] bool areBatchSortTargetsUnhooked() noexcept {
    if (!g_sortHookInstalled || !g_fastBatchSortBaselineValid) {
        return false;
    }
    return osiris::hooks::readPrologue8(g_nodeGetChildrenAddr) == g_expectedNodeGetChildrenPrologue &&
           osiris::hooks::readPrologue8(g_spriteSortAllChildrenAddr) == g_expectedSpriteSortAllChildrenPrologue &&
           osiris::hooks::readPrologue8(g_qsortWithIndexAddr) == g_expectedQsortWithIndexPrologue &&
           osiris::hooks::readPrologue8(g_sortWithIndexAddr) == g_expectedSortWithIndexPrologue &&
           osiris::hooks::readPrologue8(g_sortNoIndexAddr) == g_expectedSortNoIndexPrologue &&
           osiris::hooks::readPrologue8(g_batchSwapAddr) == g_expectedBatchSwapPrologue &&
           osiris::hooks::readPrologue8(g_batchUpdateAtlasIndexAddr) == g_expectedBatchUpdateAtlasIndexPrologue;
}

void refreshBatchTargetIntegrityImpl() noexcept {
    if (!g_hookInstalled) {
        g_cachedCleanSkipTargetsUnhooked.store(false, std::memory_order_relaxed);
        g_cachedInlineDirtyTargetsUnhooked.store(false, std::memory_order_relaxed);
        g_cachedDirectAtlasDrawTargetsUnhooked.store(false, std::memory_order_relaxed);
        g_cachedBatchSortTargetsUnhooked.store(false, std::memory_order_relaxed);
        return;
    }
    g_cachedCleanSkipTargetsUnhooked.store(areCleanSkipTargetsUnhooked(), std::memory_order_relaxed);
    g_cachedInlineDirtyTargetsUnhooked.store(areInlineDirtyTargetsUnhooked(), std::memory_order_relaxed);
    g_cachedDirectAtlasDrawTargetsUnhooked.store(areDirectAtlasDrawTargetsUnhooked(), std::memory_order_relaxed);
    g_cachedBatchSortTargetsUnhooked.store(areBatchSortTargetsUnhooked(), std::memory_order_relaxed);
}

__forceinline void flushPendingVtableCacheReset() noexcept {
    if (g_vtableCacheResetRequested.load(std::memory_order_relaxed)) {
        g_vtableCacheResetRequested.store(false, std::memory_order_relaxed);
        std::memset(g_vtableKeys, 0, sizeof(g_vtableKeys));
        std::memset(g_vtableFlags, 0, sizeof(g_vtableFlags));
        g_vtableCount = 0u;
        g_trigCache.reset();
    }
}

[[nodiscard]] __forceinline std::size_t hashVtablePtr(void const* const* vtable) noexcept {
    std::uintptr_t const v = reinterpret_cast<std::uintptr_t>(vtable);
    return static_cast<std::size_t>((v * 11400714819323198485ull) >> 54u) & (kVtableTableSize - 1u);
}

[[nodiscard]] std::uint8_t classifyVtableOnce(void const* const* vtable) noexcept {
    // Load-bearing order: `g_slotUpdateTransform` belongs to `CCNode`'s base
    // vtable. Only when it resolves (directly or via PE `FF 25` import thunk) to
    // `CCSprite::updateTransform` is `vtable` guaranteed to derive from
    // `CCSprite` and therefore contain `g_slotIsDirty` and `g_slotSetDirty`.
    if (osiris::hooks::unwrapPeImportThunk(vtable[g_slotUpdateTransform]) != g_spriteUpdateTransformAddr ||
        osiris::hooks::unwrapPeImportThunk(vtable[g_slotIsDirty]) != g_spriteIsDirtyAddr) {
        return 0u;
    }

    std::uint8_t flags = kVtableFlagCleanSkip;
    if (g_inlineDirtyBaselineValid &&
        osiris::hooks::unwrapPeImportThunk(vtable[g_slotNodeToParentTransform]) == g_nodeToParentTransformAddr &&
        osiris::hooks::unwrapPeImportThunk(vtable[g_slotSetDirty]) == g_spriteSetDirtyAddr) {
        flags |= kVtableFlagInlineDirty;
    }
    if (g_fastBatchSortBaselineValid &&
        osiris::hooks::unwrapPeImportThunk(vtable[g_slotGetChildren]) == g_nodeGetChildrenAddr &&
        osiris::hooks::unwrapPeImportThunk(vtable[g_slotSortAllChildren]) == g_spriteSortAllChildrenAddr &&
        (!g_fastSortKeyOrderValid ||
         (osiris::hooks::unwrapPeImportThunk(vtable[g_slotGetZOrder]) == g_nodeGetZOrderAddr &&
          osiris::hooks::unwrapPeImportThunk(vtable[g_slotGetOrderOfArrival]) == g_nodeGetOrderOfArrivalAddr))) {
        flags |= kVtableFlagFastBatchSort;
    }
    return flags;
}

[[nodiscard]] __declspec(noinline) std::uint8_t lookupOrInsertVtableSlow(
    void const* const* vtable,
    std::size_t startIdx
) noexcept {
    constexpr std::size_t kMask = kVtableTableSize - 1u;
    std::size_t idx = startIdx;
    for (;;) {
        void const* const* const key = g_vtableKeys[idx];
        if (key == vtable) {
            return g_vtableFlags[idx];
        }
        if (key == nullptr) {
            std::uint8_t const flags = classifyVtableOnce(vtable);
            if (g_vtableCount < kMaxVtableEntries) {
                g_vtableKeys[idx] = vtable;
                g_vtableFlags[idx] = flags;
                ++g_vtableCount;
            }
            return flags;
        }
        idx = (idx + 1u) & kMask;
    }
}

[[nodiscard]] __forceinline std::uint8_t lookupVtableFlags(void const* const* vtable) noexcept {
    std::size_t const idx = hashVtablePtr(vtable);
    if (g_vtableKeys[idx] == vtable) {
        return g_vtableFlags[idx];
    }
    return lookupOrInsertVtableSlow(vtable, idx);
}

[[nodiscard]] __forceinline std::uint8_t lookupVtableFlagsMru2(
    void const* const* vt,
    void const* const*& vt0,
    std::uint8_t& flags0,
    void const* const*& vt1,
    std::uint8_t& flags1
) noexcept {
    if (vt == vt0) {
        return flags0;
    }
    if (vt == vt1) {
        std::uint8_t const f = flags1;
        vt1 = vt0;
        flags1 = flags0;
        vt0 = vt;
        flags0 = f;
        return f;
    }
    std::uint8_t const f = lookupVtableFlags(vt);
    vt1 = vt0;
    flags1 = flags0;
    vt0 = vt;
    flags0 = f;
    return f;
}

__declspec(noinline) void updateChildrenSubtreeOutOfLine(
    cocos2d::ccArray* childArrayData,
    cocos2d::CCSprite const* verifiedParentSprite,
    cocos2d::CCSpriteBatchNode* activeBatch,
    bool allowCleanSkip,
    bool allowInlineDirty,
    unsigned long long& localSkipped,
    unsigned long long& localInlined
) noexcept;

// Isolated out-of-line so skewed or `m_bAdditionalTransformDirty` `CCAffineTransform`
// stack buffers never force MSVC `/GS` stack security cookies onto the hot dirty loop.
__declspec(noinline) void computeNodeTransformFallbackOutOfLine(
    cocos2d::CCSprite* sprite,
    osiris::math::Affine2D& outLocalTf
) noexcept {
    cocos2d::CCAffineTransform tmp;
    g_nodeToParentTransformFn(sprite, &tmp);
    std::memcpy(&outLocalTf, &tmp, sizeof(outLocalTf));
}

__forceinline void updateSingleDirtySpriteInline(
    cocos2d::CCSprite* sprite,
    cocos2d::CCSprite const* verifiedParentSprite,
    cocos2d::CCSpriteBatchNode* activeBatch,
    bool allowCleanSkip,
    bool allowInlineDirty,
    unsigned long long& localSkipped,
    unsigned long long& localInlined
) noexcept {
    void* atlasQuadPtr = nullptr;
    if (!sprite->m_bDontDraw) {
        if (cocos2d::CCTextureAtlas* targetAtlas = sprite->m_pobTextureAtlas) {
            unsigned int const idx = sprite->m_uAtlasIndex;
            if (idx < targetAtlas->m_uCapacity && targetAtlas->m_pQuads != nullptr) {
                if (idx + 1u > targetAtlas->m_uTotalQuads) {
                    targetAtlas->m_uTotalQuads = idx + 1u;
                }
                atlasQuadPtr = &targetAtlas->m_pQuads[idx];
                _mm_prefetch(reinterpret_cast<char const*>(atlasQuadPtr), _MM_HINT_T0);
                targetAtlas->m_bDirty = true;
            }
        }
    }

    bool const parentHidden = (verifiedParentSprite != nullptr && verifiedParentSprite->m_bShouldBeHidden);
    if (!sprite->m_bVisible || parentHidden) {
        sprite->m_bShouldBeHidden = true;
        osiris::math::Affine2D const zeroTf{};
        osiris::math::writeQuadVerticesSse2ZeroStlf(
            &sprite->m_sQuad,
            atlasQuadPtr,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            zeroTf,
            0.0f,
            true
        );
    } else {
        sprite->m_bShouldBeHidden = false;

        osiris::math::Affine2D localTf{};
        if (sprite->m_fSkewX == 0.0f &&
            sprite->m_fSkewY == 0.0f &&
            !sprite->m_bAdditionalTransformDirty) {
            auto* savedTf = reinterpret_cast<osiris::math::Affine2D*>(&sprite->m_sTransform);
            localTf = osiris::math::computeNodeLocalTransformExact(
                sprite->m_obPosition.x,
                sprite->m_obPosition.y,
                sprite->m_fRotationX,
                sprite->m_fRotationY,
                sprite->m_fScaleX,
                sprite->m_fScaleY,
                sprite->m_obAnchorPointInPoints.x,
                sprite->m_obAnchorPointInPoints.y,
                sprite->m_bIgnoreAnchorPointForPosition,
                sprite->m_bTransformDirty,
                sprite->m_bPositionDirty,
                sprite->m_fTransformX,
                sprite->m_fTransformY,
                *savedTf,
                g_trigCache
            );
        } else {
            computeNodeTransformFallbackOutOfLine(sprite, localTf);
        }

        osiris::math::Affine2D worldTf = localTf;
        if (verifiedParentSprite != nullptr) {
            auto const* parentTf = reinterpret_cast<osiris::math::Affine2D const*>(
                &verifiedParentSprite->m_transformToBatch
            );
            worldTf = osiris::math::concatAffineTransformExact(localTf, *parentTf);
        }
        *reinterpret_cast<osiris::math::Affine2D*>(&sprite->m_transformToBatch) = worldTf;

        if (!sprite->m_bDontDraw) {
            bool const zeroAlpha = (sprite->_realOpacity == 0u);
            float const x1 = sprite->m_obOffsetPosition.x;
            float const y1 = sprite->m_obOffsetPosition.y;
            float const x2 = sprite->m_obRect.size.width + x1;
            float const y2 = sprite->m_obRect.size.height + y1;
            osiris::math::writeQuadVerticesSse2ZeroStlf(
                &sprite->m_sQuad,
                atlasQuadPtr,
                x1,
                y1,
                x2,
                y2,
                worldTf,
                sprite->m_fVertexZ,
                zeroAlpha
            );
        }
    }

    sprite->m_bRecursiveDirty = false;
    sprite->m_bDirty = false;
    ++localInlined;

    if (cocos2d::CCArray* sub = sprite->m_pChildren) {
        if (sub->data && sub->data->num != 0u) {
            updateChildrenSubtreeOutOfLine(
                sub->data,
                sprite,
                activeBatch,
                allowCleanSkip,
                allowInlineDirty,
                localSkipped,
                localInlined
            );
        }
    }
}

// Kept strictly out-of-line (`noinline`) so `onBatchNodeDraw` uses ZERO XMM
// registers and saves ZERO `XMM6..XMM15` registers on its stack, while
// coalescing contiguous runs of dirty sprites into a single SSE2 frame with
// zero `/GS` stack security cookies.
[[nodiscard]] __declspec(noinline) unsigned int updateTopLevelDirtyRunOutOfLine(
    cocos2d::CCObject** arr,
    unsigned int startIdx,
    unsigned int count,
    cocos2d::CCSpriteBatchNode* activeBatch,
    void const* const*& ioVt0,
    std::uint8_t& ioFlags0,
    void const* const*& ioVt1,
    std::uint8_t& ioFlags1,
    bool allowCleanSkip,
    bool allowInlineDirty,
    unsigned long long& localSkipped,
    unsigned long long& localInlined
) noexcept {
    unsigned int idx = startIdx;
    updateSingleDirtySpriteInline(
        static_cast<cocos2d::CCSprite*>(arr[idx]),
        nullptr,
        activeBatch,
        allowCleanSkip,
        allowInlineDirty,
        localSkipped,
        localInlined
    );

    while (idx + 1u < count) {
        if (idx + 2u < count) {
            if (char const* const pf = reinterpret_cast<char const*>(arr[idx + 2u])) {
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 0x40, _MM_HINT_T0);
                _mm_prefetch(pf + 0x180, _MM_HINT_T0);
            }
        }
        auto* nextNode = static_cast<cocos2d::CCNode*>(arr[idx + 1u]);
        if (!nextNode) {
            break;
        }

        auto const* nextVtable = *reinterpret_cast<void const* const* const*>(nextNode);
        std::uint8_t const nextFlags = lookupVtableFlagsMru2(
            nextVtable,
            ioVt0,
            ioFlags0,
            ioVt1,
            ioFlags1
        );

        if ((nextFlags & kVtableFlagInlineDirty) == 0u) {
            break;
        }

        auto* nextSprite = static_cast<cocos2d::CCSprite*>(nextNode);
        if (!nextSprite->m_bDirty ||
            nextSprite->m_bUseVertexMod ||
            (nextSprite->m_pParent != nullptr && nextSprite->m_pParent != activeBatch)) {
            break;
        }

        ++idx;
        updateSingleDirtySpriteInline(
            nextSprite,
            nullptr,
            activeBatch,
            allowCleanSkip,
            allowInlineDirty,
            localSkipped,
            localInlined
        );
    }

    return idx;
}

__declspec(noinline) void updateChildrenSubtreeOutOfLine(
    cocos2d::ccArray* childArrayData,
    cocos2d::CCSprite const* verifiedParentSprite,
    cocos2d::CCSpriteBatchNode* activeBatch,
    bool allowCleanSkip,
    bool allowInlineDirty,
    unsigned long long& localSkipped,
    unsigned long long& localInlined
) noexcept {
    unsigned int const count = childArrayData->num;
    cocos2d::CCObject** arr = childArrayData->arr;
    void const* const* lastVtable = nullptr;
    std::uint8_t lastFlags = 0u;

    for (unsigned int i = 0u; i < count; ++i) {
        auto* node = static_cast<cocos2d::CCNode*>(arr[i]);
        if (!node) {
            break;
        }

        auto const* vtable = *reinterpret_cast<void const* const* const*>(node);
        std::uint8_t flags = lastFlags;
        if (vtable != lastVtable) {
            flags = lookupVtableFlags(vtable);
            lastVtable = vtable;
            lastFlags = flags;
        }

        if ((flags & kVtableFlagCleanSkip) != 0u) {
            auto* sprite = static_cast<cocos2d::CCSprite*>(node);
            if (!sprite->m_bDirty) {
                if (allowCleanSkip) {
                    ++localSkipped;
                    if (cocos2d::CCArray* sub = sprite->m_pChildren) {
                        if (sub->data && sub->data->num != 0u) {
                            updateChildrenSubtreeOutOfLine(
                                sub->data,
                                sprite,
                                activeBatch,
                                allowCleanSkip,
                                allowInlineDirty,
                                localSkipped,
                                localInlined
                            );
                        }
                    }
                    continue;
                }
            } else if (allowInlineDirty &&
                       (flags & kVtableFlagInlineDirty) != 0u &&
                       !sprite->m_bUseVertexMod &&
                       ((verifiedParentSprite != nullptr &&
                         sprite->m_pParent == verifiedParentSprite &&
                         sprite->m_pobBatchNode == activeBatch) ||
                        sprite->m_pParent == nullptr ||
                        sprite->m_pParent == activeBatch)) {
                cocos2d::CCSprite const* effectiveParent =
                    (sprite->m_pParent == nullptr || sprite->m_pParent == activeBatch)
                        ? nullptr
                        : verifiedParentSprite;
                updateSingleDirtySpriteInline(
                    sprite,
                    effectiveParent,
                    activeBatch,
                    allowCleanSkip,
                    allowInlineDirty,
                    localSkipped,
                    localInlined
                );
                continue;
            }

            g_spriteUpdateTransformFn(sprite);
        } else {
            node->updateTransform();
        }
    }
}

__forceinline void inlineBatchSwapExact(
    cocos2d::CCSpriteBatchNode* batch,
    int oldIndex,
    int newIndex
) noexcept {
    if (oldIndex < 0 || newIndex < 0 || g_textureAtlasVtable == nullptr) {
        g_batchSwapFn(batch, oldIndex, newIndex);
        return;
    }

    cocos2d::CCArray* descendants = batch->m_pobDescendants;
    cocos2d::ccArray* descData = descendants ? descendants->data : nullptr;
    cocos2d::CCTextureAtlas* atlas = batch->m_pobTextureAtlas;
    auto const uOld = static_cast<unsigned int>(oldIndex);
    auto const uNew = static_cast<unsigned int>(newIndex);

    if (!descData || !descData->arr || uOld >= descData->num || uNew >= descData->num ||
        !atlas || *reinterpret_cast<void const* const* const*>(atlas) != g_textureAtlasVtable ||
        !atlas->m_pQuads || uOld >= atlas->m_uCapacity || uNew >= atlas->m_uCapacity) {
        g_batchSwapFn(batch, oldIndex, newIndex);
        return;
    }

    cocos2d::CCObject** const descArr = descData->arr;
    cocos2d::CCObject* const objOld = descArr[uOld];
    cocos2d::CCObject* const objNew = descArr[uNew];
    if (!objOld || !objNew) {
        g_batchSwapFn(batch, oldIndex, newIndex);
        return;
    }

    static_cast<cocos2d::CCSprite*>(objNew)->m_uAtlasIndex = uOld;
    descArr[uOld] = objNew;
    descArr[uNew] = objOld;
    objNew->m_unknown2 = oldIndex;
    objOld->m_unknown2 = newIndex;

    auto* const qOld = reinterpret_cast<float*>(&atlas->m_pQuads[uOld]);
    auto* const qNew = reinterpret_cast<float*>(&atlas->m_pQuads[uNew]);
    __m128 const a0 = _mm_loadu_ps(qOld + 0);
    __m128 const a1 = _mm_loadu_ps(qOld + 4);
    __m128 const a2 = _mm_loadu_ps(qOld + 8);
    __m128 const a3 = _mm_loadu_ps(qOld + 12);
    __m128 const a4 = _mm_loadu_ps(qOld + 16);
    __m128 const a5 = _mm_loadu_ps(qOld + 20);

    _mm_storeu_ps(qOld + 0, _mm_loadu_ps(qNew + 0));
    _mm_storeu_ps(qOld + 4, _mm_loadu_ps(qNew + 4));
    _mm_storeu_ps(qOld + 8, _mm_loadu_ps(qNew + 8));
    _mm_storeu_ps(qOld + 12, _mm_loadu_ps(qNew + 12));
    _mm_storeu_ps(qOld + 16, _mm_loadu_ps(qNew + 16));
    _mm_storeu_ps(qOld + 20, _mm_loadu_ps(qNew + 20));

    _mm_storeu_ps(qNew + 0, a0);
    _mm_storeu_ps(qNew + 4, a1);
    _mm_storeu_ps(qNew + 8, a2);
    _mm_storeu_ps(qNew + 12, a3);
    _mm_storeu_ps(qNew + 16, a4);
    _mm_storeu_ps(qNew + 20, a5);

    atlas->m_bDirty = true;
}

void GEODE_CDECL_CALL onBatchSortAllChildren(cocos2d::CCSpriteBatchNode* batch) {
    if (!batch) {
        return;
    }

    auto const cfg = osiris::config::OsirisConfig::get().snapshot();
    if (!cfg.cleanSpriteSkip() ||
        !g_cachedBatchSortTargetsUnhooked.load(std::memory_order_relaxed)) {
        g_batchSortAllChildren(batch);
        return;
    }

    if (!batch->m_bReorderChildDirty ||
        (batch->m_bManualSortChildren && !batch->m_bManualSortAllChildrenDirty)) {
        return;
    }

    flushPendingVtableCacheReset();

    if (batch->m_bUseChildIndex) {
        g_qsortWithIndexFn(batch);
    } else if (cocos2d::CCArray* rawChildren = batch->m_pChildren;
               rawChildren && rawChildren->data && rawChildren->data->num > 1u) {
        cocos2d::ccArray* data = rawChildren->data;
        unsigned int const count = data->num;
        cocos2d::CCObject** arr = data->arr;
        bool usedFastSort = false;

        if (g_fastSortKeyOrderValid) {
            void const* const* vt0 = nullptr;
            void const* const* vt1 = nullptr;
            std::uint8_t flags0 = 0u;
            std::uint8_t flags1 = 0u;
            bool allFast = true;
            bool alreadySorted = true;
            bool hasEqualKey = false;
            std::uint64_t prevKey = 0ull;

            // Pure-GPR pre-scan: already-sorted batches return with zero buffer writes.
            for (unsigned int i = 0u; i < count; ++i) {
                auto* child = static_cast<cocos2d::CCNode*>(arr[i]);
                if (!child) {
                    allFast = false;
                    break;
                }
                auto const* vt = *reinterpret_cast<void const* const* const*>(child);
                std::uint8_t const flags = lookupVtableFlagsMru2(vt, vt0, flags0, vt1, flags1);
                if ((flags & kVtableFlagFastBatchSort) == 0u) {
                    allFast = false;
                    break;
                }
                std::uint64_t const key = osiris::math::makeNodeSortKey64(
                    child->m_nZOrder,
                    child->m_uOrderOfArrival
                );
                if (i > 0u) {
                    if (key < prevKey) {
                        alreadySorted = false;
                    } else if (key == prevKey) {
                        hasEqualKey = true;
                    }
                }
                prevKey = key;
            }

            if (allFast) {
                if (!alreadySorted) {
                    struct FastSortItem {
                        std::uint64_t key;
                        unsigned int index;
                        cocos2d::CCObject* obj;
                    };
                    static std::vector<FastSortItem> s_mainSortScratch;
                    std::vector<FastSortItem> fallbackScratch;
                    std::vector<FastSortItem>& scratch =
                        (g_mainTeb != nullptr && NtCurrentTeb() == g_mainTeb)
                            ? s_mainSortScratch
                            : fallbackScratch;
                    scratch.resize(count);
                    for (unsigned int i = 0u; i < count; ++i) {
                        auto* child = static_cast<cocos2d::CCNode*>(arr[i]);
                        scratch[i] = FastSortItem{
                            osiris::math::makeNodeSortKey64(child->m_nZOrder, child->m_uOrderOfArrival),
                            i,
                            child
                        };
                    }
                    if (!hasEqualKey) {
                        std::sort(
                            scratch.begin(),
                            scratch.end(),
                            [](FastSortItem const& a, FastSortItem const& b) noexcept {
                                return a.key < b.key;
                            }
                        );
                    } else {
                        std::sort(
                            scratch.begin(),
                            scratch.end(),
                            [](FastSortItem const& a, FastSortItem const& b) noexcept {
                                return (a.key != b.key) ? (a.key < b.key) : (a.index < b.index);
                            }
                        );
                    }
                    for (unsigned int i = 0u; i < count; ++i) {
                        arr[i] = scratch[i].obj;
                    }
                }
                usedFastSort = true;
            }
        }

        if (!usedFastSort) {
            g_sortNoIndexFn(batch);
        }
    } else if (!batch->m_bUseChildIndex && batch->m_pChildren && batch->m_pChildren->data &&
               batch->m_pChildren->data->num <= 1u) {
        // <= 1 child is already ordered; preserve m_bReorderChildDirty clear below.
    } else {
        g_sortNoIndexFn(batch);
    }

    cocos2d::CCArray* children = batch->m_pChildren;
    if (children && children->data && children->data->num != 0u) {
        void const* const* vt0 = nullptr;
        void const* const* vt1 = nullptr;
        std::uint8_t flags0 = 0u;
        std::uint8_t flags1 = 0u;

        {
            cocos2d::ccArray* data = children->data;
            unsigned int const count = data->num;
            cocos2d::CCObject** arr = data->arr;
            for (unsigned int i = 0u; i < count; ++i) {
                auto* child = static_cast<cocos2d::CCNode*>(arr[i]);
                if (!child) {
                    break;
                }
                auto const* vtable = *reinterpret_cast<void const* const* const*>(child);
                std::uint8_t const flags = lookupVtableFlagsMru2(vtable, vt0, flags0, vt1, flags1);
                if ((flags & kVtableFlagFastBatchSort) != 0u && !child->m_bReorderChildDirty) {
                    continue;
                }
                child->sortAllChildren();
            }
        }

        if (cocos2d::CCArray* postChildren = batch->m_pChildren) {
            if (cocos2d::ccArray* data = postChildren->data; data && data->num != 0u) {
                int curIndex = 0;
                unsigned int const count = data->num;
                cocos2d::CCObject** arr = data->arr;
                for (unsigned int i = 0u; i < count; ++i) {
                    auto* child = static_cast<cocos2d::CCNode*>(arr[i]);
                    if (!child) {
                        break;
                    }
                    auto const* vtable = *reinterpret_cast<void const* const* const*>(child);
                    std::uint8_t const flags = lookupVtableFlagsMru2(vtable, vt0, flags0, vt1, flags1);
                    if ((flags & kVtableFlagFastBatchSort) != 0u &&
                        child->m_pChildren == nullptr &&
                        !child->m_bUseChildIndex) {
                        auto* sprite = static_cast<cocos2d::CCSprite*>(child);
                        if (!sprite->m_bDontDraw) {
                            unsigned int const oldIdx = sprite->m_uAtlasIndex;
                            unsigned int const newIdx = static_cast<unsigned int>(curIndex);
                            sprite->m_uAtlasIndex = newIdx;
                            if (oldIdx != newIdx) {
                                inlineBatchSwapExact(batch, static_cast<int>(oldIdx), curIndex);
                            }
                            ++curIndex;
                        }
                        continue;
                    }
                    g_batchUpdateAtlasIndexFn(
                        batch,
                        static_cast<cocos2d::CCSprite*>(child),
                        &curIndex
                    );
                }
            }
        }
    }

    batch->m_bReorderChildDirty = false;
    batch->m_bManualSortAllChildrenDirty = false;
    g_acceleratedBatchSorts.store(
        g_acceleratedBatchSorts.load(std::memory_order_relaxed) + 1ull,
        std::memory_order_relaxed
    );
}

// Pure-GPR batch traversal updating dirty sprite transforms in place.
void prepareBatchForDraw(
    cocos2d::CCSpriteBatchNode* batch,
    bool wantCleanSkip,
    bool allowInlineDirty
) noexcept {
    unsigned long long skippedThisBatch = 0ull;
    unsigned long long inlinedThisBatch = 0ull;

    if (cocos2d::CCArray* children = batch->m_pChildren) {
        if (cocos2d::ccArray* data = children->data) {
            unsigned int const count = data->num;
            cocos2d::CCObject** arr = data->arr;
            void const* const* vt0 = nullptr;
            void const* const* vt1 = nullptr;
            std::uint8_t flags0 = 0u;
            std::uint8_t flags1 = 0u;
            void const* const* leafLastVt = nullptr;
            std::uint8_t leafLastFlags = 0u;

            for (unsigned int i = 0u; i < count; ++i) {
                if (i + 4u < count) {
                    if (char const* const pf = reinterpret_cast<char const*>(arr[i + 4u])) {
                        _mm_prefetch(pf, _MM_HINT_T0);
                        _mm_prefetch(pf + 0xD0, _MM_HINT_T0);
                        _mm_prefetch(pf + 0x140, _MM_HINT_T0);
                    }
                }
                auto* child = static_cast<cocos2d::CCNode*>(arr[i]);
                if (!child) {
                    break;
                }

                auto const* vtable = *reinterpret_cast<void const* const* const*>(child);
                std::uint8_t const flags = lookupVtableFlagsMru2(vtable, vt0, flags0, vt1, flags1);

                if ((flags & kVtableFlagCleanSkip) != 0u) {
                    auto* sprite = static_cast<cocos2d::CCSprite*>(child);
                    if (!sprite->m_bDirty) {
                        if (wantCleanSkip) {
                            ++skippedThisBatch;
                            if (cocos2d::CCArray* sub = sprite->m_pChildren) {
                                if (cocos2d::ccArray* subData = sub->data;
                                    subData && subData->num != 0u) {
                                    // Inline pure-GPR fast path using a dedicated leaf MRU slot so
                                    // child CCSprite vtables never evict top-level GameObject MRU slots.
                                    unsigned int const subCount = subData->num;
                                    if (subCount <= 4u) {
                                        cocos2d::CCObject** subArr = subData->arr;
                                        bool allLeafClean = true;
                                        for (unsigned int k = 0u; k < subCount; ++k) {
                                            auto* leafNode = static_cast<cocos2d::CCNode*>(subArr[k]);
                                            if (!leafNode) {
                                                break;
                                            }
                                            auto const* leafVt = *reinterpret_cast<void const* const* const*>(leafNode);
                                            std::uint8_t leafFlags = leafLastFlags;
                                            if (leafVt != leafLastVt) {
                                                leafFlags = lookupVtableFlags(leafVt);
                                                leafLastVt = leafVt;
                                                leafLastFlags = leafFlags;
                                            }
                                            if ((leafFlags & kVtableFlagCleanSkip) == 0u) {
                                                allLeafClean = false;
                                                break;
                                            }
                                            auto* leafSprite = static_cast<cocos2d::CCSprite*>(leafNode);
                                            if (leafSprite->m_bDirty || leafSprite->m_pChildren != nullptr) {
                                                allLeafClean = false;
                                                break;
                                            }
                                        }
                                        if (allLeafClean) {
                                            skippedThisBatch += subCount;
                                            continue;
                                        }
                                    }

                                    updateChildrenSubtreeOutOfLine(
                                        subData,
                                        sprite,
                                        batch,
                                        wantCleanSkip,
                                        allowInlineDirty,
                                        skippedThisBatch,
                                        inlinedThisBatch
                                    );
                                }
                            }
                            continue;
                        }
                    } else if (allowInlineDirty &&
                               (flags & kVtableFlagInlineDirty) != 0u &&
                               !sprite->m_bUseVertexMod &&
                               (sprite->m_pParent == nullptr || sprite->m_pParent == batch)) {
                        i = updateTopLevelDirtyRunOutOfLine(
                            arr,
                            i,
                            count,
                            batch,
                            vt0,
                            flags0,
                            vt1,
                            flags1,
                            wantCleanSkip,
                            allowInlineDirty,
                            skippedThisBatch,
                            inlinedThisBatch
                        );
                        continue;
                    }

                    g_spriteUpdateTransformFn(sprite);
                } else {
                    child->updateTransform();
                }
            }
        }
    }

    if (skippedThisBatch != 0ull) {
        g_skippedCleanSprites.store(
            g_skippedCleanSprites.load(std::memory_order_relaxed) + skippedThisBatch,
            std::memory_order_relaxed
        );
    }
    if (inlinedThisBatch != 0ull) {
        g_inlinedDirtySprites.store(
            g_inlinedDirtySprites.load(std::memory_order_relaxed) + inlinedThisBatch,
            std::memory_order_relaxed
        );
    }
}

void drawPreparedBatchFallback(
    cocos2d::CCSpriteBatchNode* batch,
    cocos2d::CCGLProgram* program,
    osiris::config::OsirisSnapshot cfg
) noexcept {
    if (g_ccGlEnableFn) {
        g_ccGlEnableFn(batch->m_eGLServerState);
    } else {
        cocos2d::ccGLEnable(batch->m_eGLServerState);
    }

    if (g_ccGlBlendFuncFn) {
        g_ccGlBlendFuncFn(batch->m_blendFunc.src, batch->m_blendFunc.dst);
    } else {
        cocos2d::ccGLBlendFunc(batch->m_blendFunc.src, batch->m_blendFunc.dst);
    }

    cocos2d::CCTextureAtlas* currentAtlas = batch->m_pobTextureAtlas;
    if (!currentAtlas || currentAtlas->m_uTotalQuads == 0u) {
        return;
    }

    if (g_cachedDirectAtlasDrawTargetsUnhooked.load(std::memory_order_relaxed)) {
        if (cfg.gpuQuadCulling() &&
            osiris::gpu::tryDrawCulledAtlas(
                currentAtlas,
                program,
                batch->m_blendFunc,
                cfg
            )) {
            return;
        }
        if (cfg.vboRingStreaming() && currentAtlas->m_bDirty) {
            (void)osiris::gpu::streamOrphanedFullAtlasUpload(currentAtlas);
        }
        if (g_programUseFn && g_setUniformsForBuiltinsFn) {
            g_programUseFn(program);
            g_setUniformsForBuiltinsFn(program);
        } else {
            program->use();
            program->setUniformsForBuiltins();
        }
        g_drawNumberOfQuadsFn(currentAtlas, currentAtlas->m_uTotalQuads, 0u);
    } else {
        if (cfg.vboRingStreaming() && currentAtlas->m_bDirty) {
            (void)osiris::gpu::streamOrphanedFullAtlasUpload(currentAtlas);
        }
        if (g_programUseFn && g_setUniformsForBuiltinsFn) {
            g_programUseFn(program);
            g_setUniformsForBuiltinsFn(program);
        } else {
            program->use();
            program->setUniformsForBuiltins();
        }
        currentAtlas->drawQuads();
    }
}

void GEODE_CDECL_CALL onBatchNodeDraw(cocos2d::CCSpriteBatchNode* batch) {
    if (!batch) {
        return;
    }

    if (osiris::hooks::isFrameProfilerLevelActive()) {
        static cocos2d::CCDirector* s_director = nullptr;
        if (!s_director) {
            s_director = cocos2d::CCDirector::sharedDirector();
        }
        if (s_director) {
            osiris::hooks::notifyBatchFrameTick(s_director->getTotalFrames());
        }
    }

    auto const cfg = osiris::config::OsirisConfig::get().snapshot();
    bool const wantCleanSkip = cfg.cleanSpriteSkip();
    bool const wantDirtyInline = cfg.fastDirtyTransform();
    bool const wantVboRing = cfg.vboRingStreaming();
    bool const wantGpuCull = cfg.gpuQuadCulling();
    if ((!wantCleanSkip && !wantDirtyInline && !wantVboRing && !wantGpuCull) ||
        !g_cachedCleanSkipTargetsUnhooked.load(std::memory_order_relaxed)) {
        g_batchNodeDraw(batch);
        return;
    }

    cocos2d::CCTextureAtlas* atlas = batch->m_pobTextureAtlas;
    if (!atlas || atlas->m_uTotalQuads == 0u) {
        return;
    }

    cocos2d::CCGLProgram* program = batch->getShaderProgram();
    if (!program) {
        g_batchNodeDraw(batch);
        return;
    }

    flushPendingVtableCacheReset();

    bool const allowInlineDirty =
        wantDirtyInline && g_cachedInlineDirtyTargetsUnhooked.load(std::memory_order_relaxed);
    prepareBatchForDraw(batch, wantCleanSkip, allowInlineDirty);
    drawPreparedBatchFallback(batch, program, cfg);
}

} // namespace

namespace osiris::hooks {

void installBatchDrawHook() {
    if (g_hookInstalled) {
        return;
    }

    g_mainTeb = NtCurrentTeb();
    ModuleSectionCache::get().initializeKnownModules();

    auto* batchDrawAddr = resolveCocosExport({ kBatchDrawExport });
    auto* batchSortAddr = resolveCocosExport({ kBatchSortExport });
    g_textureAtlasVtable = reinterpret_cast<void const* const*>(
        resolveCocosExport({ kTextureAtlasVtableExport })
    );

    auto const* spriteVtable = reinterpret_cast<void const* const*>(
        resolveCocosExport({ kSpriteVtableExport })
    );
    auto* updateTransformAddr = resolveCocosExport({ kSpriteUpdateTransformExport });
    auto* isDirtyAddr = resolveCocosExport({ kSpriteIsDirtyExport });
    auto* setDirtyAddr = resolveCocosExport({ kSpriteSetDirtyExport });
    auto* nodeTransformAddr = resolveCocosExport({ kNodeToParentTransformExport });
    auto* atlasUpdateQuadAddr = resolveCocosExport({ kAtlasUpdateQuadExport });

    auto* nodeGetChildrenAddr = resolveCocosExport({ kNodeGetChildrenExport });
    auto* spriteSortAllChildrenAddr = resolveCocosExport({ kSpriteSortAllChildrenExport });
    auto* nodeGetZOrderAddr = resolveCocosExport({ kNodeGetZOrderExport });
    auto* nodeGetOrderOfArrivalAddr = resolveCocosExport({ kNodeGetOrderOfArrivalExport });
    auto* qsortWithIndexAddr = resolveCocosExport({ kNodeQsortWithIndexExport });
    auto* sortWithIndexAddr = resolveCocosExport({ kNodeSortWithIndexExport });
    auto* sortNoIndexAddr = resolveCocosExport({ kNodeSortNoIndexExport });
    auto* batchSwapAddr = resolveCocosExport({ kBatchSwapExport });
    auto* batchUpdateAtlasIndexAddr = resolveCocosExport({ kBatchUpdateAtlasIndexExport });

    auto* ccGlEnableAddr = resolveCocosExport({ kCcGlEnableExport });
    auto* programUseAddr = resolveCocosExport({ kProgramUseExport });
    auto* setUniformsAddr = resolveCocosExport({ kSetUniformsForBuiltinsExport });
    auto* ccGlBlendFuncAddr = resolveCocosExport({ kCcGlBlendFuncExport });
    auto* drawQuadsAddr = resolveCocosExport({ kAtlasDrawQuadsExport });
    auto* drawNumQuadsAddr = resolveCocosExport({ kAtlasDrawNumQuadsExport });

    if (!batchDrawAddr || !spriteVtable || !updateTransformAddr || !isDirtyAddr) {
        log::warn(
            "[Osiris] Required CCSpriteBatchNode/CCSprite exports unavailable; "
            "sprite batch acceleration is off."
        );
        return;
    }

    if (looksLikeDetourJump(updateTransformAddr) || looksLikeDetourJump(isDirtyAddr)) {
        log::warn(
            "[Osiris] CCSprite::updateTransform or CCSprite::isDirty is already hooked; "
            "sprite batch acceleration stays off for compatibility."
        );
        return;
    }

    bool foundUpdate = false;
    bool foundNodeTransform = false;
    bool foundIsDirty = false;
    bool foundSetDirty = false;
    bool foundGetChildren = false;
    bool foundSortAllChildren = false;
    bool foundGetZOrder = false;
    bool foundGetOrderOfArrival = false;

    for (std::size_t i = 0u; i < kMaxVtableScanSlots; ++i) {
        if (!isReadableCommittedRange(&spriteVtable[i], sizeof(void*))) {
            break;
        }
        void const* slotFn = unwrapPeImportThunk(spriteVtable[i]);
        if (!foundUpdate && slotFn == updateTransformAddr) {
            g_slotUpdateTransform = i;
            foundUpdate = true;
        }
        if (!foundNodeTransform && nodeTransformAddr && slotFn == nodeTransformAddr) {
            g_slotNodeToParentTransform = i;
            foundNodeTransform = true;
        }
        if (!foundIsDirty && slotFn == isDirtyAddr) {
            g_slotIsDirty = i;
            foundIsDirty = true;
        }
        if (!foundSetDirty && setDirtyAddr && slotFn == setDirtyAddr) {
            g_slotSetDirty = i;
            foundSetDirty = true;
        }
        if (!foundGetChildren && nodeGetChildrenAddr && slotFn == nodeGetChildrenAddr) {
            g_slotGetChildren = i;
            foundGetChildren = true;
        }
        if (!foundSortAllChildren && spriteSortAllChildrenAddr && slotFn == spriteSortAllChildrenAddr) {
            g_slotSortAllChildren = i;
            foundSortAllChildren = true;
        }
        if (!foundGetZOrder && nodeGetZOrderAddr && slotFn == nodeGetZOrderAddr) {
            g_slotGetZOrder = i;
            foundGetZOrder = true;
        }
        if (!foundGetOrderOfArrival && nodeGetOrderOfArrivalAddr && slotFn == nodeGetOrderOfArrivalAddr) {
            g_slotGetOrderOfArrival = i;
            foundGetOrderOfArrival = true;
        }
    }

    if (!foundUpdate || !foundIsDirty || g_slotUpdateTransform >= g_slotIsDirty) {
        log::warn(
            "[Osiris] Unexpected CCSprite vtable layout (update={}/{}, dirty={}/{}); "
            "sprite batch acceleration is off.",
            foundUpdate,
            g_slotUpdateTransform,
            foundIsDirty,
            g_slotIsDirty
        );
        return;
    }

    g_batchNodeDraw = reinterpret_cast<BatchDrawFn>(batchDrawAddr);
    g_spriteUpdateTransformFn = reinterpret_cast<SpriteUpdateTransformFn>(updateTransformAddr);
    g_spriteUpdateTransformAddr = updateTransformAddr;
    g_spriteIsDirtyAddr = isDirtyAddr;
    g_expectedUpdateTransformPrologue = readPrologue8(updateTransformAddr);
    g_expectedIsDirtyPrologue = readPrologue8(isDirtyAddr);

    g_ccGlEnableFn = reinterpret_cast<CcGlEnableFn>(ccGlEnableAddr);
    g_programUseFn = reinterpret_cast<ProgramMethodFn>(programUseAddr);
    g_setUniformsForBuiltinsFn = reinterpret_cast<ProgramMethodFn>(setUniformsAddr);
    g_ccGlBlendFuncFn = reinterpret_cast<CcGlBlendFuncFn>(ccGlBlendFuncAddr);

    if (drawQuadsAddr &&
        drawNumQuadsAddr &&
        !looksLikeDetourJump(drawQuadsAddr) &&
        !looksLikeDetourJump(drawNumQuadsAddr)) {
        g_drawNumberOfQuadsFn = reinterpret_cast<AtlasDrawNumQuadsFn>(drawNumQuadsAddr);
        g_atlasDrawQuadsAddr = drawQuadsAddr;
        g_atlasDrawNumQuadsAddr = drawNumQuadsAddr;
        g_expectedDrawQuadsPrologue = readPrologue8(drawQuadsAddr);
        g_expectedDrawNumQuadsPrologue = readPrologue8(drawNumQuadsAddr);
        g_directDrawNumQuadsValid = true;
    } else {
        g_directDrawNumQuadsValid = false;
    }

    if (foundNodeTransform &&
        foundSetDirty &&
        atlasUpdateQuadAddr &&
        !looksLikeDetourJump(nodeTransformAddr) &&
        !looksLikeDetourJump(setDirtyAddr) &&
        !looksLikeDetourJump(atlasUpdateQuadAddr)) {
        g_nodeToParentTransformFn = reinterpret_cast<NodeToParentTransformFn>(nodeTransformAddr);
        g_nodeToParentTransformAddr = nodeTransformAddr;
        g_spriteSetDirtyAddr = setDirtyAddr;
        g_atlasUpdateQuadAddr = atlasUpdateQuadAddr;
        g_expectedNodeTransformPrologue = readPrologue8(nodeTransformAddr);
        g_expectedSetDirtyPrologue = readPrologue8(setDirtyAddr);
        g_expectedAtlasUpdateQuadPrologue = readPrologue8(atlasUpdateQuadAddr);
        g_inlineDirtyBaselineValid = true;
    } else {
        g_inlineDirtyBaselineValid = false;
    }

    bool const sortWithIndexValid =
        sortWithIndexAddr != nullptr &&
        (!looksLikeDetourJump(sortWithIndexAddr) ||
         doesRel32JumpTargetMatch(sortWithIndexAddr, qsortWithIndexAddr));

    if (batchSortAddr &&
        foundGetChildren &&
        foundSortAllChildren &&
        g_slotGetChildren < g_slotUpdateTransform &&
        g_slotSortAllChildren < g_slotUpdateTransform &&
        qsortWithIndexAddr &&
        sortWithIndexValid &&
        sortNoIndexAddr &&
        batchSwapAddr &&
        batchUpdateAtlasIndexAddr &&
        !looksLikeDetourJump(nodeGetChildrenAddr) &&
        !looksLikeDetourJump(spriteSortAllChildrenAddr) &&
        !looksLikeDetourJump(qsortWithIndexAddr) &&
        !looksLikeDetourJump(sortNoIndexAddr) &&
        !looksLikeDetourJump(batchSwapAddr) &&
        !looksLikeDetourJump(batchUpdateAtlasIndexAddr)) {
        g_batchSortAllChildren = reinterpret_cast<BatchSortFn>(batchSortAddr);
        g_qsortWithIndexFn = reinterpret_cast<NodeSortHelperFn>(qsortWithIndexAddr);
        g_sortNoIndexFn = reinterpret_cast<NodeSortHelperFn>(sortNoIndexAddr);
        g_batchSwapFn = reinterpret_cast<BatchSwapFn>(batchSwapAddr);
        g_batchUpdateAtlasIndexFn = reinterpret_cast<BatchUpdateAtlasIndexFn>(batchUpdateAtlasIndexAddr);
        g_nodeGetChildrenAddr = nodeGetChildrenAddr;
        g_spriteSortAllChildrenAddr = spriteSortAllChildrenAddr;
        g_nodeGetZOrderAddr = nodeGetZOrderAddr;
        g_nodeGetOrderOfArrivalAddr = nodeGetOrderOfArrivalAddr;
        g_qsortWithIndexAddr = qsortWithIndexAddr;
        g_sortWithIndexAddr = sortWithIndexAddr;
        g_sortNoIndexAddr = sortNoIndexAddr;
        g_batchSwapAddr = batchSwapAddr;
        g_batchUpdateAtlasIndexAddr = batchUpdateAtlasIndexAddr;
        g_expectedNodeGetChildrenPrologue = readPrologue8(nodeGetChildrenAddr);
        g_expectedSpriteSortAllChildrenPrologue = readPrologue8(spriteSortAllChildrenAddr);
        g_expectedQsortWithIndexPrologue = readPrologue8(qsortWithIndexAddr);
        g_expectedSortWithIndexPrologue = readPrologue8(sortWithIndexAddr);
        g_expectedSortNoIndexPrologue = readPrologue8(sortNoIndexAddr);
        g_expectedBatchSwapPrologue = readPrologue8(batchSwapAddr);
        g_expectedBatchUpdateAtlasIndexPrologue = readPrologue8(batchUpdateAtlasIndexAddr);
        g_fastSortKeyOrderValid =
            foundGetZOrder &&
            foundGetOrderOfArrival &&
            nodeGetZOrderAddr != nullptr &&
            nodeGetOrderOfArrivalAddr != nullptr &&
            !looksLikeDetourJump(nodeGetZOrderAddr) &&
            !looksLikeDetourJump(nodeGetOrderOfArrivalAddr);
        g_fastBatchSortBaselineValid = true;
    } else {
        g_fastBatchSortBaselineValid = false;
        g_fastSortKeyOrderValid = false;
    }

    auto hook = Hook::create(
        batchDrawAddr,
        &onBatchNodeDraw,
        "cocos2d::CCSpriteBatchNode::draw",
        tulip::hook::TulipConvention::Thiscall,
        tulip::hook::HookMetadata{ .m_priority = Priority::Replace }
    );

    if (auto res = Mod::get()->claimHook(hook); !res) {
        log::warn("[Osiris] Could not install CCSpriteBatchNode::draw hook: {}", res.unwrapErr());
        return;
    }

    if (g_fastBatchSortBaselineValid && batchSortAddr) {
        auto sortHook = Hook::create(
            batchSortAddr,
            &onBatchSortAllChildren,
            "cocos2d::CCSpriteBatchNode::sortAllChildren",
            tulip::hook::TulipConvention::Thiscall,
            tulip::hook::HookMetadata{ .m_priority = Priority::Replace }
        );
        if (auto sortRes = Mod::get()->claimHook(sortHook)) {
            g_sortHookInstalled = true;
        } else {
            log::warn(
                "[Osiris] Could not install CCSpriteBatchNode::sortAllChildren hook: {}",
                sortRes.unwrapErr()
            );
        }
    }

    g_hookInstalled = true;
    refreshBatchTargetIntegrityImpl();
    log::info(
        "[Osiris] Batch traversal accelerator installed (draw={}, sort={}, inlineDirty={}, directDraw={}, inlineSwap={}).",
        batchDrawAddr,
        g_sortHookInstalled ? batchSortAddr : nullptr,
        g_inlineDirtyBaselineValid,
        g_directDrawNumQuadsValid,
        g_textureAtlasVtable != nullptr
    );
}

void resetBatchVtableCache() noexcept {
    g_vtableCacheResetRequested.store(true, std::memory_order_relaxed);
}

void refreshBatchTargetIntegrity() noexcept {
    refreshBatchTargetIntegrityImpl();
}

unsigned long long skippedCleanSpriteCount() noexcept {
    return g_skippedCleanSprites.load(std::memory_order_relaxed);
}

unsigned long long inlinedDirtySpriteCount() noexcept {
    return g_inlinedDirtySprites.load(std::memory_order_relaxed);
}

unsigned long long acceleratedBatchSortCount() noexcept {
    return g_acceleratedBatchSorts.load(std::memory_order_relaxed);
}

} // namespace osiris::hooks

#include "hooks/AtlasUploadHook.hpp"
#include "hooks/CocosSymbolUtils.hpp"
#include "gpu/AtlasStreamOptimizer.hpp"
#include "gpu/GpuQuadCuller.hpp"

#include <Geode/Geode.hpp>
#include <Geode/loader/Hook.hpp>
#include <Geode/loader/Priority.hpp>
#include <Geode/cocos/textures/CCTextureAtlas.h>

using namespace geode::prelude;

namespace {

constexpr char const* kResizeCapacityExport = "?resizeCapacity@CCTextureAtlas@cocos2d@@QEAA_NI@Z";
constexpr char const* kResizeCapacityExportAlt = "?resizeCapacity@CCTextureAtlas@cocos2d@@UEAA_NI@Z";

constexpr char const* kDestroyAtlasExport = "??1CCTextureAtlas@cocos2d@@UEAA@XZ";
constexpr char const* kDestroyAtlasExportAlt = "??1CCTextureAtlas@cocos2d@@QEAA@XZ";

using AtlasResizeFn = bool (*)(cocos2d::CCTextureAtlas*, unsigned int);
using AtlasDestroyFn = void (*)(cocos2d::CCTextureAtlas*);

AtlasResizeFn g_resizeCapacity = nullptr;
AtlasDestroyFn g_destroyAtlas = nullptr;
bool g_hooksInstalled = false;

bool GEODE_CDECL_CALL onResizeCapacity(
    cocos2d::CCTextureAtlas* atlas,
    unsigned int newCapacity
) {
    if (!atlas) {
        return g_resizeCapacity(atlas, newCapacity);
    }

    unsigned int const preResizeCapacity = atlas->m_uCapacity;
    bool const isPrewarm = osiris::gpu::isPrewarmResizeActive();
    unsigned int const targetCapacity =
        osiris::gpu::computePromotedCapacity(atlas, newCapacity, isPrewarm);

    if (isPrewarm && targetCapacity <= preResizeCapacity) {
        return false;
    }

    osiris::gpu::notifyBeforeAtlasResize(atlas);
    if (g_resizeCapacity(atlas, targetCapacity)) {
        osiris::gpu::commitAtlasResize(
            atlas,
            preResizeCapacity,
            isPrewarm ? preResizeCapacity : newCapacity,
            targetCapacity,
            isPrewarm
        );
        return true;
    }

    if (!isPrewarm && targetCapacity != newCapacity) {
        bool const fallbackOk = g_resizeCapacity(atlas, newCapacity);
        if (fallbackOk) {
            osiris::gpu::commitAtlasResize(
                atlas,
                preResizeCapacity,
                newCapacity,
                newCapacity,
                false
            );
        }
        return fallbackOk;
    }
    return false;
}

void GEODE_CDECL_CALL onDestroyTextureAtlas(cocos2d::CCTextureAtlas* atlas) {
    osiris::gpu::releaseAtlasTracking(atlas);
    g_destroyAtlas(atlas);
}

} // namespace

namespace osiris::hooks {

void installAtlasUploadHook() {
    if (g_hooksInstalled) {
        return;
    }

    auto* resizeAddress = resolveCocosExport({ kResizeCapacityExport, kResizeCapacityExportAlt });
    auto* dtorAddress = resolveCocosExport({ kDestroyAtlasExport, kDestroyAtlasExportAlt });
    if (!resizeAddress || !dtorAddress) {
        log::warn(
            "[Osiris] Required CCTextureAtlas exports unavailable (resizeCapacity={}, ~CCTextureAtlas={}); "
            "batch pre-allocation is off.",
            resizeAddress,
            dtorAddress
        );
        return;
    }

    g_destroyAtlas = reinterpret_cast<AtlasDestroyFn>(dtorAddress);
    g_resizeCapacity = reinterpret_cast<AtlasResizeFn>(resizeAddress);

    auto dtorHook = Hook::create(
        dtorAddress,
        &onDestroyTextureAtlas,
        "cocos2d::CCTextureAtlas::~CCTextureAtlas",
        tulip::hook::TulipConvention::Thiscall,
        tulip::hook::HookMetadata{ .m_priority = Priority::VeryEarly }
    );

    auto dtorRes = Mod::get()->claimHook(dtorHook);
    if (!dtorRes) {
        log::warn("[Osiris] Could not install ~CCTextureAtlas hook: {}", dtorRes.unwrapErr());
        return;
    }
    Hook* claimedDtorHook = dtorRes.unwrap();

    auto resizeHook = Hook::create(
        resizeAddress,
        &onResizeCapacity,
        "cocos2d::CCTextureAtlas::resizeCapacity",
        tulip::hook::TulipConvention::Thiscall,
        tulip::hook::HookMetadata{ .m_priority = Priority::Replace }
    );

    if (auto resizeRes = Mod::get()->claimHook(resizeHook); !resizeRes) {
        (void)Mod::get()->disownHook(claimedDtorHook);
        log::warn("[Osiris] Could not install resizeCapacity hook: {}", resizeRes.unwrapErr());
        return;
    }

    g_hooksInstalled = true;
    log::info(
        "[Osiris] Batch pre-allocation hooks installed (resizeCapacity={}, ~CCTextureAtlas={}).",
        resizeAddress,
        dtorAddress
    );
}

} // namespace osiris::hooks

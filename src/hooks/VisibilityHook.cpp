#include "hooks/VisibilityHook.hpp"
#include "config/OsirisConfig.hpp"

#include <Geode/Geode.hpp>
#include <Geode/binding/ColorActionSprite.hpp>
#include <Geode/binding/GJEffectManager.hpp>
#include <Geode/binding/GJSpriteColor.hpp>
#include <Geode/binding/GameObject.hpp>
#include <Geode/binding/PlayLayer.hpp>
#include <Geode/binding/PlayerObject.hpp>
#include <Geode/loader/Hook.hpp>
#include <Geode/modify/GJEffectManager.hpp>
#include <Geode/modify/PlayLayer.hpp>

#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace geode::prelude;

namespace {

Hook* g_playLayerUpdateVisHook = nullptr;
Hook* g_effectMgrCalcLbgHook = nullptr;

// Pre-reserved main-thread scratch buffers (zero heap allocation per frame).
PlayLayer* g_activeVisPlayLayer = nullptr;
bool g_partitionedThisFrame = false;
std::vector<GameObject*> g_savedActiveObjects;
std::vector<std::uint32_t> g_keyComputedBits;

std::atomic<unsigned long long> g_visFastObjects{0ull};
std::atomic<unsigned long long> g_visSlowObjects{0ull};
std::atomic<unsigned long long> g_visColorSkips{0ull};
std::atomic<unsigned long long> g_visChildColorSkips{0ull};
std::atomic<unsigned long long> g_visGlowColorSkips{0ull};
std::atomic<unsigned long long> g_visOpacitySkips{0ull};
std::atomic<unsigned long long> g_visZeroAlphaSkips{0ull};

// Lightweight QPC frame-time profiler state (main/render thread).
std::atomic<bool> g_profilerLevelActive{false};
osiris::vis::FrameTimeRecorder g_frameRecorder{};
LARGE_INTEGER g_qpcFreq{};
LARGE_INTEGER g_prevQpc{};
bool g_hasPrevQpc = false;
unsigned int g_lastSampledDirectorFrame = UINT_MAX;
unsigned int g_warmupRemaining = 0u;

[[nodiscard]] inline osiris::vis::Rgb8 toRgb8(cocos2d::ccColor3B c) noexcept {
    return osiris::vis::Rgb8{ c.r, c.g, c.b };
}

[[nodiscard]] inline bool isSimpleSpriteObjectType(GameObjectType t) noexcept {
    return t == GameObjectType::Decoration ||
           t == GameObjectType::Solid ||
           t == GameObjectType::Slope ||
           t == GameObjectType::Hazard;
}

[[nodiscard]] inline bool checkAndMarkKeyComputed(int key) noexcept {
    if (key <= 0) {
        return false;
    }
    auto const uKey = static_cast<std::size_t>(key);
    std::size_t const wordIdx = uKey >> 5u;
    if (wordIdx >= g_keyComputedBits.size()) {
        g_keyComputedBits.resize(wordIdx + 16u, 0u);
    }
    std::uint32_t const bitMask = 1u << (uKey & 31u);
    if ((g_keyComputedBits[wordIdx] & bitMask) != 0u) {
        return true;
    }
    g_keyComputedBits[wordIdx] |= bitMask;
    return false;
}

[[nodiscard]] inline float computeObjectChannelOpacity(
    GameObject* obj,
    int colorID,
    ColorActionSprite* actionSprite
) noexcept {
    float opac = 1.0f;
    if (colorID > 0 && actionSprite != nullptr) {
        opac = osiris::vis::computeChannelActionOpacityExact(actionSprite->m_opacity);
    }
    if (obj->m_opacityGroupCount > 0) {
        opac *= obj->groupOpacityMod();
    }
    return opac;
}

[[nodiscard]] inline cocos2d::ccColor3B resolveObjectColorFast(
    GameObject* obj,
    int colorID,
    bool isMain
) {
    // Exact match to GameObject::colorForMode (`0x1401a1f90` / `0x1401a20c0`) when there are
    // no color-group modifiers, no HSV shift, and no special LBG/white/black IDs (1010..1012).
    bool const usesHsv = isMain ? obj->m_baseUsesHSV : obj->m_detailUsesHSV;
    if (obj->m_colorGroupCount <= 0 && !usesHsv) {
        if (colorID <= 0) {
            return cocos2d::ccColor3B{ 255, 255, 255 };
        }
        if (colorID < 1010 || colorID > 1012) {
            ColorActionSprite* const spr =
                isMain ? obj->m_mainActionSprite : obj->m_detailActionSprite;
            if (spr != nullptr) {
                return spr->m_copyColor;
            }
        }
    }
    return obj->colorForMode(colorID, isMain);
}

void processEligibleActiveObject(
    PlayLayer* pl,
    GameObject* obj,
    cocos2d::CCPoint const& realPos,
    osiris::vis::Rgb8 lbgComputed,
    osiris::vis::Rgb8 lbgChanCol,
    osiris::config::OsirisSnapshot cfg,
    unsigned long long& localColorSkips,
    unsigned long long& localChildColorSkips,
    unsigned long long& localGlowColorSkips,
    unsigned long long& localOpacitySkips,
    unsigned long long& localZeroAlphaSkips
) {
    // 1. Main color & base opacity (using PlayLayer::m_keyColors/m_keyOpacities cache).
    cocos2d::ccColor3B mainCol{ 255, 255, 255 };
    float mainOpac = 1.0f;
    int const mainKey = obj->m_mainColorKeyIndex;
    if (mainKey > 0 &&
        static_cast<std::size_t>(mainKey) < pl->m_keyColors.size() &&
        static_cast<std::size_t>(mainKey) < pl->m_keyOpacities.size()) {
        if (!checkAndMarkKeyComputed(mainKey)) {
            pl->m_keyColors[mainKey] = resolveObjectColorFast(obj, obj->m_activeMainColorID, true);
            mainOpac = computeObjectChannelOpacity(
                obj,
                obj->m_activeMainColorID,
                obj->m_mainActionSprite
            );
            pl->m_keyOpacities[mainKey] = mainOpac;
        }
        mainCol = pl->m_keyColors[mainKey];
        mainOpac = pl->m_keyOpacities[mainKey];
    } else {
        mainCol = resolveObjectColorFast(obj, obj->m_activeMainColorID, true);
        mainOpac = computeObjectChannelOpacity(
            obj,
            obj->m_activeMainColorID,
            obj->m_mainActionSprite
        );
    }
    if (obj->m_baseColor) {
        obj->m_baseColor->m_opacity = mainOpac;
    }

    // 2. Detail color & detail opacity.
    cocos2d::ccColor3B detailCol{ 255, 255, 255 };
    float detailOpac = 1.0f;
    bool hasDetailColorUpdate = false;
    cocos2d::CCSprite* const colorSpr = obj->m_colorSprite;
    if (colorSpr != nullptr) {
        int const detailKey = obj->m_detailColorKeyIndex;
        if (detailKey > 0 &&
            static_cast<std::size_t>(detailKey) < pl->m_keyColors.size() &&
            static_cast<std::size_t>(detailKey) < pl->m_keyOpacities.size()) {
            if (!checkAndMarkKeyComputed(detailKey)) {
                pl->m_keyColors[detailKey] = resolveObjectColorFast(obj, obj->m_activeDetailColorID, false);
                detailOpac = computeObjectChannelOpacity(
                    obj,
                    obj->m_activeDetailColorID,
                    obj->m_detailActionSprite
                );
                pl->m_keyOpacities[detailKey] = detailOpac;
            }
            detailCol = pl->m_keyColors[detailKey];
            detailOpac = pl->m_keyOpacities[detailKey];
            hasDetailColorUpdate = true;
        } else if (obj->m_activeDetailColorID != 0 || obj->m_customColorType != 0) {
            detailCol = resolveObjectColorFast(obj, obj->m_activeDetailColorID, false);
            detailOpac = computeObjectChannelOpacity(
                obj,
                obj->m_activeDetailColorID,
                obj->m_detailActionSprite
            );
            hasDetailColorUpdate = true;
        }
        if (obj->m_detailColor) {
            obj->m_detailColor->m_opacity = detailOpac;
        }
    }

    // 3. Keep already-activated object alive across preUpdateVisibility and sync moved position
    //    (exact match to GameObject::activateObject 0x140190af0 & applyEnterEffect 0x1403b17a1).
    bool const wasActivated = obj->m_isActivated;
    if (wasActivated) {
        obj->m_shouldDeactivate = false;
    } else {
        obj->activateObject();
    }
    cocos2d::CCPoint const& curPos = obj->getPosition();
    if (realPos.x != curPos.x || realPos.y != curPos.y) {
        obj->setPosition(realPos);
    }

    // 4. Opt-in Ultra visual pruning (`ultra-prune-glow`, default OFF).
    cocos2d::CCSprite* const glowSpr = obj->m_glowSprite;
    bool const pruneThisGlow =
        cfg.ultraPruneGlow() &&
        glowSpr != nullptr &&
        obj->m_objectType == GameObjectType::Decoration;
    if (pruneThisGlow) {
        if (glowSpr->isVisible()) {
            glowSpr->setVisible(false);
        }
    }

    // 5. Compute expected uniform opacity bytes once.
    std::uint8_t expMainAlpha = 255u;
    std::uint8_t expDetailAlpha = 255u;
    std::uint8_t expGlowAlpha = 255u;
    osiris::vis::computeExpectedUniformOpacityBytes(
        obj->m_opacityMod,
        obj->m_opacityMod2,
        obj->m_baseColor ? obj->m_baseColor->m_opacity : 1.0f,
        obj->m_detailColor ? obj->m_detailColor->m_opacity : 1.0f,
        obj->m_isObjectBlack,
        obj->m_blackChildOpacityLocked,
        false,
        obj->m_isColorSpriteBlack,
        false,
        false,
        expMainAlpha,
        expDetailAlpha,
        expGlowAlpha
    );

    bool const canSkipOpacity = wasActivated && !obj->m_isInvisible &&
        osiris::vis::shouldSkipUniformOpacityWrite(
            expMainAlpha,
            obj->_realOpacity,
            obj->getChildrenCount() != 0u,
            colorSpr != nullptr,
            obj->m_colorSpriteLocked,
            expDetailAlpha,
            colorSpr ? colorSpr->_realOpacity : 255u,
            colorSpr ? (colorSpr->getChildrenCount() != 0u) : false,
            glowSpr != nullptr && !pruneThisGlow,
            expGlowAlpha,
            glowSpr ? glowSpr->_realOpacity : 255u,
            glowSpr ? (glowSpr->getChildrenCount() != 0u) : false,
            obj->m_hasParticles,
            obj->m_isObjectBlack || obj->m_isColorSpriteBlack || obj->m_blackChildOpacityLocked
        );

    // Opt-in zero-opacity pruning (`ultra-skip-zero-opacity`, default OFF).
    if (cfg.ultraSkipZeroOpacity() &&
        wasActivated &&
        !obj->m_isInvisible &&
        expMainAlpha == 0u &&
        (colorSpr == nullptr || obj->m_colorSpriteLocked || expDetailAlpha == 0u) &&
        (glowSpr == nullptr || expGlowAlpha == 0u)) {
        if (!canSkipOpacity) {
            obj->setOpacity(255);
        }
        ++localZeroAlphaSkips;
        return;
    }

    // 6. Main color (skip when _realColor and implicit glow color already match).
    osiris::vis::Rgb8 const mainRgb = toRgb8(mainCol);
    if (!wasActivated ||
        !osiris::vis::shouldSkipObjectColorWrite(
            mainRgb,
            toRgb8(obj->_realColor),
            static_cast<std::uint16_t>(obj->m_colorType),
            obj->m_customGlowColor,
            glowSpr != nullptr && !pruneThisGlow,
            glowSpr ? toRgb8(glowSpr->_realColor) : osiris::vis::Rgb8{},
            obj->m_particleUseObjectColor,
            obj->m_hasAnimatedChild
        )) {
        obj->updateMainColor(mainCol);
    } else {
        ++localColorSkips;
    }

    // 7. Detail color (vanilla calls setChildColor unconditionally -- skip exact no-ops).
    if (hasDetailColorUpdate) {
        osiris::vis::Rgb8 const detailRgb = toRgb8(detailCol);
        if (!wasActivated ||
            !osiris::vis::shouldSkipChildColorWrite(
                detailRgb,
                toRgb8(colorSpr->_realColor),
                static_cast<std::uint16_t>(obj->m_childColorType),
                colorSpr->getChildrenCount() != 0u
            )) {
            obj->updateSecondaryColor(detailCol);
        } else {
            ++localChildColorSkips;
        }
    }

    // 8. Glow color (vanilla calls setGlowColor unconditionally -- skip exact no-ops).
    if (!pruneThisGlow &&
        glowSpr != nullptr &&
        !obj->m_cantColorGlow &&
        (obj->m_customGlowColor || obj->m_objectID == 0x8f)) {
        osiris::vis::Rgb8 const glowRgb =
            (obj->m_customGlowColor && obj->m_glowColorIsLBG) ? lbgChanCol : lbgComputed;
        cocos2d::ccColor3B const glowCc{ glowRgb.r, glowRgb.g, glowRgb.b };
        if (!wasActivated ||
            !osiris::vis::shouldSkipGlowColorWrite(
                glowRgb,
                toRgb8(glowSpr->_realColor),
                glowSpr->getChildrenCount() != 0u
            )) {
            obj->setGlowColor(glowCc);
        } else {
            ++localGlowColorSkips;
        }
    }

    // 9. Opacity (vanilla updates m_colorSprite & m_glowSprite even when main opacity matches).
    if (!obj->m_isInvisible) {
        if (!canSkipOpacity) {
            obj->setOpacity(255);
        } else {
            ++localOpacitySkips;
        }
    }
}

void partitionAndAccelerateActiveObjects(
    PlayLayer* pl,
    GJEffectManager* em,
    osiris::config::OsirisSnapshot cfg
) {
    if (!pl || !em || pl->m_isEditor || pl->m_activeObjectsCount <= 0) {
        return;
    }
    if (pl->m_resetActiveObjects || !pl->m_player1 || pl->m_player1->_realOpacity != 255) {
        return;
    }
    if (pl->m_gameState.m_levelFlipProgress != 0.0f &&
        pl->m_gameState.m_levelFlipProgress != 1.0f) {
        return;
    }
    if (!pl->m_blendingColors.empty()) {
        return;
    }

    int const totalCount = pl->m_activeObjectsCount;
    if (static_cast<std::size_t>(totalCount) > pl->m_activeObjects.size()) {
        return;
    }

    ColorActionSprite* const bgSpr = em->getColorSprite(1000);
    cocos2d::ccColor3B const bgCol = bgSpr ? bgSpr->m_copyColor : cocos2d::ccColor3B{ 255, 255, 255 };
    osiris::vis::Rgb8 const lbgComputed = osiris::vis::transformLightBgHsv(toRgb8(bgCol));

    ColorActionSprite* const lbgSpr = em->getColorSprite(1007);
    osiris::vis::Rgb8 const lbgChanCol = lbgSpr
        ? toRgb8(lbgSpr->m_copyColor)
        : osiris::vis::Rgb8{ 255, 255, 255 };

    std::size_t const neededWords = static_cast<std::size_t>(std::max(1, pl->m_nextColorKey) + 32) / 32u;
    if (g_keyComputedBits.size() < neededWords) {
        g_keyComputedBits.resize(neededWords, 0u);
    }
    std::fill(g_keyComputedBits.begin(), g_keyComputedBits.end(), 0u);

    float const camLeft = pl->m_gameState.m_cameraLastPosition.x;
    float const camRight = camLeft + pl->m_cameraWidth;
    float const fadeLeft = camLeft + 72.0f;
    float const fadeRight = camRight - 72.0f;
    float const camMidX = camLeft + pl->m_halfCameraWidth;

    auto const& enterMap = pl->m_gameState.m_enterChannelMap;
    auto const& exitMap = pl->m_gameState.m_exitChannelMap;

    g_savedActiveObjects.resize(static_cast<std::size_t>(totalCount));
    std::memcpy(
        g_savedActiveObjects.data(),
        pl->m_activeObjects.data(),
        static_cast<std::size_t>(totalCount) * sizeof(GameObject*)
    );
    g_partitionedThisFrame = true;

    int slowWriteIdx = 0;
    unsigned long long localFast = 0ull;
    unsigned long long localSlow = 0ull;
    unsigned long long localColorSkips = 0ull;
    unsigned long long localChildColorSkips = 0ull;
    unsigned long long localGlowColorSkips = 0ull;
    unsigned long long localOpacitySkips = 0ull;
    unsigned long long localZeroAlphaSkips = 0ull;

    for (int i = 0; i < totalCount; ++i) {
        GameObject* const obj = g_savedActiveObjects[static_cast<std::size_t>(i)];
        if (!obj) {
            pl->m_activeObjects[static_cast<std::size_t>(slowWriteIdx++)] = obj;
            ++localSlow;
            continue;
        }

        if (cfg.ultraPruneGlow() && obj->m_objectType == GameObjectType::Decoration) {
            if (cocos2d::CCSprite* glow = obj->m_glowSprite; glow != nullptr && glow->isVisible()) {
                glow->setVisible(false);
            }
        }

        bool const safeSimple =
            obj->m_isActivated &&
            !obj->m_isHide &&
            !obj->m_unk3F8 &&
            !obj->m_isUIObject &&
            !obj->m_isInvisibleBlock &&
            !obj->m_hasParticles &&
            !obj->m_usesAudioScale &&
            !obj->m_hasCustomChild &&
            !obj->m_hasAnimatedChild &&
            !obj->m_hasAreaParent &&
            obj->m_areaOpacityIndex == 0 &&
            obj->m_colorType != 2 &&
            obj->m_childColorType != 2 &&
            !obj->m_shouldBlendBase &&
            !obj->m_shouldBlendDetail &&
            isSimpleSpriteObjectType(obj->m_objectType) &&
            !obj->getHasSyncedAnimation() &&
            !obj->getHasRotateAction();

        if (!safeSimple) {
            pl->m_activeObjects[static_cast<std::size_t>(slowWriteIdx++)] = obj;
            ++localSlow;
            continue;
        }

        // Exact vanilla parity (PlayLayer::updateVisibility 0x1403afd27..0x1403b008c and
        // applyEnterEffect 0x1403b1660): with no running enter/exit effect, a channel value of
        // -1 (default edge fade) or -2 (DontEnter) yields opacity 255 and only a position sync
        // for any object whose fade margin lies strictly inside [camLeft + 72, camRight - 72]
        // (matching GD's 70.0f edge-fade ramp `.rdata 0x140623244`).
        cocos2d::CCPoint const realPos = obj->getRealPosition();
        float const margin = obj->m_fadeMargin;
        bool const insideEnterZone = (realPos.x > fadeLeft && realPos.x < fadeRight);
        bool const insideFadeZone = obj->m_ignoreFade ||
            ((realPos.x + margin) > fadeLeft && (realPos.x - margin) < fadeRight);
        bool eligible = insideEnterZone &&
            insideFadeZone &&
            obj->m_enterType == -1 &&
            obj->m_exitType == -1 &&
            !obj->m_unk3E8;
        if (eligible) {
            bool const isRight = (realPos.x > camMidX);
            auto const& activeMap = isRight ? enterMap : exitMap;
            int const ch = static_cast<int>(obj->m_enterChannel);
            if (ch < 0 || static_cast<std::size_t>(ch) >= activeMap.size()) {
                eligible = false;
            } else {
                int const chVal = activeMap[static_cast<std::size_t>(ch)];
                eligible = (chVal == -1 || chVal == -2) ||
                    (obj->m_ignoreEnter && chVal != -15);
            }
        }

        if (!eligible) {
            pl->m_activeObjects[static_cast<std::size_t>(slowWriteIdx++)] = obj;
            ++localSlow;
            continue;
        }

        ++localFast;
        processEligibleActiveObject(
            pl,
            obj,
            realPos,
            lbgComputed,
            lbgChanCol,
            cfg,
            localColorSkips,
            localChildColorSkips,
            localGlowColorSkips,
            localOpacitySkips,
            localZeroAlphaSkips
        );
    }

    pl->m_activeObjectsCount = slowWriteIdx;

    if (localFast != 0ull) {
        g_visFastObjects.store(
            g_visFastObjects.load(std::memory_order_relaxed) + localFast,
            std::memory_order_relaxed
        );
    }
    if (localSlow != 0ull) {
        g_visSlowObjects.store(
            g_visSlowObjects.load(std::memory_order_relaxed) + localSlow,
            std::memory_order_relaxed
        );
    }
    if (localColorSkips != 0ull) {
        g_visColorSkips.store(
            g_visColorSkips.load(std::memory_order_relaxed) + localColorSkips,
            std::memory_order_relaxed
        );
    }
    if (localChildColorSkips != 0ull) {
        g_visChildColorSkips.store(
            g_visChildColorSkips.load(std::memory_order_relaxed) + localChildColorSkips,
            std::memory_order_relaxed
        );
    }
    if (localGlowColorSkips != 0ull) {
        g_visGlowColorSkips.store(
            g_visGlowColorSkips.load(std::memory_order_relaxed) + localGlowColorSkips,
            std::memory_order_relaxed
        );
    }
    if (localOpacitySkips != 0ull) {
        g_visOpacitySkips.store(
            g_visOpacitySkips.load(std::memory_order_relaxed) + localOpacitySkips,
            std::memory_order_relaxed
        );
    }
    if (localZeroAlphaSkips != 0ull) {
        g_visZeroAlphaSkips.store(
            g_visZeroAlphaSkips.load(std::memory_order_relaxed) + localZeroAlphaSkips,
            std::memory_order_relaxed
        );
    }
}

class $modify(OsirisPlayLayerVisHook, PlayLayer) {
    static void onModify(auto& self) {
        if (auto res = self.getHook("PlayLayer::updateVisibility")) {
            Hook* h = res.unwrap();
            (void)h->setAutoEnable(false);
            g_playLayerUpdateVisHook = h;
        }
    }

    void updateVisibility(float dt) {
        auto const cfg = osiris::config::OsirisConfig::get().snapshot();
        if (!cfg.fastVisibility() || this->m_isEditor) {
            PlayLayer::updateVisibility(dt);
            return;
        }

        PlayLayer* const prevPl = g_activeVisPlayLayer;
        bool const prevPart = g_partitionedThisFrame;
        g_activeVisPlayLayer = this;
        g_partitionedThisFrame = false;

        PlayLayer::updateVisibility(dt);

        if (cfg.ultraPruneGlow()) {
            int const rawSlowCount = this->m_activeObjectsCount;
            std::size_t const slowCount = (rawSlowCount > 0)
                ? std::min<std::size_t>(
                      static_cast<std::size_t>(rawSlowCount),
                      this->m_activeObjects.size()
                  )
                : 0u;
            for (std::size_t i = 0u; i < slowCount; ++i) {
                GameObject* const obj = this->m_activeObjects[i];
                if (obj && obj->m_objectType == GameObjectType::Decoration) {
                    if (cocos2d::CCSprite* glow = obj->m_glowSprite;
                        glow != nullptr && glow->isVisible()) {
                        glow->setVisible(false);
                    }
                }
            }
        }

        if (g_partitionedThisFrame && !g_savedActiveObjects.empty()) {
            std::size_t const restoredCount = g_savedActiveObjects.size();
            if (restoredCount <= this->m_activeObjects.size()) {
                std::memcpy(
                    this->m_activeObjects.data(),
                    g_savedActiveObjects.data(),
                    restoredCount * sizeof(GameObject*)
                );
                this->m_activeObjectsCount = static_cast<int>(restoredCount);
            }
        }
        g_partitionedThisFrame = prevPart;
        g_activeVisPlayLayer = prevPl;
    }
};

class $modify(OsirisEffectMgrVisHook, GJEffectManager) {
    static void onModify(auto& self) {
        if (auto res = self.getHook("GJEffectManager::calculateLightBGColor")) {
            Hook* h = res.unwrap();
            (void)h->setAutoEnable(false);
            g_effectMgrCalcLbgHook = h;
        }
    }

    void calculateLightBGColor(cocos2d::ccColor3B color) {
        GJEffectManager::calculateLightBGColor(color);

        PlayLayer* const pl = g_activeVisPlayLayer;
        if (!pl || pl->m_effectManager != this) {
            return;
        }
        g_activeVisPlayLayer = nullptr;

        auto const cfg = osiris::config::OsirisConfig::get().snapshot();
        if (!cfg.fastVisibility()) {
            return;
        }
        partitionAndAccelerateActiveObjects(pl, this, cfg);
    }
};

} // namespace

namespace osiris::hooks {

void syncVisibilityHooks(bool enableFastVis) noexcept {
    g_activeVisPlayLayer = nullptr;
    g_partitionedThisFrame = false;

    for (Hook* h : { g_playLayerUpdateVisHook, g_effectMgrCalcLbgHook }) {
        if (!h) {
            continue;
        }
        bool const currentlyEnabled = h->isEnabled();
        if (enableFastVis && !currentlyEnabled) {
            (void)h->enable();
        } else if (!enableFastVis && currentlyEnabled) {
            (void)h->disable();
        }
    }
}

void setFrameProfilerLevelActive(bool active) noexcept {
    g_profilerLevelActive.store(active, std::memory_order_relaxed);
    if (!active) {
        g_hasPrevQpc = false;
        g_lastSampledDirectorFrame = UINT_MAX;
    }
}

bool isFrameProfilerLevelActive() noexcept {
    return g_profilerLevelActive.load(std::memory_order_relaxed);
}

void resetVisibilityTelemetry() noexcept {
    g_visFastObjects.store(0ull, std::memory_order_relaxed);
    g_visSlowObjects.store(0ull, std::memory_order_relaxed);
    g_visColorSkips.store(0ull, std::memory_order_relaxed);
    g_visChildColorSkips.store(0ull, std::memory_order_relaxed);
    g_visGlowColorSkips.store(0ull, std::memory_order_relaxed);
    g_visOpacitySkips.store(0ull, std::memory_order_relaxed);
    g_visZeroAlphaSkips.store(0ull, std::memory_order_relaxed);
}

void resetFrameProfilerWindow(unsigned int warmupFrames) noexcept {
    g_frameRecorder.reset();
    g_hasPrevQpc = false;
    g_warmupRemaining = warmupFrames;
    g_lastSampledDirectorFrame = UINT_MAX;
}

void notifyBatchFrameTick(unsigned int directorTotalFrames) noexcept {
    if (!g_profilerLevelActive.load(std::memory_order_relaxed)) {
        return;
    }
    if (directorTotalFrames == g_lastSampledDirectorFrame) {
        return;
    }
    g_lastSampledDirectorFrame = directorTotalFrames;

    if (g_qpcFreq.QuadPart == 0) {
        QueryPerformanceFrequency(&g_qpcFreq);
        if (g_qpcFreq.QuadPart <= 0) {
            return;
        }
    }

    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    if (g_warmupRemaining > 0u) {
        --g_warmupRemaining;
        g_prevQpc = now;
        g_hasPrevQpc = true;
        return;
    }
    if (g_hasPrevQpc) {
        double const dtMs =
            static_cast<double>(now.QuadPart - g_prevQpc.QuadPart) * 1000.0 /
            static_cast<double>(g_qpcFreq.QuadPart);
        // Ignore multi-second pause gaps (> 500 ms) so pause menu doesn't skew 1% Low.
        if (dtMs > 0.0 && dtMs <= 500.0) {
            g_frameRecorder.recordFrameMs(dtMs);
        }
    }
    g_prevQpc = now;
    g_hasPrevQpc = true;
}

osiris::vis::FrameStatsSummary consumeAndResetFrameStats() noexcept {
    osiris::vis::FrameStatsSummary summary = g_frameRecorder.summarize();
    resetFrameProfilerWindow(2u);
    return summary;
}

unsigned long long visFastObjectCount() noexcept {
    return g_visFastObjects.load(std::memory_order_relaxed);
}

unsigned long long visSlowFallbackObjectCount() noexcept {
    return g_visSlowObjects.load(std::memory_order_relaxed);
}

unsigned long long visColorSkipCount() noexcept {
    return g_visColorSkips.load(std::memory_order_relaxed);
}

unsigned long long visChildColorSkipCount() noexcept {
    return g_visChildColorSkips.load(std::memory_order_relaxed);
}

unsigned long long visGlowColorSkipCount() noexcept {
    return g_visGlowColorSkips.load(std::memory_order_relaxed);
}

unsigned long long visOpacitySkipCount() noexcept {
    return g_visOpacitySkips.load(std::memory_order_relaxed);
}

unsigned long long visZeroAlphaSkipCount() noexcept {
    return g_visZeroAlphaSkips.load(std::memory_order_relaxed);
}

} // namespace osiris::hooks

#include "hooks/TriggerGroupHook.hpp"
#include "hooks/BatchTransformMath.hpp"
#include "config/OsirisConfig.hpp"

#include <Geode/Geode.hpp>
#include <Geode/binding/GJBaseGameLayer.hpp>
#include <Geode/binding/GameObject.hpp>
#include <Geode/binding/PlayLayer.hpp>
#include <Geode/cocos/cocoa/CCAffineTransform.h>
#include <Geode/cocos/cocoa/CCArray.h>
#include <Geode/cocos/support/data_support/ccCArray.h>
#include <Geode/loader/Hook.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <xmmintrin.h>

using namespace geode::prelude;

namespace {

Hook* g_moveObjectsHook = nullptr;
Hook* g_rotateObjectsHook = nullptr;

std::atomic<unsigned long long> g_skippedSectionUpdates{0ull};
std::atomic<unsigned long long> g_acceleratedRotateObjects{0ull};

class $modify(OsirisTriggerGroupHooks, GJBaseGameLayer) {
    static void onModify(auto& self) {
        if (auto res = self.getHook("GJBaseGameLayer::moveObjects")) {
            Hook* h = res.unwrap();
            h->setAutoEnable(false);
            g_moveObjectsHook = h;
        }
        if (auto res = self.getHook("GJBaseGameLayer::rotateObjects")) {
            Hook* h = res.unwrap();
            h->setAutoEnable(false);
            g_rotateObjectsHook = h;
        }
    }

    void moveObjects(cocos2d::CCArray* objects, double dx, double dy, bool lockPlayerY) {
        auto const cfg = osiris::config::OsirisConfig::get().snapshot();
        PlayLayer* pl = PlayLayer::get();
        if (!cfg.ultraMode() ||
            !pl ||
            static_cast<GJBaseGameLayer*>(pl) != static_cast<GJBaseGameLayer*>(this) ||
            this->m_isEditor) {
            GJBaseGameLayer::moveObjects(objects, dx, dy, lockPlayerY);
            return;
        }

        if (!objects) {
            return;
        }

        bool const hasDx = (dx != 0.0);
        bool const hasDy = (dy != 0.0);
        this->m_movedCount += static_cast<int>(objects->count());

        cocos2d::ccArray* data = objects->data;
        unsigned long long localSkippedSections = 0ull;
        auto* selfLayer = static_cast<GJBaseGameLayer*>(this);

        if (data && data->num != 0u) {
            int const cmdIdx = this->m_gameState.m_commandIndex;
            float const secXF = this->m_sectionXFactor;
            float const secYF = this->m_sectionYFactor;
            unsigned int const count = data->num;
            cocos2d::CCObject** arr = data->arr;

            for (unsigned int i = 0u; i < count; ++i) {
                if (i + 4u < count) {
                    if (char const* const pf = reinterpret_cast<char const*>(arr[i + 4u])) {
                        _mm_prefetch(pf, _MM_HINT_T0);
                        _mm_prefetch(pf + offsetof(GameObject, m_positionX), _MM_HINT_T0);
                    }
                }
                auto* obj = static_cast<GameObject*>(arr[i]);
                if (!obj) {
                    break;
                }

                if (!obj->m_isDecoration2 && obj->m_unk4C4 != cmdIdx) {
                    obj->m_lastPosition.x = static_cast<float>(obj->m_positionX);
                    obj->m_lastPosition.y = static_cast<float>(obj->m_positionY);
                    obj->m_unk4C4 = cmdIdx;
                    obj->m_isObjectRectDirty = true;
                    obj->m_isOrientedBoxDirty = true;
                }

                if (hasDx && !obj->m_tempOffsetXRelated) {
                    obj->m_positionX += dx;
                }
                if (hasDy) {
                    obj->m_positionY += dy;
                }

                obj->m_isObjectPosDirty = true;
                obj->m_isUnmodifiedPosDirty = true;

                int const oldSecX = obj->m_outerSectionIndex;
                if (oldSecX >= 0) {
                    if (hasDx || hasDy) {
                        int const newSecX =
                            osiris::math::computeSectionIndexExact(obj->m_positionX, secXF);
                        int const newSecY =
                            osiris::math::computeSectionIndexExact(obj->m_positionY, secYF);
                        if (newSecX != oldSecX || newSecY != obj->m_middleSectionIndex) {
                            selfLayer->updateObjectSection(obj);
                        } else {
                            ++localSkippedSections;
                        }
                    } else {
                        ++localSkippedSections;
                    }
                }
            }
        }

        // Must dispatch virtually through `GJBaseGameLayer*` (out-of-line in Windows bindings).
        selfLayer->updateDisabledObjectsLastPos(objects);

        if (localSkippedSections != 0ull) {
            g_skippedSectionUpdates.store(
                g_skippedSectionUpdates.load(std::memory_order_relaxed) + localSkippedSections,
                std::memory_order_relaxed
            );
        }
    }

    void rotateObjects(
        cocos2d::CCArray* objects,
        float rotation,
        cocos2d::CCPoint position,
        cocos2d::CCPoint offset,
        bool finished,
        bool unused
    ) {
        auto const cfg = osiris::config::OsirisConfig::get().snapshot();
        PlayLayer* pl = PlayLayer::get();
        if (!cfg.ultraMode() ||
            !pl ||
            static_cast<GJBaseGameLayer*>(pl) != static_cast<GJBaseGameLayer*>(this) ||
            this->m_isEditor ||
            !this->m_objectLayer ||
            !this->m_areaRotateNode ||
            !this->m_areaSkewNode ||
            !this->m_areaScaleNode ||
            !this->m_areaTransformNode2) {
            GJBaseGameLayer::rotateObjects(objects, rotation, position, offset, finished, unused);
            return;
        }

        if (!objects) {
            return;
        }

        cocos2d::ccArray* data = objects->data;
        if (!data || data->num == 0u) {
            GJBaseGameLayer::rotateObjects(objects, rotation, position, offset, finished, unused);
            return;
        }

        float const origScaleX = this->m_objectLayer->getScaleX();
        float const origScaleY = this->m_objectLayer->getScaleY();
        cocos2d::CCPoint const origPos = this->m_objectLayer->getPosition();

        this->m_objectLayer->setScale(1.0f);
        this->m_objectLayer->setPosition({ 0.0f, 0.0f });

        this->m_areaTransformNode2->setPosition({ 0.0f, 0.0f });
        this->m_areaRotateNode->setPosition(position);
        this->m_areaRotateNode->setScaleX(1.0f);
        this->m_areaRotateNode->setScaleY(1.0f);
        this->m_areaRotateNode->setSkewX(0.0f);
        this->m_areaRotateNode->setSkewY(0.0f);
        this->m_areaScaleNode->setScaleX(1.0f);
        this->m_areaScaleNode->setScaleY(1.0f);
        this->m_areaSkewNode->setSkewX(0.0f);
        this->m_areaSkewNode->setSkewY(0.0f);
        this->m_areaRotateNode->setRotation(rotation);

        this->m_areaTransformNode2->retain();
        this->m_areaTransformNode2->removeFromParentAndCleanup(false);
        this->m_areaRotateNode->addChild(this->m_areaTransformNode2);
        this->m_areaTransformNode2->release();

        cocos2d::CCAffineTransform const rotCC = this->m_areaRotateNode->nodeToWorldTransform();
        (void)this->m_areaSkewNode->nodeToWorldTransform();
        (void)this->m_areaScaleNode->nodeToWorldTransform();

        this->m_areaTransformNode2->setScaleX(1.0f);
        this->m_areaTransformNode2->setScaleY(1.0f);
        this->m_areaTransformNode2->setSkewX(0.0f);
        this->m_areaTransformNode2->setSkewY(0.0f);
        this->m_areaTransformNode2->setRotation(0.0f);

        osiris::math::Affine2D const rotMat{
            rotCC.a,
            rotCC.b,
            rotCC.c,
            rotCC.d,
            rotCC.tx,
            rotCC.ty
        };

        int const cmdIdx = this->m_gameState.m_commandIndex;
        float const secXF = this->m_sectionXFactor;
        float const secYF = this->m_sectionYFactor;
        unsigned int const count = data->num;
        cocos2d::CCObject** arr = data->arr;
        auto* selfLayer = static_cast<GJBaseGameLayer*>(this);

        unsigned long long localSkippedSections = 0ull;
        unsigned long long localRotatedObjects = 0ull;

        for (unsigned int i = 0u; i < count; ++i) {
            if (i + 4u < count) {
                if (char const* const pf = reinterpret_cast<char const*>(arr[i + 4u])) {
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + offsetof(GameObject, m_positionX), _MM_HINT_T0);
                }
            }
            auto* obj = static_cast<GameObject*>(arr[i]);
            if (!obj) {
                break;
            }

            obj->m_unk4fb = false;

            if (!obj->m_isDecoration2 && obj->m_unk4C4 != cmdIdx) {
                obj->m_lastPosition.x = static_cast<float>(obj->m_positionX);
                obj->m_lastPosition.y = static_cast<float>(obj->m_positionY);
                obj->m_unk4C4 = cmdIdx;
                obj->m_isObjectRectDirty = true;
                obj->m_isOrientedBoxDirty = true;
            }

            obj->m_isDirty = true;
            obj->m_isUnmodifiedPosDirty = true;

            osiris::math::computeRotatedObjectDeltaExact(
                obj->m_positionX,
                obj->m_positionY,
                obj->m_positionXOffset,
                obj->m_positionYOffset,
                position.x,
                position.y,
                offset.x,
                offset.y,
                rotMat,
                obj->m_positionX,
                obj->m_positionY
            );

            if (rotation != 0.0f && obj->m_canRotateFree) {
                if (obj->m_objectType == GameObjectType::Decoration) {
                    obj->m_rotationYOffset += rotation;
                    obj->m_rotationXOffset += rotation;
                    obj->addRotation(rotation);
                } else {
                    this->rotateObject(obj, rotation);
                }
            }

            int const oldSecX = obj->m_outerSectionIndex;
            if (oldSecX >= 0) {
                int const newSecX =
                    osiris::math::computeSectionIndexExact(obj->m_positionX, secXF);
                int const newSecY =
                    osiris::math::computeSectionIndexExact(obj->m_positionY, secYF);
                if (newSecX != oldSecX || newSecY != obj->m_middleSectionIndex) {
                    selfLayer->updateObjectSection(obj);
                } else {
                    ++localSkippedSections;
                }
            }

            ++localRotatedObjects;
        }

        selfLayer->updateDisabledObjectsLastPos(objects);

        this->m_objectLayer->setScaleX(origScaleX);
        this->m_objectLayer->setScaleY(origScaleY);
        this->m_objectLayer->setPosition(origPos);

        if (localSkippedSections != 0ull) {
            g_skippedSectionUpdates.store(
                g_skippedSectionUpdates.load(std::memory_order_relaxed) + localSkippedSections,
                std::memory_order_relaxed
            );
        }
        if (localRotatedObjects != 0ull) {
            g_acceleratedRotateObjects.store(
                g_acceleratedRotateObjects.load(std::memory_order_relaxed) + localRotatedObjects,
                std::memory_order_relaxed
            );
        }
    }
};

void syncSingleHook(Hook* hook, bool enableUltra) noexcept {
    if (!hook) {
        return;
    }
    if (enableUltra) {
        if (!hook->isEnabled()) {
            (void)hook->enable();
        }
    } else if (hook->isEnabled()) {
        (void)hook->disable();
    }
}

} // namespace

namespace osiris::hooks {

void syncTriggerGroupHooks(bool enableUltra) noexcept {
    syncSingleHook(g_moveObjectsHook, enableUltra);
    syncSingleHook(g_rotateObjectsHook, enableUltra);
}

unsigned long long skippedSectionUpdateCount() noexcept {
    return g_skippedSectionUpdates.load(std::memory_order_relaxed);
}

unsigned long long acceleratedRotateObjectCount() noexcept {
    return g_acceleratedRotateObjects.load(std::memory_order_relaxed);
}

} // namespace osiris::hooks

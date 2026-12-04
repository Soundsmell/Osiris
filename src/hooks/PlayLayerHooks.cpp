#include "config/OsirisConfig.hpp"
#include "gpu/AtlasStreamOptimizer.hpp"
#include "gpu/GpuQuadCuller.hpp"
#include "hooks/BatchDrawHook.hpp"
#include "hooks/DrawNodeHook.hpp"
#include "hooks/ParticleHook.hpp"
#include "hooks/TriggerGroupHook.hpp"
#include "hooks/VisibilityHook.hpp"

#include <Geode/Geode.hpp>
#include <Geode/modify/MenuLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>

using namespace geode::prelude;

namespace {

void logLevelSummary(char const* reason) {
    auto const cfg = osiris::config::OsirisConfig::get().snapshot();
    auto const frameStats = osiris::hooks::consumeAndResetFrameStats();
    if (frameStats.frames == 0ull) {
        return; // onQuit + onExit duplicate / empty window
    }
    std::size_t const totalPreallocKiB =
        (osiris::gpu::extraPreallocatedBytes() +
         osiris::hooks::extraDrawNodePreallocatedBytes() +
         osiris::gpu::extraGpuCullBytes()) / 1024u;

    log::info(
        "[Osiris] {} | frames={} avg={:.1f}fps p50={:.2f}ms p99={:.2f}ms (1%Low={:.1f}fps) max={:.2f}ms | "
        "prewarmProm={}, midRunProm={}, budgetSkip={}, ringStream={} ({} staticDraw, {} KiB), "
        "vbo3Rot={}, staticSync={}, fenceSkip={}, orphanUp={}, spanUp={}, gpuCull={}, prealloc={} KiB",
        reason,
        frameStats.frames,
        frameStats.avgFps,
        frameStats.p50Ms,
        frameStats.p99Ms,
        frameStats.onePercentLowFps,
        frameStats.maxSpikeMs,
        osiris::gpu::prewarmPromotionCount(),
        osiris::gpu::midRunPromotionCount(),
        osiris::gpu::budgetSkipCount(),
        osiris::gpu::persistentRingStreamCount(),
        osiris::gpu::persistentRingStaticDrawCount(),
        osiris::gpu::persistentRingBytes() / 1024u,
        osiris::gpu::vbo3RotationCount(),
        osiris::gpu::staticSyncCount(),
        osiris::gpu::ringFenceSkipCount(),
        osiris::gpu::orphanedAtlasUploadCount(),
        osiris::gpu::spanAtlasUploadCount(),
        osiris::gpu::gpuCulledDrawCount(),
        totalPreallocKiB
    );

    if (cfg.fastVisibility()) {
        log::info(
            "[Osiris] Visibility ({}): fast={}, slowFallback={}, colorSkip={}, childSkip={}, "
            "glowSkip={}, opacitySkip={}, zeroAlphaSkip={}, secSkip={}, rotAcc={}",
            reason,
            osiris::hooks::visFastObjectCount(),
            osiris::hooks::visSlowFallbackObjectCount(),
            osiris::hooks::visColorSkipCount(),
            osiris::hooks::visChildColorSkipCount(),
            osiris::hooks::visGlowColorSkipCount(),
            osiris::hooks::visOpacitySkipCount(),
            osiris::hooks::visZeroAlphaSkipCount(),
            osiris::hooks::skippedSectionUpdateCount(),
            osiris::hooks::acceleratedRotateObjectCount()
        );
    }
}

class $modify(OsirisMenuLayerReset, MenuLayer) {
    bool init() {
        if (!MenuLayer::init()) {
            return false;
        }
        osiris::hooks::setFrameProfilerLevelActive(false);
        osiris::hooks::syncTriggerGroupHooks(false);
        osiris::hooks::syncVisibilityHooks(false);
        return true;
    }
};

class $modify(OsirisPlayLayerLifecycle, PlayLayer) {
    void setupHasCompleted() {
        PlayLayer::setupHasCompleted();

        osiris::config::OsirisConfig::get().latchPendingSettings();
        auto const cfg = osiris::config::OsirisConfig::get().snapshot();
        osiris::hooks::resetBatchVtableCache();
        osiris::hooks::refreshBatchTargetIntegrity();
        osiris::hooks::refreshDrawNodeTargetIntegrity();
        osiris::hooks::refreshParticleTargetIntegrity();
        osiris::gpu::refreshGpuCullBaseline();
        osiris::hooks::syncTriggerGroupHooks(cfg.ultraMode());
        osiris::hooks::syncVisibilityHooks(cfg.fastVisibility());
        osiris::gpu::syncResourcePolicy(cfg);
        osiris::hooks::syncDrawNodeResourcePolicy(cfg);
        osiris::gpu::syncGpuCullResourcePolicy(cfg);
        osiris::gpu::resetPromotionTelemetry();
        osiris::hooks::resetVisibilityTelemetry();
        osiris::gpu::prewarmPlayLayerBatches(this, cfg);
        osiris::hooks::resetFrameProfilerWindow(2u);
        osiris::hooks::setFrameProfilerLevelActive(true);

        std::size_t const totalPreallocKiB =
            (osiris::gpu::extraPreallocatedBytes() +
             osiris::hooks::extraDrawNodePreallocatedBytes() +
             osiris::gpu::extraGpuCullBytes()) / 1024u;

        log::info(
            "[Osiris] Level entry: CleanSkip={} | DirtyFast={} | PreAlloc={} | GpuCull={} | FastVis={} | Ultra={} "
            "(ZeroAlpha={}, PruneGlow={}) | Budget={} MiB "
            "[prewarmProm={}, midRunProm={}, budgetSkip={}, ringStream={}, orphanUp={}, prealloc={} KiB].",
            cfg.cleanSpriteSkip() ? "on" : "off",
            cfg.fastDirtyTransform() ? "on" : "off",
            cfg.vboRingStreaming() ? "on" : "off",
            cfg.gpuQuadCulling() ? "on" : "off",
            cfg.fastVisibility() ? "on" : "off",
            cfg.ultraMode() ? "on" : "off",
            cfg.ultraSkipZeroOpacity() ? "on" : "off",
            cfg.ultraPruneGlow() ? "on" : "off",
            cfg.vramBudgetMiB(),
            osiris::gpu::prewarmPromotionCount(),
            osiris::gpu::midRunPromotionCount(),
            osiris::gpu::budgetSkipCount(),
            osiris::gpu::persistentRingStreamCount(),
            osiris::gpu::orphanedAtlasUploadCount(),
            totalPreallocKiB
        );
    }

    void resetLevel() {
        auto const attemptStats = osiris::hooks::consumeAndResetFrameStats();
        if (attemptStats.frames >= 120ull) {
            log::info(
                "[Osiris] Attempt summary | frames={} avg={:.1f}fps p50={:.2f}ms p99={:.2f}ms "
                "(1%Low={:.1f}fps) max={:.2f}ms | midRunProm={}, orphanUp={}",
                attemptStats.frames,
                attemptStats.avgFps,
                attemptStats.p50Ms,
                attemptStats.p99Ms,
                attemptStats.onePercentLowFps,
                attemptStats.maxSpikeMs,
                osiris::gpu::midRunPromotionCount(),
                osiris::gpu::orphanedAtlasUploadCount()
            );
        }

        PlayLayer::resetLevel();
        osiris::hooks::refreshBatchTargetIntegrity();
        osiris::hooks::refreshDrawNodeTargetIntegrity();
        osiris::hooks::refreshParticleTargetIntegrity();
        osiris::gpu::refreshGpuCullBaseline();

        bool const isZeroPercentRestart =
            !this->m_isTestMode &&
            this->m_startPosObject == nullptr &&
            (!this->m_checkpointArray || this->m_checkpointArray->count() == 0);

        if (!isZeroPercentRestart) {
            return;
        }

        auto const prevCfg = osiris::config::OsirisConfig::get().snapshot();
        osiris::config::OsirisConfig::get().latchPendingSettings();
        auto const nextCfg = osiris::config::OsirisConfig::get().snapshot();

        if (prevCfg != nextCfg) {
            osiris::hooks::resetBatchVtableCache();
            osiris::hooks::syncTriggerGroupHooks(nextCfg.ultraMode());
            osiris::hooks::syncVisibilityHooks(nextCfg.fastVisibility());
            osiris::gpu::syncResourcePolicy(nextCfg);
            osiris::hooks::syncDrawNodeResourcePolicy(nextCfg);
            osiris::gpu::syncGpuCullResourcePolicy(nextCfg);
            if (nextCfg.vboRingStreaming() && !prevCfg.vboRingStreaming()) {
                osiris::gpu::prewarmPlayLayerBatches(this, nextCfg);
            }
            log::info(
                "[Osiris] Attempt-Latch applied: CleanSkip={} | DirtyFast={} | PreAlloc={} | GpuCull={} | FastVis={} | "
                "Ultra={} (ZeroAlpha={}, PruneGlow={}) | Budget={} MiB.",
                nextCfg.cleanSpriteSkip() ? "on" : "off",
                nextCfg.fastDirtyTransform() ? "on" : "off",
                nextCfg.vboRingStreaming() ? "on" : "off",
                nextCfg.gpuQuadCulling() ? "on" : "off",
                nextCfg.fastVisibility() ? "on" : "off",
                nextCfg.ultraMode() ? "on" : "off",
                nextCfg.ultraSkipZeroOpacity() ? "on" : "off",
                nextCfg.ultraPruneGlow() ? "on" : "off",
                nextCfg.vramBudgetMiB()
            );
        }
    }

    void onExit() {
        logLevelSummary("Level exit");
        osiris::hooks::setFrameProfilerLevelActive(false);
        osiris::hooks::syncTriggerGroupHooks(false);
        osiris::hooks::syncVisibilityHooks(false);
        PlayLayer::onExit();
    }
};

} // namespace

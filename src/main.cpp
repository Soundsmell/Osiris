#include "config/OsirisConfig.hpp"
#include "gpu/AtlasStreamOptimizer.hpp"
#include "gpu/GpuQuadCuller.hpp"
#include "hooks/AtlasUploadHook.hpp"
#include "hooks/BatchDrawHook.hpp"
#include "hooks/DrawNodeHook.hpp"
#include "hooks/ParticleHook.hpp"
#include "hooks/TriggerGroupHook.hpp"
#include "hooks/VisibilityHook.hpp"

#include <Geode/Geode.hpp>

using namespace geode::prelude;

$on_mod(Loaded) {
    osiris::gpu::initializeMainThread();
    osiris::gpu::initializeGpuCullThread();
    osiris::config::OsirisConfig::get().initialize();
    osiris::hooks::installAtlasUploadHook();
    osiris::hooks::installBatchDrawHook();
    osiris::hooks::installDrawNodeHook();
    osiris::hooks::installParticleHook();

    auto const cfg = osiris::config::OsirisConfig::get().snapshot();
    // Ultra gameplay hooks strictly stay disabled outside PlayLayer attempts.
    osiris::hooks::syncTriggerGroupHooks(false);
    osiris::hooks::syncVisibilityHooks(false);
    osiris::hooks::setFrameProfilerLevelActive(false);

    log::info(
        "[Osiris] v0.1.0 loaded for GD {} | CleanSkip={} DirtyFast={} PreAlloc={} GpuCull={} FastVis={} Ultra={} Budget={} MiB (Attempt-Latched).",
        GEODE_GD_VERSION_STRING,
        cfg.cleanSpriteSkip() ? "on" : "off",
        cfg.fastDirtyTransform() ? "on" : "off",
        cfg.vboRingStreaming() ? "on" : "off",
        cfg.gpuQuadCulling() ? "on" : "off",
        cfg.fastVisibility() ? "on" : "off",
        cfg.ultraMode() ? "on" : "off",
        cfg.vramBudgetMiB()
    );
}

$on_game(ModsLoaded) {
    osiris::hooks::refreshBatchTargetIntegrity();
    osiris::hooks::refreshDrawNodeTargetIntegrity();
    osiris::hooks::refreshParticleTargetIntegrity();
    osiris::gpu::refreshGpuCullBaseline();
    osiris::hooks::syncTriggerGroupHooks(false);
    osiris::hooks::syncVisibilityHooks(false);
}

$on_game(Loaded) {
    osiris::hooks::refreshBatchTargetIntegrity();
    osiris::hooks::refreshDrawNodeTargetIntegrity();
    osiris::hooks::refreshParticleTargetIntegrity();
    osiris::gpu::refreshGpuCullBaseline();
    osiris::hooks::syncTriggerGroupHooks(false);
    osiris::hooks::syncVisibilityHooks(false);
}

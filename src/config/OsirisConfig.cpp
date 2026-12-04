#include "config/OsirisConfig.hpp"

#include <Geode/Geode.hpp>
#include <Geode/loader/SettingV3.hpp>

#include <algorithm>
#include <cstdint>
#include <string>

using namespace geode::prelude;

namespace osiris::config {
namespace {

[[nodiscard]] std::uint64_t packSnapshot(
    bool masterEnabled,
    std::string const& preset,
    bool customCleanSkip,
    bool customFastDirty,
    bool customVboRing,
    bool customGpuCull,
    bool customUltra,
    bool ultraSkipZeroOpacity,
    bool ultraPruneGlow,
    bool customFastVis,
    std::int64_t rawBudgetMiB
) noexcept {
    std::int64_t const clampedMiB = std::clamp<std::int64_t>(rawBudgetMiB, 64, 1024);
    std::uint64_t bits = static_cast<std::uint64_t>(clampedMiB & 0xFFFF) << 16u;

    if (!masterEnabled) {
        return bits;
    }

    bool cleanSkip = true;
    bool fastDirty = true;
    bool vboRing = true;
    bool gpuCull = false;
    bool ultra = false;
    bool fastVis = true;

    if (preset == "Ultra (Unchained)") {
        cleanSkip = true;
        fastDirty = true;
        vboRing = true;
        gpuCull = false;
        ultra = true;
    } else if (preset == "Balanced (1% Low)") {
        cleanSkip = false;
        fastDirty = false;
        vboRing = true;
        gpuCull = false;
        ultra = false;
        fastVis = false;
    } else if (preset == "Custom") {
        cleanSkip = customCleanSkip;
        fastDirty = customFastDirty;
        vboRing = customVboRing;
        gpuCull = customGpuCull;
        ultra = customUltra;
        fastVis = customFastVis || customUltra;
    }

    return OsirisSnapshot::pack(
        cleanSkip,
        fastDirty,
        vboRing,
        gpuCull,
        ultra,
        static_cast<std::size_t>(clampedMiB),
        ultra && ultraSkipZeroOpacity,
        ultra && ultraPruneGlow,
        fastVis
    ).raw;
}

} // namespace

void OsirisConfig::refreshPendingFromMod() {
    auto* mod = Mod::get();
    if (!mod) {
        return;
    }

    std::uint64_t const packed = packSnapshot(
        mod->getSettingValue<bool>("enable-optimization"),
        mod->getSettingValue<std::string>("performance-preset"),
        mod->getSettingValue<bool>("clean-sprite-skip"),
        mod->getSettingValue<bool>("fast-dirty-transform"),
        mod->getSettingValue<bool>("vbo-ring-streaming"),
        mod->getSettingValue<bool>("gpu-quad-culling"),
        mod->getSettingValue<bool>("ultra-unchained"),
        mod->getSettingValue<bool>("ultra-skip-zero-opacity"),
        mod->getSettingValue<bool>("ultra-prune-glow"),
        mod->getSettingValue<bool>("fast-visibility"),
        mod->getSettingValue<std::int64_t>("vram-budget-mib")
    );

    m_pendingBits.store(packed, std::memory_order_relaxed);
    m_dirty.store(true, std::memory_order_release);
}

void OsirisConfig::initialize() {
    if (!Mod::get()) {
        return;
    }

    this->refreshPendingFromMod();
    this->latchPendingSettings();

    listenForSettingChanges<bool>("enable-optimization", [this](bool) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<std::string>("performance-preset", [this](std::string) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<bool>("clean-sprite-skip", [this](bool) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<bool>("fast-dirty-transform", [this](bool) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<bool>("vbo-ring-streaming", [this](bool) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<bool>("gpu-quad-culling", [this](bool) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<bool>("ultra-unchained", [this](bool) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<bool>("ultra-skip-zero-opacity", [this](bool) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<bool>("ultra-prune-glow", [this](bool) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<bool>("fast-visibility", [this](bool) {
        this->refreshPendingFromMod();
    });
    listenForSettingChanges<std::int64_t>("vram-budget-mib", [this](std::int64_t) {
        this->refreshPendingFromMod();
    });
}

void OsirisConfig::latchPendingSettings() noexcept {
    if (!m_dirty.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    m_activeBits.store(m_pendingBits.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

} // namespace osiris::config

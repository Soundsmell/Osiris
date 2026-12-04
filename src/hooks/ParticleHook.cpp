#include "hooks/ParticleHook.hpp"
#include "hooks/CocosSymbolUtils.hpp"
#include "config/OsirisConfig.hpp"

#include <Geode/Geode.hpp>
#include <Geode/loader/Hook.hpp>
#include <Geode/loader/Priority.hpp>
#include <Geode/cocos/particle_nodes/CCParticleSystem.h>
#include <Geode/cocos/particle_nodes/CCParticleSystemQuad.h>

#include <windows.h>
#include <GL/gl.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

using namespace geode::prelude;

namespace {

// Pin `CCParticleSystem` & `CCParticleSystemQuad` offsets against Win64
// `libcocos2d.dll` disassembly (`0x18006aa90`, `0x18006a5e0`, `0x180065c60`).
static_assert(
    offsetof(cocos2d::CCParticleSystem, m_uParticleIdx) == 0x1B4,
    "unexpected CCParticleSystem::m_uParticleIdx"
);
static_assert(
    offsetof(cocos2d::CCParticleSystem, m_pBatchNode) == 0x1B8,
    "unexpected CCParticleSystem::m_pBatchNode"
);
static_assert(
    offsetof(cocos2d::CCParticleSystem, m_uParticleCount) == 0x1D0,
    "unexpected CCParticleSystem::m_uParticleCount"
);
#if GEODE_COMP_GD_VERSION >= 22090
constexpr std::size_t kExpectedTotalParticlesOffset = 0x29C;
#else
constexpr std::size_t kExpectedTotalParticlesOffset = 0x298;
#endif
static_assert(
    offsetof(cocos2d::CCParticleSystem, m_uTotalParticles) == kExpectedTotalParticlesOffset,
    "unexpected CCParticleSystem::m_uTotalParticles"
);
static_assert(
    offsetof(cocos2d::CCParticleSystemQuad, m_pQuads) == 0x318,
    "unexpected CCParticleSystemQuad::m_pQuads"
);
static_assert(
    offsetof(cocos2d::CCParticleSystemQuad, m_pBuffersVBO) == 0x328,
    "unexpected CCParticleSystemQuad::m_pBuffersVBO"
);
static_assert(
    sizeof(cocos2d::ccV3F_C4B_T2F_Quad) == 96,
    "unexpected ccV3F_C4B_T2F_Quad stride"
);

constexpr char const* kParticlePostStepExport =
    "?postStep@CCParticleSystemQuad@cocos2d@@UEAAXXZ";
constexpr GLenum kGlArrayBuffer = 0x8892u;

using ParticlePostStepFn = void (*)(cocos2d::CCParticleSystemQuad*);
using PfnGlBindBuffer = void (APIENTRY*)(GLenum, GLuint);
using PfnGlBufferSubData = void (APIENTRY*)(GLenum, std::ptrdiff_t, std::ptrdiff_t, void const*);

ParticlePostStepFn g_particlePostStep = nullptr;
void const* g_mainTeb = nullptr;
HGLRC g_resolvedGlContext = nullptr;
PfnGlBindBuffer g_glBindBuffer = nullptr;
PfnGlBufferSubData g_glBufferSubData = nullptr;
bool g_hookInstalled = false;

std::atomic<unsigned long long> g_skippedEmptyParticles{0ull};
std::atomic<unsigned long long> g_streamedParticleUploads{0ull};

[[nodiscard]] bool isValidWglProc(PROC proc) noexcept {
    auto const addr = reinterpret_cast<std::uintptr_t>(proc);
    return addr > 3u && addr != UINTPTR_MAX;
}

[[nodiscard]] bool ensureGlBufferProcsForContext(HGLRC ctx) noexcept {
    if (ctx == g_resolvedGlContext && g_glBindBuffer && g_glBufferSubData) {
        return true;
    }
    PROC const rawBind = wglGetProcAddress("glBindBuffer");
    PROC const rawSubData = wglGetProcAddress("glBufferSubData");
    if (!isValidWglProc(rawBind) || !isValidWglProc(rawSubData)) {
        return false;
    }
    g_glBindBuffer = reinterpret_cast<PfnGlBindBuffer>(rawBind);
    g_glBufferSubData = reinterpret_cast<PfnGlBufferSubData>(rawSubData);
    g_resolvedGlContext = ctx;
    return true;
}

void GEODE_CDECL_CALL onParticlePostStep(cocos2d::CCParticleSystemQuad* sys) {
    if (!sys) {
        return;
    }

    auto const cfg = osiris::config::OsirisConfig::get().snapshot();
    if (!cfg.vboRingStreaming() ||
        sys->m_pBatchNode != nullptr ||
        (g_mainTeb != nullptr && NtCurrentTeb() != g_mainTeb)) {
        g_particlePostStep(sys);
        return;
    }

    // Note: `CCParticleSystemQuad` declares a RobTop `GLushort m_uParticleIdx`
    // that shadows `CCParticleSystem::m_uParticleIdx` (`unsigned int` at +0x1B4).
    unsigned int const sysIdx = sys->cocos2d::CCParticleSystem::m_uParticleIdx;
    unsigned int const count = sys->m_uParticleCount;
    unsigned int const totalCap = sys->m_uTotalParticles;
    unsigned int const activeQuads = std::min(std::max(sysIdx, count), totalCap);

    if (activeQuads == 0u) {
        g_skippedEmptyParticles.store(
            g_skippedEmptyParticles.load(std::memory_order_relaxed) + 1ull,
            std::memory_order_relaxed
        );
        return;
    }

    GLuint const vbo = sys->m_pBuffersVBO[0];
    if (vbo == 0u || sys->m_pQuads == nullptr) {
        g_particlePostStep(sys);
        return;
    }

    HGLRC const curCtx = wglGetCurrentContext();
    if (curCtx == nullptr || !ensureGlBufferProcsForContext(curCtx)) {
        g_particlePostStep(sys);
        return;
    }

    g_glBindBuffer(kGlArrayBuffer, vbo);
    g_glBufferSubData(
        kGlArrayBuffer,
        0,
        static_cast<std::ptrdiff_t>(activeQuads) *
            static_cast<std::ptrdiff_t>(sizeof(cocos2d::ccV3F_C4B_T2F_Quad)),
        sys->m_pQuads
    );
    g_glBindBuffer(kGlArrayBuffer, 0u);

    g_streamedParticleUploads.store(
        g_streamedParticleUploads.load(std::memory_order_relaxed) + 1ull,
        std::memory_order_relaxed
    );
}

} // namespace

namespace osiris::hooks {

void installParticleHook() {
    if (g_hookInstalled) {
        return;
    }

    g_mainTeb = NtCurrentTeb();
    auto* postStepAddr = resolveCocosExport({ kParticlePostStepExport });
    if (!postStepAddr) {
        log::warn("[Osiris] CCParticleSystemQuad::postStep export unavailable; particle VBO optimization off.");
        return;
    }

    g_particlePostStep = reinterpret_cast<ParticlePostStepFn>(postStepAddr);
    auto hook = Hook::create(
        postStepAddr,
        &onParticlePostStep,
        "cocos2d::CCParticleSystemQuad::postStep",
        tulip::hook::TulipConvention::Thiscall,
        tulip::hook::HookMetadata{ .m_priority = Priority::Replace }
    );
    if (auto res = Mod::get()->claimHook(hook); !res) {
        log::warn("[Osiris] Could not install CCParticleSystemQuad::postStep hook: {}", res.unwrapErr());
        return;
    }

    g_hookInstalled = true;
    log::info("[Osiris] CCParticleSystemQuad active-quad VBO streamer installed (postStep={}).", postStepAddr);
}

void refreshParticleTargetIntegrity() noexcept {}

unsigned long long skippedEmptyParticleCount() noexcept {
    return g_skippedEmptyParticles.load(std::memory_order_relaxed);
}

unsigned long long streamedParticleUploadCount() noexcept {
    return g_streamedParticleUploads.load(std::memory_order_relaxed);
}

} // namespace osiris::hooks

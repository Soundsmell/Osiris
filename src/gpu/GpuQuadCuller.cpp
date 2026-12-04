#include "gpu/GpuQuadCuller.hpp"
#include "gpu/AtlasStreamOptimizer.hpp"
#include "hooks/CocosSymbolUtils.hpp"
#include "hooks/DrawNodeHook.hpp"

#include <Geode/Geode.hpp>
#include <Geode/cocos/kazmath/include/kazmath/GL/matrix.h>
#include <Geode/cocos/kazmath/include/kazmath/mat4.h>
#include <Geode/cocos/shaders/CCGLProgram.h>
#include <Geode/cocos/shaders/CCShaderCache.h>
#include <Geode/cocos/shaders/ccGLStateCache.h>
#include <Geode/cocos/textures/CCTexture2D.h>
#include <Geode/cocos/textures/CCTextureAtlas.h>

#include <windows.h>
#include <GL/gl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace geode::prelude;

namespace osiris::gpu {
namespace {

static_assert(
    offsetof(cocos2d::CCTextureAtlas, m_pBuffersVBO) == 0x40,
    "unexpected CCTextureAtlas::m_pBuffersVBO"
);
static_assert(
    offsetof(cocos2d::CCTextureAtlas, m_bDirty) == 0x48,
    "unexpected CCTextureAtlas::m_bDirty"
);
static_assert(
    offsetof(cocos2d::CCTextureAtlas, m_uTotalQuads) == 0x4C,
    "unexpected CCTextureAtlas::m_uTotalQuads"
);
static_assert(
    offsetof(cocos2d::CCTextureAtlas, m_uCapacity) == 0x50,
    "unexpected CCTextureAtlas::m_uCapacity"
);
static_assert(
    offsetof(cocos2d::CCTextureAtlas, m_pTexture) == 0x58,
    "unexpected CCTextureAtlas::m_pTexture"
);
static_assert(
    offsetof(cocos2d::CCTextureAtlas, m_pQuads) == 0x60,
    "unexpected CCTextureAtlas::m_pQuads"
);
static_assert(
    sizeof(cocos2d::ccV3F_C4B_T2F) == 24,
    "unexpected ccV3F_C4B_T2F stride"
);
static_assert(
    sizeof(cocos2d::ccV3F_C4B_T2F_Quad) == 96,
    "unexpected ccV3F_C4B_T2F_Quad size"
);

constexpr GLenum kGlMajorVersion = 0x821Bu;
constexpr GLenum kGlMinorVersion = 0x821Cu;
constexpr GLenum kGlComputeShader = 0x91B9u;
constexpr GLenum kGlShaderStorageBuffer = 0x90D2u;
constexpr GLenum kGlDrawIndirectBuffer = 0x8F3Fu;
constexpr GLenum kGlElementArrayBuffer = 0x8893u;
constexpr GLenum kGlArrayBuffer = 0x8892u;
constexpr GLenum kGlStaticDraw = 0x88E4u;
constexpr GLenum kGlDynamicDraw = 0x88E8u;
constexpr GLenum kGlDynamicCopy = 0x88EAu;
constexpr unsigned int kGlMapWriteBit = 0x0002u;
constexpr unsigned int kGlMapPersistentBit = 0x0040u;
constexpr unsigned int kGlMapCoherentBit = 0x0080u;
constexpr GLenum kGlCompileStatus = 0x8B81u;
constexpr GLenum kGlLinkStatus = 0x8B82u;
constexpr GLenum kGlSyncGpuCommandsComplete = 0x9117u;
constexpr GLenum kGlAlreadySignaled = 0x911Au;
constexpr GLenum kGlConditionSatisfied = 0x911Cu;
constexpr GLenum kGlWaitFailed = 0x911Du;
constexpr unsigned int kGlElementArrayBarrierBit = 0x00000002u;
constexpr unsigned int kGlCommandBarrierBit = 0x00000040u;
constexpr unsigned int kGlShaderStorageBarrierBit = 0x00002000u;

constexpr unsigned int kMinSingleGpuCullQuads = 2048u;
constexpr unsigned int kMaxSafeCullQuads = 16384u;

// 4-slice non-blocking epoch ring:
// Large:   4 * 131,072 = 524,288 quads (12 MiB EBO) + 4 * 512 = 2,048 cmds (40 KiB)
// Compact: 4 * 16,384  = 65,536 quads (1.5 MiB EBO) + 4 * 64  = 256 cmds (5 KiB)
constexpr unsigned int kLargeSliceQuads = 131072u;
constexpr unsigned int kLargeSliceCmds = 512u;
constexpr unsigned int kCompactSliceQuads = 16384u;
constexpr unsigned int kCompactSliceCmds = 64u;
constexpr std::size_t kBytesPerIndirectCmd = 20u; // 5 * uint32

static_assert(kLargeSliceQuads >= kMaxSafeCullQuads, "large slice must fit max batch");
static_assert(kCompactSliceQuads >= kMaxSafeCullQuads, "compact slice must fit max batch");
static_assert(
    kCompactSliceCmds >= (kMaxSafeCullQuads / kCullWorkgroupQuads),
    "compact slice commands must fit max batch"
);

// Coarsened OpenGL 4.30 Compute Shader (4 quads per thread = 1,024 quads per
// 256-thread workgroup) using a double-buffered 8-barrier shared-memory prefix
// scan that preserves exact `m_uAtlasIndex` order and `{0, 1, 2, 3, 2, 1}` winding.
constexpr char const* kQuadCullComputeGlsl = R"GLSL(
#version 430 core
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct DrawElementsIndirectCommand {
    uint count;
    uint instanceCount;
    uint firstIndex;
    int baseVertex;
    uint baseInstance;
};

layout(std430, binding = 0) readonly buffer InQuads {
    uint quadWords[];
};

layout(std430, binding = 1) writeonly buffer OutIndices {
    uint outIndices[];
};

layout(std430, binding = 2) writeonly buffer OutCmds {
    DrawElementsIndirectCommand outCmds[];
};

uniform mat4 uMvp;
uniform uint uTotalQuads;
uniform uint uBaseQuadOffset;
uniform uint uBaseCmdOffset;
uniform uint uCullTransparent;

shared uint s_scan0[256];
shared uint s_scan1[256];

vec4 loadPos(uint wordBase) {
    return vec4(
        uintBitsToFloat(quadWords[wordBase + 0u]),
        uintBitsToFloat(quadWords[wordBase + 1u]),
        uintBitsToFloat(quadWords[wordBase + 2u]),
        1.0
    );
}

bool shouldKeepQuad(uint q) {
    uint qb = q * 24u;
    vec4 p0 = loadPos(qb + 0u);
    vec4 p1 = loadPos(qb + 6u);
    vec4 p2 = loadPos(qb + 12u);
    vec4 p3 = loadPos(qb + 18u);

    if (p0 == p1 && p0 == p2 && p0 == p3) {
        return false;
    }

    if (uCullTransparent == 2u) {
        uint a0 = quadWords[qb + 3u] & 0xFF000000u;
        uint a1 = quadWords[qb + 9u] & 0xFF000000u;
        uint a2 = quadWords[qb + 15u] & 0xFF000000u;
        uint a3 = quadWords[qb + 21u] & 0xFF000000u;
        if ((a0 | a1 | a2 | a3) == 0u) {
            return false;
        }
    } else if (uCullTransparent == 1u) {
        uint c0 = quadWords[qb + 3u];
        uint c1 = quadWords[qb + 9u];
        uint c2 = quadWords[qb + 15u];
        uint c3 = quadWords[qb + 21u];
        if ((c0 | c1 | c2 | c3) == 0u) {
            return false;
        }
    }

    vec4 c0 = uMvp * p0;
    vec4 c1 = uMvp * p1;
    vec4 c2 = uMvp * p2;
    vec4 c3 = uMvp * p3;

    if (c0.w > 0.0 && c1.w > 0.0 && c2.w > 0.0 && c3.w > 0.0) {
        const float margin = 1.002;
        float w0 = c0.w * margin;
        float w1 = c1.w * margin;
        float w2 = c2.w * margin;
        float w3 = c3.w * margin;
        if ((c0.x < -w0 && c1.x < -w1 && c2.x < -w2 && c3.x < -w3) ||
            (c0.x >  w0 && c1.x >  w1 && c2.x >  w2 && c3.x >  w3) ||
            (c0.y < -w0 && c1.y < -w1 && c2.y < -w2 && c3.y < -w3) ||
            (c0.y >  w0 && c1.y >  w1 && c2.y >  w2 && c3.y >  w3) ||
            (c0.z < -w0 && c1.z < -w1 && c2.z < -w2 && c3.z < -w3) ||
            (c0.z >  w0 && c1.z >  w1 && c2.z >  w2 && c3.z >  w3)) {
            return false;
        }
    }
    return true;
}

void main() {
    uint lid = gl_LocalInvocationID.x;
    uint qBase = gl_WorkGroupID.x * 1024u + lid * 4u;
    uint keepMask = 0u;
    uint localCount = 0u;

    for (uint k = 0u; k < 4u; ++k) {
        uint q = qBase + k;
        if (q >= uTotalQuads) {
            break;
        }
        if (shouldKeepQuad(q)) {
            keepMask |= (1u << k);
            localCount += 1u;
        }
    }

    s_scan0[lid] = localCount;
    barrier();

    s_scan1[lid] = s_scan0[lid] + ((lid >= 1u)   ? s_scan0[lid - 1u]   : 0u); barrier();
    s_scan0[lid] = s_scan1[lid] + ((lid >= 2u)   ? s_scan1[lid - 2u]   : 0u); barrier();
    s_scan1[lid] = s_scan0[lid] + ((lid >= 4u)   ? s_scan0[lid - 4u]   : 0u); barrier();
    s_scan0[lid] = s_scan1[lid] + ((lid >= 8u)   ? s_scan1[lid - 8u]   : 0u); barrier();
    s_scan1[lid] = s_scan0[lid] + ((lid >= 16u)  ? s_scan0[lid - 16u]  : 0u); barrier();
    s_scan0[lid] = s_scan1[lid] + ((lid >= 32u)  ? s_scan1[lid - 32u]  : 0u); barrier();
    s_scan1[lid] = s_scan0[lid] + ((lid >= 64u)  ? s_scan0[lid - 64u]  : 0u); barrier();
    s_scan0[lid] = s_scan1[lid] + ((lid >= 128u) ? s_scan1[lid - 128u] : 0u); barrier();

    uint incSum = s_scan0[lid];
    uint outQuadSlot = incSum - localCount;
    uint tileStartIdx = (uBaseQuadOffset + gl_WorkGroupID.x * 1024u) * 6u;

    if (keepMask != 0u) {
        for (uint k = 0u; k < 4u; ++k) {
            if ((keepMask & (1u << k)) != 0u) {
                uint idxBase = tileStartIdx + outQuadSlot * 6u;
                uint vBase = (qBase + k) * 4u;
                // Exact Cocos2d CCTextureAtlas::setupIndices (`0x1800a6ed0`) winding: {0, 1, 2, 3, 2, 1}
                outIndices[idxBase + 0u] = vBase + 0u;
                outIndices[idxBase + 1u] = vBase + 1u;
                outIndices[idxBase + 2u] = vBase + 2u;
                outIndices[idxBase + 3u] = vBase + 3u;
                outIndices[idxBase + 4u] = vBase + 2u;
                outIndices[idxBase + 5u] = vBase + 1u;
                outQuadSlot += 1u;
            }
        }
    }

    if (lid == 255u) {
        uint cmdIdx = uBaseCmdOffset + gl_WorkGroupID.x;
        outCmds[cmdIdx].count = incSum * 6u;
        outCmds[cmdIdx].instanceCount = 1u;
        outCmds[cmdIdx].firstIndex = tileStartIdx;
        outCmds[cmdIdx].baseVertex = 0;
        outCmds[cmdIdx].baseInstance = 0u;
    }
}
)GLSL";

struct OsirisGlSyncOpaque;
using GlSyncPtr = OsirisGlSyncOpaque*;

using PfnGlCreateShader = GLuint (APIENTRY*)(GLenum);
using PfnGlShaderSource = void (APIENTRY*)(GLuint, GLsizei, char const* const*, GLint const*);
using PfnGlCompileShader = void (APIENTRY*)(GLuint);
using PfnGlGetShaderiv = void (APIENTRY*)(GLuint, GLenum, GLint*);
using PfnGlDeleteShader = void (APIENTRY*)(GLuint);
using PfnGlCreateProgram = GLuint (APIENTRY*)();
using PfnGlAttachShader = void (APIENTRY*)(GLuint, GLuint);
using PfnGlLinkProgram = void (APIENTRY*)(GLuint);
using PfnGlGetProgramiv = void (APIENTRY*)(GLuint, GLenum, GLint*);
using PfnGlDeleteProgram = void (APIENTRY*)(GLuint);
using PfnGlGetUniformLocation = GLint (APIENTRY*)(GLuint, char const*);
using PfnGlUniformMatrix4fv = void (APIENTRY*)(GLint, GLsizei, GLboolean, GLfloat const*);
using PfnGlUniform1ui = void (APIENTRY*)(GLint, GLuint);
using PfnGlGenBuffers = void (APIENTRY*)(GLsizei, GLuint*);
using PfnGlBindBuffer = void (APIENTRY*)(GLenum, GLuint);
using PfnGlBufferData = void (APIENTRY*)(GLenum, std::ptrdiff_t, void const*, GLenum);
using PfnGlBufferStorage = void (APIENTRY*)(GLenum, std::ptrdiff_t, void const*, unsigned int);
using PfnGlMapBufferRange = void* (APIENTRY*)(GLenum, std::ptrdiff_t, std::ptrdiff_t, unsigned int);
using PfnGlUnmapBuffer = GLboolean (APIENTRY*)(GLenum);
using PfnGlBufferSubData = void (APIENTRY*)(GLenum, std::ptrdiff_t, std::ptrdiff_t, void const*);
using PfnGlBindBufferBase = void (APIENTRY*)(GLenum, GLuint, GLuint);
using PfnGlBindBufferRange = void (APIENTRY*)(GLenum, GLuint, GLuint, std::ptrdiff_t, std::ptrdiff_t);
using PfnGlDeleteBuffers = void (APIENTRY*)(GLsizei, GLuint const*);
using PfnGlGenVertexArrays = void (APIENTRY*)(GLsizei, GLuint*);
using PfnGlBindVertexArray = void (APIENTRY*)(GLuint);
using PfnGlDeleteVertexArrays = void (APIENTRY*)(GLsizei, GLuint const*);
using PfnGlEnableVertexAttribArray = void (APIENTRY*)(GLuint);
using PfnGlVertexAttribFormat = void (APIENTRY*)(GLuint, GLint, GLenum, GLboolean, GLuint);
using PfnGlVertexAttribBinding = void (APIENTRY*)(GLuint, GLuint);
using PfnGlBindVertexBuffer = void (APIENTRY*)(GLuint, GLuint, std::ptrdiff_t, GLsizei);
using PfnGlDispatchCompute = void (APIENTRY*)(GLuint, GLuint, GLuint);
using PfnGlMemoryBarrier = void (APIENTRY*)(unsigned int);
using PfnGlMultiDrawElementsIndirect = void (APIENTRY*)(GLenum, GLenum, void const*, GLsizei, GLsizei);
using PfnGlVertexAttribPointer = void (APIENTRY*)(GLuint, GLint, GLenum, GLboolean, GLsizei, void const*);
using PfnGlFenceSync = GlSyncPtr (APIENTRY*)(GLenum, unsigned int);
using PfnGlClientWaitSync = GLenum (APIENTRY*)(GlSyncPtr, unsigned int, std::uint64_t);
using PfnGlDeleteSync = void (APIENTRY*)(GlSyncPtr);

using KmGlGetMatrixFn = void (*)(kmGLEnum, kmMat4*);
using KmMat4MultiplyFn = kmMat4* (*)(kmMat4*, kmMat4 const*, kmMat4 const*);
using CcGlBindTex2dFn = void (*)(GLuint);
using CcGlUseProgramFn = void (*)(GLuint);
using CcGlBindVaoFn = void (*)(GLuint);

void const* g_mainTeb = nullptr;
HGLRC g_ctx = nullptr;
HGLRC g_failedCtx = nullptr;
bool g_initialized = false;

// Lightweight GL 1.5/2.0 buffer APIs (no GL 4.3 required).
HGLRC g_basicBufCtx = nullptr;
PfnGlBindBuffer g_basicBindBuffer = nullptr;
PfnGlBufferData g_basicBufferData = nullptr;
PfnGlBufferSubData g_basicBufferSubData = nullptr;

GLuint g_cullProgram = 0u;
GLuint g_culledEbo = 0u;
GLuint g_indirectCmdBuf = 0u;
GLuint g_cullVao = 0u;

GLint g_uMvpLoc = -1;
GLint g_uTotalQuadsLoc = -1;
GLint g_uBaseQuadOffsetLoc = -1;
GLint g_uBaseCmdOffsetLoc = -1;
GLint g_uCullTransparentLoc = -1;

unsigned int g_sliceQuads = 0u;
unsigned int g_sliceCmds = 0u;
GpuRingCursor g_ringCursor{};
GlSyncPtr g_sliceFence[kGpuRingSliceCount]{nullptr, nullptr, nullptr, nullptr};

cocos2d::CCGLProgram* g_stdSpriteProgram = nullptr;
KmGlGetMatrixFn g_kmGlGetMatrixFn = nullptr;
KmMat4MultiplyFn g_kmMat4MultiplyFn = nullptr;
CcGlBindTex2dFn g_ccGlBindTexture2dFn = nullptr;
CcGlUseProgramFn g_ccGlUseProgramFn = nullptr;
CcGlBindVaoFn g_ccGlBindVaoFn = nullptr;

std::atomic<unsigned long long> g_culledDraws{0ull};
std::atomic<unsigned long long> g_spanUploads{0ull};
std::atomic<unsigned long long> g_orphanUploads{0ull};
std::atomic<unsigned long long> g_ringStreams{0ull};
std::atomic<unsigned long long> g_ringStaticDraws{0ull};
std::atomic<unsigned long long> g_ringStreamBytes{0ull};
std::atomic<unsigned long long> g_vbo3Rotations{0ull};
std::atomic<unsigned long long> g_staticSyncs{0ull};
std::atomic<unsigned long long> g_ringFenceSkips{0ull};
std::atomic<std::size_t> g_extraBytesAtomic{0u};

PfnGlCreateShader g_glCreateShader = nullptr;
PfnGlShaderSource g_glShaderSource = nullptr;
PfnGlCompileShader g_glCompileShader = nullptr;
PfnGlGetShaderiv g_glGetShaderiv = nullptr;
PfnGlDeleteShader g_glDeleteShader = nullptr;
PfnGlCreateProgram g_glCreateProgram = nullptr;
PfnGlAttachShader g_glAttachShader = nullptr;
PfnGlLinkProgram g_glLinkProgram = nullptr;
PfnGlGetProgramiv g_glGetProgramiv = nullptr;
PfnGlDeleteProgram g_glDeleteProgram = nullptr;
PfnGlGetUniformLocation g_glGetUniformLocation = nullptr;
PfnGlUniformMatrix4fv g_glUniformMatrix4fv = nullptr;
PfnGlUniform1ui g_glUniform1ui = nullptr;
PfnGlGenBuffers g_glGenBuffers = nullptr;
PfnGlBindBuffer g_glBindBuffer = nullptr;
PfnGlBufferData g_glBufferData = nullptr;
PfnGlBufferStorage g_glBufferStorage = nullptr;
PfnGlBufferSubData g_glBufferSubData = nullptr;
PfnGlBindBufferBase g_glBindBufferBase = nullptr;
PfnGlDeleteBuffers g_glDeleteBuffers = nullptr;
PfnGlGenVertexArrays g_glGenVertexArrays = nullptr;
PfnGlBindVertexArray g_glBindVertexArray = nullptr;
PfnGlDeleteVertexArrays g_glDeleteVertexArrays = nullptr;
PfnGlEnableVertexAttribArray g_glEnableVertexAttribArray = nullptr;
PfnGlVertexAttribFormat g_glVertexAttribFormat = nullptr;
PfnGlVertexAttribBinding g_glVertexAttribBinding = nullptr;
PfnGlBindVertexBuffer g_glBindVertexBuffer = nullptr;
PfnGlDispatchCompute g_glDispatchCompute = nullptr;
PfnGlMemoryBarrier g_glMemoryBarrier = nullptr;
PfnGlMultiDrawElementsIndirect g_glMultiDrawElementsIndirect = nullptr;
PfnGlFenceSync g_glFenceSync = nullptr;
PfnGlClientWaitSync g_glClientWaitSync = nullptr;
PfnGlDeleteSync g_glDeleteSync = nullptr;

template <typename Fn>
[[nodiscard]] bool fetchWglProc(char const* name, Fn& outFn) noexcept {
    PROC const proc = wglGetProcAddress(name);
    auto const addr = reinterpret_cast<std::uintptr_t>(proc);
    if (addr <= 3u || addr == UINTPTR_MAX) {
        outFn = nullptr;
        return false;
    }
    outFn = reinterpret_cast<Fn>(proc);
    return true;
}

[[nodiscard]] bool ensureBasicBufferProcs(HGLRC curCtx) noexcept {
    if (g_basicBufCtx == curCtx &&
        g_basicBindBuffer &&
        g_basicBufferData &&
        g_basicBufferSubData) {
        return true;
    }
    PfnGlBindBuffer bindFn = nullptr;
    PfnGlBufferData dataFn = nullptr;
    PfnGlBufferSubData subFn = nullptr;
    if (!fetchWglProc("glBindBuffer", bindFn) ||
        !fetchWglProc("glBufferData", dataFn) ||
        !fetchWglProc("glBufferSubData", subFn)) {
        return false;
    }
    g_basicBindBuffer = bindFn;
    g_basicBufferData = dataFn;
    g_basicBufferSubData = subFn;
    g_basicBufCtx = curCtx;
    return true;
}

void resetComputeLocalOnly() noexcept {
    g_initialized = false;
    g_cullProgram = 0u;
    g_culledEbo = 0u;
    g_indirectCmdBuf = 0u;
    g_cullVao = 0u;
    g_uMvpLoc = -1;
    g_uTotalQuadsLoc = -1;
    g_uBaseQuadOffsetLoc = -1;
    g_uBaseCmdOffsetLoc = -1;
    g_uCullTransparentLoc = -1;
    g_sliceQuads = 0u;
    g_sliceCmds = 0u;
    g_ringCursor = GpuRingCursor{};
    for (GlSyncPtr& fence : g_sliceFence) {
        fence = nullptr;
    }
    g_stdSpriteProgram = nullptr;
    g_glBufferStorage = nullptr;
    g_extraBytesAtomic.store(0u, std::memory_order_relaxed);
}

void releaseActiveContextResources() noexcept {
    if (!g_initialized || g_ctx == nullptr) {
        resetComputeLocalOnly();
        return;
    }
    if (wglGetCurrentContext() == g_ctx) {
        for (GlSyncPtr& fence : g_sliceFence) {
            if (fence && g_glDeleteSync) {
                g_glDeleteSync(fence);
            }
            fence = nullptr;
        }
        if (g_cullVao && g_glDeleteVertexArrays) {
            g_glDeleteVertexArrays(1, &g_cullVao);
        }
        if (g_culledEbo && g_glDeleteBuffers) {
            g_glDeleteBuffers(1, &g_culledEbo);
        }
        if (g_indirectCmdBuf && g_glDeleteBuffers) {
            g_glDeleteBuffers(1, &g_indirectCmdBuf);
        }
        if (g_cullProgram && g_glDeleteProgram) {
            g_glDeleteProgram(g_cullProgram);
        }
    }
    g_ctx = nullptr;
    resetComputeLocalOnly();
}

[[nodiscard]] bool resolveGl43Procs() noexcept {
    return
        fetchWglProc("glCreateShader", g_glCreateShader) &&
        fetchWglProc("glShaderSource", g_glShaderSource) &&
        fetchWglProc("glCompileShader", g_glCompileShader) &&
        fetchWglProc("glGetShaderiv", g_glGetShaderiv) &&
        fetchWglProc("glDeleteShader", g_glDeleteShader) &&
        fetchWglProc("glCreateProgram", g_glCreateProgram) &&
        fetchWglProc("glAttachShader", g_glAttachShader) &&
        fetchWglProc("glLinkProgram", g_glLinkProgram) &&
        fetchWglProc("glGetProgramiv", g_glGetProgramiv) &&
        fetchWglProc("glDeleteProgram", g_glDeleteProgram) &&
        fetchWglProc("glGetUniformLocation", g_glGetUniformLocation) &&
        fetchWglProc("glUniformMatrix4fv", g_glUniformMatrix4fv) &&
        fetchWglProc("glUniform1ui", g_glUniform1ui) &&
        fetchWglProc("glGenBuffers", g_glGenBuffers) &&
        fetchWglProc("glBindBuffer", g_glBindBuffer) &&
        fetchWglProc("glBufferData", g_glBufferData) &&
        fetchWglProc("glBufferSubData", g_glBufferSubData) &&
        fetchWglProc("glBindBufferBase", g_glBindBufferBase) &&
        fetchWglProc("glDeleteBuffers", g_glDeleteBuffers) &&
        fetchWglProc("glGenVertexArrays", g_glGenVertexArrays) &&
        fetchWglProc("glBindVertexArray", g_glBindVertexArray) &&
        fetchWglProc("glDeleteVertexArrays", g_glDeleteVertexArrays) &&
        fetchWglProc("glEnableVertexAttribArray", g_glEnableVertexAttribArray) &&
        fetchWglProc("glVertexAttribFormat", g_glVertexAttribFormat) &&
        fetchWglProc("glVertexAttribBinding", g_glVertexAttribBinding) &&
        fetchWglProc("glBindVertexBuffer", g_glBindVertexBuffer) &&
        fetchWglProc("glDispatchCompute", g_glDispatchCompute) &&
        fetchWglProc("glMemoryBarrier", g_glMemoryBarrier) &&
        fetchWglProc("glMultiDrawElementsIndirect", g_glMultiDrawElementsIndirect) &&
        fetchWglProc("glFenceSync", g_glFenceSync) &&
        fetchWglProc("glClientWaitSync", g_glClientWaitSync) &&
        fetchWglProc("glDeleteSync", g_glDeleteSync);
}

void unbindVaoSynchronized(PfnGlBindVertexArray bindVaoFn) noexcept {
    if (bindVaoFn) {
        bindVaoFn(0u);
    }
    if (g_ccGlBindVaoFn) {
        g_ccGlBindVaoFn(0u);
    } else {
        cocos2d::ccGLBindVAO(0u);
    }
}

void configureSpriteVertexAttribVao(GLuint vao, GLuint ebo) noexcept {
    g_glBindVertexArray(vao);
    g_glBindBuffer(kGlElementArrayBuffer, ebo);
    g_glEnableVertexAttribArray(0u);
    g_glEnableVertexAttribArray(1u);
    g_glEnableVertexAttribArray(2u);
    g_glVertexAttribFormat(0u, 3, GL_FLOAT, GL_FALSE, 0u);
    g_glVertexAttribBinding(0u, 0u);
    g_glVertexAttribFormat(1u, 4, GL_UNSIGNED_BYTE, GL_TRUE, 12u);
    g_glVertexAttribBinding(1u, 0u);
    g_glVertexAttribFormat(2u, 2, GL_FLOAT, GL_FALSE, 16u);
    g_glVertexAttribBinding(2u, 0u);
    unbindVaoSynchronized(g_glBindVertexArray);
}

void bindTextureFast(GLuint texName) noexcept {
    if (g_ccGlBindTexture2dFn) {
        g_ccGlBindTexture2dFn(texName);
    } else {
        cocos2d::ccGLBindTexture2D(texName);
    }
}

void useProgramSynchronized(GLuint programId) noexcept {
    if (g_ccGlUseProgramFn) {
        g_ccGlUseProgramFn(programId);
    } else {
        cocos2d::ccGLUseProgram(programId);
    }
}

void computeMvpMatrix(kmMat4& outMvp) noexcept {
    kmMat4 proj{};
    kmMat4 mv{};
    if (g_kmGlGetMatrixFn && g_kmMat4MultiplyFn) {
        g_kmGlGetMatrixFn(KM_GL_PROJECTION, &proj);
        g_kmGlGetMatrixFn(KM_GL_MODELVIEW, &mv);
        g_kmMat4MultiplyFn(&outMvp, &proj, &mv);
    } else {
        kmGLGetMatrix(KM_GL_PROJECTION, &proj);
        kmGLGetMatrix(KM_GL_MODELVIEW, &mv);
        kmMat4Multiply(&outMvp, &proj, &mv);
    }
}

[[nodiscard]] bool ensureInitialized(
    HGLRC curCtx,
    config::OsirisSnapshot policy
) noexcept {
    if (g_initialized && g_ctx == curCtx) {
        return true;
    }
    if (g_failedCtx == curCtx) {
        return false;
    }

    // Check unified VRAM budget BEFORE touching any GL query/flush (`glGetError`).
    std::size_t const budgetBytes = policy.vramBudgetBytes();
    std::size_t const usedElsewhere =
        extraPreallocatedBytes() + hooks::extraDrawNodePreallocatedBytes();
    std::size_t const availBytes =
        (budgetBytes > usedElsewhere) ? (budgetBytes - usedElsewhere) : 0u;

    constexpr unsigned int kLargeRingQuads = kLargeSliceQuads * kGpuRingSliceCount;
    constexpr unsigned int kLargeRingCmds = kLargeSliceCmds * kGpuRingSliceCount;
    constexpr unsigned int kCompactRingQuads = kCompactSliceQuads * kGpuRingSliceCount;
    constexpr unsigned int kCompactRingCmds = kCompactSliceCmds * kGpuRingSliceCount;

    constexpr std::size_t kLargeBytes =
        static_cast<std::size_t>(kLargeRingQuads) * 6u * sizeof(GLuint) +
        static_cast<std::size_t>(kLargeRingCmds) * kBytesPerIndirectCmd;
    constexpr std::size_t kCompactBytes =
        static_cast<std::size_t>(kCompactRingQuads) * 6u * sizeof(GLuint) +
        static_cast<std::size_t>(kCompactRingCmds) * kBytesPerIndirectCmd;

    unsigned int targetSliceQuads = 0u;
    unsigned int targetSliceCmds = 0u;
    std::size_t targetRingBytes = 0u;
    if (availBytes >= kLargeBytes) {
        targetSliceQuads = kLargeSliceQuads;
        targetSliceCmds = kLargeSliceCmds;
        targetRingBytes = kLargeBytes;
    } else if (availBytes >= kCompactBytes) {
        targetSliceQuads = kCompactSliceQuads;
        targetSliceCmds = kCompactSliceCmds;
        targetRingBytes = kCompactBytes;
    } else {
        return false;
    }

    if (g_ctx != nullptr && g_ctx != curCtx) {
        resetComputeLocalOnly();
        g_ctx = nullptr;
    }

    while (glGetError() != GL_NO_ERROR) {}

    GLint major = 0;
    GLint minor = 0;
    glGetIntegerv(kGlMajorVersion, &major);
    glGetIntegerv(kGlMinorVersion, &minor);
    if (glGetError() != GL_NO_ERROR || (major < 4) || (major == 4 && minor < 3)) {
        g_failedCtx = curCtx;
        log::info(
            "[Osiris] GPU compute culling disabled (OpenGL {}.{} < 4.3); using CPU path.",
            major,
            minor
        );
        return false;
    }

    if (!resolveGl43Procs()) {
        g_failedCtx = curCtx;
        log::info("[Osiris] Required GL 4.3 entry points unavailable; GPU culling off.");
        return false;
    }

    bool useBufferStorage = false;
    if ((major > 4 || (major == 4 && minor >= 4)) &&
        fetchWglProc("glBufferStorage", g_glBufferStorage)) {
        useBufferStorage = true;
    } else {
        g_glBufferStorage = nullptr;
    }

    GLuint const cs = g_glCreateShader(kGlComputeShader);
    if (cs == 0u) {
        g_failedCtx = curCtx;
        return false;
    }

    char const* src = kQuadCullComputeGlsl;
    g_glShaderSource(cs, 1, &src, nullptr);
    g_glCompileShader(cs);
    GLint compiled = 0;
    g_glGetShaderiv(cs, kGlCompileStatus, &compiled);
    if (!compiled) {
        g_glDeleteShader(cs);
        g_failedCtx = curCtx;
        log::warn("[Osiris] GPU cull compute shader failed to compile; falling back cleanly.");
        return false;
    }

    GLuint const prog = g_glCreateProgram();
    if (prog == 0u) {
        g_glDeleteShader(cs);
        g_failedCtx = curCtx;
        return false;
    }
    g_glAttachShader(prog, cs);
    g_glLinkProgram(prog);
    g_glDeleteShader(cs);

    GLint linked = 0;
    g_glGetProgramiv(prog, kGlLinkStatus, &linked);
    if (!linked) {
        g_glDeleteProgram(prog);
        g_failedCtx = curCtx;
        log::warn("[Osiris] GPU cull compute program failed to link; falling back cleanly.");
        return false;
    }

    GLint const uMvp = g_glGetUniformLocation(prog, "uMvp");
    GLint const uTotal = g_glGetUniformLocation(prog, "uTotalQuads");
    GLint const uBaseQuad = g_glGetUniformLocation(prog, "uBaseQuadOffset");
    GLint const uBaseCmd = g_glGetUniformLocation(prog, "uBaseCmdOffset");
    GLint const uCullTrans = g_glGetUniformLocation(prog, "uCullTransparent");

    if (uMvp < 0 || uTotal < 0 || uBaseQuad < 0 || uBaseCmd < 0 || uCullTrans < 0) {
        g_glDeleteProgram(prog);
        g_failedCtx = curCtx;
        log::warn("[Osiris] GPU cull uniform reflection incomplete; falling back cleanly.");
        return false;
    }

    GLuint ebo = 0u;
    GLuint cmdBuf = 0u;
    GLuint cullVao = 0u;
    g_glGenBuffers(1, &ebo);
    g_glGenBuffers(1, &cmdBuf);
    g_glGenVertexArrays(1, &cullVao);
    if (ebo == 0u || cmdBuf == 0u || cullVao == 0u) {
        if (cullVao) g_glDeleteVertexArrays(1, &cullVao);
        if (ebo) g_glDeleteBuffers(1, &ebo);
        if (cmdBuf) g_glDeleteBuffers(1, &cmdBuf);
        g_glDeleteProgram(prog);
        g_failedCtx = curCtx;
        return false;
    }

    auto const eboBytes = static_cast<std::ptrdiff_t>(
        static_cast<std::size_t>(targetSliceQuads) * kGpuRingSliceCount * 6u * sizeof(GLuint)
    );
    auto const cmdBytes = static_cast<std::ptrdiff_t>(
        static_cast<std::size_t>(targetSliceCmds) * kGpuRingSliceCount * kBytesPerIndirectCmd
    );

    if (useBufferStorage) {
        g_glBindBuffer(kGlShaderStorageBuffer, ebo);
        g_glBufferStorage(kGlShaderStorageBuffer, eboBytes, nullptr, 0u);
        g_glBindBuffer(kGlShaderStorageBuffer, cmdBuf);
        g_glBufferStorage(kGlShaderStorageBuffer, cmdBytes, nullptr, 0u);
        g_glBindBuffer(kGlShaderStorageBuffer, 0u);
    } else {
        g_glBindBuffer(kGlShaderStorageBuffer, ebo);
        g_glBufferData(kGlShaderStorageBuffer, eboBytes, nullptr, kGlDynamicCopy);
        g_glBindBuffer(kGlShaderStorageBuffer, cmdBuf);
        g_glBufferData(kGlShaderStorageBuffer, cmdBytes, nullptr, kGlDynamicCopy);
        g_glBindBuffer(kGlShaderStorageBuffer, 0u);
    }

    configureSpriteVertexAttribVao(cullVao, ebo);

    if (glGetError() != GL_NO_ERROR) {
        g_glDeleteVertexArrays(1, &cullVao);
        g_glDeleteBuffers(1, &ebo);
        g_glDeleteBuffers(1, &cmdBuf);
        g_glDeleteProgram(prog);
        g_failedCtx = curCtx;
        log::warn("[Osiris] GPU cull buffer/VAO allocation error; falling back cleanly.");
        return false;
    }

    g_ctx = curCtx;
    g_cullProgram = prog;
    g_culledEbo = ebo;
    g_indirectCmdBuf = cmdBuf;
    g_cullVao = cullVao;
    g_uMvpLoc = uMvp;
    g_uTotalQuadsLoc = uTotal;
    g_uBaseQuadOffsetLoc = uBaseQuad;
    g_uBaseCmdOffsetLoc = uBaseCmd;
    g_uCullTransparentLoc = uCullTrans;
    g_sliceQuads = targetSliceQuads;
    g_sliceCmds = targetSliceCmds;
    g_ringCursor = GpuRingCursor{};
    for (GlSyncPtr& fence : g_sliceFence) {
        fence = nullptr;
    }
    g_initialized = true;
    g_extraBytesAtomic.store(targetRingBytes, std::memory_order_relaxed);

    log::info(
        "[Osiris] GPU compute culler ready (OpenGL {}.{}, {}, 4x-coarsened 4-slice ring={} KiB, minQuads={}).",
        major,
        minor,
        useBufferStorage ? "immutable glBufferStorage" : "glBufferData",
        targetRingBytes / 1024u,
        kMinSingleGpuCullQuads
    );
    return true;
}

} // namespace

void initializeGpuCullThread() noexcept {
    g_mainTeb = NtCurrentTeb();
}

void refreshGpuCullBaseline() noexcept {
    if (auto* cache = cocos2d::CCShaderCache::sharedShaderCache()) {
        g_stdSpriteProgram = cache->programForKey(kCCShader_PositionTextureColor);
    }

    auto* kmGetAddr = hooks::resolveCocosExport({ "kmGLGetMatrix" });
    auto* kmMulAddr = hooks::resolveCocosExport({ "kmMat4Multiply" });
    auto* bindTexAddr = hooks::resolveCocosExport({ "?ccGLBindTexture2D@cocos2d@@YAXI@Z" });
    auto* useProgAddr = hooks::resolveCocosExport({ "?ccGLUseProgram@cocos2d@@YAXI@Z" });
    auto* bindVaoAddr = hooks::resolveCocosExport({ "?ccGLBindVAO@cocos2d@@YAXI@Z" });

    g_kmGlGetMatrixFn =
        (kmGetAddr && !hooks::looksLikeDetourJump(kmGetAddr))
            ? reinterpret_cast<KmGlGetMatrixFn>(kmGetAddr)
            : nullptr;
    g_kmMat4MultiplyFn =
        (kmMulAddr && !hooks::looksLikeDetourJump(kmMulAddr))
            ? reinterpret_cast<KmMat4MultiplyFn>(kmMulAddr)
            : nullptr;
    g_ccGlBindTexture2dFn =
        (bindTexAddr && !hooks::looksLikeDetourJump(bindTexAddr))
            ? reinterpret_cast<CcGlBindTex2dFn>(bindTexAddr)
            : nullptr;
    g_ccGlUseProgramFn =
        (useProgAddr && !hooks::looksLikeDetourJump(useProgAddr))
            ? reinterpret_cast<CcGlUseProgramFn>(useProgAddr)
            : nullptr;
    g_ccGlBindVaoFn =
        (bindVaoAddr && !hooks::looksLikeDetourJump(bindVaoAddr))
            ? reinterpret_cast<CcGlBindVaoFn>(bindVaoAddr)
            : nullptr;
}

void syncGpuCullResourcePolicy(config::OsirisSnapshot policy) noexcept {
    if (!policy.anyActive() || !policy.gpuQuadCulling()) {
        releaseActiveContextResources();
        return;
    }

    if (g_initialized) {
        std::size_t const budgetBytes = policy.vramBudgetBytes();
        std::size_t const totalUsed =
            extraPreallocatedBytes() +
            hooks::extraDrawNodePreallocatedBytes() +
            extraGpuCullBytes();
        if (totalUsed > budgetBytes) {
            releaseActiveContextResources();
        }
    }
}

void notifyBeforeAtlasResize(cocos2d::CCTextureAtlas*) noexcept {}

void releaseAtlasRingState(cocos2d::CCTextureAtlas*) noexcept {}

bool uploadAtlasDirtySpans(
    cocos2d::CCTextureAtlas* atlas,
    math::DirtySpan const* spans,
    std::size_t spanCount
) noexcept {
    if (!atlas || !spans || spanCount == 0u || !atlas->m_pQuads) {
        return false;
    }
    unsigned int const totalQuads = atlas->m_uTotalQuads;
    if (totalQuads == 0u || totalQuads > atlas->m_uCapacity) {
        return false;
    }
    if (math::computeInlineDirtySpanQuads(spans, spanCount, totalQuads) == 0u) {
        return false;
    }
    GLuint const vbo = atlas->m_pBuffersVBO[0];
    if (vbo == 0u) {
        return false;
    }
    if (g_mainTeb != nullptr && NtCurrentTeb() != g_mainTeb) {
        return false;
    }
    HGLRC const curCtx = wglGetCurrentContext();
    if (curCtx == nullptr || !ensureBasicBufferProcs(curCtx)) {
        return false;
    }

    g_basicBindBuffer(kGlArrayBuffer, vbo);
    for (std::size_t i = 0u; i < spanCount; ++i) {
        unsigned int const first = spans[i].first;
        unsigned int const count = (spans[i].last - first) + 1u;
        auto const offsetBytes = static_cast<std::ptrdiff_t>(first) *
            static_cast<std::ptrdiff_t>(sizeof(cocos2d::ccV3F_C4B_T2F_Quad));
        auto const spanBytes = static_cast<std::ptrdiff_t>(count) *
            static_cast<std::ptrdiff_t>(sizeof(cocos2d::ccV3F_C4B_T2F_Quad));
        g_basicBufferSubData(kGlArrayBuffer, offsetBytes, spanBytes, atlas->m_pQuads + first);
    }
    g_basicBindBuffer(kGlArrayBuffer, 0u);
    atlas->m_bDirty = false;
    g_spanUploads.store(
        g_spanUploads.load(std::memory_order_relaxed) + 1ull,
        std::memory_order_relaxed
    );
    return true;
}

bool streamOrphanedFullAtlasUpload(cocos2d::CCTextureAtlas* atlas) noexcept {
    if (!atlas || !atlas->m_bDirty || !atlas->m_pQuads) {
        return false;
    }
    unsigned int const totalQuads = atlas->m_uTotalQuads;
    unsigned int const capacity = atlas->m_uCapacity;
    if (totalQuads <= math::kMaxInlinePushbufferQuads ||
        totalQuads > capacity ||
        capacity > (1u << 20u)) {
        return false;
    }
    GLuint const vbo = atlas->m_pBuffersVBO[0];
    if (vbo == 0u) {
        return false;
    }
    if (g_mainTeb != nullptr && NtCurrentTeb() != g_mainTeb) {
        return false;
    }
    HGLRC const curCtx = wglGetCurrentContext();
    if (curCtx == nullptr || !ensureBasicBufferProcs(curCtx)) {
        return false;
    }

    auto const capacityBytes = static_cast<std::ptrdiff_t>(capacity) *
        static_cast<std::ptrdiff_t>(sizeof(cocos2d::ccV3F_C4B_T2F_Quad));
    auto const activeBytes = static_cast<std::ptrdiff_t>(totalQuads) *
        static_cast<std::ptrdiff_t>(sizeof(cocos2d::ccV3F_C4B_T2F_Quad));
    g_basicBindBuffer(kGlArrayBuffer, vbo);
    g_basicBufferData(kGlArrayBuffer, capacityBytes, nullptr, kGlDynamicDraw);
    g_basicBufferSubData(kGlArrayBuffer, 0, activeBytes, atlas->m_pQuads);
    g_basicBindBuffer(kGlArrayBuffer, 0u);
    atlas->m_bDirty = false;
    g_orphanUploads.store(
        g_orphanUploads.load(std::memory_order_relaxed) + 1ull,
        std::memory_order_relaxed
    );
    return true;
}

bool tryDrawCulledAtlas(
    cocos2d::CCTextureAtlas* atlas,
    cocos2d::CCGLProgram* program,
    cocos2d::ccBlendFunc const& blendFunc,
    config::OsirisSnapshot policy
) noexcept {
    if (!policy.gpuQuadCulling() || !atlas || !program) {
        return false;
    }

    unsigned int const totalQuads = atlas->m_uTotalQuads;
    if (totalQuads < kMinSingleGpuCullQuads ||
        totalQuads > kMaxSafeCullQuads ||
        totalQuads > atlas->m_uCapacity) {
        return false;
    }

    if (g_mainTeb != nullptr && NtCurrentTeb() != g_mainTeb) {
        return false;
    }

    HGLRC const curCtx = wglGetCurrentContext();
    if (curCtx == nullptr) {
        return false;
    }

    if (g_ctx != nullptr && g_ctx != curCtx) {
        resetComputeLocalOnly();
        g_ctx = nullptr;
    }

    if (!g_stdSpriteProgram) {
        if (auto* cache = cocos2d::CCShaderCache::sharedShaderCache()) {
            g_stdSpriteProgram = cache->programForKey(kCCShader_PositionTextureColor);
        }
    }
    if (!g_stdSpriteProgram || program != g_stdSpriteProgram) {
        return false;
    }

    GLuint const renderProg = program->getProgram();
    GLuint const vbo = atlas->m_pBuffersVBO[0];
    cocos2d::CCTexture2D* texture = atlas->m_pTexture;
    if (renderProg == 0u || vbo == 0u || !texture || !atlas->m_pQuads) {
        return false;
    }

    if (!ensureInitialized(curCtx, policy)) {
        return false;
    }

    unsigned int const numGroups = computeCoarsenedCullGroups(totalQuads);
    unsigned int const alignedQuads = numGroups * kCullWorkgroupQuads;

    GpuRingReservation res{};
    if (!planMultiSliceGpuRing(
            alignedQuads,
            numGroups,
            g_sliceQuads,
            g_sliceCmds,
            g_ringCursor,
            res
        )) {
        return false;
    }

    if (res.switchedSlice) {
        if (g_sliceFence[res.activeSlice] != nullptr) {
            GLenum const waitRes = g_glClientWaitSync(g_sliceFence[res.activeSlice], 0u, 0ull);
            if (waitRes == kGlWaitFailed) {
                releaseActiveContextResources();
                g_failedCtx = curCtx;
                return false;
            }
            if (waitRes != kGlAlreadySignaled && waitRes != kGlConditionSatisfied) {
                return false;
            }
            g_glDeleteSync(g_sliceFence[res.activeSlice]);
            g_sliceFence[res.activeSlice] = nullptr;
        }
        g_glMemoryBarrier(kGlShaderStorageBarrierBit);
    }

    g_ringCursor = res.nextCursor;

    bindTextureFast(texture->getName());

    GLuint const sourceVbo = vbo;

    if (atlas->m_bDirty) {
        if (!streamOrphanedFullAtlasUpload(atlas)) {
            g_glBindBuffer(kGlArrayBuffer, vbo);
            g_glBufferSubData(
                kGlArrayBuffer,
                0,
                static_cast<std::ptrdiff_t>(totalQuads) *
                    static_cast<std::ptrdiff_t>(sizeof(cocos2d::ccV3F_C4B_T2F_Quad)),
                atlas->m_pQuads
            );
            g_glBindBuffer(kGlArrayBuffer, 0u);
            atlas->m_bDirty = false;
        }
    }

    kmMat4 mvp{};
    computeMvpMatrix(mvp);

    unsigned int cullMode = classifyBlendCullMode(blendFunc.src, blendFunc.dst);
    if (cullMode != 0u && (glIsEnabled(GL_STENCIL_TEST) || glIsEnabled(GL_DEPTH_TEST))) {
        cullMode = 0u;
    }

    useProgramSynchronized(g_cullProgram);
    g_glUniformMatrix4fv(g_uMvpLoc, 1, GL_FALSE, mvp.mat);
    g_glUniform1ui(g_uTotalQuadsLoc, totalQuads);
    g_glUniform1ui(g_uBaseQuadOffsetLoc, res.baseQuadOffset);
    g_glUniform1ui(g_uBaseCmdOffsetLoc, res.baseCmdOffset);
    g_glUniform1ui(g_uCullTransparentLoc, cullMode);

    g_glBindBufferBase(kGlShaderStorageBuffer, 0u, sourceVbo);
    g_glBindBufferBase(kGlShaderStorageBuffer, 1u, g_culledEbo);
    g_glBindBufferBase(kGlShaderStorageBuffer, 2u, g_indirectCmdBuf);

    g_glDispatchCompute(numGroups, 1u, 1u);
    g_glMemoryBarrier(kGlElementArrayBarrierBit | kGlCommandBarrierBit);
    g_glBindBufferBase(kGlShaderStorageBuffer, 0u, 0u);

    // Activate Cocos2d render shader once after compute so `s_uCurrentShaderProgram`
    // stays 100% synchronized without an extra pre-compute program switch.
    program->use();
    program->setUniformsForBuiltins();

    g_glBindVertexArray(g_cullVao);
    g_glBindVertexBuffer(0u, sourceVbo, 0, sizeof(cocos2d::ccV3F_C4B_T2F));
    g_glBindBuffer(kGlDrawIndirectBuffer, g_indirectCmdBuf);
    g_glMultiDrawElementsIndirect(
        GL_TRIANGLES,
        GL_UNSIGNED_INT,
        reinterpret_cast<void const*>(static_cast<std::uintptr_t>(res.baseCmdOffset) * kBytesPerIndirectCmd),
        static_cast<GLsizei>(numGroups),
        0
    );
    g_glBindBuffer(kGlDrawIndirectBuffer, 0u);
    unbindVaoSynchronized(g_glBindVertexArray);

    if (res.switchedSlice) {
        GlSyncPtr const prevFence = g_glFenceSync(kGlSyncGpuCommandsComplete, 0u);
        if (prevFence == nullptr) {
            releaseActiveContextResources();
            g_failedCtx = curCtx;
            return true;
        }
        if (g_sliceFence[res.prevSlice] != nullptr) {
            g_glDeleteSync(g_sliceFence[res.prevSlice]);
        }
        g_sliceFence[res.prevSlice] = prevFence;
    }

    g_culledDraws.store(
        g_culledDraws.load(std::memory_order_relaxed) + 1ull,
        std::memory_order_relaxed
    );
    return true;
}

bool tryDrawBatchFastRing(
    cocos2d::CCTextureAtlas*,
    bool,
    unsigned int,
    math::DirtySpanTracker const&,
    cocos2d::CCGLProgram*,
    config::OsirisSnapshot
) noexcept {
    // Compatibility-Profile VAO 0 (`drawNumberOfQuads`) + offset-0 VBO streaming
    // avoids per-batch VAO switching and 3-VBO flip-queue stalls.
    return false;
}

unsigned long long gpuCulledDrawCount() noexcept {
    return g_culledDraws.load(std::memory_order_relaxed);
}

unsigned long long spanAtlasUploadCount() noexcept {
    return g_spanUploads.load(std::memory_order_relaxed);
}

unsigned long long orphanedAtlasUploadCount() noexcept {
    return g_orphanUploads.load(std::memory_order_relaxed);
}

unsigned long long persistentRingStreamCount() noexcept {
    return g_ringStreams.load(std::memory_order_relaxed);
}

unsigned long long persistentRingStaticDrawCount() noexcept {
    return g_ringStaticDraws.load(std::memory_order_relaxed);
}

unsigned long long persistentRingBytes() noexcept {
    return g_ringStreamBytes.load(std::memory_order_relaxed);
}

unsigned long long vbo3RotationCount() noexcept {
    return g_vbo3Rotations.load(std::memory_order_relaxed);
}

unsigned long long staticSyncCount() noexcept {
    return g_staticSyncs.load(std::memory_order_relaxed);
}

unsigned long long ringFenceSkipCount() noexcept {
    return g_ringFenceSkips.load(std::memory_order_relaxed);
}

std::size_t extraGpuCullBytes() noexcept {
    return g_extraBytesAtomic.load(std::memory_order_relaxed);
}

} // namespace osiris::gpu

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <emmintrin.h>

namespace osiris::math {

struct Affine2D {
    float a{1.0f};
    float b{0.0f};
    float c{0.0f};
    float d{1.0f};
    float tx{0.0f};
    float ty{0.0f};
};

// Exact IEEE-754 float constant from Win64 libcocos2d.dll (`0x1800e61a4`).
inline constexpr float kCocosDegToRad = 0.01745329238474369f;
static_assert(
    std::bit_cast<std::uint32_t>(kCocosDegToRad) == 0x3c8efa35u,
    "unexpected kCocosDegToRad bit pattern"
);

[[nodiscard]] inline float negateFloatExact(float v) noexcept {
    return std::bit_cast<float>(std::bit_cast<std::uint32_t>(v) ^ 0x80000000u);
}

struct TrigPair {
    float c{1.0f};
    float s{0.0f};
};

// 256-slot direct-mapped 0-ULP trig memoizer backed by UCRT `cosf`/`sinf`.
class TrigLutCache {
public:
    static constexpr std::size_t kTableSize = 256u;
    static constexpr std::uint32_t kEmptyKey = 0x7FC0BEEFu;

    TrigLutCache() noexcept {
        reset();
    }

    void reset() noexcept {
        m_keys.fill(kEmptyKey);
        m_vals.fill(TrigPair{});
    }

    [[nodiscard]] TrigPair lookupRad(float rad) noexcept {
        std::uint32_t const bits = std::bit_cast<std::uint32_t>(rad);
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            return TrigPair{ ::cosf(rad), ::sinf(rad) };
        }
        std::size_t const slot = static_cast<std::size_t>((bits * 2654435761u) >> 24u);
        if (m_keys[slot] == bits) {
            return m_vals[slot];
        }
        TrigPair const pair{ ::cosf(rad), ::sinf(rad) };
        m_keys[slot] = bits;
        m_vals[slot] = pair;
        return pair;
    }

private:
    std::array<std::uint32_t, kTableSize> m_keys{};
    std::array<TrigPair, kTableSize> m_vals{};
};

// Exact instruction-order replica of `libcocos2d.dll!CCNode::nodeToParentTransform`
// (`0x1800037f0`) for non-skewed nodes with `!m_bAdditionalTransformDirty`.
[[nodiscard]] inline Affine2D computeNodeLocalTransformExact(
    float posX,
    float posY,
    float rotX,
    float rotY,
    float scaleX,
    float scaleY,
    float apX,
    float apY,
    bool ignoreAnchorPointForPosition,
    bool& ioTransformDirty,
    bool& ioPositionDirty,
    float& ioTransformX,
    float& ioTransformY,
    Affine2D& ioSavedTransform,
    TrigLutCache& trigCache
) noexcept {
    if (!ioTransformDirty) {
        if (ioPositionDirty) {
            float const prevTx = ioTransformX;
            ioTransformX = posX;
            ioPositionDirty = false;
            ioSavedTransform.tx = (posX - prevTx) + ioSavedTransform.tx;

            float const prevTy = ioTransformY;
            ioTransformY = posY;
            ioSavedTransform.ty = (posY - prevTy) + ioSavedTransform.ty;
        }
        return ioSavedTransform;
    }

    float x = posX;
    float y = posY;
    ioTransformX = x;
    ioTransformY = y;
    if (ignoreAnchorPointForPosition) {
        x += apX;
        y += apY;
    }

    bool const rotated = (rotX != 0.0f || rotY != 0.0f);
    if (!rotated) {
        if (apX != 0.0f || apY != 0.0f) {
            x += negateFloatExact(apX) * scaleX;
            y += negateFloatExact(apY) * scaleY;
        }
        ioSavedTransform.a = scaleX;
        ioSavedTransform.b = 0.0f;
        ioSavedTransform.c = 0.0f;
        ioSavedTransform.d = scaleY;
        ioSavedTransform.tx = x;
        ioSavedTransform.ty = y;
    } else {
        float const radX = negateFloatExact(rotX * kCocosDegToRad);
        float cx = 1.0f;
        float sx = 0.0f;
        float cy = 1.0f;
        float sy = 0.0f;

        if (rotX == rotY) {
            TrigPair const px = trigCache.lookupRad(radX);
            cx = px.c;
            sx = px.s;
            cy = cx;
            sy = sx;
        } else {
            float const radY = negateFloatExact(rotY * kCocosDegToRad);
            TrigPair const px = trigCache.lookupRad(radX);
            TrigPair const py = trigCache.lookupRad(radY);
            cx = px.c;
            sx = px.s;
            cy = py.c;
            sy = py.s;
        }

        if (apX != 0.0f || apY != 0.0f) {
            float const negApX = negateFloatExact(apX);
            float const negApY = negateFloatExact(apY);
            float const termX = ((negApX * cy) * scaleX) - ((negApY * sx) * scaleY);
            float const termY = ((negApY * cx) * scaleY) - ((apX * sy) * scaleX);
            x += termX;
            y += termY;
        }

        ioSavedTransform.a = scaleX * cy;
        ioSavedTransform.b = scaleX * sy;
        ioSavedTransform.c = negateFloatExact(sx) * scaleY;
        ioSavedTransform.d = scaleY * cx;
        ioSavedTransform.tx = x;
        ioSavedTransform.ty = y;
    }

    ioTransformDirty = false;
    ioPositionDirty = false;
    return ioSavedTransform;
}

// Exact operand order of `libcocos2d.dll!CCAffineTransformConcat` (`0x180006040`).
[[nodiscard]] inline Affine2D concatAffineTransformExact(
    Affine2D const& t1,
    Affine2D const& t2
) noexcept {
    Affine2D out{};
    out.a = (t2.a * t1.a) + (t2.c * t1.b);
    out.b = (t2.b * t1.a) + (t2.d * t1.b);
    out.c = (t2.a * t1.c) + (t2.c * t1.d);
    out.d = (t2.b * t1.c) + (t2.d * t1.d);
    out.tx = ((t2.a * t1.tx) + (t2.c * t1.ty)) + t2.tx;
    out.ty = ((t2.b * t1.tx) + (t2.d * t1.ty)) + t2.ty;
    return out;
}

// Computes all 4 quad corners in SSE2 with exact IEEE-754 arithmetic order,
// blends them into the 96-byte `ccV3F_C4B_T2F_Quad` layout in registers
// (zero Store-To-Load Forwarding stalls), and writes both `spriteQuad96`
// and (optionally) `atlasQuad96OrNull`.
inline void writeQuadVerticesSse2ZeroStlf(
    void* spriteQuad96,
    void* atlasQuad96OrNull,
    float x1,
    float y1,
    float x2,
    float y2,
    Affine2D const& m,
    float vz,
    bool zeroVertices
) noexcept {
    auto* const sq = static_cast<float*>(spriteQuad96);
    __m128 const q0 = _mm_loadu_ps(sq + 0);
    __m128 const q1 = _mm_loadu_ps(sq + 4);
    __m128 const q2 = _mm_loadu_ps(sq + 8);
    __m128 const q3 = _mm_loadu_ps(sq + 12);
    __m128 const q4 = _mm_loadu_ps(sq + 16);
    __m128 const q5 = _mm_loadu_ps(sq + 20);

    __m128 px;
    __m128 py;
    __m128 vzVec;

    if (zeroVertices) {
        px = _mm_setzero_ps();
        py = _mm_setzero_ps();
        vzVec = _mm_setzero_ps();
    } else {
        float const negC = negateFloatExact(m.c);
        __m128 const vx = _mm_setr_ps(x1, x2, x1, x2); // bl, br, tl, tr
        __m128 const vy = _mm_setr_ps(y1, y1, y2, y2);

        __m128 const ax = _mm_mul_ps(_mm_set1_ps(m.a), vx);
        __m128 const ncy = _mm_mul_ps(_mm_set1_ps(negC), vy);
        px = _mm_add_ps(_mm_sub_ps(ax, ncy), _mm_set1_ps(m.tx));

        __m128 const bx = _mm_mul_ps(_mm_set1_ps(m.b), vx);
        __m128 const dy = _mm_mul_ps(_mm_set1_ps(m.d), vy);
        py = _mm_add_ps(_mm_add_ps(bx, dy), _mm_set1_ps(m.ty));

        vzVec = _mm_set1_ps(vz);
    }

    __m128 const xyLo = _mm_unpacklo_ps(px, py); // [bl.x, bl.y, br.x, br.y]
    __m128 const xyHi = _mm_unpackhi_ps(px, py); // [tl.x, tl.y, tr.x, tr.y]

    __m128 const vzQ0 = _mm_unpackhi_ps(vzVec, q0);
    __m128 const w0 = _mm_shuffle_ps(xyHi, vzQ0, _MM_SHUFFLE(3, 0, 1, 0));
    __m128 const w1 = _mm_shuffle_ps(q1, xyLo, _MM_SHUFFLE(1, 0, 1, 0));
    __m128 const vzQ2 = _mm_unpacklo_ps(vzVec, q2);
    __m128 const w2 = _mm_shuffle_ps(vzQ2, q2, _MM_SHUFFLE(3, 2, 3, 0));

    __m128 const vzQ3 = _mm_unpackhi_ps(vzVec, q3);
    __m128 const w3 = _mm_shuffle_ps(xyHi, vzQ3, _MM_SHUFFLE(3, 0, 3, 2));
    __m128 const w4 = _mm_shuffle_ps(q4, xyLo, _MM_SHUFFLE(3, 2, 1, 0));
    __m128 const vzQ5 = _mm_unpacklo_ps(vzVec, q5);
    __m128 const w5 = _mm_shuffle_ps(vzQ5, q5, _MM_SHUFFLE(3, 2, 3, 0));

    _mm_storeu_ps(sq + 0, w0);
    _mm_storeu_ps(sq + 4, w1);
    _mm_storeu_ps(sq + 8, w2);
    _mm_storeu_ps(sq + 12, w3);
    _mm_storeu_ps(sq + 16, w4);
    _mm_storeu_ps(sq + 20, w5);

    if (atlasQuad96OrNull) {
        auto* const aq = static_cast<float*>(atlasQuad96OrNull);
        _mm_storeu_ps(aq + 0, w0);
        _mm_storeu_ps(aq + 4, w1);
        _mm_storeu_ps(aq + 8, w2);
        _mm_storeu_ps(aq + 12, w3);
        _mm_storeu_ps(aq + 16, w4);
        _mm_storeu_ps(aq + 20, w5);
    }
}

struct DirtySpan {
    unsigned int first{0u};
    unsigned int last{0u};
};

// Coalesces dirty `CCTextureAtlas` quad writes into up to 4 sorted intervals
// (merging spans separated by `<= 32` quads) so `glBufferSubData` only uploads
// modified ranges instead of the full `[0 .. m_uTotalQuads)` prefix.
struct DirtySpanTracker {
    static constexpr std::size_t kMaxSpans = 4u;
    static constexpr unsigned int kMergeGapQuads = 32u;

    std::array<DirtySpan, kMaxSpans> spans{};
    std::size_t count{0u};
    bool overflowOrFallback{false};

    void markFallbackDirty() noexcept {
        overflowOrFallback = true;
    }

    void record(unsigned int idx) noexcept {
        if (overflowOrFallback) {
            return;
        }

        // Fast check for monotonic append/adjacent update on the tail span.
        if (count > 0u) {
            DirtySpan& tail = spans[count - 1u];
            if (idx >= tail.first && idx <= tail.last) {
                return;
            }
            if (idx > tail.last && (idx - tail.last) <= kMergeGapQuads) {
                tail.last = idx;
                return;
            }
        }

        std::array<DirtySpan, kMaxSpans + 1u> tmp{};
        std::size_t tmpCount = 0u;
        bool inserted = false;

        for (std::size_t i = 0u; i < count; ++i) {
            if (!inserted && idx < spans[i].first) {
                tmp[tmpCount++] = DirtySpan{ idx, idx };
                inserted = true;
            }
            tmp[tmpCount++] = spans[i];
        }
        if (!inserted) {
            tmp[tmpCount++] = DirtySpan{ idx, idx };
        }

        // Coalesce overlapping or nearby spans (`gap <= kMergeGapQuads`).
        std::size_t mergedCount = 0u;
        for (std::size_t i = 0u; i < tmpCount; ++i) {
            DirtySpan const cur = tmp[i];
            if (mergedCount == 0u) {
                tmp[mergedCount++] = cur;
            } else {
                DirtySpan& prev = tmp[mergedCount - 1u];
                if (cur.first <= prev.last || (cur.first - prev.last) <= kMergeGapQuads) {
                    if (cur.last > prev.last) {
                        prev.last = cur.last;
                    }
                } else {
                    tmp[mergedCount++] = cur;
                }
            }
        }

        // If 5 disjoint spans remain, merge the adjacent pair with the smallest gap.
        while (mergedCount > kMaxSpans) {
            std::size_t bestIdx = 0u;
            unsigned int bestGap = tmp[1].first - tmp[0].last;
            for (std::size_t i = 1u; i + 1u < mergedCount; ++i) {
                unsigned int const gap = tmp[i + 1u].first - tmp[i].last;
                if (gap < bestGap) {
                    bestGap = gap;
                    bestIdx = i;
                }
            }
            tmp[bestIdx].last = tmp[bestIdx + 1u].last;
            for (std::size_t j = bestIdx + 1u; j + 1u < mergedCount; ++j) {
                tmp[j] = tmp[j + 1u];
            }
            --mergedCount;
        }

        count = mergedCount;
        for (std::size_t i = 0u; i < count; ++i) {
            spans[i] = tmp[i];
        }
    }

    [[nodiscard]] bool canUploadSpans(
        bool wasAtlasDirtyOnEntry,
        unsigned int prevTotalQuads,
        unsigned int curTotalQuads
    ) const noexcept {
        return !wasAtlasDirtyOnEntry &&
               !overflowOrFallback &&
               count > 0u &&
               curTotalQuads == prevTotalQuads &&
               spans[count - 1u].last < curTotalQuads;
    }
};

// NVIDIA/AMD WGL drivers place partial `glBufferSubData` updates <= 16 KiB into the
// inline command-buffer pushbuffer without stalling on in-flight frames or ghosting.
inline constexpr unsigned int kMaxInlinePushbufferQuads = 160u; // 160 * 96 B = 15,360 B

[[nodiscard]] constexpr unsigned int computeInlineDirtySpanQuads(
    DirtySpan const* spans,
    std::size_t spanCount,
    unsigned int totalQuads,
    unsigned int maxInlineQuads = kMaxInlinePushbufferQuads
) noexcept {
    if (!spans || spanCount == 0u || totalQuads == 0u) {
        return 0u;
    }
    unsigned int sum = 0u;
    for (std::size_t i = 0u; i < spanCount; ++i) {
        unsigned int const first = spans[i].first;
        unsigned int const last = spans[i].last;
        if (last < first || last >= totalQuads) {
            return 0u;
        }
        unsigned int const count = (last - first) + 1u;
        if (count > maxInlineQuads || sum > (maxInlineQuads - count)) {
            return 0u;
        }
        sum += count;
    }
    return sum;
}

// Exact replica of GD's 100-unit spatial section index clamping (`0x140227f50` / `0x140330ba0`).
[[nodiscard]] inline int computeSectionIndexExact(double pos, float factor) noexcept {
    if (0.0 >= pos) {
        return 0;
    }
    constexpr double kMaxCoordD = 10000000.0;
    constexpr float kMaxCoordF = 10000000.0f;
    double const scaled = (pos >= kMaxCoordD)
        ? static_cast<double>(factor * kMaxCoordF)
        : (static_cast<double>(factor) * pos);
    return static_cast<int>(scaled);
}

// Exact replica of GD's rotated object delta calculation (`0x14022c45e..0x14022c5b5`).
inline void computeRotatedObjectDeltaExact(
    double posX,
    double posY,
    float offX,
    float offY,
    float pivotX,
    float pivotY,
    float extraOffX,
    float extraOffY,
    Affine2D const& rotMat,
    double& outNewPosX,
    double& outNewPosY
) noexcept {
    float const unmodX = static_cast<float>(posX - static_cast<double>(offX));
    float const unmodY = static_cast<float>(posY - static_cast<double>(offY));
    float const relX = unmodX - pivotX;
    float const relY = unmodY - pivotY;
    float const worldX = ((rotMat.a * relX) + (rotMat.c * relY)) + rotMat.tx;
    float const worldY = ((rotMat.b * relX) + (rotMat.d * relY)) + rotMat.ty;
    float const deltaX = (worldX + extraOffX) - unmodX;
    float const deltaY = (worldY + extraOffY) - unmodY;
    outNewPosX = static_cast<double>(deltaX) + posX;
    outNewPosY = static_cast<double>(deltaY) + posY;
}

// Total-order 64-bit key isomorphic to (a.z < b.z) || (a.z == b.z && a.order < b.order).
[[nodiscard]] inline unsigned long long makeNodeSortKey64(
    int zOrder,
    unsigned int orderOfArrival
) noexcept {
    unsigned int const biasedZ = static_cast<unsigned int>(zOrder) ^ 0x80000000u;
    return (static_cast<unsigned long long>(biasedZ) << 32u) |
           static_cast<unsigned long long>(orderOfArrival);
}

} // namespace osiris::math

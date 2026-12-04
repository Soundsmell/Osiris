# Osiris — Demonlist & Record Compliance Specification

This document describes the hook surface and parity architecture of **Osiris** (`jk.osiris`) **v0.1.0** for reviewers (Pointercrate, GMD Korea Forum, AREDL).

---

## 1. Dual-Tier Hook Architecture

Osiris separates its hooks into two tiers controlled by an Attempt-Latched 64-bit atomic snapshot (`OsirisSnapshot`):

- **Tier 1 — Default Modes (`Max FPS` & `Balanced (1% Low)`):** Zero trigger, physics, collision, or input hooks. Both Tier-2 `GJBaseGameLayer` hooks are created with `Hook::setAutoEnable(false)` and explicitly kept disabled (`Hook::disable()`), leaving zero detour bytes in `GJBaseGameLayer::moveObjects` or `GJBaseGameLayer::rotateObjects`.
  - Note: **`Balanced (1% Low)`** runs only batch/atlas/`CCDrawNode`/`CCParticleSystemQuad` buffer pre-allocation and streaming; **`Max FPS`** additionally enables vanilla-exact **`Fast Visibility Cache`** (`PlayLayer::updateVisibility` / `GJEffectManager::calculateLightBGColor` redundant-write skipping, also toggleable independently in `Custom` mode).
- **Tier 2 — Opt-In `Ultra (Unchained)` Mode (Non-Demonlist):** Dynamically enables `TriggerGroupHook` at true 0% attempt boundaries (`PlayLayer::setupHasCompleted` / `PlayLayer::resetLevel`) and unlocks opt-in `ultra-skip-zero-opacity` / `ultra-prune-glow` pruning (both OFF by default).

### 1.1 Tier-1 Hooks (No Physics / Input / Collision / Trigger Hooks)

| # | Hooked Symbol | Module / Role | Auto-Enable | Notes |
| :-: | :--- | :--- | :---: | :--- |
| 1 | `MenuLayer::init` | `PlayLayerHooks` | `true` | Ensures `VisibilityHook` and Tier-2 trigger hooks are disabled in menus |
| 2 | `PlayLayer::setupHasCompleted` | `PlayLayerHooks` | `true` | Latches settings on level entry, verifies target integrity, resets telemetry, and pre-warms gameplay atlases |
| 3 | `PlayLayer::resetLevel` | `PlayLayerHooks` | `true` | Applies Attempt-Latched changes only on true 0% restarts (no checkpoints / Start Pos / Test Mode) |
| 4 | `PlayLayer::onExit` | `PlayLayerHooks` | `true` | Logs QPC frame summary and disables level-only hooks on exit |
| 5 | `PlayLayer::updateVisibility` | `VisibilityHook` | `false` | Active only when `fast-visibility` is latched (`Max FPS` / `Ultra` / `Custom`); partitions interior simple objects before vanilla visibility |
| 6 | `GJEffectManager::calculateLightBGColor` | `VisibilityHook` | `false` | Paired with `PlayLayer::updateVisibility` during `fast-visibility` passes |
| 7 | `cocos2d::CCSpriteBatchNode::draw` | `BatchDrawHook` | `true` | Pure-GPR + 2-way MRU clean-sprite skip, inline SSE2 dirty-sprite transforms, offset-0 VAO-0 streaming, and opt-in GPU compute culling |
| 8 | `cocos2d::CCSpriteBatchNode::sortAllChildren` | `BatchDrawHook` | `true` | 64-bit `(zOrder, orderOfArrival)` batch sort with O(N) already-sorted pre-scan and SSE2 inline quad swap |
| 9 | `cocos2d::CCTextureAtlas::resizeCapacity` | `AtlasUploadHook` | `true` | Power-of-two capacity promotion within `vram-budget-mib` (`<= 16,384` `GLushort` ceiling) |
| 10 | `cocos2d::CCTextureAtlas::~CCTextureAtlas` | `AtlasUploadHook` | `true` | Releases atlas VRAM tracking on destruction |
| 11 | `cocos2d::CCDrawNode::draw` | `DrawNodeHook` | `true` | Skips 0-vertex draws and streams active vertices to persistent power-of-two `GL_DYNAMIC_DRAW` VBOs |
| 12 | `cocos2d::CCDrawNode::~CCDrawNode` | `DrawNodeHook` | `true` | Releases `CCDrawNode` VBO tracking on destruction |
| 13 | `cocos2d::CCParticleSystemQuad::postStep` | `ParticleHook` | `true` | Skips 0-particle uploads and streams only active particle quads (`m_pBatchNode == nullptr`) |

### 1.2 Tier-2 Opt-In Hooks (Disabled Unless `Ultra (Unchained)` Is Latched — Non-Demonlist)

| # | Hooked Symbol | Module | Auto-Enable | Purpose |
| :-: | :--- | :--- | :---: | :--- |
| 14 | `GJBaseGameLayer::moveObjects` | `TriggerGroupHook` | `false` | Inline 100-unit section boundary filtering (`computeSectionIndexExact`) skipping no-op `updateObjectSection` calls |
| 15 | `GJBaseGameLayer::rotateObjects` | `TriggerGroupHook` | `false` | O(1) pre-loop rotation matrix capture, inline rotated-delta + `Decoration` rotation, and inline section filtering |

### Permanently Unhooked Subsystems (Zero Interference in All Modes)
Osiris never hooks, patches, or modifies:
- `GJBaseGameLayer::update`, `PlayLayer::postUpdate`, `CCScheduler::update`
- `PlayerObject::*` (movement, rotation, gravity, slopes, hitboxes)
- `GJBaseGameLayer::checkCollisions`, `OBB2D::*`
- `GJBaseGameLayer::preUpdateVisibility`
- RNG seeds / `rand()` counts, TPS/FPS delta calculation, Smooth Fix, or input polling

---

## 2. Mathematical & Visual Parity Summary

1. **Pure-GPR Clean-Sprite & Batch-Sort Acceleration:** Unwraps PE `FF 25` import thunks to verify that a node's vtable resolves to unmodified `CCSprite::updateTransform`, `CCSprite::isDirty`, `CCNode::getChildren`, and `CCSprite::sortAllChildren`. Skipping `updateTransform` when `!m_bDirty` (and clean leaf children) and sorting via 64-bit `(zOrder, orderOfArrival)` keys preserve exact scene output.
2. **SSE2 Zero-STLF Dirty-Sprite Transform:** Executes exact IEEE-754 arithmetic matching `libcocos2d.dll` (`CCSprite::updateTransform`, `CCNode::nodeToParentTransform`, `CCAffineTransformConcat`) with a 0-ULP UCRT `::cosf`/`::sinf` memoizer (`TrigLutCache`).
3. **Zero-Stall `VAO-0` Streaming & Opt-In Compute Culling:** Draws on standard `VAO 0` (`drawNumberOfQuads`) with offset-0 pushbuffer / same-capacity orphan uploads; when `gpu-quad-culling` is explicitly enabled in `Custom` mode, OpenGL 4.3/4.4 compute compaction preserves exact monotonic `m_uAtlasIndex` order and `{0, 1, 2, 3, 2, 1}` winding.
4. **Vanilla-Exact Visibility Partitioning:** Under `Fast Visibility Cache` (with both `Ultra` pruning sub-toggles OFF), only active simple sprites untouched by area opacity/color/enter/exit ramps (`m_areaOpacityIndex == 0`, `m_enterType == -1`, `m_exitType == -1`, `!m_unk3E8`, interior bounds) skip exact redundant color/child/glow/opacity writes while preserving full visual parity.

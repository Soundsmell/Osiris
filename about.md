# Osiris

**Osiris v0.1.0** is a dual-tier render and engine accelerator for Geometry Dash (Win64) designed to maximize **peak/average FPS**, eliminate **1% low buffer stalls**, and preserve **100% vanilla pixel parity** across GD 2.2 levels.

## Dual-Tier Architecture

- **Tier 1 (`Max FPS` & `Balanced (1% Low)`) — 100% Demonlist-Compliant:** Keeps gameplay physics, hitboxes, and trigger groups completely untouched (`Hook::setAutoEnable(false)` keeps `TriggerGroupHook` disabled). Combines `Fast Visibility Cache` (`VisibilityHook`), zero-stall `VAO-0` VBO pre-allocation & same-capacity buffer orphaning (`AtlasStreamOptimizer`, `GpuQuadCuller`), pure-GPR 2-way MRU clean-sprite skipping & 64-bit batch sorting (`BatchDrawHook`), zero-STLF SSE2 + 0-ULP `TrigLutCache` dirty transforms (`BatchTransformMath`), `CCDrawNode`/`CCParticleSystemQuad` VBO streaming, and opt-in OpenGL 4.3/4.4 GPU compute quad culling.
- **Tier 2 (`Ultra (Unchained)`) — Opt-In Non-Demonlist Mode:** Dynamically unlocks `TriggerGroupHook` (`GJBaseGameLayer::moveObjects` / `rotateObjects` spatial-section filtering and O(1) rotation matrix evaluation) plus opt-in visual pruning sub-toggles (`Skip Zero-Opacity Object Updates` and `Prune Decoration Glow`, both OFF by default).

## Strict Integrity Guarantees

- **100% pixel parity by default:** Exact IEEE-754 transform order, 0-ULP UCRT trig parity, draw order, shaders, blend modes, `ShaderLayer` FBO passes, and darkness masks remain identical to vanilla.
- **No overlays or hotkeys:** Contains zero in-game HUDs, debug viewers, or keyboard shortcuts.
- **Attempt-Latched settings:** Profile, module toggles, and memory budget only take effect at level entry or a true 0% restart — never mid-attempt.

#pragma once

namespace osiris::hooks {

void installBatchDrawHook();
void resetBatchVtableCache() noexcept;
void refreshBatchTargetIntegrity() noexcept;

[[nodiscard]] unsigned long long skippedCleanSpriteCount() noexcept;
[[nodiscard]] unsigned long long inlinedDirtySpriteCount() noexcept;
[[nodiscard]] unsigned long long acceleratedBatchSortCount() noexcept;

} // namespace osiris::hooks

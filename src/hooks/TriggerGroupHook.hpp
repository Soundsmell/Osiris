#pragma once

namespace osiris::hooks {

void syncTriggerGroupHooks(bool enableUltra) noexcept;

[[nodiscard]] unsigned long long skippedSectionUpdateCount() noexcept;
[[nodiscard]] unsigned long long acceleratedRotateObjectCount() noexcept;

} // namespace osiris::hooks

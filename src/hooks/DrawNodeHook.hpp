#pragma once

#include "config/OsirisConfig.hpp"

#include <cstddef>

namespace osiris::hooks {

void installDrawNodeHook();
void refreshDrawNodeTargetIntegrity() noexcept;
void syncDrawNodeResourcePolicy(config::OsirisSnapshot policy) noexcept;

[[nodiscard]] unsigned long long skippedEmptyDrawNodeCount() noexcept;
[[nodiscard]] unsigned long long streamedDrawNodeUploadCount() noexcept;
[[nodiscard]] std::size_t extraDrawNodePreallocatedBytes() noexcept;

} // namespace osiris::hooks

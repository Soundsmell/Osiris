#pragma once

namespace osiris::hooks {

void installParticleHook();
void refreshParticleTargetIntegrity() noexcept;

[[nodiscard]] unsigned long long skippedEmptyParticleCount() noexcept;
[[nodiscard]] unsigned long long streamedParticleUploadCount() noexcept;

} // namespace osiris::hooks

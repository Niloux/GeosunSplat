/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace geosun::splat {

struct Sha256Digest {
  std::array<uint8_t, 32> bytes{};
  bool operator==(const Sha256Digest&) const = default;
};

class Sha256Hasher {
 public:
  Sha256Hasher() noexcept;

  void update(const void* data, size_t len) noexcept;
  Sha256Digest finalize() noexcept;

 private:
  void transform(const uint8_t block[64]) noexcept;

  uint32_t state_[8];
  uint64_t bit_len_ = 0;
  uint8_t buffer_[64];
  size_t buffer_len_ = 0;
};

Sha256Digest sha256_bytes(const void* data, size_t len) noexcept;
std::string sha256_hex(const Sha256Digest& digest);

}  // namespace geosun::splat

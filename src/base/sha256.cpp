/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "base/sha256.hpp"

#include <cstring>

namespace geosun::splat {
namespace {

constexpr uint32_t kRoundK[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr32(uint32_t x, unsigned int n) noexcept {
  return (x >> n) | (x << (32u - n));
}

}  // namespace

Sha256Hasher::Sha256Hasher() noexcept
    : state_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
      bit_len_(0),
      buffer_{},
      buffer_len_(0) {}

void Sha256Hasher::transform(const uint8_t block[64]) noexcept {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
           static_cast<uint32_t>(block[i * 4 + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }

  uint32_t a = state_[0];
  uint32_t b = state_[1];
  uint32_t c = state_[2];
  uint32_t d = state_[3];
  uint32_t e = state_[4];
  uint32_t f = state_[5];
  uint32_t g = state_[6];
  uint32_t h = state_[7];

  for (int i = 0; i < 64; ++i) {
    const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t temp1 = h + S1 + ch + kRoundK[i] + w[i];
    const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temp2 = S0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state_[0] += a;
  state_[1] += b;
  state_[2] += c;
  state_[3] += d;
  state_[4] += e;
  state_[5] += f;
  state_[6] += g;
  state_[7] += h;
}

void Sha256Hasher::update(const void* data, size_t len) noexcept {
  if (!data || len == 0) return;
  const auto* ptr = static_cast<const uint8_t*>(data);
  bit_len_ += static_cast<uint64_t>(len) * 8ull;

  if (buffer_len_ > 0) {
    const size_t take = (len < (64u - buffer_len_)) ? len : (64u - buffer_len_);
    std::memcpy(buffer_ + buffer_len_, ptr, take);
    buffer_len_ += take;
    ptr += take;
    len -= take;
    if (buffer_len_ == 64u) {
      transform(buffer_);
      buffer_len_ = 0;
    }
  }

  while (len >= 64u) {
    transform(ptr);
    ptr += 64u;
    len -= 64u;
  }

  if (len > 0) {
    std::memcpy(buffer_, ptr, len);
    buffer_len_ = len;
  }
}

Sha256Digest Sha256Hasher::finalize() noexcept {
  buffer_[buffer_len_++] = 0x80u;
  if (buffer_len_ > 56u) {
    std::memset(buffer_ + buffer_len_, 0, 64u - buffer_len_);
    transform(buffer_);
    buffer_len_ = 0;
  }
  std::memset(buffer_ + buffer_len_, 0, 56u - buffer_len_);
  for (int i = 0; i < 8; ++i) {
    buffer_[56 + i] = static_cast<uint8_t>((bit_len_ >> (56 - i * 8)) & 0xFFu);
  }
  transform(buffer_);

  Sha256Digest out{};
  for (int i = 0; i < 8; ++i) {
    out.bytes[size_t(i) * 4u + 0u] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
    out.bytes[size_t(i) * 4u + 1u] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
    out.bytes[size_t(i) * 4u + 2u] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
    out.bytes[size_t(i) * 4u + 3u] = static_cast<uint8_t>(state_[i] & 0xFFu);
  }
  return out;
}

Sha256Digest sha256_bytes(const void* data, size_t len) noexcept {
  Sha256Hasher h;
  h.update(data, len);
  return h.finalize();
}

std::string sha256_hex(const Sha256Digest& digest) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (size_t i = 0; i < 32; ++i) {
    out[i * 2 + 0] = kHex[(digest.bytes[i] >> 4) & 0xFu];
    out[i * 2 + 1] = kHex[digest.bytes[i] & 0xFu];
  }
  return out;
}

}  // namespace geosun::splat

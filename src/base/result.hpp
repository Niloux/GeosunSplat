/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <expected>
#include <string>
#include <utility>

namespace geosun::splat {

template <class T>
using Result = std::expected<T, std::string>;

using Status = std::expected<void, std::string>;

inline std::unexpected<std::string> make_error(std::string message) {
  return std::unexpected<std::string>(std::move(message));
}

}  // namespace geosun::splat

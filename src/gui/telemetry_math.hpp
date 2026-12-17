/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace geosun::splat::gui::telemetry {

struct AxisRange {
  double min_val = 0.0;
  double max_val = 1.0;
  bool valid = false;
};

inline int formatIterTick(double value, char* buff, int size, void* /*user_data*/) {
  if (!buff || size <= 0) return 0;
  if (!std::isfinite(value)) {
    return std::snprintf(buff, static_cast<size_t>(size), "0");
  }
  const double av = std::abs(value);
  if (av >= 1000000.0) {
    const double m = value * 1e-6;
    if (std::abs(m - std::round(m)) < 0.05) {
      return std::snprintf(buff, static_cast<size_t>(size), "%.0fM", m);
    }
    return std::snprintf(buff, static_cast<size_t>(size), "%.1fM", m);
  }
  if (av >= 1000.0) {
    const double k = value * 1e-3;
    if (std::abs(k - std::round(k)) < 0.05) {
      return std::snprintf(buff, static_cast<size_t>(size), "%.0fk", k);
    }
    return std::snprintf(buff, static_cast<size_t>(size), "%.1fk", k);
  }
  return std::snprintf(buff, static_cast<size_t>(size), "%.0f", value);
}

inline void computeSeriesEma(std::span<const float> src, float alpha, std::vector<float>& out) {
  out.resize(src.size());
  if (src.empty()) return;
  const float a = std::clamp(alpha, 0.0f, 1.0f);
  bool initialized = false;
  float cur = 0.0f;
  for (size_t i = 0; i < src.size(); ++i) {
    const float v = src[i];
    if (std::isfinite(v)) {
      cur = initialized ? ((1.0f - a) * cur + a * v) : v;
      initialized = true;
    }
    out[i] = initialized ? cur : std::numeric_limits<float>::quiet_NaN();
  }
}

inline bool hasNegativeFinite(std::span<const float> ys) noexcept {
  for (const float v : ys) {
    if (std::isfinite(v) && v < -1e-7f) {
      return true;
    }
  }
  return false;
}

inline AxisRange computePaddedRange(
    std::span<const float> ys,
    double pad_frac,
    double min_half_span,
    std::optional<double> clamp_min = std::nullopt) noexcept {
  AxisRange out{};
  double lo = 0.0;
  double hi = 0.0;
  for (const float v : ys) {
    if (!std::isfinite(v)) continue;
    const double d = static_cast<double>(v);
    if (!out.valid) {
      lo = d;
      hi = d;
      out.valid = true;
    } else {
      lo = std::min(lo, d);
      hi = std::max(hi, d);
    }
  }
  if (!out.valid) return out;

  const double safe_half = std::max(1e-6, min_half_span);
  const double span = hi - lo;
  if (span < safe_half * 0.25) {
    const double mid = 0.5 * (lo + hi);
    lo = mid - safe_half;
    hi = mid + safe_half;
  } else {
    const double pad = std::max(span * std::max(0.0, pad_frac), safe_half * 0.2);
    lo -= pad;
    hi += pad;
  }
  if (clamp_min.has_value()) {
    lo = std::max(lo, *clamp_min);
    if (hi <= lo + 1e-6) {
      hi = lo + safe_half * 2.0;
    }
  }
  out.min_val = lo;
  out.max_val = hi;
  return out;
}

inline AxisRange mergeRanges(const AxisRange& a, const AxisRange& b) noexcept {
  if (!a.valid) return b;
  if (!b.valid) return a;
  return AxisRange{
      .min_val = std::min(a.min_val, b.min_val),
      .max_val = std::max(a.max_val, b.max_val),
      .valid = true,
  };
}

inline AxisRange computeMrnfRange(
    std::span<const float> splats_m,
    double cap_m,
    bool& out_show_cap_line) noexcept {
  out_show_cap_line = false;
  AxisRange out{};
  double lo = 0.0;
  double hi = 0.0;
  for (const float v : splats_m) {
    if (!std::isfinite(v)) continue;
    const double d = static_cast<double>(v);
    if (!out.valid) {
      lo = d;
      hi = d;
      out.valid = true;
    } else {
      lo = std::min(lo, d);
      hi = std::max(hi, d);
    }
  }
  if (!out.valid) return out;

  if (std::isfinite(cap_m) && cap_m > 1e-6 && hi >= cap_m * 0.65) {
    out_show_cap_line = true;
    hi = std::max(hi, cap_m);
  }
  const double span = hi - lo;
  const double min_half = std::max(0.05, hi * 0.05);
  if (span < min_half * 0.5) {
    const double mid = 0.5 * (lo + hi);
    lo = std::max(0.0, mid - min_half);
    hi = mid + min_half;
  } else {
    const double pad = std::max(span * 0.10, min_half * 0.25);
    lo = std::max(0.0, lo - pad);
    hi += pad;
  }
  out.min_val = lo;
  out.max_val = hi;
  return out;
}

}  // namespace geosun::splat::gui::telemetry

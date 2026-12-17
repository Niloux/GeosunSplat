/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "model/train_config.hpp"
#include "base/platform.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>

namespace geosun::splat {

namespace {

constexpr ConfigFieldSpec kFieldSpecs[] = {
#define GSPLAT_INT_FIELD(name, def, cli_flag, min_v, max_v, desc) \
  ConfigFieldSpec{#name, cli_flag, desc, ConfigFieldType::Int, static_cast<double>(min_v), static_cast<double>(max_v)},
#define GSPLAT_FLOAT_FIELD(name, def, cli_flag, min_v, max_v, desc) \
  ConfigFieldSpec{#name, cli_flag, desc, ConfigFieldType::Float, static_cast<double>(min_v), static_cast<double>(max_v)},
#define GSPLAT_BOOL_FIELD(name, def, cli_flag, desc) \
  ConfigFieldSpec{#name, cli_flag, desc, ConfigFieldType::Bool, 0.0, 1.0},
#include "model/train_config.def"
};

Status parse_bool_str(std::string_view s, bool& out) {
  if (s == "true" || s == "1" || s == "yes" || s == "on") {
    out = true;
    return {};
  }
  if (s == "false" || s == "0" || s == "no" || s == "off") {
    out = false;
    return {};
  }
  return make_error("Invalid boolean value: '" + std::string(s) + "'");
}

}  // namespace

std::span<const ConfigFieldSpec> train_config_specs() noexcept {
  return std::span<const ConfigFieldSpec>(kFieldSpecs);
}

Status validate_train_config(const TrainConfig& cfg) {
#define GSPLAT_INT_FIELD(name, def, cli_flag, min_v, max_v, desc)                      \
  if (cfg.name < (min_v) || cfg.name > (max_v)) {                                      \
    return make_error("Field '" #name "' out of range [" #min_v ", " #max_v "]: " +    \
                      std::to_string(cfg.name));                                       \
  }
#define GSPLAT_FLOAT_FIELD(name, def, cli_flag, min_v, max_v, desc)                    \
  if (!std::isfinite(cfg.name) || cfg.name < (min_v) || cfg.name > (max_v)) {          \
    return make_error("Field '" #name "' invalid or out of range [" #min_v ", " #max_v \
                      "]");                                                            \
  }
#define GSPLAT_BOOL_FIELD(name, def, cli_flag, desc)
#include "model/train_config.def"

  return {};
}

std::string train_config_to_json(const TrainConfig& cfg, int indent) {
  nlohmann::ordered_json j;
#define GSPLAT_INT_FIELD(name, def, cli_flag, min_v, max_v, desc) j[#name] = cfg.name;
#define GSPLAT_FLOAT_FIELD(name, def, cli_flag, min_v, max_v, desc) j[#name] = cfg.name;
#define GSPLAT_BOOL_FIELD(name, def, cli_flag, desc) j[#name] = cfg.name;
#include "model/train_config.def"
  return j.dump(indent);
}

Result<TrainConfig> train_config_from_json(
    std::string_view json_text,
    const TrainConfig& base,
    std::unordered_set<std::string>* out_explicit_keys) {
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(json_text.begin(), json_text.end());
  } catch (const std::exception& e) {
    return make_error(std::string("JSON parse error: ") + e.what());
  }
  if (!j.is_object()) {
    return make_error("TrainConfig JSON root must be an object");
  }

  TrainConfig out = base;
  std::unordered_set<std::string> explicit_keys;
  if (out_explicit_keys != nullptr) {
    explicit_keys.reserve(j.size());
  }
  for (const auto& [key, val] : j.items()) {
    bool matched = false;
#define GSPLAT_INT_FIELD(name, def, cli_flag, min_v, max_v, desc)                       \
  if (key == #name) {                                                                   \
    matched = true;                                                                     \
    if (val.is_boolean() || !val.is_number_integer()) {                                 \
      return make_error("Field '" #name "' must be an integer");                        \
    }                                                                                   \
    const int64_t v = val.get<int64_t>();                                               \
    if (v < static_cast<int64_t>(min_v) || v > static_cast<int64_t>(max_v)) {           \
      return make_error("Field '" #name "' out of range [" #min_v ", " #max_v "]");     \
    }                                                                                   \
    out.name = static_cast<int>(v);                                                     \
  } else
#define GSPLAT_FLOAT_FIELD(name, def, cli_flag, min_v, max_v, desc)                     \
  if (key == #name) {                                                                   \
    matched = true;                                                                     \
    if (val.is_boolean() || !val.is_number()) {                                         \
      return make_error("Field '" #name "' must be a number");                          \
    }                                                                                   \
    const double v = val.get<double>();                                                 \
    if (!std::isfinite(v) || v < static_cast<double>(min_v) ||                          \
        v > static_cast<double>(max_v)) {                                               \
      return make_error("Field '" #name "' out of range [" #min_v ", " #max_v "]");     \
    }                                                                                   \
    out.name = static_cast<float>(v);                                                   \
  } else
#define GSPLAT_BOOL_FIELD(name, def, cli_flag, desc)                                    \
  if (key == #name) {                                                                   \
    matched = true;                                                                     \
    if (!val.is_boolean()) {                                                            \
      return make_error("Field '" #name "' must be a boolean");                         \
    }                                                                                   \
    out.name = val.get<bool>();                                                         \
  } else
#include "model/train_config.def"
    {
      (void)matched;
      return make_error("Unknown TrainConfig field: '" + key + "'");
    }
    if (out_explicit_keys != nullptr) {
      explicit_keys.insert(key);
    }
  }

  if (auto st = validate_train_config(out); !st) {
    return std::unexpected(st.error());
  }
  if (out_explicit_keys != nullptr) {
    *out_explicit_keys = std::move(explicit_keys);
  }
  return out;
}

Result<TrainConfig> load_train_config_file(
    const std::filesystem::path& path,
    const TrainConfig& base,
    std::unordered_set<std::string>* out_explicit_keys) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    return make_error("Failed to open TrainConfig file: " + path_to_utf8(path));
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return train_config_from_json(oss.str(), base, out_explicit_keys);
}

Status save_train_config_file(const std::filesystem::path& path, const TrainConfig& cfg) {
  if (auto st = validate_train_config(cfg); !st) return st;
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    return make_error("Failed to write TrainConfig file: " + path_to_utf8(path));
  }
  const std::string dumped = train_config_to_json(cfg, 2);
  ofs.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
  ofs.put('\n');
  if (!ofs) {
    return make_error("I/O error writing TrainConfig file: " + path_to_utf8(path));
  }
  return {};
}

Status apply_train_config_cli_arg(TrainConfig& cfg,
                                  std::string_view key_or_flag,
                                  std::string_view raw_value) {
#define GSPLAT_INT_FIELD(name, def, cli_flag, min_v, max_v, desc)                        \
  if (key_or_flag == #name || key_or_flag == cli_flag) {                                 \
    int64_t v = 0;                                                                       \
    const auto* end = raw_value.data() + raw_value.size();                               \
    auto res = std::from_chars(raw_value.data(), end, v);                                \
    if (res.ec != std::errc{} || res.ptr != end) {                                       \
      return make_error("Invalid integer for '" + std::string(key_or_flag) + "'");       \
    }                                                                                    \
    if (v < static_cast<int64_t>(min_v) || v > static_cast<int64_t>(max_v)) {            \
      return make_error("Value out of range for '" + std::string(key_or_flag) + "'");    \
    }                                                                                    \
    cfg.name = static_cast<int>(v);                                                      \
    return {};                                                                           \
  }
#define GSPLAT_FLOAT_FIELD(name, def, cli_flag, min_v, max_v, desc)                      \
  if (key_or_flag == #name || key_or_flag == cli_flag) {                                 \
    double v = 0.0;                                                                      \
    const auto* end = raw_value.data() + raw_value.size();                               \
    auto res = std::from_chars(raw_value.data(), end, v);                                \
    if (res.ec != std::errc{} || res.ptr != end || !std::isfinite(v)) {                  \
      return make_error("Invalid number for '" + std::string(key_or_flag) + "'");        \
    }                                                                                    \
    if (v < static_cast<double>(min_v) || v > static_cast<double>(max_v)) {              \
      return make_error("Value out of range for '" + std::string(key_or_flag) + "'");    \
    }                                                                                    \
    cfg.name = static_cast<float>(v);                                                    \
    return {};                                                                           \
  }
#define GSPLAT_BOOL_FIELD(name, def, cli_flag, desc)                                     \
  if (key_or_flag == #name || key_or_flag == cli_flag) {                                 \
    bool b = false;                                                                      \
    if (auto st = parse_bool_str(raw_value, b); !st) return st;                          \
    cfg.name = b;                                                                        \
    return {};                                                                           \
  }
#include "model/train_config.def"

  return make_error("Unknown config option: '" + std::string(key_or_flag) + "'");
}

}  // namespace geosun::splat

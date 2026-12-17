/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/result.hpp"

#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>

namespace geosun::splat {

enum class ConfigFieldType : uint8_t {
  Int = 0,
  Float = 1,
  Bool = 2,
};

struct ConfigFieldSpec {
  std::string_view name;
  std::string_view cli_flag;
  std::string_view description;
  ConfigFieldType type;
  double min_value;
  double max_value;
};

struct TrainConfig {
#define GSPLAT_INT_FIELD(name, def, cli_flag, min_v, max_v, desc) int name = def;
#define GSPLAT_FLOAT_FIELD(name, def, cli_flag, min_v, max_v, desc) float name = def;
#define GSPLAT_BOOL_FIELD(name, def, cli_flag, desc) bool name = def;
#include "model/train_config.def"

  bool operator==(const TrainConfig&) const = default;
};

std::span<const ConfigFieldSpec> train_config_specs() noexcept;

Status validate_train_config(const TrainConfig& cfg);
std::string train_config_to_json(const TrainConfig& cfg, int indent = 2);
Result<TrainConfig> train_config_from_json(
    std::string_view json_text,
    const TrainConfig& base = TrainConfig{},
    std::unordered_set<std::string>* out_explicit_keys = nullptr);
Result<TrainConfig> load_train_config_file(
    const std::filesystem::path& path,
    const TrainConfig& base = TrainConfig{},
    std::unordered_set<std::string>* out_explicit_keys = nullptr);
Status save_train_config_file(const std::filesystem::path& path, const TrainConfig& cfg);
Status apply_train_config_cli_arg(TrainConfig& cfg,
                                  std::string_view key_or_flag,
                                  std::string_view raw_value);

}  // namespace geosun::splat

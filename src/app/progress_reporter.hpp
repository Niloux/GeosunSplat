/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace geosun::splat::app {

    class ProgressReporter {
    public:
        explicit ProgressReporter(std::filesystem::path path) : path_(std::move(path)) {}

        void emit(const nlohmann::json& payload) {
            if (path_.empty()) {
                return;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            emit_locked(payload);
        }

        void emit_throttled_progress(const int iter, const int total_iters) {
            if (path_.empty()) {
                return;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            const auto now = std::chrono::steady_clock::now();
            const bool force = (iter <= 1 || iter >= total_iters);
            if (!force && (now - last_progress_at_) < std::chrono::milliseconds(250)) {
                return;
            }
            last_progress_at_ = now;
            emit_locked({
                {"type", "progress"},
                {"stage", "training"},
                {"current_iteration", iter},
                {"total_iterations", total_iters},
            });
        }

        void emit_stage(const std::string_view stage) {
            if (path_.empty()) {
                return;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            emit_locked({
                {"type", "stage"},
                {"stage", stage},
            });
        }

        void emit_throttled_percent(const std::string_view stage, const double percent) {
            if (path_.empty()) {
                return;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            const auto now = std::chrono::steady_clock::now();
            const double clamped = std::isfinite(percent) ? std::clamp(percent, 0.0, 100.0) : 0.0;
            const int pct = static_cast<int>(std::lround(clamped));
            const bool force = (stage != last_percent_stage_) || pct <= 0 || pct >= 100;
            if (!force && (now - last_percent_at_) < std::chrono::milliseconds(250)) {
                return;
            }
            last_percent_stage_.assign(stage);
            last_percent_at_ = now;
            emit_locked({
                {"type", "progress"},
                {"stage", stage},
                {"percent", pct},
            });
        }

        void emit_completed(
            const std::filesystem::path& osgb_path,
            const std::filesystem::path& osgb_dir,
            const std::filesystem::path& ply_path) {
            if (path_.empty()) {
                return;
            }
            nlohmann::json outputs = nlohmann::json::object();
            if (!osgb_path.empty()) {
                outputs["osgb"] = core::path_to_utf8(osgb_path);
            }
            if (!osgb_dir.empty()) {
                outputs["osgb_dir"] = core::path_to_utf8(osgb_dir);
            }
            if (!ply_path.empty()) {
                outputs["ply"] = core::path_to_utf8(ply_path);
            }
            emit({
                {"type", "completed"},
                {"outputs", std::move(outputs)},
            });
        }

        void emit_cancelled(const std::string_view stage) {
            emit({
                {"type", "cancelled"},
                {"stage", stage},
            });
        }

        void emit_failed(const std::string_view stage, const std::string_view error) {
            emit({
                {"type", "failed"},
                {"stage", stage},
                {"error", error},
            });
        }

    private:
        void emit_locked(const nlohmann::json& payload) {
            if (!dir_created_) {
                std::error_code ec;
                if (const auto parent = path_.parent_path(); !parent.empty()) {
                    core::native_fs::create_directories(parent, ec);
                }
                dir_created_ = true;
            }
            std::ofstream out(path_, std::ios::app | std::ios::binary);
            if (!out) {
                return;
            }
            const std::string line =
                payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
            out.write(line.data(), static_cast<std::streamsize>(line.size()));
            out.flush();
        }

        std::filesystem::path path_;
        std::mutex mutex_;
        bool dir_created_ = false;
        std::chrono::steady_clock::time_point last_progress_at_{};
        std::chrono::steady_clock::time_point last_percent_at_{};
        std::string last_percent_stage_;
    };

} // namespace geosun::splat::app

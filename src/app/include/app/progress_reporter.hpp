/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/native_fs.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <utility>

namespace lfs::app {

    // JSONL stage reporter shared by the single-run headless path and the
    // partition driver. The SDK parses these lines, so both paths must emit the
    // same schema from the same implementation.
    class ProgressReporter {
    public:
        explicit ProgressReporter(std::filesystem::path path) : path_(std::move(path)) {}

        [[nodiscard]] bool enabled() const noexcept { return !path_.empty(); }

        void emit(const nlohmann::json& payload) {
            if (path_.empty()) {
                return;
            }
            std::lock_guard<std::mutex> lock(mutex_);
            if (!dir_created_) {
                std::error_code ec;
                if (const auto parent = path_.parent_path(); !parent.empty()) {
                    lfs::core::native_fs::create_directories(parent, ec);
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

        void emit_throttled_progress(const int iter, const int total_iters) {
            if (path_.empty()) {
                return;
            }
            const auto now = std::chrono::steady_clock::now();
            const bool force = (iter <= 1 || iter >= total_iters);
            if (!force && (now - last_progress_at_) < std::chrono::milliseconds(250)) {
                return;
            }
            last_progress_at_ = now;
            emit({
                {"type", "progress"},
                {"stage", "training"},
                {"current_iteration", iter},
                {"total_iterations", total_iters},
            });
        }

    private:
        std::filesystem::path path_;
        std::mutex mutex_;
        bool dir_created_ = false;
        std::chrono::steady_clock::time_point last_progress_at_{};
    };

} // namespace lfs::app
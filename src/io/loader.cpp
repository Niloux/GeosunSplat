/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/loader.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "loader_service.hpp"
#include <filesystem>
#include <memory>

namespace geosun::splat::io {

    namespace {
        // Implementation class that hides all internal details
        class LoaderImpl : public Loader {
        public:
            LoaderImpl() : service_(std::make_unique<LoaderService>()) {
                LOG_TRACE("LoaderImpl created");
            }

            [[nodiscard]] Result<LoadResult> load(
                const std::filesystem::path& path,
                const LoadOptions& options) override {

                LOG_DEBUG("Loading from path: {}", geosun::splat::core::path_to_utf8(path));
                // Just delegate to the service
                return service_->load(path, options);
            }

        private:
            std::unique_ptr<LoaderService> service_;
        };
    } // namespace

    // Factory method implementation
    std::unique_ptr<Loader> Loader::create() {
        LOG_DEBUG("Creating Loader instance");
        return std::make_unique<LoaderImpl>();
    }

} // namespace geosun::splat::io

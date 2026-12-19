/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/provenance.hpp"
#include "core/tensor.hpp"
#include "product_identity.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <string>

namespace {

    TEST(CoreSmokeTest, ProductIdentityUsesGeosunSplat) {
        EXPECT_STREQ(GSPLAT_PRODUCT_NAME, "Geosun Splat");
        EXPECT_STREQ(GSPLAT_PRODUCT_COMMAND, "geosunsplat");
        EXPECT_STREQ(GSPLAT_LOG_FILENAME, "geosunsplat.log");
    }

    TEST(CoreSmokeTest, ProvenanceJsonUsesGeosunSplatKey) {
        auto stamp = geosun::splat::core::make_provenance_stamp();
        stamp.iteration = 100;
        stamp.strategy = "mrnf";

        const std::string serialized = geosun::splat::core::provenance_to_json(stamp);
        EXPECT_EQ(serialized.find("lichtfeld"), std::string::npos);

        const auto parsed = nlohmann::json::parse(serialized);
        ASSERT_TRUE(parsed.is_object());
        EXPECT_EQ(parsed.at("geosunsplat_provenance").get<int>(), 1);
        EXPECT_EQ(parsed.at("iteration").get<int>(), 100);
        EXPECT_EQ(parsed.at("strategy").get<std::string>(), "mrnf");
    }

    TEST(CoreSmokeTest, TensorCpuAndCudaBasicRoundTrip) {
        auto cpu = geosun::splat::core::Tensor::ones({2, 3}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::Float32);
        EXPECT_EQ(cpu.numel(), 6u);
        EXPECT_FLOAT_EQ(cpu.sum_scalar(), 6.0f);

        auto cuda = cpu.to(geosun::splat::core::Device::CUDA);
        auto doubled = cuda * 2.0f;
        auto back = doubled.to(geosun::splat::core::Device::CPU);
        EXPECT_FLOAT_EQ(back.sum_scalar(), 12.0f);
    }

} // namespace

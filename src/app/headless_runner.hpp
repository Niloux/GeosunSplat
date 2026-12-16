/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/cli_parser.hpp"

namespace geosun::splat::app {

int run_headless_training(const ParsedCli& cli, int min_sm);
int run_headless_eval_only(const ParsedCli& cli, int min_sm);

}  // namespace geosun::splat::app

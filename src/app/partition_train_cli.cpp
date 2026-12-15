/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/partition_train_cli.hpp"

#include "app/cli_parser.hpp"
#include "app/partition_training.hpp"
#include "core/executable_path.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <print>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace lfs::app {

    namespace {

        namespace fs = std::filesystem;
        using lfs::core::param::TrainingParameters;

        struct PartitionCliOptions {
            PartitionRunSettings run;
            bool cleanup = false;
            bool prepare_only = false;
        };

        void print_usage() {
            std::print(
                "usage:\n"
                "  GeosunSplat partition-train <training options> [partition options]\n"
                "\n"
                "Splits a COLMAP dataset into parts, trains each part with this same\n"
                "executable and your training options, and merges the trained splats into\n"
                "one PLY. Camera models, masks, depth/normal sidecars and the user mask\n"
                "mode are kept unchanged; only the image list and seed points are subset.\n"
                "Each part runs max(50 * part_images, iterations * part_images /\n"
                "dataset_images): 600 images -> 30000, 300 images -> 15000. Parts below\n"
                "--partition-min-images are absorbed into their nearest neighbour.\n"
                "\n"
                "training options (any normal training flag):\n"
                "  -d, --data-path DIR     COLMAP dataset (sparse/0 + images/)\n"
                "  -o, --output-path DIR   destination for the merged model\n"
                "  --config FILE           training config used as the per-part base\n"
                "\n"
                "partition options:\n"
                "  --partition-parts N               fixed number of parts (0 = by max images)\n"
                "  --partition-max-images N          hard cap on a part's core images (default 600)\n"
                "  --partition-min-images N          absorb parts below N core images (default 300)\n"
                "  --partition-outside-near-fraction F  keep F of dense points near a part (default 0.5)\n"
                "  --partition-outside-far-fraction F   keep F of dense points far from a part (default 0.1)\n"
                "  --partition-budget-scale F        multiplier on each part's gaussian budget\n"
                "  --partition-method NAME           viewgraph (default), graph, voronoi\n"
                "  --partition-source NAME           auto, tracks, projection, proximity\n"
                "  --partition-copy-images           copy images instead of hard-linking\n"
                "  --partition-region-masks          bake per-part region masks\n"
                "  --partition-export-parts          keep disjoint per-part PLYs for viewing\n"
                "  --partition-prepare-only          split and prepare the parts, then stop\n"
                "  --partition-cleanup               delete the scratch directory on success\n"
                "  -h, --partition-help\n");
        }

        bool parse_int(const std::string& text, int& out) {
            try {
                std::size_t used = 0;
                out = std::stoi(text, &used);
                return used == text.size();
            } catch (...) {
                return false;
            }
        }

        bool parse_float(const std::string& text, float& out) {
            try {
                std::size_t used = 0;
                out = std::stof(text, &used);
                return used == text.size();
            } catch (...) {
                return false;
            }
        }

        bool split_arguments(const int argc, const char* const argv[],
                             PartitionCliOptions& opt, std::vector<std::string>& training,
                             std::string& error) {
            training.push_back(argv[0]);
            for (int i = 2; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "-h" || arg == "--partition-help") {
                    print_usage();
                    std::exit(0);
                }

                std::string name = arg;
                std::string inline_value;
                bool has_inline = false;
                if (arg.rfind("--partition-", 0) == 0) {
                    if (const auto eq = arg.find('='); eq != std::string::npos) {
                        name = arg.substr(0, eq);
                        inline_value = arg.substr(eq + 1);
                        has_inline = true;
                    }
                    const auto need = [&](std::string& out) {
                        if (has_inline) {
                            out = inline_value;
                            return true;
                        }
                        if (i + 1 >= argc) {
                            error = "missing value for " + name;
                            return false;
                        }
                        out = argv[++i];
                        return true;
                    };
                    if (name == "--partition-copy-images") {
                        opt.run.copy_images = true;
                        continue;
                    }
                    if (name == "--partition-region-masks") {
                        opt.run.region_masks = true;
                        continue;
                    }
                    if (name == "--partition-export-parts") {
                        opt.run.export_parts = true;
                        continue;
                    }
                    if (name == "--partition-cleanup") {
                        opt.cleanup = true;
                        continue;
                    }
                    if (name == "--partition-prepare-only") {
                        opt.prepare_only = true;
                        continue;
                    }
                    std::string value;
                    if (!need(value)) {
                        return false;
                    }
                    if (name == "--partition-parts") {
                        if (!parse_int(value, opt.run.parts)) { error = "invalid " + name; return false; }
                    } else if (name == "--partition-max-images") {
                        if (!parse_int(value, opt.run.max_images)) { error = "invalid " + name; return false; }
                    } else if (name == "--partition-min-images") {
                        if (!parse_int(value, opt.run.min_images)) { error = "invalid " + name; return false; }
                    } else if (name == "--partition-outside-near-fraction") {
                        if (!parse_float(value, opt.run.outside_near_fraction)) { error = "invalid " + name; return false; }
                    } else if (name == "--partition-outside-far-fraction" ||
                               name == "--partition-outside-seed-fraction") {
                        if (!parse_float(value, opt.run.outside_far_fraction)) { error = "invalid " + name; return false; }
                    } else if (name == "--partition-budget-scale") {
                        if (!parse_float(value, opt.run.budget_scale)) { error = "invalid " + name; return false; }
                    } else if (name == "--partition-method") {
                        opt.run.method = value;
                    } else if (name == "--partition-source") {
                        opt.run.source = value;
                    } else if (name == "--partition-ring-fraction") {
                        if (!parse_float(value, opt.run.ring_fraction)) { error = "invalid " + name; return false; }
                    } else if (name == "--partition-ring-min-points") {
                        if (!parse_int(value, opt.run.ring_min_points)) { error = "invalid " + name; return false; }
                    } else {
                        error = "unknown partition option " + name;
                        return false;
                    }
                    continue;
                }
                training.push_back(arg);
            }
            return true;
        }

        bool is_value_option(const std::string& name) {
            return name == "-d" || name == "--data-path" || name == "-o" || name == "--output-path" ||
                   name == "--output" || name == "--export" || name == "--output-name" ||
                   name == "--config" || name == "--max-cap" || name == "--centralize" ||
                   name == "--min-track-length" ||
                   // The part config already carries the image-share scaled
                   // iteration schedule; passing these again would overwrite it.
                   name == "-i" || name == "--iter" || name == "--steps-scaler" ||
                   name == "--sh-degree-interval" || name == "--morton-reorder-interval" ||
                   name == "--color-variance-warmup-iters" || name == "--eval-steps";
        }

        bool is_dropped_flag(const std::string& name) {
            return name == "--headless" || name == "--export-background" ||
                   name == "--no-export-background";
        }

        // Every user training option except the dataset/output/export/config
        // flags that the part loop replaces.
        std::vector<std::string> child_training_args(const std::vector<std::string>& training) {
            std::vector<std::string> out;
            out.reserve(training.size());
            out.push_back(training.front());
            for (std::size_t i = 1; i < training.size(); ++i) {
                const std::string& arg = training[i];
                if (is_dropped_flag(arg)) {
                    continue;
                }
                if (is_value_option(arg)) {
                    ++i;
                    continue;
                }
                if (arg.rfind("--", 0) == 0) {
                    if (const auto eq = arg.find('='); eq != std::string::npos) {
                        if (is_value_option(arg.substr(0, eq)) ||
                            is_dropped_flag(arg.substr(0, eq))) {
                            continue;
                        }
                    }
                }
                out.push_back(arg);
            }
            return out;
        }

        std::wstring quote_windows_arg(const std::wstring& arg) {
            if (arg.empty()) {
                return L"\"\"";
            }
            if (arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
                return arg;
            }
            std::wstring out;
            out.push_back(L'"');
            for (auto it = arg.begin();; ++it) {
                std::size_t backslashes = 0;
                while (it != arg.end() && *it == L'\\') {
                    ++it;
                    ++backslashes;
                }
                if (it == arg.end()) {
                    out.append(backslashes * 2, L'\\');
                    break;
                }
                if (*it == L'"') {
                    out.append(backslashes * 2 + 1, L'\\');
                    out.push_back(L'"');
                } else {
                    out.append(backslashes, L'\\');
                    out.push_back(*it);
                }
            }
            out.push_back(L'"');
            return out;
        }

        int run_child(const fs::path& executable, const std::vector<std::string>& args) {
#ifdef _WIN32
            std::wstring command_line;
            for (std::size_t i = 0; i < args.size(); ++i) {
                if (i != 0) {
                    command_line.push_back(L' ');
                }
                command_line += quote_windows_arg(lfs::core::utf8_to_path(args[i]).wstring());
            }
            STARTUPINFOW startup{};
            startup.cb = sizeof(startup);
            PROCESS_INFORMATION process{};
            std::wstring mutable_command = command_line;
            if (!CreateProcessW(executable.c_str(), mutable_command.data(), nullptr, nullptr, TRUE,
                                CREATE_UNICODE_ENVIRONMENT, nullptr, nullptr, &startup, &process)) {
                LOG_ERROR("Failed to start {}", lfs::core::path_to_utf8(executable));
                return -1;
            }
            WaitForSingleObject(process.hProcess, INFINITE);
            DWORD code = 1;
            GetExitCodeProcess(process.hProcess, &code);
            CloseHandle(process.hThread);
            CloseHandle(process.hProcess);
            return static_cast<int>(code);
#else
            std::vector<std::string> storage = args;
            std::vector<char*> argv;
            argv.reserve(storage.size() + 1);
            for (auto& arg : storage) {
                argv.push_back(arg.data());
            }
            argv.push_back(nullptr);
            const std::string program = lfs::core::path_to_utf8(executable);
            const pid_t pid = fork();
            if (pid < 0) {
                LOG_ERROR("Failed to fork for {}", program);
                return -1;
            }
            if (pid == 0) {
                execvp(program.c_str(), argv.data());
                _exit(127);
            }
            int status = 0;
            pid_t waited = -1;
            do {
                waited = waitpid(pid, &status, 0);
            } while (waited < 0 && errno == EINTR);
            if (waited < 0) {
                return 1;
            }
            if (WIFEXITED(status)) {
                return WEXITSTATUS(status);
            }
            if (WIFSIGNALED(status)) {
                return 128 + WTERMSIG(status);
            }
            return 1;
#endif
        }

        fs::path find_part_ply(const fs::path& directory) {
            fs::path best;
            std::filesystem::file_time_type best_time{};
            std::error_code ec;
            for (const auto& entry : fs::directory_iterator(directory, ec)) {
                if (!entry.is_regular_file()) {
                    continue;
                }
                if (entry.path().extension() != ".ply") {
                    continue;
                }
                const auto time = entry.last_write_time(ec);
                if (best.empty() || time > best_time) {
                    best = entry.path();
                    best_time = time;
                }
            }
            return best;
        }

    } // namespace

    int run_partition_training(const int argc, const char* const argv[]) {
        PartitionCliOptions cli;
        std::vector<std::string> training_args;
        std::string error;
        if (!split_arguments(argc, argv, cli, training_args, error)) {
            std::println(stderr, "Error: {}", error);
            std::println(stderr, "Run 'GeosunSplat partition-train --partition-help' for usage.");
            return 2;
        }
        if (training_args.size() <= 1) {
            print_usage();
            return 2;
        }

        // Parse the untouched training options exactly like a normal headless run.
        std::vector<std::string> parse_args = training_args;
        if (std::find(parse_args.begin(), parse_args.end(), "--headless") == parse_args.end()) {
            parse_args.push_back("--headless");
        }
        // The normal CLI requires an explicit output path; partition-train keeps
        // working with the dataset's default <data>/output directory.
        const auto last_value = [&](const std::string& short_name,
                                    const std::string& long_name) -> std::string {
            std::string value;
            for (std::size_t i = 1; i + 1 < parse_args.size(); ++i) {
                if (parse_args[i] == short_name || parse_args[i] == long_name) {
                    value = parse_args[i + 1];
                }
                const std::string prefix = long_name + "=";
                if (parse_args[i].rfind(prefix, 0) == 0) {
                    value = parse_args[i].substr(prefix.size());
                }
            }
            return value;
        };
        if (last_value("-o", "--output-path").empty() &&
            last_value("", "--output").empty()) {
            const std::string data = last_value("-d", "--data-path");
            if (!data.empty()) {
                const auto default_output =
                    lfs::core::param::default_dataset_output_path(lfs::core::utf8_to_path(data));
                parse_args.push_back("-o");
                parse_args.push_back(lfs::core::path_to_utf8(default_output));
            }
        }
        std::vector<const char*> parse_argv;
        parse_argv.reserve(parse_args.size());
        for (const auto& arg : parse_args) {
            parse_argv.push_back(arg.c_str());
        }
        auto parsed = parse_cli(static_cast<int>(parse_argv.size()), parse_argv.data(), false);
        if (!parsed) {
            std::println(stderr, "Error: {}", parsed.error());
            return 1;
        }
        if (parsed->mode != AppMode::HeadlessTrain || !parsed->params) {
            std::println(stderr, "Error: partition-train takes dataset training options");
            return 1;
        }
        const std::unique_ptr<TrainingParameters>& params = parsed->params;
        if (params->dataset.data_path.empty()) {
            std::println(stderr, "Error: partition-train requires -d/--data-path");
            return 1;
        }

        PartitionRun run;
        if (!run.prepare(*params, cli.run, error)) {
            std::println(stderr, "Error: {}", error);
            return 1;
        }
        if (cli.prepare_only) {
            std::println("[partition] parts prepared under {}",
                         lfs::core::path_to_utf8(run.workDir() / "parts"));
            return 0;
        }

        const fs::path executable = lfs::core::getExecutablePath();
        const std::vector<std::string> training = child_training_args(training_args);
        std::vector<std::string> part_plys(run.parts().size());

        for (std::size_t i = 0; i < run.parts().size(); ++i) {
            const PartitionPartInfo& part = run.parts()[i];
            std::error_code ec;
            lfs::core::native_fs::create_directories(part.output, ec);

            TrainingParameters part_params = *params;
            run.applyPartParameters(part_params, part);
            const fs::path config_path = part.output / "partition_config.json";
            if (const auto saved = lfs::core::param::save_training_parameters_to_json(
                    part_params, config_path);
                !saved) {
                std::println(stderr, "Error: cannot write {}: {}", lfs::core::path_to_utf8(config_path),
                             saved.error());
                return 1;
            }

            std::vector<std::string> child;
            child.reserve(training.size() + 12);
            child.push_back(training.front());
            for (std::size_t a = 1; a < training.size(); ++a) {
                child.push_back(training[a]);
            }
            child.push_back("--headless");
            child.push_back("-d");
            child.push_back(lfs::core::path_to_utf8(part.dataset));
            child.push_back("-o");
            child.push_back(lfs::core::path_to_utf8(part.output));
            child.push_back("--config");
            child.push_back(lfs::core::path_to_utf8(config_path));
            child.push_back("--export");
            child.push_back("ply");
            // Parts must stay in the dataset's frame, keep the full dense seed
            // cloud, and export geometry only for the merge.
            child.push_back("--centralize");
            child.push_back("off");
            child.push_back("--min-track-length");
            child.push_back("0");
            child.push_back("--no-export-background");

            std::println("\n[partition] training part {}/{}: {} (iterations={})", i + 1,
                         run.parts().size(), lfs::core::path_to_utf8(part.dataset),
                         part.iterations);
            std::fflush(stdout);
            if (const int code = run_child(executable, child); code != 0) {
                std::println(stderr, "Error: part {} training exited with code {}", part.index, code);
                return 1;
            }

            const fs::path ply = find_part_ply(part.output);
            if (ply.empty()) {
                std::println(stderr, "Error: part {} wrote no PLY under {}", part.index,
                             lfs::core::path_to_utf8(part.output));
                return 1;
            }
            part_plys[i] = lfs::core::path_to_utf8(ply);
        }

        for (std::size_t i = 0; i < run.parts().size(); ++i) {
            const PartitionPartInfo& part = run.parts()[i];
            if (!part_plys[i].empty()) {
                run.setPartPly(part.index, lfs::core::utf8_to_path(part_plys[i]));
            }
        }

        fs::path output_dir = params->dataset.output_path;
        if (output_dir.empty()) {
            output_dir = lfs::core::param::default_dataset_output_path(params->dataset.data_path);
        }
        const std::string stem = params->dataset.output_name.empty()
                                     ? "splat_" + std::to_string(params->optimization.iterations)
                                     : params->dataset.output_stem();
        const fs::path merged = output_dir / (stem + ".ply");
        const fs::path parts_out = output_dir / "parts";

        if (!run.merge(merged, parts_out, error, cli.run.export_parts, cli.run.export_parts)) {
            std::println(stderr, "Error: {}", error);
            return 1;
        }
        std::println("[partition] wrote {}", lfs::core::path_to_utf8(merged));
        if (cli.run.export_parts) {
            std::println("[partition] disjoint parts under {}", lfs::core::path_to_utf8(parts_out));
        }

        if (cli.cleanup) {
            std::error_code ec;
            lfs::core::native_fs::remove_all(run.workDir(), ec);
        } else {
            std::println("[partition] scratch kept at {}", lfs::core::path_to_utf8(run.workDir()));
        }
        return 0;
    }

} // namespace lfs::app

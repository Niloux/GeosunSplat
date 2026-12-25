/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/partition_train_cli.hpp"

#include "app/cli_parser.hpp"
#include "app/headless_run_coordinator.hpp"
#include "app/partition_training.hpp"
#include "app/progress_reporter.hpp"
#include "core/executable_path.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/runtime_paths.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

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
            bool keep_work = false;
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
                "  --export ply,sog        final formats after the merge (default ply; sog is\n"
                "                           converted once from the merged cloud)\n"
                "  --config FILE           training config used as the per-part base\n"
                "\n"
                "partition options:\n"
                "  --partition-parts N               fixed number of parts (0 = by max images)\n"
                "  --partition-max-images N          hard cap on a part's core images (default 600)\n"
                "  --partition-min-images N          absorb parts below N core images (default 300)\n"
                "  --partition-outside-near-fraction F  keep F of dense points near a part (default 0.5)\n"
                "  --partition-outside-far-fraction F   keep F of dense points far from a part (default 0.1)\n"
                "  --partition-visibility-min-coverage N\n"
                "                           cameras a dense point needs; 0 disables visibility ownership (default 3)\n"
                "  --partition-coverage-ring-fraction F\n"
                "                           cap on coverage-ring cameras per part, fraction of core (default 0.1)\n"
                "  --partition-sparse-gap-factor F\n"
                "                           seed dense points only where the nearest sparse point is\n"
                "                           F x the median sparse spacing away; 0 uses dense points\n"
                "                           everywhere (default 2.0)\n"
                "  --partition-budget-scale F        multiplier on each part's gaussian budget\n"
                "  --partition-method NAME           viewgraph (default), graph, voronoi\n"
                "  --partition-source NAME           auto, tracks, projection, proximity\n"
                "  --partition-copy-images           copy images instead of hard-linking\n"
                "  --partition-region-masks          bake per-part region masks\n"
                "  --partition-export-parts          keep disjoint per-part PLYs for viewing\n"
                "  --partition-mesh                  after merging, extract a mesh and bake its OSGB model\n"
                "  --partition-mesh-no-osgb          write only the mesh PLY, skip the texture bake\n"
                "  --partition-prepare-only          split and prepare the parts, then stop\n"
                "  --partition-keep-work             keep the temporary scratch directory (default: deleted)\n"
                "  --partition-cleanup               accepted for compatibility; cleanup is the default\n"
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
                             std::string& error, const bool subcommand_present) {
            training.push_back(argv[0]);
            for (int i = subcommand_present ? 2 : 1; i < argc; ++i) {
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
                    if (name == "--partition-mesh") {
                        opt.run.mesh_after_merge = true;
                        continue;
                    }
                    if (name == "--partition-mesh-no-osgb") {
                        opt.run.mesh_osgb = false;
                        continue;
                    }
                    if (name == "--partition-cleanup") {
                        // 旧开关；现在清理是默认行为，保留仅为兼容。
                        continue;
                    }
                    if (name == "--partition-keep-work" || name == "--partition-keep") {
                        opt.keep_work = true;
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
                    } else if (name == "--partition-visibility-min-coverage") {
                        if (!parse_int(value, opt.run.visibility_min_coverage)) { error = "invalid " + name; return false; }
                        opt.run.visibility_ownership = opt.run.visibility_min_coverage > 0;
                    } else if (name == "--partition-coverage-ring-fraction") {
                        if (!parse_float(value, opt.run.coverage_ring_fraction)) { error = "invalid " + name; return false; }
                    } else if (name == "--partition-sparse-gap-factor") {
                        if (!parse_float(value, opt.run.sparse_gap_factor)) { error = "invalid " + name; return false; }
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
                   // The partition driver owns progress and cancellation: parts
                   // get their own per-part progress file and never see the
                   // host event, otherwise the SDK would observe several
                   // interleaved stage sequences from one training run.
                   name == "--progress-file" || name == "--cancel-event" ||
                   // The part config already carries the image-share scaled
                   // iteration schedule; passing these again would overwrite it.
                   name == "-i" || name == "--iter" || name == "--steps-scaler" ||
                   name == "--sh-degree-interval" || name == "--morton-reorder-interval" ||
                   name == "--color-variance-warmup-iters" || name == "--eval-steps";
        }

        bool is_dropped_flag(const std::string& name) {
            // The variant flag is re-added per part only when the host asked for
            // it, so the user copy never reaches the child twice.
            return name == "--headless" || name == "--export-background" ||
                   name == "--no-export-background" || name == "--export-background-variants" ||
                   name == "--skip-export-on-cancel";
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

        struct ChildRun {
            int exit_code = 1;
            bool cancelled = false;
        };

        // Runs one part. The parent owns the host progress file and cancel event:
        // the part only writes its own progress JSONL, which is tailed here and
        // remapped onto the global iteration budget.
        ChildRun run_child(const fs::path& executable, const std::vector<std::string>& args,
                           HeadlessRunCoordinator* coordinator, const fs::path& part_progress,
                           ProgressReporter* reporter, const int iter_base, const int iter_total) {
            ChildRun result;
            std::ifstream tail;
            // The part creates its progress file after it starts, so the stream
            // is opened on the first pump that finds it instead of up front.
            const auto open_tail = [&] {
                if (tail.is_open() || part_progress.empty()) {
                    return;
                }
                tail.clear();
                tail.open(part_progress, std::ios::binary);
            };
            int part_iter = 0;
            const auto pump = [&] {
                open_tail();
                if (!tail.is_open()) {
                    return;
                }
                // Reaching the end of a file that is still being appended leaves
                // eof set, so the stream has to be cleared before every read.
                if (tail.eof()) {
                    tail.clear();
                }
                std::string line;
                while (std::getline(tail, line)) {
                    if (line.empty()) {
                        continue;
                    }
                    try {
                        const nlohmann::json event = nlohmann::json::parse(line);
                        if (event.value("type", std::string()) == "progress") {
                            part_iter = event.value("current_iteration", part_iter);
                        }
                    } catch (const std::exception&) {
                        // Tailing can catch a partially written trailing line.
                    }
                }
                if (part_iter > 0 && reporter) {
                    reporter->emit_throttled_progress(iter_base + part_iter, iter_total);
                }
            };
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
                result.exit_code = -1;
                return result;
            }
            for (;;) {
                const DWORD waited = WaitForSingleObject(process.hProcess, 200);
                if (waited == WAIT_OBJECT_0 || waited == WAIT_FAILED) {
                    break;
                }
                pump();
                if (coordinator && coordinator->interrupted()) {
                    result.cancelled = true;
                    TerminateProcess(process.hProcess, 130);
                    WaitForSingleObject(process.hProcess, 5000);
                    break;
                }
            }
            pump();
            DWORD code = 1;
            GetExitCodeProcess(process.hProcess, &code);
            CloseHandle(process.hThread);
            CloseHandle(process.hProcess);
            result.exit_code = static_cast<int>(code);
            return result;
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
                result.exit_code = -1;
                return result;
            }
            if (pid == 0) {
                execvp(program.c_str(), argv.data());
                _exit(127);
            }
            int status = 0;
            for (;;) {
                const pid_t waited = waitpid(pid, &status, WNOHANG);
                if (waited == pid) {
                    break;
                }
                if (waited < 0 && errno != EINTR) {
                    result.exit_code = 1;
                    return result;
                }
                pump();
                if (coordinator && coordinator->interrupted()) {
                    result.cancelled = true;
                    kill(pid, SIGTERM);
                    waitpid(pid, &status, 0);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
            pump();
            if (WIFEXITED(status)) {
                result.exit_code = WEXITSTATUS(status);
            } else if (WIFSIGNALED(status)) {
                result.exit_code = 128 + WTERMSIG(status);
            } else {
                result.exit_code = 1;
            }
            return result;
#endif
        }

        fs::path find_part_ply(const fs::path& directory, const bool background) {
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
                const std::string stem = entry.path().stem().string();
                const bool is_background =
                    stem.size() > 16 && stem.compare(stem.size() - 16, 16, "_with_background") == 0;
                if (is_background != background) {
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

    std::optional<int64_t> count_dataset_cameras(const std::filesystem::path& data_path) {
        std::error_code ec;
        const std::filesystem::path model_dirs[] = {
            data_path / "sparse" / "0", data_path / "sparse", data_path};
        for (const auto& dir : model_dirs) {
            const std::filesystem::path bin = dir / "images.bin";
            if (std::filesystem::is_regular_file(bin, ec)) {
                std::ifstream in(bin, std::ios::binary);
                if (in) {
                    unsigned long long count = 0;
                    in.read(reinterpret_cast<char*>(&count), sizeof count);
                    if (in.gcount() == static_cast<std::streamsize>(sizeof count))
                        return static_cast<int64_t>(count);
                }
                continue;
            }
            const std::filesystem::path txt = dir / "images.txt";
            if (std::filesystem::is_regular_file(txt, ec)) {
                std::ifstream in(txt, std::ios::binary);
                if (!in) continue;
                std::string line;
                int64_t rows = 0;
                while (std::getline(in, line)) {
                    if (line.empty() || line.front() == '#') continue;
                    ++rows;
                }
                // 文本模型里每张图像占两行：位姿一行，二维点一行。
                return rows / 2;
            }
        }
        return std::nullopt;
    }

    std::int64_t count_ply_vertices(const fs::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return 0;
        }
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("element vertex ", 0) == 0) {
                try {
                    return std::stoll(line.substr(15));
                } catch (const std::exception&) {
                    return 0;
                }
            }
            if (line.rfind("end_header", 0) == 0) {
                break;
            }
        }
        return 0;
    }

    int run_partition_training(const int argc, const char* const argv[],
                               const bool subcommand_present) {
        // 分块派生的训练子进程继承这个变量，从而只做单次训练，不会再次分块。
#ifdef _WIN32
        _putenv_s(lfs::app::kNoAutoPartitionEnv, "1");
#else
        setenv(lfs::app::kNoAutoPartitionEnv, "1", 1);
#endif
        PartitionCliOptions cli;
        std::vector<std::string> training_args;
        std::string error;
        if (!split_arguments(argc, argv, cli, training_args, error, subcommand_present)) {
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
        // 父进程自己也要写日志：分块/合并阶段的日志不能只留在控制台。
        if (!lfs::core::Logger::get().is_ready()) {
            lfs::core::configure_runtime_log_paths({}, params->dataset.output_path);
            lfs::core::Logger::get().init(lfs::core::LogLevel::Info);
        }
        // 宿主（SDK）在训练结束后自己调 gs_train mesh 出 OSGB；这里再跑一遍就是同
        // 一份模型两次建网格。分块只在纯本地调用时允许自带 mesh。
        const bool host_driven =
            !params->progress_file.empty() || !params->cancel_event_name.empty();
        if (cli.run.mesh_after_merge && host_driven) {
            std::println(stderr,
                         "Error: --partition-mesh conflicts with the host contract "
                         "(--progress-file/--cancel-event); the caller runs the mesh stage itself");
            return 2;
        }

        // The host contract (progress JSONL + cancel event) belongs to this
        // driver, never to the parts: parts are separate processes and would
        // otherwise emit their own stage sequences.
        ProgressReporter reporter(params->progress_file);
        HeadlessRunCoordinator coordinator(params->cancel_event_name);
        std::size_t stage_index = 0;
        std::string current_stage;
        std::chrono::steady_clock::time_point stage_started_at{};
        const auto begin_stage = [&](const std::string& name) {
            current_stage = name;
            stage_started_at = std::chrono::steady_clock::now();
            ++stage_index;
            reporter.emit({{"type", "stage_start"}, {"stage", name}, {"stage_index", stage_index}});
        };
        const auto end_stage = [&] {
            if (current_stage.empty()) {
                return;
            }
            const auto seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_started_at).count();
            reporter.emit({{"type", "stage_done"}, {"stage", current_stage},
                           {"stage_index", stage_index}, {"seconds", seconds}});
            current_stage.clear();
        };
        const auto fail_stage = [&](const std::string& message) {
            reporter.emit({{"type", "failed"},
                           {"stage", current_stage.empty() ? std::string("training") : current_stage},
                           {"error", message}});
            end_stage();
        };

        PartitionRun run;
        begin_stage("loading");
        if (!run.prepare(*params, cli.run, error)) {
            std::println(stderr, "Error: {}", error);
            fail_stage(error);
            return 1;
        }
        end_stage();
        // 失败时把临时工作目录一起收掉；只有 keep_work 才留作排查。
        const auto discard_scratch = [&] {
            if (cli.keep_work) return;
            run.releaseScratchLock();
            std::error_code rim;
            lfs::core::native_fs::remove_all(run.workDir(), rim);
        };
        if (cli.prepare_only) {
            std::println("[partition] parts prepared under {}",
                         lfs::core::path_to_utf8(run.workDir() / "parts"));
            return 0;
        }

        const fs::path executable = lfs::core::getExecutablePath();
        const std::vector<std::string> training = child_training_args(training_args);
        std::vector<std::string> part_plys(run.parts().size());
        // 宿主（SDK）要天空变体时，每块各写一份 _with_background，父进程按区域
        // 归属合并成唯一的一份，既满足交付契约又不会按块数叠加天空。
        const bool want_background = params->export_background_variants;
        std::vector<fs::path> part_background_plys(run.parts().size());

        int iter_total = 0;
        for (const PartitionPartInfo& part : run.parts()) {
            iter_total += part.iterations;
        }
        int iter_done = 0;
        begin_stage("training");

        for (std::size_t i = 0; i < run.parts().size(); ++i) {
            const PartitionPartInfo& part = run.parts()[i];
            std::error_code ec;
            lfs::core::native_fs::create_directories(part.output, ec);

            TrainingParameters part_params = *params;
            run.applyPartParameters(part_params, part);
            // Parts stay in the dataset's frame and keep the full dense seed
            // cloud; these travel in the part config because the headless child
            // only accepts the options the SDK contract needs.
            part_params.dataset.centralize_dataset = "off";
            part_params.dataset.min_track_length = 0;
            // The extra variant is requested on the child command line; the part
            // config never carries it, and a part's own PLY must stay skybox-free.
            part_params.export_background_variants = false;
            const fs::path config_path = part.output / "partition_config.json";
            if (const auto saved = lfs::core::param::save_training_parameters_to_json(
                    part_params, config_path);
                !saved) {
                std::println(stderr, "Error: cannot write {}: {}", lfs::core::path_to_utf8(config_path),
                             saved.error());
                discard_scratch();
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
            // The part dataset mirrors the full scene.dat, so the scene policy
            // would derive the full-scene schedule again; these two flags pin
            // the part's own values and also bypass the adaptive derivation.
            child.push_back("--iter");
            child.push_back(std::to_string(part.iterations));
            if (part.max_cap > 0) {
                child.push_back("--max-cap");
                child.push_back(std::to_string(part.max_cap));
            }
            if (want_background) {
                child.push_back("--export-background-variants");
            }
            // Each part reports into its own file; the parent tails it and maps
            // the local iteration onto the global budget.
            const fs::path part_progress_file = part.output / "progress.jsonl";
            child.push_back("--progress-file");
            child.push_back(lfs::core::path_to_utf8(part_progress_file));

            std::println("\n[partition] training part {}/{}: {} (iterations={})", i + 1,
                         run.parts().size(), lfs::core::path_to_utf8(part.dataset),
                         part.iterations);
            std::fflush(stdout);
            const ChildRun child_run = run_child(executable, child, &coordinator, part_progress_file,
                                                 &reporter, iter_done, iter_total);
            if (child_run.cancelled) {
                std::println(stderr, "[partition] cancelled during part {}", part.index);
                fail_stage("cancelled");
                discard_scratch();
                return 130;
            }
            if (child_run.exit_code != 0) {
                std::println(stderr, "Error: part {} training exited with code {}", part.index,
                             child_run.exit_code);
                fail_stage("part " + std::to_string(part.index) + " training failed");
                discard_scratch();
                return 1;
            }
            iter_done += part.iterations;
            reporter.emit({{"type", "progress"},
                           {"stage", "training"},
                           {"current_iteration", iter_done},
                           {"total_iterations", iter_total}});

            const fs::path ply = find_part_ply(part.output, false);
            if (ply.empty()) {
                std::println(stderr, "Error: part {} wrote no PLY under {}", part.index,
                             lfs::core::path_to_utf8(part.output));
                discard_scratch();
                return 1;
            }
            part_plys[i] = lfs::core::path_to_utf8(ply);
            if (want_background) {
                part_background_plys[i] = find_part_ply(part.output, true);
            }
        }

        for (std::size_t i = 0; i < run.parts().size(); ++i) {
            const PartitionPartInfo& part = run.parts()[i];
            if (!part_plys[i].empty()) {
                run.setPartPly(part.index, lfs::core::utf8_to_path(part_plys[i]));
            }
        }
        end_stage();
        begin_stage("merge");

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
            fail_stage(error);
            discard_scratch();
            return 1;
        }
        std::println("[partition] wrote {}", lfs::core::path_to_utf8(merged));
        if (cli.run.export_parts) {
            std::println("[partition] disjoint parts under {}", lfs::core::path_to_utf8(parts_out));
        }

        // The sky variant has to be merged here, while the per-part clouds still
        // exist: the scratch directory is dropped before the export stage.
        fs::path merged_background;
        if (want_background) {
            const auto missing = std::count_if(part_background_plys.begin(), part_background_plys.end(),
                                               [](const fs::path& path) { return path.empty(); });
            if (missing == static_cast<std::ptrdiff_t>(part_background_plys.size())) {
                std::println(stderr,
                             "[partition] 没有块写出天空变体（训练未收敛出天空），跳过 {}_with_background",
                             stem);
            } else {
                if (missing > 0) {
                    std::println(stderr, "[partition] {} 块缺少天空变体，只合并其余块",
                                 missing);
                }
                merged_background = output_dir / (stem + "_with_background.ply");
                if (!run.mergeVariant(part_background_plys, merged_background, error)) {
                    std::println(stderr, "Error: {}", error);
                    fail_stage(error);
                    discard_scratch();
                    return 1;
                }
                std::println("[partition] wrote {}", lfs::core::path_to_utf8(merged_background));
            }
        }
        end_stage();
        begin_stage("export");

        if (cli.keep_work) {
            std::println("[partition] scratch kept at {}", lfs::core::path_to_utf8(run.workDir()));
        } else {
            // 只留合并后的模型：分块数据集、每块模型与日志都不再需要。
            run.releaseScratchLock();
            std::error_code ec;
            lfs::core::native_fs::remove_all(run.workDir(), ec);
            if (ec) {
                std::println(stderr, "[partition] could not remove {}: {}",
                             lfs::core::path_to_utf8(run.workDir()), ec.message());
            } else {
                std::println("[partition] removed scratch {}", lfs::core::path_to_utf8(run.workDir()));
            }
        }

        if (cli.run.mesh_after_merge) {
            const fs::path mesh_ply = output_dir / "mesh.ply";
            const fs::path osgb_dir = cli.run.mesh_osgb ? output_dir / "osgb" : fs::path{};
            std::println("[partition] extracting mesh from {}", lfs::core::path_to_utf8(merged));
            std::string mesh_error;
            if (!extract_mesh_from_merged(*params, merged, mesh_ply, osgb_dir,
                                          lfs::core::SplatMeshSettings{}, mesh_error)) {
                std::println(stderr, "Error: mesh extraction failed: {}", mesh_error);
                fail_stage(mesh_error);
                return 1;
            }
            std::println("[partition] mesh written to {}", lfs::core::path_to_utf8(mesh_ply));
        }

        // 合并结果先写 PLY；--export sog 在合并后转换一次，块内训练不会各写一份 SOG。
        const auto& formats = params->export_formats;
        const auto wants = [&](const lfs::core::param::OutputFormat format) {
            return std::find(formats.begin(), formats.end(), format) != formats.end();
        };
        const bool want_ply =
            formats.empty() || wants(lfs::core::param::OutputFormat::PLY);
        fs::path sog_path;
        fs::path background_sog_path;
        if (wants(lfs::core::param::OutputFormat::SOG)) {
            const auto write_sog = [&](const fs::path& source, const fs::path& target) {
                std::println("[partition] exporting SOG from {}", lfs::core::path_to_utf8(source));
                std::string sog_error;
                if (!export_sog_from_merged(*params, source, target, sog_error)) {
                    std::println(stderr, "Error: SOG export failed: {}", sog_error);
                    fail_stage(sog_error);
                    return false;
                }
                std::println("[partition] wrote {}", lfs::core::path_to_utf8(target));
                if (!want_ply) {
                    std::error_code ec;
                    fs::remove(source, ec);
                }
                return true;
            };
            sog_path = output_dir / (stem + ".sog");
            if (!write_sog(merged, sog_path)) {
                return 1;
            }
            if (!merged_background.empty()) {
                background_sog_path = output_dir / (stem + "_with_background.sog");
                if (!write_sog(merged_background, background_sog_path)) {
                    return 1;
                }
            }
        } else if (!want_ply) {
            std::println(stderr,
                         "[partition] 分块合并目前只支持 PLY / SOG 输出；保留 PLY 作为最终模型");
        }
        end_stage();

        // One completed event for the host: counts describe the merged model,
        // never a single part.
        const std::int64_t gaussians = count_ply_vertices(merged);
        nlohmann::json files = nlohmann::json::array();
        if (want_ply) {
            files.push_back({{"format", "ply"},
                             {"with_background", false},
                             {"path", lfs::core::path_to_utf8(merged)},
                             {"gaussians", gaussians}});
        }
        if (!sog_path.empty()) {
            files.push_back({{"format", "sog"},
                             {"with_background", false},
                             {"path", lfs::core::path_to_utf8(sog_path)},
                             {"gaussians", gaussians}});
        }
        if (!merged_background.empty()) {
            const std::int64_t background_gaussians = count_ply_vertices(merged_background);
            if (want_ply) {
                files.push_back({{"format", "ply"},
                                 {"with_background", true},
                                 {"path", lfs::core::path_to_utf8(merged_background)},
                                 {"gaussians", background_gaussians}});
            }
            if (!background_sog_path.empty()) {
                files.push_back({{"format", "sog"},
                                 {"with_background", true},
                                 {"path", lfs::core::path_to_utf8(background_sog_path)},
                                 {"gaussians", background_gaussians}});
            }
        }
        reporter.emit({{"type", "completed"},
                       {"completed_iterations", params->optimization.iterations},
                       {"has_background", !merged_background.empty()},
                       {"files", std::move(files)}});
        return 0;
    }

} // namespace lfs::app

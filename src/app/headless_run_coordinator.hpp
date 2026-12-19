/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <atomic>
#include <chrono>
#include <csignal>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace geosun::splat::app {

    class HeadlessRunCoordinator {
    public:
        explicit HeadlessRunCoordinator(std::string_view cancel_event_name = {}) {
            pending_signal_ = 0;
#ifdef _WIN32
            if (!cancel_event_name.empty()) {
                const int wide_len = MultiByteToWideChar(
                    CP_UTF8, 0, cancel_event_name.data(), static_cast<int>(cancel_event_name.size()), nullptr, 0);
                if (wide_len <= 0) {
                    throw std::runtime_error("Invalid UTF-8 cancel event name");
                }
                std::wstring wide_name(static_cast<size_t>(wide_len), L'\0');
                MultiByteToWideChar(CP_UTF8, 0, cancel_event_name.data(), static_cast<int>(cancel_event_name.size()),
                                    wide_name.data(), wide_len);
                cancel_event_ = CreateEventW(nullptr, TRUE, FALSE, wide_name.c_str());
                if (!cancel_event_) {
                    throw std::runtime_error("Failed to create or open Win32 cancel event");
                }
            }
#else
            static_cast<void>(cancel_event_name);
#endif
            previous_sigint_ = std::signal(SIGINT, &HeadlessRunCoordinator::signal_handler);
            previous_sigterm_ = std::signal(SIGTERM, &HeadlessRunCoordinator::signal_handler);
#ifdef SIGBREAK
            previous_sigbreak_ = std::signal(SIGBREAK, &HeadlessRunCoordinator::signal_handler);
#endif
            if (previous_sigint_ == SIG_ERR || previous_sigterm_ == SIG_ERR
#ifdef SIGBREAK
                || previous_sigbreak_ == SIG_ERR
#endif
            ) {
                if (previous_sigint_ != SIG_ERR) {
                    std::signal(SIGINT, previous_sigint_);
                }
                if (previous_sigterm_ != SIG_ERR) {
                    std::signal(SIGTERM, previous_sigterm_);
                }
#ifdef SIGBREAK
                if (previous_sigbreak_ != SIG_ERR) {
                    std::signal(SIGBREAK, previous_sigbreak_);
                }
#endif
#ifdef _WIN32
                if (cancel_event_) {
                    CloseHandle(cancel_event_);
                    cancel_event_ = nullptr;
                }
#endif
                throw std::runtime_error("Failed to install headless signal handlers");
            }
            monitor_ = std::jthread([this](const std::stop_token token) { monitor_signals(token); });
        }

        // Re-install after a later import (pycolmap/glog) steals SIGTERM/SIGINT.
        // Does not replace the previous handlers captured at construction.
        static void install_signal_handlers() {
            std::signal(SIGINT, &HeadlessRunCoordinator::signal_handler);
            std::signal(SIGTERM, &HeadlessRunCoordinator::signal_handler);
#ifdef SIGBREAK
            std::signal(SIGBREAK, &HeadlessRunCoordinator::signal_handler);
#endif
        }

        [[nodiscard]] static void (*signal_handler_for_test())(int) {
            return &signal_handler;
        }

        ~HeadlessRunCoordinator() {
            monitor_.request_stop();
            if (monitor_.joinable()) {
                monitor_.join();
            }
#ifdef _WIN32
            if (cancel_event_) {
                CloseHandle(cancel_event_);
                cancel_event_ = nullptr;
            }
#endif
            if (previous_sigint_ != SIG_ERR) {
                std::signal(SIGINT, previous_sigint_);
            }
            if (previous_sigterm_ != SIG_ERR) {
                std::signal(SIGTERM, previous_sigterm_);
            }
#ifdef SIGBREAK
            if (previous_sigbreak_ != SIG_ERR) {
                std::signal(SIGBREAK, previous_sigbreak_);
            }
#endif
        }

        HeadlessRunCoordinator(const HeadlessRunCoordinator&) = delete;
        HeadlessRunCoordinator& operator=(const HeadlessRunCoordinator&) = delete;

        [[nodiscard]] std::stop_token stop_token() const noexcept {
            return stop_source_.get_token();
        }

        [[nodiscard]] int received_signal() const noexcept {
            return received_signal_.load(std::memory_order_acquire);
        }

        [[nodiscard]] bool cancelled_by_event() const noexcept {
            return cancelled_by_event_.load(std::memory_order_acquire);
        }

        [[nodiscard]] bool interrupted() const noexcept {
            return received_signal() != 0 || cancelled_by_event();
        }

        [[nodiscard]] int interrupted_exit_code() const noexcept {
            const int signal = received_signal();
            if (signal != 0) {
                return 128 + signal;
            }
            return cancelled_by_event() ? 130 : 0;
        }

    private:
        using SignalHandler = void (*)(int);

        static void signal_handler(const int signal) noexcept {
            if (signal == SIGINT || signal == SIGTERM
#ifdef SIGBREAK
                || signal == SIGBREAK
#endif
            ) {
                pending_signal_ = signal;
            }
        }

        void monitor_signals(const std::stop_token token) {
            while (!token.stop_requested()) {
                const int signal = pending_signal_;
                if (signal != 0) {
                    received_signal_.store(signal, std::memory_order_release);
                    stop_source_.request_stop();
                    return;
                }
#ifdef _WIN32
                if (cancel_event_ && WaitForSingleObject(cancel_event_, 0) == WAIT_OBJECT_0) {
                    cancelled_by_event_.store(true, std::memory_order_release);
                    stop_source_.request_stop();
                    return;
                }
#endif
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }

        inline static volatile std::sig_atomic_t pending_signal_ = 0;

        SignalHandler previous_sigint_ = SIG_DFL;
        SignalHandler previous_sigterm_ = SIG_DFL;
#ifdef SIGBREAK
        SignalHandler previous_sigbreak_ = SIG_DFL;
#endif
#ifdef _WIN32
        HANDLE cancel_event_ = nullptr;
#endif
        std::stop_source stop_source_;
        std::atomic<int> received_signal_{0};
        std::atomic<bool> cancelled_by_event_{false};
        std::jthread monitor_;
    };

} // namespace geosun::splat::app

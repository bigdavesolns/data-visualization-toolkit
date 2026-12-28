#include "ConsoleProgress.h"

#include <cmath>
#include <iostream>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {

    constexpr double showDelay = 1.0; // seconds, as in the views
    constexpr std::chrono::milliseconds redrawInterval{ 50 };
    constexpr int barWidth = 30;
    constexpr std::size_t maximumLabel = 36; // keeps the line under 80 columns: a wrapped line could not be cleared

    constexpr const char* clearLine = "\r\x1b[2K";
    constexpr const char* resetColor = "\x1b[0m";
    constexpr const char* filledColor = "\x1b[48;2;70;170;255m"; // the blue of ProgressWindow's bar

    // Whether std::cout is a terminal that understands ANSI sequences. On Windows they have to be switched on.
    bool prepareTerminal() {
#ifdef _WIN32
        const HANDLE output = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode = 0;
        return output != INVALID_HANDLE_VALUE && GetConsoleMode(output, &mode) != 0 &&
            SetConsoleMode(output, mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
#else
        return isatty(STDOUT_FILENO) != 0;
#endif
    }

} // namespace

ConsoleProgress::ConsoleProgress(std::string text)
    : label(std::move(text)), canDraw(prepareTerminal()), start(std::chrono::steady_clock::now()), lastDraw(start) {
    if (label.size() > maximumLabel)
        label = label.substr(0, maximumLabel - 3) + "...";
}
ConsoleProgress::~ConsoleProgress() {
    clear();
}

Progress ConsoleProgress::progress() {
    return Progress([this](double fraction) { update(fraction); });
}

void ConsoleProgress::update(double fraction) {
    if (!canDraw)
        return;
    const auto now = std::chrono::steady_clock::now();
    if (shown ? now - lastDraw < redrawInterval
        : !progressIsDue(std::chrono::duration<double>(now - start).count(), fraction, showDelay))
        return;
    shown = true;
    lastDraw = now;
    draw(fraction);
}

void ConsoleProgress::draw(double fraction) const {
    const int filled = static_cast<int>(std::lround(fraction * barWidth));
    std::cout << clearLine << label << "  " << static_cast<int>(fraction * 100.0) << "% [" << filledColor
        << std::string(static_cast<std::size_t>(filled), ' ') << resetColor
        << std::string(static_cast<std::size_t>(barWidth - filled), ' ') << "]" << std::flush;
}

void ConsoleProgress::clear() {
    if (shown)
        std::cout << clearLine << std::flush;
    shown = false;
}

void ConsoleProgress::finish(const std::string& message) {
    clear();
    std::cout << message << "\n" << std::flush;
}
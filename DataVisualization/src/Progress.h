#pragma once

// Progress.h : how a long computation says how far along it is, and how it is told to stop. The computing modules
// (Classification.h, Regression.h, the CSV reader) only know this file; who shows the progress is up to the caller:
//
//                      Progress  (this file: what the computation reports to)
//                                  |
//                  +---------------+---------------+
//                  |                               |
//      ViewBase::runWithProgress(...)        ConsoleProgress  (ConsoleProgress.h)
//      an indicator over a view, drawn       a bar on the console, for work done before there
//      by ProgressWindow; Escape aborts      is any view: loading the CSV file
//
// The two displays share the rule for when to appear (progressIsDue) and nothing else. An operation uses one or the
// other, so it never shows in both places.
//
// A computation takes a 'const Progress& progress = {}' and calls progress.report(fraction) as it goes, 0 to 1. A
// default-made Progress ignores reports, so callers that do not care pass nothing. To give a step of a larger job its
// share of the bar, hand it a part: loadStep(progress.part(0.0, 0.2)); fitStep(progress.part(0.2, 1.0)).
//
// Reports may come from any thread. The fraction shown never goes back, so estimates may be rough: a computation that
// can stop early (an iterative fit) reports against its upper bound and simply finishes ahead of the bar.
//
// Aborting. Once the user has asked for it, the next report() throws OperationAborted, which unwinds the computation
// like any other exception; a computation needs no code of its own for it. It does mean that how quickly it stops
// depends on how often it reports, and that it must not leave half-made results in anything that outlives it.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

// Thrown out of a computation by Progress::report() after an abort was requested, and on to whoever started it.
class OperationAborted : public std::exception {
public:
    const char* what() const noexcept override {
        return "operation aborted";
    }
};

// Shared by the computing side and the showing side.
class ProgressState {
public:
    void raise(double fraction) noexcept { // keeps the highest value reported
        double seen = value.load();
        while (fraction > seen && !value.compare_exchange_weak(seen, fraction)) {
        }
    }
    double getFraction() const noexcept {
        return value.load();
    }
    void dismiss() noexcept {
        dismissed = true;
    }
    bool isDismissed() const noexcept {
        return dismissed;
    }
    void requestAbort() noexcept {
        abortRequested = true;
    }
    bool isAbortRequested() const noexcept {
        return abortRequested;
    }

private:
    std::atomic<double> value{ 0.0 };
    std::atomic<bool> dismissed{ false };
    std::atomic<bool> abortRequested{ false };
};

class Progress {
public:
    Progress() = default; // ignores every report
    explicit Progress(ProgressState& target) : state(&target), sink([&target](double f) { target.raise(f); }) {}
    // Reports go to 'receiver', on the reporting thread; cannot be aborted.
    explicit Progress(std::function<void(double)> receiver) : sink(std::move(receiver)) {}

    // Throws OperationAborted when the operation is to stop.
    void report(double fraction) const {
        if (state != nullptr && state->isAbortRequested())
            throw OperationAborted();
        if (sink)
            sink(std::clamp(fraction, 0.0, 1.0));
    }
    // The stretch [from, to] of this progress, as a progress of its own that runs 0 to 1.
    Progress part(double from, double to) const {
        if (!sink)
            return *this;
        return Progress(state, [whole = sink, from, to](double f) { whole(from + (to - from) * f); });
    }
    // 'count' equal parts that run at the same time (one per thread, say): this progress is their average.
    std::vector<Progress> split(std::size_t count) const {
        std::vector<Progress> parts(count, *this);
        if (!sink || count == 0)
            return parts;
        const auto done = std::make_shared<std::vector<std::atomic<double>>>(count);
        for (std::size_t i = 0; i < count; ++i)
            parts[i] = Progress(state, [whole = sink, done, i](double f) {
            (*done)[i] = f;
            double sum = 0.0;
            for (const auto& value : *done)
                sum += value.load();
            whole(sum / static_cast<double>(done->size()));
                });
        return parts;
    }
    // Can still be aborted, but does not move the bar: for a step too small, or too hard to foresee, to have a share.
    Progress quiet() const {
        return Progress(state, nullptr);
    }
    // Takes the indicator down for the rest of this operation (which carries on).
    void dismiss() const {
        if (state != nullptr)
            state->dismiss();
    }

private:
    Progress(ProgressState* target, std::function<void(double)> report) : state(target), sink(std::move(report)) {}
    ProgressState* state{ nullptr };
    std::function<void(double)> sink;
};

// Whether an operation deserves an indicator: it has run for 'delay' seconds, or its pace so far says that it will.
// The forecast waits for a fifth of the delay, so a slow first step does not make a quick operation flash one.
inline bool progressIsDue(double elapsed, double fraction, double delay) noexcept {
    if (elapsed >= delay)
        return true;
    return elapsed >= 0.2 * delay && fraction > 0.0 && elapsed / fraction > delay;
}
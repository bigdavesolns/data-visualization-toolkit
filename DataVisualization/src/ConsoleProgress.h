#pragma once

#include <chrono>
#include <iosfwd>
#include <string>

#include "Progress.h"

// A progress bar on one line of the console, in colour (ANSI escape sequences):
//
//     Loading data.csv  42% [##########              ]
//
// The counterpart of ProgressWindow for work done while there is no view to show it in: loading the CSV file. It
// shares only the reporting side with the views' indicator (see Progress.h). Work that runs inside a view uses
// ViewBase::runWithProgress instead, never both.
//
//     ConsoleProgress loading("Loading data.csv");
//     load(loading.progress());              // reports redraw the bar, on the same thread
//     loading.finish("Loading successful");  // replaces the bar on its line
//
// Like the views' indicator, the bar appears only when the work takes, or is going to take, longer than a second. When
// the output is not a terminal (redirected to a file, say) or cannot do colour, only the finish() message is written.
class ConsoleProgress {
public:
    explicit ConsoleProgress(std::string label);
    ~ConsoleProgress(); // clears the bar if finish() was not called: the work failed
    ConsoleProgress(const ConsoleProgress&) = delete;
    ConsoleProgress& operator=(const ConsoleProgress&) = delete;

    Progress progress(); // hand this to the work; valid while this object lives
    void finish(const std::string& message);

private:
    void update(double fraction);
    void draw(double fraction) const;
    void clear();

    std::string label;
    bool canDraw;
    bool shown{ false };
    std::chrono::steady_clock::time_point start, lastDraw;
};
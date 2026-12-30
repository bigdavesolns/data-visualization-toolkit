#pragma once

#include <chrono>
#include <cstddef>
#include <deque>
#include <functional>
#include <iosfwd>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "FloatingWindow.h"

// The program's journal: a list of messages, each with a title saying which operation produced it. It only stores
// them; JournalView shows them (list on the left, message on the right), and any other viewer could.
//
//      a view, a session  ->  ViewBase::report(title, write)  ->  Journal  ->  JournalView   (or another listener)
//                                                                         ->  the console   (setEcho, for -v)
//
// Text has the same formatting as the floating windows: a message is a list of TextWindow::Line, so every span can
// have a colour and every line an alignment. Two ways to make one:
//
//     journal.add("Colour map", {TextWindow::Line("Jet ").add("reversed", red)});      // from lines
//
//     JournalText text;                                                                 // or as a stream, for tables
//     text << ink::heading << std::setw(8) << "class" << ink::plain << "\n" << ...;
//     journal.add("Class statistics", text.takeLines());
//
// Use it from the thread that runs the windows only.

// How an entry is announced and shown.
struct JournalOptions {
    bool reveal{ true }; // open the journal if it is closed: for what a key was pressed to report
    bool wrap{ false };  // break long lines at the edge of the pane: for prose; tables stay in columns without it
};

class Journal {
public:
    struct Entry {
        std::string title;
        std::chrono::system_clock::time_point time;
        std::vector<TextWindow::Line> lines;
        JournalOptions options;

        std::string text() const; // plain, every line ended by '\n'
    };
    using Listener = std::function<void(const Entry& entry)>;

    const Entry& add(std::string title, std::vector<TextWindow::Line> lines, JournalOptions options = {});
    const std::deque<Entry>& getEntries() const noexcept { // oldest first; entries stay where they are in memory
        return entries;
    }
    // Called after each new entry. One listener; an empty function removes it.
    void setListener(Listener value) {
        listener = std::move(value);
    }
    // Copies the plain text of every new entry to 'stream' (non-owning; nullptr, the default: nowhere).
    void setEcho(std::ostream* stream) noexcept {
        echo = stream;
    }

private:
    std::deque<Entry> entries;
    Listener listener;
    std::ostream* echo{ nullptr };
};

// Switches the colour of the text written after it to a JournalText; written to any other stream (the console) it
// does nothing, so the same report function serves both.
struct Ink {
    std::optional<cv::Scalar> color; // BGR; unset: the viewer's text colour
};
std::ostream& operator<<(std::ostream& out, const Ink& value);

namespace ink {
    inline const Ink plain{};
    inline const Ink heading{ cv::Scalar(255, 200, 130) }; // light blue: table heads
    inline const Ink good{ cv::Scalar(120, 225, 120) };    // green: the best, the verdict
    inline const Ink note{ cv::Scalar(90, 190, 255) };     // amber: remarks and warnings
    inline const Ink dim{ cv::Scalar(140, 140, 140) };     // grey: not available
} // namespace ink

// An output stream that collects lines of coloured text.
class JournalText : public std::ostream {
public:
    JournalText();
    ~JournalText() override;
    std::vector<TextWindow::Line> takeLines(); // what was written so far; starts afresh

private:
    friend std::ostream& operator<<(std::ostream& out, const Ink& value);
    class Buffer;
    std::unique_ptr<Buffer> buffer;
};
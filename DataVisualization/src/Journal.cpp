#include "Journal.h"

#include <streambuf>
#include <utility>

std::string Journal::Entry::text() const {
    std::string result;
    for (const TextWindow::Line& line : lines)
        result += line.text() + "\n";
    return result;
}

const Journal::Entry& Journal::add(std::string title, std::vector<TextWindow::Line> lines, JournalOptions options) {
    entries.push_back({ std::move(title), std::chrono::system_clock::now(), std::move(lines), options });
    const Entry& entry = entries.back();
    if (echo != nullptr)
        *echo << entry.text() << std::flush;
    if (listener)
        listener(entry);
    return entry;
}

class JournalText::Buffer : public std::streambuf {
public:
    void setColor(std::optional<cv::Scalar> value) {
        finishSpan();
        color = value;
    }
    std::vector<TextWindow::Line> take() {
        finishSpan();
        if (!line.spans.empty()) // a last line without '\n'
            finishLine();
        return std::exchange(lines, {});
    }

protected:
    int_type overflow(int_type value) override {
        if (!traits_type::eq_int_type(value, traits_type::eof()))
            put(traits_type::to_char_type(value));
        return traits_type::not_eof(value);
    }
    std::streamsize xsputn(const char* text, std::streamsize count) override {
        for (std::streamsize i = 0; i < count; ++i)
            put(text[i]);
        return count;
    }

private:
    void put(char character) {
        if (character != '\n') {
            span += character;
            return;
        }
        finishSpan();
        finishLine();
    }
    void finishSpan() {
        if (!span.empty())
            line.add(std::exchange(span, {}), color);
    }
    void finishLine() {
        lines.push_back(std::exchange(line, {}));
    }

    std::vector<TextWindow::Line> lines;
    TextWindow::Line line;
    std::string span;
    std::optional<cv::Scalar> color;
};

JournalText::JournalText() : std::ostream(nullptr), buffer(std::make_unique<Buffer>()) {
    rdbuf(buffer.get());
}
JournalText::~JournalText() = default;

std::vector<TextWindow::Line> JournalText::takeLines() {
    return buffer->take();
}

std::ostream& operator<<(std::ostream& out, const Ink& value) {
    if (auto* text = dynamic_cast<JournalText*>(&out))
        text->buffer->setColor(value.color);
    return out;
}
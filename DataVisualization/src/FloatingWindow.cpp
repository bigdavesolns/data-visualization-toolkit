#include "FloatingWindow.h"

#include <algorithm>

// =====================================================================================================================
// FloatingWindow
// =====================================================================================================================

FloatingWindow::FloatingWindow(Dock where) : placement(Placement::docked(where)) {}

void FloatingWindow::setPlacement(const Placement& value) {
    if (value == placement)
        return;
    placement = value;
    changed();
}
void FloatingWindow::setVisible(bool value) {
    if (value == visible)
        return;
    visible = value;
    changed();
}
void FloatingWindow::setUserHidden(bool value) {
    if (value == userHidden)
        return;
    userHidden = value;
    changed();
}
void FloatingWindow::setBackground(cv::Scalar bgr, double opacity) {
    opacity = std::clamp(opacity, 0.0, 1.0);
    if (bgr == backgroundColor && opacity == backgroundOpacity)
        return;
    backgroundColor = bgr;
    backgroundOpacity = opacity;
    changed();
}
void FloatingWindow::setBorder(std::optional<cv::Scalar> bgr) {
    if (bgr == borderColor)
        return;
    borderColor = bgr;
    changed();
}
void FloatingWindow::changed() const {
    if (onChanged)
        onChanged();
}

bool FloatingWindow::isLeftDocked() const noexcept {
    const Dock d = placement.dock;
    return d == Dock::TopLeft || d == Dock::Left || d == Dock::BottomLeft;
}
bool FloatingWindow::isRightDocked() const noexcept {
    const Dock d = placement.dock;
    return d == Dock::TopRight || d == Dock::Right || d == Dock::BottomRight;
}
bool FloatingWindow::isTopDocked() const noexcept {
    const Dock d = placement.dock;
    return d == Dock::TopLeft || d == Dock::Top || d == Dock::TopRight;
}
bool FloatingWindow::isBottomDocked() const noexcept {
    const Dock d = placement.dock;
    return d == Dock::BottomLeft || d == Dock::Bottom || d == Dock::BottomRight;
}

void FloatingWindow::draw(cv::Mat& image, const cv::Rect& box) const {
    drawBackground(image, box);
    drawContent(image, box);
    if (borderColor) {
        const cv::Rect clipped = box & cv::Rect(0, 0, image.cols, image.rows);
        if (!clipped.empty())
            cv::rectangle(image, clipped, colorFor(image, *borderColor), 1);
    }
}
void FloatingWindow::drawBackground(cv::Mat& image, const cv::Rect& box) const {
    shadeBox(image, box, backgroundColor, backgroundOpacity);
}
bool FloatingWindow::onClick(const cv::Point&) {
    return false;
}

int FloatingWindow::textWidth(const std::string& text) {
    if (text.empty())
        return 0;
    int baseline = 0;
    return cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, textScale, 1, &baseline).width;
}

// Views may show other kinds of image than 8-bit BGR (ImageView shows its data as it is: one channel, 16-bit or
// float), where the same numbers would come out a different brightness.
cv::Scalar FloatingWindow::colorFor(const cv::Mat& image, const cv::Scalar& bgr) {
    cv::Scalar color = bgr;
    if (image.channels() == 1)
        color = cv::Scalar::all(.114 * bgr[0] + .587 * bgr[1] + .299 * bgr[2]);
    switch (image.depth()) {
    case CV_16U:
        return color * 257.0;
    case CV_32F:
    case CV_64F:
        return color * (1.0 / 255.0);
    default:
        return color;
    }
}

void FloatingWindow::shadeBox(cv::Mat& image, const cv::Rect& box, const cv::Scalar& bgr, double opacity) {
    const cv::Rect clipped = box & cv::Rect(0, 0, image.cols, image.rows);
    if (clipped.empty() || opacity <= 0.0)
        return;
    cv::Mat region = image(clipped);
    const cv::Mat backing(region.size(), region.type(), colorFor(image, bgr));
    cv::addWeighted(backing, opacity, region, 1.0 - opacity, 0, region);
}

void FloatingWindow::putText(cv::Mat& image, const std::string& text, const cv::Point& origin, const cv::Scalar& bgr) {
    cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, textScale, colorFor(image, bgr), 1, cv::LINE_AA);
}

// =====================================================================================================================
// TextWindow
// =====================================================================================================================

// Mid grey: well above the backing, so disabled lines stay readable and clickable, but clearly "off" next to the
// coloured ones.
const cv::Scalar TextWindow::disabledColor(115, 115, 115);

std::string TextWindow::Line::text() const {
    std::string result;
    for (const Span& span : spans)
        result += span.text;
    return result;
}

TextWindow::TextWindow(Dock dock, std::string text) : FloatingWindow(dock) {
    setText(text);
}

// --- Content ---------------------------------------------------------------------------------------------------------

void TextWindow::setText(const std::string& text) {
    std::vector<Line> parsed;
    if (!text.empty()) {
        std::size_t start = 0;
        for (;;) {
            const std::size_t end = text.find('\n', start);
            parsed.emplace_back(text.substr(start, end == std::string::npos ? std::string::npos : end - start));
            if (end == std::string::npos)
                break;
            start = end + 1;
        }
        if (text.back() == '\n')
            parsed.pop_back(); // a trailing newline ends the last line; it does not start an empty one
    }
    setLines(std::move(parsed));
}

std::string TextWindow::getText() const {
    std::string result;
    for (std::size_t i = 0; i < lines.size(); ++i)
        result += (i ? "\n" : "") + lines[i].text();
    return result;
}

void TextWindow::setLines(std::vector<Line> value) {
    // Cheap check that spares a redraw when the same content is set again (views re-send their captions often).
    const bool same =
        value.size() == lines.size() &&
        std::equal(value.begin(), value.end(), lines.begin(), [](const Line& a, const Line& b) {
        if (a.horizontal != b.horizontal || a.vertical != b.vertical || a.enabled != b.enabled ||
            a.swatch.has_value() != b.swatch.has_value() || a.spans.size() != b.spans.size())
            return false;
        if (a.swatch && (a.swatch->color != b.swatch->color || a.swatch->thickness != b.swatch->thickness))
            return false;
        for (std::size_t i = 0; i < a.spans.size(); ++i)
            if (a.spans[i].text != b.spans[i].text || a.spans[i].color != b.spans[i].color)
                return false;
        return true;
            });
    if (same)
        return;
    lines = std::move(value);
    changed();
}
void TextWindow::addLine(Line line) {
    lines.push_back(std::move(line));
    changed();
}
void TextWindow::clear() {
    if (lines.empty())
        return;
    lines.clear();
    changed();
}
bool TextWindow::hasContent() const {
    return !lines.empty();
}

// --- Look ------------------------------------------------------------------------------------------------------------

void TextWindow::setTextColor(cv::Scalar bgr) {
    if (bgr == textColor)
        return;
    textColor = bgr;
    changed();
}
void TextWindow::setAlignment(HAlign value) {
    if (value == alignment)
        return;
    alignment = value;
    changed();
}
void TextWindow::setMinimumSize(cv::Size size) {
    size = { std::max(0, size.width), std::max(0, size.height) };
    if (size == minimumSize)
        return;
    minimumSize = size;
    changed();
}
void TextWindow::setMaximumWidth(int width) {
    width = std::max(0, width);
    if (width == maximumWidthLimit)
        return;
    maximumWidthLimit = width;
    changed();
}
void TextWindow::addColorDecorator(ColorDecorator decorator) {
    if (!decorator)
        return;
    decorators.push_back(std::move(decorator));
    changed();
}
void TextWindow::clearColorDecorators() {
    if (decorators.empty())
        return;
    decorators.clear();
    changed();
}

// --- Enabling lines --------------------------------------------------------------------------------------------------

void TextWindow::setLineEnabled(std::size_t index, bool enabled) {
    if (index >= lines.size() || lines[index].enabled == enabled)
        return;
    lines[index].enabled = enabled;
    changed();
}
void TextWindow::setToggleHandler(ToggleHandler handler) {
    toggleHandler = std::move(handler);
}

bool TextWindow::onClick(const cv::Point& point) {
    if (!toggleHandler)
        return false;
    const auto index = lineAt(point);
    if (!index)
        return true; // inside the window but between lines: still not a click on the view underneath
    lines[*index].enabled = !lines[*index].enabled;
    changed();
    toggleHandler(*index, lines[*index].enabled);
    return true;
}

std::optional<std::size_t> TextWindow::lineAt(const cv::Point& point) const {
    if (lastBoxSize.width <= 0)
        return std::nullopt;
    for (const Row& row : layout(lastBoxSize.width).rows) {
        const int top = row.baseline - lineHeight + padding / 2;
        if (point.y >= top && point.y < top + lineHeight)
            return row.line;
    }
    return std::nullopt;
}

// --- Wrapping --------------------------------------------------------------------------------------------------------

std::vector<std::pair<std::size_t, std::size_t>> TextWindow::wrapRanges(const std::string& line, int maximumWidth) {
    using Range = std::pair<std::size_t, std::size_t>;
    const auto trimEnd = [&line](std::size_t begin, std::size_t end) {
        while (end > begin && line[end - 1] == ' ')
            --end;
        return end;
        };
    const auto width = [&line](std::size_t begin, std::size_t end) {
        return textWidth(line.substr(begin, end - begin));
        };
    std::vector<Range> result;
    if (trimEnd(0, line.size()) == 0)
        return result;
    if (width(0, line.size()) <= maximumWidth) {
        result.push_back({ 0, trimEnd(0, line.size()) });
        return result;
    }

    // Pieces that may start a new row: "Sinusoidal + ", "3x Gaussian + ", ..., each keeping its trailing separator.
    std::vector<Range> pieces;
    for (std::size_t start = 0; start < line.size();) {
        const std::size_t separator = line.find(" + ", start);
        const std::size_t end = separator == std::string::npos ? line.size() : separator + 3;
        if (width(start, trimEnd(start, end)) <= maximumWidth) {
            pieces.push_back({ start, end });
        }
        else {
            // A piece (or a line without separators) that is too wide by itself: break it at its spaces.
            for (std::size_t wordStart = start; wordStart < end;) {
                const std::size_t space = line.find(' ', wordStart);
                const std::size_t wordEnd = space == std::string::npos || space >= end ? end : space + 1;
                pieces.push_back({ wordStart, wordEnd });
                wordStart = wordEnd;
            }
        }
        start = end;
    }

    // Greedy fill: add pieces to the current row until the next one would not fit.
    constexpr std::size_t none = std::string::npos;
    std::size_t rowBegin = none, rowEnd = 0;
    const auto finishRow = [&] {
        const std::size_t end = trimEnd(rowBegin, rowEnd);
        if (end > rowBegin)
            result.push_back({ rowBegin, end });
        rowBegin = none;
        };
    for (const auto& [begin, end] : pieces) {
        if (rowBegin != none && width(rowBegin, trimEnd(rowBegin, end)) > maximumWidth)
            finishRow();
        if (rowBegin == none)
            rowBegin = begin;
        rowEnd = end;
    }
    if (rowBegin != none)
        finishRow();
    return result;
}

std::vector<std::string> TextWindow::wrapLine(const std::string& line, int maximumWidth) {
    std::vector<std::string> result;
    for (const auto& [begin, end] : wrapRanges(line, maximumWidth))
        result.push_back(line.substr(begin, end - begin));
    if (result.empty())
        result.emplace_back();
    return result;
}

// --- Layout and drawing ----------------------------------------------------------------------------------------------

TextWindow::HAlign TextWindow::effectiveAlignment(const Line& line) const noexcept {
    const HAlign wanted = line.horizontal.value_or(alignment);
    if (wanted != HAlign::Automatic)
        return wanted;
    if (isRightDocked())
        return HAlign::Right;
    if (isLeftDocked())
        return HAlign::Left;
    return HAlign::Center; // top, centre and bottom docks
}

// Rows of every line, wrapped to the space available, then placed: vertical groups (top / middle / bottom) share out
// any height beyond what the rows need, and each row is aligned in its line's text area (after the swatch, if any).
TextWindow::Layout TextWindow::layout(int maximumWidth) const {
    if (maximumWidthLimit > 0)
        maximumWidth = std::min(maximumWidth, maximumWidthLimit);
    maximumWidth = std::max(maximumWidth, 2 * padding + 1);
    const int inner = maximumWidth - 2 * padding;
    constexpr int swatchSpace = swatchLength + swatchGap;

    struct Pending {
        std::size_t line, begin, end;
        int width;
        bool first;
        VAlign vertical;
    };
    std::vector<Pending> pending;
    int contentWidth = 0;
    VAlign vertical = VAlign::Top;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const Line& line = lines[i];
        // Top < Middle < Bottom: a line may move down the window, never back up (it keeps the last valid one).
        if (line.vertical && *line.vertical >= vertical)
            vertical = *line.vertical;
        const std::string text = line.text();
        const int indent = line.swatch ? swatchSpace : 0;
        auto ranges = wrapRanges(text, std::max(1, inner - indent));
        if (ranges.empty())
            ranges.push_back({ 0, 0 }); // an empty line still takes a row
        for (std::size_t k = 0; k < ranges.size(); ++k) {
            const auto [begin, end] = ranges[k];
            const int width = textWidth(text.substr(begin, end - begin));
            contentWidth = std::max(contentWidth, indent + width);
            pending.push_back({ i, begin, end, width, k == 0, vertical });
        }
    }

    Layout result;
    const int width = std::max(std::min(contentWidth, inner) + 2 * padding, std::min(minimumSize.width, maximumWidth));
    const int natural = lineHeight * static_cast<int>(pending.size()) + padding;
    const int height = std::max(natural, minimumSize.height);
    const int extra = height - natural;
    result.size = { width, height };
    for (std::size_t r = 0; r < pending.size(); ++r) {
        const Pending& p = pending[r];
        const Line& line = lines[p.line];
        const int shift = p.vertical == VAlign::Top ? 0 : p.vertical == VAlign::Middle ? extra / 2 : extra;
        const int left = padding + (line.swatch ? swatchSpace : 0);
        const int areaWidth = width - padding - left;
        int x = left;
        switch (effectiveAlignment(line)) {
        case HAlign::Center:
            x = left + (areaWidth - p.width) / 2;
            break;
        case HAlign::Right:
            x = left + areaWidth - p.width;
            break;
        default:
            break;
        }
        result.rows.push_back(
            { p.line, p.begin, p.end, std::max(left, x), lineHeight * static_cast<int>(r + 1) + shift, p.first });
    }
    return result;
}

cv::Size TextWindow::measure(int maximumWidth) const {
    return layout(maximumWidth).size;
}

// Each character's colour: its span's (or the text colour), then every decorator in turn.
std::vector<cv::Scalar> TextWindow::glyphColors(std::size_t index, const std::string& text) const {
    std::vector<cv::Scalar> colors;
    colors.reserve(text.size());
    for (const Span& span : lines[index].spans)
        colors.insert(colors.end(), span.text.size(), span.color.value_or(textColor));
    if (!decorators.empty())
        for (std::size_t column = 0; column < text.size(); ++column)
            for (const ColorDecorator& decorator : decorators)
                colors[column] = decorator(Glyph{ index, column, text[column], colors[column] });
    return colors;
}

namespace {
    // One row of text whose characters have different colours. The row is drawn once, as a coverage mask, so the glyphs
    // sit exactly where a single putText() would put them (drawing character by character would not: each call snaps to
    // whole pixels and getTextSize() pads every piece); then each character's columns of that mask are filled with its
    // colour. Hershey glyphs keep to their own advance, so a column belongs to one character.
    void drawMulticolorRow(cv::Mat& image, const std::string& text, const std::vector<cv::Scalar>& colors,
        const cv::Point& origin) {
        const cv::Rect strip =
            cv::Rect(0, origin.y - FloatingWindow::lineHeight + 2, image.cols, FloatingWindow::lineHeight + 4) &
            cv::Rect(0, 0, image.cols, image.rows);
        if (strip.empty())
            return;
        cv::Mat mask(strip.size(), CV_8UC1, cv::Scalar(0));
        cv::putText(mask, text, origin - strip.tl(), cv::FONT_HERSHEY_SIMPLEX, FloatingWindow::textScale, cv::Scalar(255),
            1, cv::LINE_AA);
        cv::Mat region = image(strip), pixels;
        region.convertTo(pixels, CV_32F);
        const int channels = region.channels();
        std::size_t begin = 0;
        while (begin < text.size()) {
            std::size_t end = begin + 1;
            while (end < text.size() && colors[end] == colors[begin])
                ++end;
            // Columns of characters [begin, end): from the end of the text before them to the end of theirs.
            const int left = origin.x - strip.x + (begin == 0 ? -4 : FloatingWindow::textWidth(text.substr(0, begin)) - 1);
            const int right =
                end == text.size() ? strip.width : origin.x - strip.x + FloatingWindow::textWidth(text.substr(0, end)) - 1;
            const cv::Rect columns =
                cv::Rect(left, 0, right - left, strip.height) & cv::Rect(0, 0, strip.width, strip.height);
            if (!columns.empty()) {
                const cv::Scalar color = FloatingWindow::colorFor(region, colors[begin]);
                for (int y = 0; y < columns.height; ++y) {
                    const uchar* coverage = mask.ptr<uchar>(columns.y + y) + columns.x;
                    float* pixel = pixels.ptr<float>(columns.y + y) + columns.x * channels;
                    for (int x = 0; x < columns.width; ++x, pixel += channels) {
                        const float alpha = coverage[x] / 255.0f;
                        if (alpha <= 0.0f)
                            continue;
                        for (int c = 0; c < channels; ++c)
                            pixel[c] = pixel[c] * (1.0f - alpha) + static_cast<float>(color[c]) * alpha;
                    }
                }
            }
            begin = end;
        }
        pixels.convertTo(region, region.type());
    }
} // namespace

// Text is drawn into the box's own sub-image, so nothing can spill outside it.
void TextWindow::drawContent(cv::Mat& image, const cv::Rect& box) const {
    lastBoxSize = box.size();
    const cv::Rect clipped = box & cv::Rect(0, 0, image.cols, image.rows);
    if (clipped.empty())
        return;
    cv::Mat inside = image(clipped);
    const cv::Point origin = box.tl() - clipped.tl(); // box (0, 0) in 'inside'
    const Layout placed = layout(box.width);

    std::size_t cachedLine = static_cast<std::size_t>(-1);
    std::string text;
    std::vector<cv::Scalar> colors;
    for (const Row& row : placed.rows) {
        const Line& line = lines[row.line];
        if (row.line != cachedLine) {
            cachedLine = row.line;
            text = line.text();
            colors = line.enabled ? glyphColors(row.line, text) : std::vector<cv::Scalar>(text.size(), disabledColor);
        }
        if (row.first && line.swatch) {
            const int midY = origin.y + row.baseline - 5;
            cv::line(inside, { origin.x + padding, midY }, { origin.x + padding + swatchLength, midY },
                colorFor(inside, line.enabled ? line.swatch->color : disabledColor),
                line.enabled ? line.swatch->thickness : 1, cv::LINE_AA);
        }
        if (row.begin >= row.end)
            continue;
        const std::string part = text.substr(row.begin, row.end - row.begin);
        const cv::Point at(origin.x + row.x, origin.y + row.baseline);
        const bool uniform = std::all_of(colors.begin() + static_cast<std::ptrdiff_t>(row.begin),
            colors.begin() + static_cast<std::ptrdiff_t>(row.end),
            [&](const cv::Scalar& color) { return color == colors[row.begin]; });
        if (uniform)
            putText(inside, part, at, colors[row.begin]);
        else
            drawMulticolorRow(inside, part,
                std::vector<cv::Scalar>(colors.begin() + static_cast<std::ptrdiff_t>(row.begin),
                    colors.begin() + static_cast<std::ptrdiff_t>(row.end)),
                at);
    }
}

// =====================================================================================================================
// Legend
// =====================================================================================================================

Legend::Legend(Dock dock) : TextWindow(dock) {
    setAlignment(HAlign::Left); // labels line up after their swatches, wherever the legend is docked
}

void Legend::setEntries(const std::vector<Entry>& entries) {
    std::vector<Line> list;
    list.reserve(entries.size());
    for (const Entry& entry : entries)
        list.push_back(Line(entry.label).withSwatch(entry.color, entry.thickness).setEnabled(entry.enabled));
    setLines(std::move(list));
}
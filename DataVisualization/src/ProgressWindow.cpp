#include "ProgressWindow.h"

#include <algorithm>
#include <utility>
#include <vector>

ProgressWindow::ProgressWindow(Dock dock) : TextWindow(dock) {
    setUserHideable(false);
    setAlignment(HAlign::Center);
    setMaximumWidth(460);
    setBackground(cv::Scalar(40, 40, 40), .92); // nearly solid: it sits over the middle of the picture
    setBorder(cv::Scalar(120, 120, 120));
    setBarSize(barSize);
    refreshText();
}

void ProgressWindow::setLabel(const std::string& text) {
    label = text;
    refreshText();
}
void ProgressWindow::setFraction(double value) {
    value = std::clamp(value, 0.0, 1.0);
    if (value == fraction)
        return;
    fraction = value;
    refreshText();
    changed();
}
void ProgressWindow::setAborted(bool value) {
    if (value == aborted)
        return;
    aborted = value;
    refreshText();
    changed();
}
void ProgressWindow::setShowPercentage(bool show) {
    showPercentage = show;
    refreshText();
}
void ProgressWindow::setBarSize(cv::Size size) {
    barSize = { std::max(8, size.width), std::max(6, size.height) };
    setMinimumSize({ barSize.width + 2 * padding, 0 }); // so the text is centred over the bar
    changed();
}
void ProgressWindow::setBarColor(cv::Scalar bgr) {
    barColor = bgr;
    changed();
}
void ProgressWindow::setBarOutlineColor(cv::Scalar bgr) {
    outlineColor = bgr;
    changed();
}
void ProgressWindow::setAbortedColor(cv::Scalar bgr) {
    abortedColor = bgr;
    refreshText();
    changed();
}

// The percentage is rounded down, so 100% never shows before the operation is done.
void ProgressWindow::refreshText() {
    std::string text = label;
    if (showPercentage)
        text += (text.empty() ? "" : "  ") + std::to_string(static_cast<int>(fraction * 100.0 + 1e-9)) + "%";
    if (!aborted) {
        setText(text);
        return;
    }
    // One line of the window per line of text, the last one with the verdict behind it.
    std::vector<Line> lines;
    std::size_t start = 0;
    for (std::size_t end; (end = text.find('\n', start)) != std::string::npos; start = end + 1)
        lines.emplace_back(text.substr(start, end - start));
    lines.push_back(Line(text.substr(start) + ": ").add("ABORTED", abortedColor));
    setLines(std::move(lines));
}

bool ProgressWindow::hasContent() const {
    return true; // the bar, even without text
}
cv::Size ProgressWindow::measure(int maximumWidth) const {
    const cv::Size text = TextWindow::measure(maximumWidth);
    return { text.width, text.height + barSize.height + padding };
}
void ProgressWindow::drawContent(cv::Mat& image, const cv::Rect& box) const {
    TextWindow::drawContent(image, { box.x, box.y, box.width, std::max(1, box.height - barSize.height - padding) });
    const int width = std::min(barSize.width, box.width - 2 * padding);
    if (width < 5)
        return;
    const cv::Rect outline(box.x + (box.width - width) / 2, box.br().y - padding - barSize.height, width,
        barSize.height);
    cv::rectangle(image, outline, colorFor(image, outlineColor), 1);
    const cv::Rect inside(outline.x + 2, outline.y + 2, outline.width - 4, outline.height - 4);
    const int filled = cvRound(inside.width * fraction);
    if (filled > 0)
        cv::rectangle(image, cv::Rect(inside.x, inside.y, filled, inside.height),
            colorFor(image, aborted ? abortedColor : barColor), cv::FILLED);
}
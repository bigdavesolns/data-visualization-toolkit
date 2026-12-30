#include "ImageView.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "helpers.h"

namespace {
    void clear(std::stack<cv::Rect>& values) {
        while (!values.empty())
            values.pop();
    }

    template <typename T> std::string formatComponents(const cv::Mat& image, const cv::Point& point) {
        std::ostringstream output;
        output << std::setprecision(10);
        const T* const pixel = image.ptr<T>(point.y) + point.x * image.channels();
        if (image.channels() > 1)
            output << '[';
        for (int channel = 0; channel < image.channels(); ++channel) {
            if (channel != 0)
                output << ", ";
            if constexpr (sizeof(T) == 1)
                output << static_cast<int>(pixel[channel]); // print 8-bit values as numbers, not characters
            else
                output << static_cast<double>(pixel[channel]);
        }
        if (image.channels() > 1)
            output << ']';
        return output.str();
    }

    std::string formatRawValue(const cv::Mat& image, const cv::Point& point) {
        if (point.x < 0 || point.y < 0 || point.x >= image.cols || point.y >= image.rows)
            return "<outside raw-data bounds>";
        switch (image.depth()) {
        case CV_8U:
            return formatComponents<uchar>(image, point);
        case CV_8S:
            return formatComponents<schar>(image, point);
        case CV_16U:
            return formatComponents<ushort>(image, point);
        case CV_16S:
            return formatComponents<short>(image, point);
        case CV_32S:
            return formatComponents<int>(image, point);
        case CV_32F:
            return formatComponents<float>(image, point);
        case CV_64F:
            return formatComponents<double>(image, point);
        case CV_16F:
            return formatComponents<cv::float16_t>(image, point);
        default:
            return "<unsupported depth>";
        }
    }
} // namespace

ImageView::ImageView(const std::string& windowHandle) : ViewBase(windowHandle) {
    setMouseInputProcessing(true);
    setSpectrumColorMap(colormapIndex);
    classLegend = addFloatingWindow(std::make_shared<Legend>(FloatingWindow::Dock::TopLeft));
    classLegend->setToggleHandler([this](std::size_t index, bool enabled) { setClassVisible(index, enabled); });
}

// =====================================================================================================================
// Image
// =====================================================================================================================

void ImageView::setImage(const cv::Mat& image) {
    if (image.size() != orig.size())
        clearClassMap(); // a map for another size of image cannot be drawn over this one
    orig = image.clone();
    setViewInColorAsOriginal();
    resetBuffers();
    viewportChanged();
}

bool ImageView::canOpen() const {
    return !orig.empty();
}
void ImageView::onOpened() {
    fitPlotToViewport();
}
void ImageView::onPaneResized(cv::Size size) {
    setMaximumWindowSize(size);
}

void ImageView::associateRawData(const cv::Mat* rawData) {
    pdata = rawData != nullptr && !rawData->empty() ? rawData : nullptr;
}
void ImageView::clearRawDataAssociation() noexcept {
    pdata = nullptr;
}
bool ImageView::hasAssociatedRawData() const noexcept {
    return pdata != nullptr && !pdata->empty();
}
const cv::Mat* ImageView::getAssociatedRawData() const noexcept {
    return hasAssociatedRawData() ? pdata : nullptr;
}

// =====================================================================================================================
// View options
// =====================================================================================================================

void ImageView::viewportChanged() {
    ++viewportVersion;
    invalidateView();
}
void ImageView::viewOptionsChanged() {
    ++viewOptionVersion;
    if (!orig.empty())
        fitPlotToViewport(); // the spectrum strip may have come or gone
    invalidateView();
}

void ImageView::setShowValueSpectrum(bool show) {
    if (_showSpectrum == show)
        return;
    _showSpectrum = show;
    viewOptionsChanged();
}

void ImageView::setSpectrumColorMap(int colormap, bool reverse) {
    colormapIndex = std::clamp(colormap, 0, builtinColormapCount() - 1);
    colormapReversed = reverse;
    setSpectrumColorMap(colormapTable(colormapIndex, reverse));
}

void ImageView::setSpectrumColorMap(const cv::Mat& colormap) {
    if (colormap.type() != CV_8UC3 || colormap.total() != 256)
        return;
    // Stored as one column of 256 entries (cv::applyColorMap's user-table form), whatever shape it came in.
    cv::Mat normalized = colormap.reshape(3, 256).clone();
    if (!customColormap.empty() && cv::norm(normalized, customColormap, cv::NORM_INF) == 0.0)
        return;
    customColormap = normalized;
    viewOptionsChanged();
}

cv::Mat ImageView::getSpectrumColorMap() const {
    return customColormap.clone();
}

void ImageView::setViewInColor(bool viewAsColor) {
    if (_viewAsColor == viewAsColor)
        return;
    _viewAsColor = viewAsColor;
    viewOptionsChanged();
}

void ImageView::setViewInColorAsOriginal() {
    setViewInColor(!orig.empty() && orig.channels() >= 3);
}

void ImageView::setKeepAspect(bool keep) {
    if (_aspectLocked == keep)
        return;
    _aspectLocked = keep;
    if (!orig.empty())
        fitPlotToViewport();
}

void ImageView::setMaximumWindowSize(cv::Size size) {
    if (size.width <= 0 || size.height <= 0)
        return;
    maxplotsize = size;
    fitPlotToViewport();
}

bool ImageView::hasSpectrumStrip() const noexcept {
    return _showSpectrum && _viewAsColor && orig.channels() == 1;
}
int ImageView::spectrumWidth(int plotWidth) noexcept {
    return std::max(5, plotWidth / 40);
}

// The picture gets the whole pane, less the room for the spectrum strip beside it.
void ImageView::fitPlotToViewport() {
    cv::Size room = maxplotsize;
    if (hasSpectrumStrip())
        room.width = std::max(1, room.width - spectrumWidth(room.width));
    cv::Size size = room;
    if (_aspectLocked && !viewport.empty()) {
        const double scale = std::min(static_cast<double>(room.width) / viewport.width,
            static_cast<double>(room.height) / viewport.height);
        size = { std::max(1, cvRound(viewport.width * scale)), std::max(1, cvRound(viewport.height * scale)) };
    }
    resizeWindow(size);
}

// =====================================================================================================================
// Zoom and selections
// =====================================================================================================================

cv::Rect ImageView::getCurrentRightSelectRect() const {
    return rightSelectionHistory.empty() ? cv::Rect{} : rightSelectionHistory.top();
}
cv::Mat ImageView::getViewImage() const {
    return viewCache.empty() ? buildBaseView() : viewCache.clone();
}
cv::Mat ImageView::getViewportImage() const {
    return orig.empty() || viewport.empty() ? cv::Mat{} : orig(viewport).clone();
}

void ImageView::resetBuffers() {
    viewport = { 0, 0, orig.cols, orig.rows };
    clear(leftSelectionHistory);
    clear(leftSelectionRedo);
    clear(rightSelectionHistory);
    clear(rightSelectionRedo);
    leftClicks.clear();
    rightClicks.clear();
    fitPlotToViewport();
}

bool ImageView::undoLeft() {
    if (leftSelectionHistory.empty())
        return false;
    leftSelectionRedo.push(viewport);
    viewport = leftSelectionHistory.top();
    leftSelectionHistory.pop();
    fitPlotToViewport();
    viewportChanged();
    return true;
}
bool ImageView::redoLeft() {
    if (leftSelectionRedo.empty())
        return false;
    leftSelectionHistory.push(viewport);
    viewport = leftSelectionRedo.top();
    leftSelectionRedo.pop();
    fitPlotToViewport();
    viewportChanged();
    return true;
}
bool ImageView::undoRight() {
    if (rightSelectionHistory.empty())
        return false;
    rightSelectionRedo.push(rightSelectionHistory.top());
    rightSelectionHistory.pop();
    invalidateView();
    return true;
}
bool ImageView::redoRight() {
    if (rightSelectionRedo.empty())
        return false;
    rightSelectionHistory.push(rightSelectionRedo.top());
    rightSelectionRedo.pop();
    invalidateView();
    return true;
}
void ImageView::clearRightSelection() {
    clear(rightSelectionHistory);
    clear(rightSelectionRedo);
    invalidateView();
}

// =====================================================================================================================
// Class map
// =====================================================================================================================

void ImageView::setClassMap(const cv::Mat& labels, const std::vector<std::string>& names,
    std::vector<cv::Scalar> colors) {
    if (labels.empty() || labels.type() != CV_32SC1 || labels.size() != orig.size() || names.empty()) {
        clearClassMap();
        return;
    }
    classLabels = labels.clone();
    for (std::size_t i = colors.size(); i < names.size(); ++i)
        colors.push_back(categoricalColor(i));
    colors.resize(names.size());
    // Keep a class switched off when the new map has a class of the same name at the same position (re-running a
    // method with the same class count, say); everything else starts visible.
    std::vector<bool> hidden(names.size(), false);
    for (std::size_t i = 0; i < names.size() && i < classNames.size(); ++i)
        if (names[i] == classNames[i])
            hidden[i] = classHidden[i];
    classNames = names;
    classColors = std::move(colors);
    classHidden = std::move(hidden);
    std::vector<Legend::Entry> entries;
    for (std::size_t i = 0; i < classNames.size(); ++i)
        entries.push_back({ classNames[i], classColors[i], !classHidden[i], 6 });
    classLegend->setEntries(std::move(entries));
    classLegend->setVisible(classMapVisible);
    invalidateView();
}

void ImageView::clearClassMap() {
    if (classLabels.empty() && classNames.empty())
        return;
    classLabels.release();
    classNames.clear();
    classColors.clear();
    classHidden.clear();
    classLegend->setEntries({});
    invalidateView();
}

void ImageView::setClassMapVisible(bool visible) {
    if (visible == classMapVisible)
        return;
    classMapVisible = visible;
    classLegend->setVisible(visible);
    invalidateView();
}

void ImageView::setClassOpacity(double opacity) {
    opacity = std::clamp(opacity, 0.0, 1.0);
    if (opacity == classOpacity)
        return;
    classOpacity = opacity;
    if (hasClassMap())
        invalidateView();
}

void ImageView::setClassVisible(std::size_t index, bool visible) {
    if (index >= classHidden.size() || classHidden[index] == !visible)
        return;
    classHidden[index] = !visible;
    classLegend->setEntryEnabled(index, visible);
    invalidateView();
}

// Blends the class colours over the content part of 'view' (not the spectrum strip). The view becomes 8-bit BGR,
// converted the way cv::imshow() would show it, so colours look the same over any kind of image.
void ImageView::drawClassMap(cv::Mat& view) const {
    if (!hasClassMap() || !classMapVisible || view.empty() || viewport.empty() || classOpacity <= 0.0)
        return;
    if (view.depth() != CV_8U) {
        const double scale = view.depth() == CV_16U ? 1.0 / 257.0
            : view.depth() == CV_32F || view.depth() == CV_64F ? 255.0
            : 1.0;
        view.convertTo(view, CV_8U, scale);
    }
    if (view.channels() == 1)
        cv::cvtColor(view, view, cv::COLOR_GRAY2BGR);
    else if (view.channels() == 4)
        cv::cvtColor(view, view, cv::COLOR_BGRA2BGR);
    cv::Mat labels;
    cv::resize(classLabels(viewport), labels, plotsize, 0.0, 0.0, cv::INTER_NEAREST);
    const int classCount = getClassCount();
    std::vector<cv::Vec3b> colors(classCount);
    for (int c = 0; c < classCount; ++c)
        colors[c] = cv::Vec3b(cv::saturate_cast<uchar>(classColors[c][0]), cv::saturate_cast<uchar>(classColors[c][1]),
            cv::saturate_cast<uchar>(classColors[c][2]));
    const float alpha = static_cast<float>(classOpacity);
    for (int y = 0; y < labels.rows && y < view.rows; ++y) {
        const int* label = labels.ptr<int>(y);
        cv::Vec3b* pixel = view.ptr<cv::Vec3b>(y);
        for (int x = 0; x < labels.cols && x < view.cols; ++x) {
            const int c = label[x];
            if (c < 0 || c >= classCount || classHidden[c])
                continue;
            for (int ch = 0; ch < 3; ++ch)
                pixel[x][ch] = cv::saturate_cast<uchar>(pixel[x][ch] * (1.0f - alpha) + colors[c][ch] * alpha);
        }
    }
}

// =====================================================================================================================
// Reports
// =====================================================================================================================

bool ImageView::printRawSelectionStatistics(std::ostream& output) const {
    if (pdata == nullptr || pdata->empty() || pdata->dims != 2 || viewport.empty()) {
        output << "Raw selection statistics unavailable: no compatible raw matrix is associated.\n";
        return false;
    }
    const cv::Rect requested = rightSelectionHistory.empty() ? viewport : rightSelectionHistory.top();
    const cv::Rect selection = requested & cv::Rect(0, 0, pdata->cols, pdata->rows);
    if (selection.empty()) {
        output << "Raw selection statistics unavailable: selected rectangle is outside raw-data bounds.\n";
        return false;
    }
    const cv::Mat rawSelection = (*pdata)(selection);
    output << "Raw statistics for " << (rightSelectionHistory.empty() ? "viewport " : "right selection ") << selection
        << " (" << rawSelection.total() << " pixels, " << rawSelection.channels() << " channel"
        << (rawSelection.channels() == 1 ? "" : "s") << ")\n";
    if (selection != requested)
        output << "  Note: clipped from " << requested << " to raw-data bounds.\n";
    for (int channelIndex = 0; channelIndex < rawSelection.channels(); ++channelIndex) {
        cv::Mat channel;
        cv::extractChannel(rawSelection, channel, channelIndex);
        cv::Scalar mean, standardDeviation;
        double minimum{}, maximum{};
        cv::minMaxLoc(channel, &minimum, &maximum);
        cv::meanStdDev(channel, mean, standardDeviation);
        output << "  channel " << channelIndex << ": mean=" << std::setprecision(10) << mean[0]
            << " stddev=" << standardDeviation[0] << " min=" << minimum << " max=" << maximum << '\n';
    }
    return true;
}

// Walks the undo stack down and back up again, so the history is unchanged afterwards.
void ImageView::printSelectionHistory(std::ostream& output) {
    std::size_t count = 0;
    do
        output << ++count << ". " << viewport << "\n";
    while (undoLeft());
    while (redoLeft())
        ;
}

void ImageView::printStatus(std::ostream& output) const {
    output << "colormap: " << (colormapReversed ? "Reverse " : "") << colormapName(colormapIndex) << "="
        << colormapIndex << "\nSelection: " << viewport << "\n";
}

// =====================================================================================================================
// Keys
// =====================================================================================================================

bool ImageView::handleKey(int key) {
    if (!isOpen())
        return false;
    switch (key) {
    case 'A':
        setKeepAspect(!isKeepAspect());
        showStatus(std::string("Keep aspect ratio: ") + (isKeepAspect() ? "on" : "off"));
        return true;
    case 26: // Ctrl-Z
        if (!undoLeft())
            showStatus("Nothing to undo: this is the first zoom");
        return true;
    case 25: // Ctrl-Y
        if (!redoLeft())
            showStatus("Nothing to redo");
        return true;
    case 'C':
        setViewInColor(!isViewInColor());
        return true;
    case 'c':
        setSpectrumColorMap((colormapIndex + 1) % builtinColormapCount(), colormapReversed);
        showStatus(std::string("Colour map: ") + (colormapReversed ? "reversed " : "") + colormapName(colormapIndex));
        return true;
    case 'R':
        setSpectrumColorMap(colormapIndex, !colormapReversed);
        showStatus(std::string("Colour map: ") + (colormapReversed ? "reversed " : "") + colormapName(colormapIndex));
        return true;
    case 'S':
        setShowValueSpectrum(!isShowingValueSpectrum());
        return true;
    case 'p':
        report("Zoom history", [this](std::ostream& out) { printSelectionHistory(out); });
        return true;
    case 'v':
        report(rightSelectionHistory.empty() ? "Raw statistics: viewport" : "Raw statistics: right selection",
            [this](std::ostream& out) { printRawSelectionStatistics(out); });
        return true;
    case ' ':
        report("Colour map and viewport", [this](std::ostream& out) { printStatus(out); });
        return true;
    case 'O':
        if (hasClassMap())
            setClassMapVisible(!isClassMapVisible());
        return hasClassMap();
    case 'o': // 25% -> 50% -> 75% -> 100% -> 25%
        if (hasClassMap()) {
            setClassOpacity(classOpacity >= 0.99 ? 0.25 : std::min(1.0, classOpacity + 0.25));
            showStatus("Class map opacity " + std::to_string(cvRound(classOpacity * 100)) + "%");
        }
        return hasClassMap();
    default:
        return false;
    }
}

void ImageView::printKeyHelp(std::ostream& out) const {
    out << "Image view (" << getTitle()
        << "): left drag zooms, right drag selects (v prints its raw statistics), right click shows the raw value\n";
    out << "A - Toggle keeping aspect ratio of selection\n";
    out << "p - Print the zoom history (undo stack)\n";
    out << "Ctrl-Z / Ctrl-Y - Undo / redo zoom\n";
    out << "C - Toggle false-color image; c - next false-color map; R - reverse it; S - toggle the spectrum strip\n";
    out << "v - Print raw statistics for the right selection, or the current viewport\n";
    out << "space - Print the colour map and viewport\n";
    out << "O - Show/hide the class map; o - class map opacity (25/50/75/100%); click a class legend entry to "
        "hide/show that class\n";
}

// =====================================================================================================================
// Drawing and mouse
// =====================================================================================================================

cv::Point ImageView::convertWindowToImageCoordinates(const cv::Point& point) const {
    if (viewport.empty() || plotsize.width <= 0 || plotsize.height <= 0)
        return {};
    return { viewport.x + point.x * viewport.width / plotsize.width,
            viewport.y + point.y * viewport.height / plotsize.height };
}

cv::Point ImageView::convertImageToWindowCoordinates(const cv::Point& point) const {
    if (viewport.empty())
        return {};
    return { (point.x - viewport.x) * plotsize.width / viewport.width,
            (point.y - viewport.y) * plotsize.height / viewport.height };
}

cv::Mat ImageView::buildBaseView() const {
    if (orig.empty() || viewport.empty() || plotsize.width <= 0 || plotsize.height <= 0)
        return {};
    cv::Mat resized;
    cv::resize(orig(viewport), resized, plotsize, 0.0, 0.0, cv::INTER_NEAREST);
    cv::Mat view;
    if (orig.channels() != 1 || !_viewAsColor) {
        view = resized;
    }
    else {
        cv::applyColorMap(resized, view, customColormap);
        if (_showSpectrum) {
            const int stripWidth = spectrumWidth(plotsize.width);
            cv::Mat output(plotsize.height, plotsize.width + stripWidth, CV_8UC3);
            view.copyTo(output(cv::Rect(0, 0, view.cols, view.rows)));
            cv::Mat ramp(plotsize.height, stripWidth, CV_8UC1);
            for (int y = 0; y < ramp.rows; ++y)
                ramp.row(y).setTo(cv::Scalar(255 - (255 * y) / std::max(1, ramp.rows - 1)));
            cv::Mat strip = output(cv::Rect(plotsize.width, 0, stripWidth, plotsize.height));
            cv::applyColorMap(ramp, strip, customColormap);
            view = output;
        }
    }
    // 'view' is a fresh buffer here (resized or colour-mapped), never 'orig', so it may be drawn into.
    drawClassMap(view);
    drawPersistentRightSelection(view);
    return view;
}

void ImageView::drawPersistentRightSelection(cv::Mat& view) const {
    if (rightSelectionHistory.empty() || view.empty())
        return;
    const cv::Rect imageSelection = rightSelectionHistory.top();
    const cv::Rect windowSelection(convertImageToWindowCoordinates(imageSelection.tl()),
        convertImageToWindowCoordinates(imageSelection.br()));
    const cv::Rect visibleSelection = windowSelection & cv::Rect(0, 0, plotsize.width, plotsize.height);
    if (!visibleSelection.empty())
        cv::rectangle(view, visibleSelection, FloatingWindow::colorFor(view, cv::Scalar(255, 255, 255)), 1,
            cv::LINE_AA);
}

cv::Mat ImageView::buildOverlay() const {
    cv::Mat overlay = ViewBase::buildOverlay();
    if (overlay.empty())
        return overlay;
    const cv::Rect plotArea(0, 0, plotsize.width, plotsize.height);
    if (_lDragging)
        cv::rectangle(overlay, normrect(_lbtnLanding, _currPos) & plotArea,
            FloatingWindow::colorFor(overlay, cv::Scalar(255, 255, 255)));
    if (_rDragging)
        cv::rectangle(overlay, normrect(_rbtnLanding, _currPos) & plotArea,
            FloatingWindow::colorFor(overlay, cv::Scalar(0, 255, 255)));
    return overlay;
}

cv::Rect ImageView::clippedImageRectangle(const cv::Point& first, const cv::Point& second) const {
    if (orig.empty())
        return {};
    const cv::Point a = convertWindowToImageCoordinates(first);
    const cv::Point b = convertWindowToImageCoordinates(second);
    const cv::Rect raw(cv::Point(std::min(a.x, b.x), std::min(a.y, b.y)),
        cv::Point(std::max(a.x, b.x) + 1, std::max(a.y, b.y) + 1));
    return raw & cv::Rect(0, 0, orig.cols, orig.rows);
}

// A drag of at least 3 x 3 image pixels zooms; anything smaller counts as a click.
void ImageView::onLeftDragDone() {
    const cv::Rect selection = clippedImageRectangle(_lbtnLanding, _currPos);
    if (selection.width < 3 || selection.height < 3) {
        leftClicks.push_back(convertWindowToImageCoordinates(_currPos));
        _lClick = true;
    }
    else {
        clear(leftSelectionRedo);
        leftSelectionHistory.push(viewport);
        viewport = selection;
        fitPlotToViewport();
        viewportChanged();
    }
    ViewBase::onLeftDragDone();
}

void ImageView::onRightDragDone() {
    const cv::Rect selection = clippedImageRectangle(_rbtnLanding, _currPos);
    if (selection.width < 3 || selection.height < 3) {
        rightClicks.push_back(convertWindowToImageCoordinates(_currPos));
        _rClick = true;
    }
    else {
        clear(rightSelectionRedo);
        rightSelectionHistory.push(selection);
        // Automatic report: the status window (v puts it in the journal on demand).
        std::ostringstream report;
        printRawSelectionStatistics(report);
        showStatus(report.str());
        invalidateView();
    }
    ViewBase::onRightDragDone();
}

void ImageView::onRightClick() {
    if (pdata != nullptr && !rightClicks.empty()) {
        const cv::Point coordinate = rightClicks.back();
        std::string classText;
        if (hasClassMap() && coordinate.inside(cv::Rect(0, 0, classLabels.cols, classLabels.rows))) {
            const int c = classLabels.at<int>(coordinate);
            classText = c >= 0 && c < getClassCount() ? "  class: " + classNames[c] : "  class: none";
        }
        const std::string readout = toString(coordinate) + " = " + formatRawValue(*pdata, coordinate) + classText;
        setTitleAddOn("  Click: " + readout);
        showStatus("Raw value at " + readout);
    }
    ViewBase::onRightClick();
}
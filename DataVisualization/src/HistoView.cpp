#include "HistoView.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>

#include "helpers.h"

HistoView::HistoView(const std::string& windowHandle) : ViewBase(windowHandle) {
    setTitle("Histogram View");
    setMouseInputProcessing(true);
    sourceColormap = colormapTable(cv::COLORMAP_JET);
    colormap = sourceColormap.clone();
    bandClass.fill(-1);
}

// =====================================================================================================================
// Source
// =====================================================================================================================

void HistoView::setSource(ImageView* view) {
    source = view;
    seenViewportVersion = seenOptionVersion = 0;
    if (source != nullptr && isOpen())
        synchronizeWithSource();
}

void HistoView::setImage(const cv::Mat& image) {
    source = nullptr;
    setHistogramImage(image);
    applyIntensitySelection();
}

bool HistoView::canOpen() const {
    return source != nullptr ? source->hasImage() : !histogramSource.empty();
}
void HistoView::onOpened() {
    if (source != nullptr)
        synchronizeWithSource();
}

// Follows the source while it is open: a new zoom or image recomputes the histogram, a new colour map or colouring
// is taken over. The source's version counters say whether anything changed since the last look.
void HistoView::poll() {
    if (source == nullptr || !source->isOpen())
        return;
    if (source->getViewportVersion() != seenViewportVersion || source->getViewOptionVersion() != seenOptionVersion)
        synchronizeWithSource();
}

void HistoView::synchronizeWithSource() {
    if (source == nullptr)
        return;
    if (source->getViewportVersion() != seenViewportVersion || histogramSource.empty())
        setHistogramImage(source->getViewportImage());
    const cv::Mat map = source->getSpectrumColorMap();
    // While a selection is active, the source shows our derived map. Do not mistake it for a new user-chosen map.
    if (lastAppliedColormap.empty() || cv::norm(map, lastAppliedColormap, cv::NORM_INF) != 0.0)
        sourceColormap = map;
    viewInColor = source->isViewInColor();
    applyIntensitySelection(); // may push a derived map to the source, which changes its option version
    seenViewportVersion = source->getViewportVersion();
    seenOptionVersion = source->getViewOptionVersion();
}

void HistoView::setHistogramImage(const cv::Mat& image) {
    cv::Mat gray;
    if (image.empty() || (image.channels() == 1 && image.depth() == CV_8U))
        gray = image;
    else if (image.channels() == 1)
        image.convertTo(gray, CV_8U);
    else
        cv::cvtColor(image, gray, image.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
    histogramSource = gray.clone();
    computeHistogram(histogramSource);
}

void HistoView::computeHistogram(const cv::Mat& image) {
    histogram.fill(0);
    maximumCount = 0;
    ++histogramVersion;
    if (!image.empty() && image.type() == CV_8UC1) {
        for (int row = 0; row < image.rows; ++row) {
            const auto* pixels = image.ptr<uchar>(row);
            for (int column = 0; column < image.cols; ++column)
                ++histogram[pixels[column]];
        }
        for (const auto count : histogram)
            maximumCount = std::max(maximumCount, count);
    }
    invalidateView();
}

// Window pixels per bin (x) and per counted pixel (y), for the current window size.
cv::Point2d HistoView::pixelsPerUnit() const noexcept {
    return { static_cast<double>(plotsize.width) / 255.0,
            maximumCount == 0 ? 1.0 : static_cast<double>(plotsize.height - 1) / maximumCount };
}

// =====================================================================================================================
// Appearance
// =====================================================================================================================

void HistoView::setBackgroundColor(cv::Scalar color) {
    if (color == backgroundColor)
        return;
    backgroundColor = color;
    invalidateView();
}
void HistoView::setSolidForegroundColor(cv::Scalar color) {
    if (color == foregroundColor)
        return;
    foregroundColor = color;
    if (!viewInColor)
        invalidateView();
}
void HistoView::setThickness(int value) {
    value = std::max(1, value);
    if (value == thickness)
        return;
    thickness = value;
    invalidateView();
}
void HistoView::drawConnectingLines(bool connected) {
    if (drawDots != connected)
        return;
    drawDots = !connected;
    invalidateView();
}
void HistoView::setViewInColor(bool value) {
    if (value == viewInColor)
        return;
    viewInColor = value;
    invalidateView();
}

// =====================================================================================================================
// Class bands
// =====================================================================================================================

void HistoView::setClassBands(const std::array<int, 256>& binClass, std::vector<cv::Scalar> colors) {
    bandClass = binClass;
    bandColors = std::move(colors);
    invalidateView();
}
void HistoView::setClassCurves(std::vector<std::function<double(double)>> curves, std::vector<cv::Scalar> colors) {
    classCurves = std::move(curves);
    curveColors = std::move(colors);
    invalidateView();
}
void HistoView::clearClassBands() {
    bandClass.fill(-1);
    bandColors.clear();
    classCurves.clear();
    curveColors.clear();
    invalidateView();
}

// =====================================================================================================================
// Selections
// =====================================================================================================================

void HistoView::setColorSelectedRange(bool colorSelected) {
    if (colorSelectedRange == colorSelected)
        return;
    colorSelectedRange = colorSelected;
    applyIntensitySelection();
    reportSelectedRawStatistics();
}
void HistoView::setThreshold(int bin) {
    selectedRange = IntensityRange{ std::clamp(bin, 0, 255), 255 };
    selectionIsHysteresis = false;
    applyIntensitySelection();
    reportSelectedRawStatistics();
}
void HistoView::setHysteresis(int lowerBin, int upperBin) {
    lowerBin = std::clamp(lowerBin, 0, 255);
    upperBin = std::clamp(upperBin, 0, 255);
    selectedRange = IntensityRange{ std::min(lowerBin, upperBin), std::max(lowerBin, upperBin) };
    selectionIsHysteresis = true;
    applyIntensitySelection();
    reportSelectedRawStatistics();
}
void HistoView::setPopulationThreshold(std::size_t count) {
    selectedPopulation = PopulationRange{ std::min(count, maximumCount), maximumCount };
    applyIntensitySelection();
    reportSelectedRawStatistics();
}
void HistoView::setPopulationHysteresis(std::size_t lowerCount, std::size_t upperCount) {
    lowerCount = std::min(lowerCount, maximumCount);
    upperCount = std::min(upperCount, maximumCount);
    selectedPopulation = PopulationRange{ std::min(lowerCount, upperCount), std::max(lowerCount, upperCount) };
    applyIntensitySelection();
    reportSelectedRawStatistics();
}
void HistoView::clearIntensitySelection() {
    if (!selectedRange)
        return;
    selectedRange.reset();
    selectionIsHysteresis = false;
    applyIntensitySelection();
}
void HistoView::clearPopulationSelection() {
    if (!selectedPopulation)
        return;
    selectedPopulation.reset();
    applyIntensitySelection();
}
void HistoView::clearSelections() {
    if (!selectedRange && !selectedPopulation)
        return;
    selectedRange.reset();
    selectedPopulation.reset();
    selectionIsHysteresis = false;
    applyIntensitySelection();
}

bool HistoView::isColorizedBin(int bin) const noexcept {
    const bool selected = isSelectedBin(bin);
    return colorSelectedRange ? selected : !selected;
}
bool HistoView::isSelectedBin(int bin) const noexcept {
    const bool inIntensityRange = !selectedRange || (bin >= selectedRange->lower && bin <= selectedRange->upper);
    const bool inPopulationRange = !selectedPopulation || (histogram[bin] >= selectedPopulation->lower &&
        histogram[bin] <= selectedPopulation->upper);
    return inIntensityRange && inPopulationRange;
}

// The user's colour map with every bin that is not colourized replaced by its grey level.
cv::Mat HistoView::buildSelectionColorMap() const {
    if (!selectedRange && !selectedPopulation)
        return sourceColormap.clone();
    cv::Mat result(256, 1, CV_8UC3);
    for (int bin = 0; bin < 256; ++bin) {
        if (isColorizedBin(bin))
            result.at<cv::Vec3b>(bin, 0) = sourceColormap.at<cv::Vec3b>(bin, 0);
        else
            result.at<cv::Vec3b>(bin, 0) = cv::Vec3b::all(static_cast<uchar>(bin));
    }
    return result;
}

void HistoView::applyIntensitySelection() {
    colormap = buildSelectionColorMap();
    lastAppliedColormap = colormap;
    if (source != nullptr) {
        source->setSpectrumColorMap(colormap);
        seenOptionVersion = source->getViewOptionVersion(); // our own change: nothing new to follow
    }
    // The caption names the selection in force (none: no caption).
    std::string caption;
    if (selectedRange)
        caption = (selectionIsHysteresis ? "Intensity band " : "Intensity threshold ") +
        std::to_string(selectedRange->lower) + " - " + std::to_string(selectedRange->upper);
    if (selectedPopulation)
        caption += (caption.empty() ? "" : "\n") + std::string("Population ") +
        std::to_string(selectedPopulation->lower) + " - " + std::to_string(selectedPopulation->upper);
    if (!caption.empty() && !colorSelectedRange)
        caption += "\n(colouring everything else)";
    setCaption(caption);
    invalidateView();
}

// After every new selection: an automatic report, so the status window (s puts it in the journal on demand).
void HistoView::reportSelectedRawStatistics() {
    if (hasIntensitySelection() || hasPopulationSelection()) {
        std::ostringstream report;
        printSelectedRawStatistics(report);
        showStatus(report.str());
    }
}

bool HistoView::printSelectedRawStatistics(std::ostream& output) const {
    if (!hasIntensitySelection() && !hasPopulationSelection()) {
        output << "Histogram raw statistics unavailable: no histogram selection is active.\n";
        return false;
    }
    if (source == nullptr || !source->hasAssociatedRawData() || histogramSource.empty()) {
        output << "Histogram raw statistics unavailable: the followed ImageView has no raw data.\n";
        return false;
    }
    const cv::Mat* const raw = source->getAssociatedRawData();
    const cv::Rect viewportRect = source->getCurrentLeftSelectRect();
    cv::Rect sourceSelection = viewportRect;
    const cv::Rect rightSelection = source->getCurrentRightSelectRect();
    if (!rightSelection.empty())
        sourceSelection &= rightSelection;
    sourceSelection &= cv::Rect(0, 0, raw->cols, raw->rows);
    if (sourceSelection.empty()) {
        output << "Histogram raw statistics unavailable: selected area is outside raw data bounds.\n";
        return false;
    }
    const cv::Rect localSelection(sourceSelection.x - viewportRect.x, sourceSelection.y - viewportRect.y,
        sourceSelection.width, sourceSelection.height);
    if ((localSelection & cv::Rect(0, 0, histogramSource.cols, histogramSource.rows)) != localSelection) {
        output << "Histogram raw statistics unavailable: raw and display image coordinates do not align.\n";
        return false;
    }
    const cv::Mat displaySelection = histogramSource(localSelection);
    cv::Mat mask(displaySelection.size(), CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < displaySelection.rows; ++row) {
        const uchar* const values = displaySelection.ptr<uchar>(row);
        uchar* const selected = mask.ptr<uchar>(row);
        for (int column = 0; column < displaySelection.cols; ++column)
            selected[column] = isColorizedBin(values[column]) ? 255 : 0;
    }
    const int selectedPixelCount = cv::countNonZero(mask);
    if (selectedPixelCount == 0) {
        output << "Histogram raw statistics: selection contains no pixels.\n";
        return true;
    }
    const cv::Mat rawSelection = (*raw)(sourceSelection);
    output << "Histogram-filtered raw statistics for " << sourceSelection << " (" << selectedPixelCount << " of "
        << sourceSelection.area() << " pixels, " << rawSelection.channels() << " channel"
        << (rawSelection.channels() == 1 ? "" : "s") << ")\n";
    for (int channelIndex = 0; channelIndex < rawSelection.channels(); ++channelIndex) {
        cv::Mat channel;
        cv::extractChannel(rawSelection, channel, channelIndex);
        cv::Scalar mean, standardDeviation;
        double minimum{}, maximum{};
        cv::minMaxLoc(channel, &minimum, &maximum, nullptr, nullptr, mask);
        cv::meanStdDev(channel, mean, standardDeviation, mask);
        output << "  channel " << channelIndex << ": mean=" << std::setprecision(10) << mean[0]
            << " stddev=" << standardDeviation[0] << " min=" << minimum << " max=" << maximum << '\n';
    }
    return true;
}

// =====================================================================================================================
// Keys
// =====================================================================================================================

bool HistoView::handleKey(int key) {
    if (!isOpen())
        return false;
    switch (key) {
    case 'b': // dark grey <-> black background
        setBackgroundColor(backgroundColor == cv::Scalar() ? cv::Scalar(64, 64, 64) : cv::Scalar());
        return true;
    case 'f': { // step the solid foreground colour (shown when not in colour)
        const auto step = [](double value) { return std::fmod(value + 30.0, 256.0); };
        setSolidForegroundColor(cv::Scalar(foregroundColor[0], step(foregroundColor[1]), step(foregroundColor[2])));
        return true;
    }
    case 't': // thickness 1, 3, 5, ... 23, then 1 again
        setThickness(thickness >= 23 ? 1 : thickness + 2);
        return true;
    case 'd':
        drawConnectingLines(!isConnectedByLines());
        return true;
    case 'i':
        setColorSelectedRange(!isColoringSelectedRange());
        if (!hasIntensitySelection() && !hasPopulationSelection())
            showStatus(isColoringSelectedRange() ? "Selections will colour the selected range"
                : "Selections will colour everything but the selected range");
        return true;
    case 's':
        report("Histogram selection statistics", [this](std::ostream& out) { printSelectedRawStatistics(out); });
        return true;
    case 'x':
        clearSelections();
        if (source != nullptr)
            source->clearRightSelection();
        showStatus("Selections cleared");
        return true;
    case '1':
        setSelectionBehavior(SelectionBehavior::AutoIntensity);
        showStatus("Selecting by intensity: click sets a threshold, drag a band");
        return true;
    case '2':
        setSelectionBehavior(SelectionBehavior::IntensityHysteresis);
        showStatus("Selecting an intensity band: drag across the bins");
        return true;
    case '3':
        setSelectionBehavior(SelectionBehavior::PopulationThreshold);
        showStatus("Selecting by population: click sets the lowest count");
        return true;
    case '4':
        setSelectionBehavior(SelectionBehavior::PopulationHysteresis);
        showStatus("Selecting a population band: drag between two counts");
        return true;
    case '5':
        setSelectionBehavior(SelectionBehavior::BoxHysteresis);
        showStatus("Selecting a box: intensity and population bands at once");
        return true;
    default:
        return false;
    }
}

void HistoView::printKeyHelp(std::ostream& out) const {
    out << "With histogram open: 1 intensity auto (click threshold, drag band); 2 intensity band; 3 population "
        "threshold; 4 population band; 5 box band\n";
    out << "With histogram open: s prints raw statistics of the selected pixels; i flips selected-range coloring; x "
        "clears all selections\n";
    out << "With histogram open: b background; f foreground colour; t line thickness; d dots/lines\n";
}

// =====================================================================================================================
// Drawing and mouse
// =====================================================================================================================

cv::Mat HistoView::buildBaseView() const {
    cv::Mat view(plotsize, CV_8UC3, backgroundColor);
    if (maximumCount == 0)
        return view;
    const cv::Point2d scale = pixelsPerUnit();
    const auto pointFor = [this, scale](int bin) {
        return cv::Point(cvRound(bin * scale.x), plotsize.height - 1 - cvRound(histogram[bin] * scale.y));
        };
    // Class bands behind everything: each bin's column (half a bin either side) tinted with its class colour.
    if (!bandColors.empty()) {
        cv::Mat bands = view.clone();
        for (int bin = 0; bin < 256; ++bin) {
            const int c = bandClass[bin];
            if (c < 0 || c >= static_cast<int>(bandColors.size()))
                continue;
            const int left = std::max(0, cvRound((bin - 0.5) * scale.x));
            const int right = std::min(plotsize.width - 1, cvRound((bin + 0.5) * scale.x));
            cv::rectangle(bands, cv::Point(left, 0), cv::Point(right, plotsize.height - 1), bandColors[c], cv::FILLED);
        }
        cv::addWeighted(bands, .25, view, .75, 0, view);
    }
    const bool hasSelection = selectedRange || selectedPopulation;
    for (int bin = 0; bin < 256; ++bin) {
        const cv::Scalar pointColor =
            hasSelection || viewInColor ? cv::Scalar(colormap.at<cv::Vec3b>(bin, 0)) : foregroundColor;
        if (drawDots) {
            cv::circle(view, pointFor(bin), std::max(1, thickness / 2), pointColor, cv::FILLED, cv::LINE_AA);
        }
        else if (bin > 0) {
            // A segment represents the interval between two bins. It is only colourized when both endpoints are
            // selected; otherwise a lone selected endpoint would make the preceding segment look selected.
            const bool colorizeSegment = !hasSelection || (isColorizedBin(bin - 1) && isColorizedBin(bin));
            const cv::Scalar segmentColor = colorizeSegment ? pointColor : cv::Scalar::all(bin);
            cv::line(view, pointFor(bin - 1), pointFor(bin), segmentColor, thickness, cv::LINE_AA);
        }
    }
    // Class curves (e.g. mixture components) on top, sampled every half bin.
    for (std::size_t i = 0; i < classCurves.size(); ++i) {
        if (!classCurves[i])
            continue;
        const cv::Scalar color = i < curveColors.size() ? curveColors[i] : cv::Scalar(255, 255, 255);
        std::vector<cv::Point> curve;
        for (int step = 0; step <= 510; ++step) {
            const double bin = step * 0.5;
            const double count = classCurves[i](bin);
            if (std::isfinite(count))
                curve.emplace_back(cvRound(bin * scale.x),
                    plotsize.height - 1 - cvRound(std::min(count, 4.0 * maximumCount) * scale.y));
        }
        cv::polylines(view, curve, false, color, 2, cv::LINE_AA);
    }
    return view;
}

cv::Mat HistoView::buildOverlay() const {
    cv::Mat overlay = ViewBase::buildOverlay();
    if (overlay.empty())
        return overlay;
    const cv::Point cursor = getMouseCurrentPosition();
    if (cursor.x >= 0 && cursor.x < plotsize.width)
        cv::line(overlay, { cursor.x, 0 }, { cursor.x, plotsize.height - 1 }, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    if (cursor.y >= 0 && cursor.y < plotsize.height)
        cv::line(overlay, { 0, cursor.y }, { plotsize.width - 1, cursor.y }, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    if (isLeftDragging()) {
        // Keep the press point visible while the white guides follow the live cursor; together they make the
        // selected box clear.
        const cv::Point anchor = clampToSize(_lbtnLanding, plotsize);
        const cv::Point current = clampToSize(cursor, plotsize);
        const cv::Scalar anchorColor(0, 255, 255);
        cv::line(overlay, { anchor.x, 0 }, { anchor.x, plotsize.height - 1 }, anchorColor, 1, cv::LINE_AA);
        cv::line(overlay, { 0, anchor.y }, { plotsize.width - 1, anchor.y }, anchorColor, 1, cv::LINE_AA);
        cv::rectangle(overlay, anchor, current, anchorColor, 1, cv::LINE_AA);
    }
    return overlay;
}

cv::Point HistoView::convertWindowToImageCoordinates(const cv::Point& point) const {
    return { binAt(point), static_cast<int>(std::min<std::size_t>(
                              populationAt(point), static_cast<std::size_t>(std::numeric_limits<int>::max()))) };
}
cv::Point HistoView::convertImageToWindowCoordinates(const cv::Point& point) const {
    return { cvRound(point.x * pixelsPerUnit().x), plotsize.height - 1 - cvRound(point.y * pixelsPerUnit().y) };
}

int HistoView::binAt(const cv::Point& point) const noexcept {
    const double scale = pixelsPerUnit().x > 0.0 ? pixelsPerUnit().x : 1.0;
    return std::clamp(cvRound(point.x / scale), 0, 255);
}
std::size_t HistoView::populationAt(const cv::Point& point) const noexcept {
    const double scale = pixelsPerUnit().y > 0.0 ? pixelsPerUnit().y : 1.0;
    const double count = (plotsize.height - 1 - point.y) / scale;
    if (count <= 0.0)
        return 0;
    return std::min(maximumCount, static_cast<std::size_t>(std::llround(count)));
}

void HistoView::onMouseMove() {
    const cv::Point position = convertWindowToImageCoordinates(getMouseCurrentPosition());
    setTitleAddOn("  bin/population: (" + std::to_string(position.x) + ", " + std::to_string(position.y) + ")");
    invalidateView(false, true);
    ViewBase::onMouseMove();
}

void HistoView::onLeftDragDone() {
    const int firstBin = binAt(_lbtnLanding);
    const int lastBin = binAt(_currPos);
    const std::size_t firstPopulation = populationAt(_lbtnLanding);
    const std::size_t lastPopulation = populationAt(_currPos);
    switch (selectionBehavior) {
    case SelectionBehavior::AutoIntensity:
        if (firstBin == lastBin)
            setThreshold(firstBin);
        else
            setHysteresis(firstBin, lastBin);
        break;
    case SelectionBehavior::IntensityThreshold:
        setThreshold(lastBin);
        break;
    case SelectionBehavior::IntensityHysteresis:
        setHysteresis(firstBin, lastBin);
        break;
    case SelectionBehavior::PopulationThreshold:
        setPopulationThreshold(lastPopulation);
        break;
    case SelectionBehavior::PopulationHysteresis:
        setPopulationHysteresis(firstPopulation, lastPopulation);
        break;
    case SelectionBehavior::BoxHysteresis: {
        selectedRange = IntensityRange{ std::min(firstBin, lastBin), std::max(firstBin, lastBin) };
        selectionIsHysteresis = true;
        const std::size_t lower = std::min(firstPopulation, maximumCount);
        const std::size_t upper = std::min(lastPopulation, maximumCount);
        selectedPopulation = PopulationRange{ std::min(lower, upper), std::max(lower, upper) };
        applyIntensitySelection();
        reportSelectedRawStatistics();
        break;
    }
    }
    ViewBase::onLeftDragDone();
}
#include "HistoView.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

HistoView::HistoView(const std::string& windowHandle) : ImageView(windowHandle) {}

void HistoView::setBackgroundColor(cv::Scalar color) { 
    if (color != backgroundColor)
        backgroundColor = color; invalidateView(); 
}
void HistoView::setSolidForegroundColor(cv::Scalar color) { 
    if (color != foregroundColor) { 
        foregroundColor = color; 
        if (!isViewInColor()) 
            invalidateView(); 
    }
}
void HistoView::setThickness(int value) { 
    value = std::max(1, value);
    if (value != thickness) { 
        thickness = value; 
        invalidateView(); 
    }
}
void HistoView::drawConnectingLines(bool connected) { 
    if (drawDots == connected) { 
        drawDots = !connected; 
        invalidateView(); 
    }
}

void HistoView::setColorSelectedRange(bool colorSelected) {
    if (colorSelectedRange == colorSelected) return;
    colorSelectedRange = colorSelected;
    applyIntensitySelection();
    reportSelectedRawStatistics();
}

void HistoView::setThreshold(int bin) {
    selectedRange = IntensityRange{std::clamp(bin, 0, 255), 255};
    selectionIsHysteresis = false;
    applyIntensitySelection();
    reportSelectedRawStatistics();
}

void HistoView::setHysteresis(int lowerBin, int upperBin) {
    lowerBin = std::clamp(lowerBin, 0, 255);
    upperBin = std::clamp(upperBin, 0, 255);
    selectedRange = IntensityRange{std::min(lowerBin, upperBin), std::max(lowerBin, upperBin)};
    selectionIsHysteresis = true;
    applyIntensitySelection();
    reportSelectedRawStatistics();
}

void HistoView::setPopulationThreshold(std::size_t count) {
    selectedPopulation = PopulationRange{std::min(count, maximumCount), maximumCount};
    applyIntensitySelection();
    reportSelectedRawStatistics();
}

void HistoView::setPopulationHysteresis(std::size_t lowerCount, std::size_t upperCount) {
    lowerCount = std::min(lowerCount, maximumCount);
    upperCount = std::min(upperCount, maximumCount);
    selectedPopulation = PopulationRange{std::min(lowerCount, upperCount), std::max(lowerCount, upperCount)};
    applyIntensitySelection();
    reportSelectedRawStatistics();
}

void HistoView::clearIntensitySelection() {
    if (!selectedRange.has_value()) return;
    selectedRange.reset();
    selectionIsHysteresis = false;
    applyIntensitySelection();
}

void HistoView::clearPopulationSelection() {
    if (!selectedPopulation.has_value()) return;
    selectedPopulation.reset();
    applyIntensitySelection();
}

void HistoView::clearSelections() {
    if (!selectedRange.has_value() && !selectedPopulation.has_value()) return;
    selectedRange.reset();
    selectedPopulation.reset();
    selectionIsHysteresis = false;
    applyIntensitySelection();
}

void HistoView::computeHistogram(const cv::Mat& image) {
    histogram.fill(0);
    maximumCount = 0;
    if (image.empty() || image.type() != CV_8UC1) { pixelsPerUnit = {1.0, 1.0}; return; }
    for (int row = 0; row < image.rows; ++row) {
        const auto* pixels = image.ptr<uchar>(row);
        for (int column = 0; column < image.cols; ++column) ++histogram[pixels[column]];
    }
    for (const auto count : histogram) maximumCount = std::max(maximumCount, count);
    pixelsPerUnit.x = static_cast<double>(plotsize.width) / 255.0;
    pixelsPerUnit.y = maximumCount == 0 ? 1.0 : static_cast<double>(plotsize.height - 1) / maximumCount;
}

void HistoView::setHistogramImage(const cv::Mat& image) {
    cv::Mat gray;
    if (image.channels() == 1) {
        if (image.depth() == CV_8U) gray = image;
        else image.convertTo(gray, CV_8U);
    } else cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    histogramSource = gray.clone();
    computeHistogram(gray);
}

void HistoView::synchronizeViewOptions(const ImageView& view) {
    const cv::Mat map = view.getSpectrumColorMap();
    // While a selection is active, the associated view contains our derived
    // map. Do not mistake it for a new user-selected source colormap.
    if (lastAppliedColormap.empty() || cv::norm(map, lastAppliedColormap, cv::NORM_INF) != 0.0)
        sourceColormap = map;
    setViewInColor(view.isViewInColor());
    applyIntensitySelection();
}

bool HistoView::isColorizedBin(int bin) const noexcept {
    const bool selected = isSelectedBin(bin);
    return colorSelectedRange ? selected : !selected;
}

bool HistoView::isSelectedBin(int bin) const noexcept {
    const bool inIntensityRange = !selectedRange.has_value() ||
        (bin >= selectedRange->lower && bin <= selectedRange->upper);
    const bool inPopulationRange = !selectedPopulation.has_value() ||
        (histogram[bin] >= selectedPopulation->lower && histogram[bin] <= selectedPopulation->upper);
    return inIntensityRange && inPopulationRange;
}

cv::Mat HistoView::buildSelectionColorMap() const {
    const cv::Mat& source = sourceColormap.empty() ? customColormap : sourceColormap;
    if (!selectedRange.has_value() && !selectedPopulation.has_value()) return source.clone();

    cv::Mat result(256, 1, CV_8UC3);
    for (int bin = 0; bin < 256; ++bin) {
        if (isColorizedBin(bin)) result.at<cv::Vec3b>(bin, 0) = source.at<cv::Vec3b>(bin, 0);
        else result.at<cv::Vec3b>(bin, 0) = cv::Vec3b(static_cast<uchar>(bin), static_cast<uchar>(bin), static_cast<uchar>(bin));
    }
    return result;
}

void HistoView::applyIntensitySelection() {
    if (sourceColormap.empty()) sourceColormap = getSpectrumColorMap();
    const cv::Mat derived = buildSelectionColorMap();
    lastAppliedColormap = derived;
    ImageView::setSpectrumColorMap(derived);
    if (associatedView != nullptr) associatedView->setSpectrumColorMap(derived);
    invalidateView();
}

void HistoView::reportSelectedRawStatistics() const {
    if (hasIntensitySelection() || hasPopulationSelection())
        printSelectedRawStatistics(std::cout);
}

bool HistoView::printSelectedRawStatistics(std::ostream& output) const {
    if (!hasIntensitySelection() && !hasPopulationSelection()) {
        output << "Histogram raw statistics unavailable: no histogram selection is active.\n";
        return false;
    }
    if (associatedView == nullptr || !associatedView->hasAssociatedRawData() || histogramSource.empty()) {
        output << "Histogram raw statistics unavailable: the associated ImageView has no raw data.\n";
        return false;
    }
    const cv::Mat* const raw = associatedView->getAssociatedRawData();
    const cv::Rect viewportRect = associatedView->getCurrentLeftSelectRect();
    cv::Rect sourceSelection = viewportRect;
    const cv::Rect rightSelection = associatedView->getCurrentRightSelectRect();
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
        const uchar* const source = displaySelection.ptr<uchar>(row);
        uchar* const selected = mask.ptr<uchar>(row);
        for (int column = 0; column < displaySelection.cols; ++column)
            selected[column] = isColorizedBin(source[column]) ? 255 : 0;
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
        cv::Scalar mean;
        cv::Scalar standardDeviation;
        double minimum{};
        double maximum{};
        cv::minMaxLoc(channel, &minimum, &maximum, nullptr, nullptr, mask);
        cv::meanStdDev(channel, mean, standardDeviation, mask);
        output << "  channel " << channelIndex << ": mean=" << std::setprecision(10) << mean[0]
               << " stddev=" << standardDeviation[0] << " min=" << minimum << " max=" << maximum << '\n';
    }
    return true;
}

cv::Mat HistoView::buildBaseView() const {
    cv::Mat view(plotsize, CV_8UC3, backgroundColor);
    if (maximumCount == 0) return view;

    const auto pointFor = [this](int bin) {
        return cv::Point(cvRound(bin * pixelsPerUnit.x), plotsize.height - 1 - cvRound(histogram[bin] * pixelsPerUnit.y));
    };
    for (int bin = 0; bin < 256; ++bin) {
        //const cv::Scalar color = (selectedRange.has_value() || selectedPopulation.has_value())
        const bool hasSelection = selectedRange.has_value() || selectedPopulation.has_value();
        const cv::Scalar pointColor=hasSelection
            ? cv::Scalar(customColormap.at<cv::Vec3b>(bin, 0))
            : (isViewInColor() ? cv::Scalar(customColormap.at<cv::Vec3b>(bin, 0)) : foregroundColor);
        //if (drawDots) cv::circle(view, pointFor(bin), std::max(1, thickness / 2), color, cv::FILLED, cv::LINE_AA);
        //else if (bin > 0) cv::line(view, pointFor(bin - 1), pointFor(bin), color, thickness, cv::LINE_AA);
        if (drawDots) {
            cv::circle(view, pointFor(bin), std::max(1, thickness / 2), pointColor, cv::FILLED, cv::LINE_AA);
        }
        else if (bin > 0) {
            // A segment represents the interval between two bins. It is only
            // colorized when both endpoints are selected; otherwise a lone
            // selected endpoint would make the preceding segment look selected.
            const bool colorizeSegment = !hasSelection || (isColorizedBin(bin - 1) && isColorizedBin(bin));
            const cv::Scalar segmentColor = colorizeSegment ? pointColor : cv::Scalar(bin, bin, bin);
            cv::line(view, pointFor(bin - 1), pointFor(bin), segmentColor, thickness, cv::LINE_AA);
        }
    }
    return view;
}

cv::Mat HistoView::buildOverlay() const {
    cv::Mat overlay = ViewBase::buildOverlay();
    if (overlay.empty()) 
        return overlay;
    const cv::Point cursor = getMouseCurrentPosition();
    if (cursor.x >= 0 && cursor.x < plotsize.width) 
        cv::line(overlay, {cursor.x, 0}, {cursor.x, plotsize.height - 1}, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    if (cursor.y >= 0 && cursor.y < plotsize.height) 
        cv::line(overlay, {0, cursor.y}, {plotsize.width - 1, cursor.y}, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

    if (isLeftDragging()) {
        // Keep the press point visible while the white guides continue to
        // follow the live cursor; together they make the selected box clear.
        const auto clip = [this](const cv::Point& point) {
            return cv::Point(std::clamp(point.x, 0, plotsize.width - 1), std::clamp(point.y, 0, plotsize.height - 1));
        };
        const cv::Point anchor = clip(_lbtnLanding);
        const cv::Point current = clip(cursor);
        const cv::Scalar anchorColor(0, 255, 255);
        cv::line(overlay, { anchor.x,0 }, { anchor.x,plotsize.height - 1 }, anchorColor, 1, cv::LINE_AA);
        cv::line(overlay, { 0,anchor.y }, { plotsize.width - 1,anchor.y }, anchorColor, 1, cv::LINE_AA);
        cv::rectangle(overlay, anchor, current, anchorColor, 1, cv::LINE_AA);
    }
    return overlay;
}

cv::Point HistoView::convertWindowToImageCoordinates(const cv::Point& point) const {
    return {binAt(point), static_cast<int>(std::min<std::size_t>(
                              populationAt(point), static_cast<std::size_t>(std::numeric_limits<int>::max())))};
}

cv::Point HistoView::convertImageToWindowCoordinates(const cv::Point& point) const {
    return {cvRound(point.x * pixelsPerUnit.x), plotsize.height - 1 - cvRound(point.y * pixelsPerUnit.y)};
}

void HistoView::onMouseMove() {
    setTitleAddOn("  bin/population: (" + std::to_string(convertWindowToImageCoordinates(getMouseCurrentPosition()).x) +
                  ", " + std::to_string(convertWindowToImageCoordinates(getMouseCurrentPosition()).y) + ")");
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
        if (firstBin == lastBin) setThreshold(firstBin);
        else setHysteresis(firstBin, lastBin);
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
    case SelectionBehavior::BoxHysteresis:
        //setHysteresis(firstBin, lastBin);
        //setPopulationHysteresis(firstPopulation, lastPopulation);
        selectedRange = IntensityRange{std::min(firstBin, lastBin), std::max(firstBin, lastBin)};
        selectionIsHysteresis = true;
        const std::size_t lowerPopulation = std::min(firstPopulation, maximumCount);
        const std::size_t upperPopulation = std::min(lastPopulation, maximumCount);
        selectedPopulation = PopulationRange{std::min(lowerPopulation, upperPopulation), 
            std::max(lowerPopulation, upperPopulation)};
        applyIntensitySelection();
        reportSelectedRawStatistics();
        break;
    }
    ViewBase::onLeftDragDone();
}

int HistoView::binAt(const cv::Point& point) const noexcept {
    //return std::clamp(cvRound(point.x / std::max(1.0, pixelsPerUnit.x)), 0, 255);
    const double scale = pixelsPerUnit.x > 0.0 ? pixelsPerUnit.x : 1.0;
    return std::clamp(cvRound(point.x / scale), 0, 255);
}

std::size_t HistoView::populationAt(const cv::Point& point) const noexcept {
    //const double count = (plotsize.height - 1 - point.y) / std::max(1.0, pixelsPerUnit.y);
    const double scale = pixelsPerUnit.y > 0.0 ? pixelsPerUnit.y : 1.0;
    const double count = (plotsize.height - 1 - point.y) / scale;
    if (count <= 0.0) return 0;
    return std::min(maximumCount, static_cast<std::size_t>(std::llround(count)));
}

int HistoView::goModal(ImageView& view) {
    associatedView = &view;
    synchronizeViewOptions(view);
    setHistogramImage(view.getViewportImage());
    return ImageView::goModal(view.getViewportImage());
}
int HistoView::goModal(const cv::Mat& image) {
    setHistogramImage(image);
    return ImageView::goModal(image);
}

void HistoView::startModeless(ImageView& view) {
    associatedView = &view;
    synchronizeViewOptions(view);
    const cv::Mat image = view.getViewportImage();
    setHistogramImage(image);
    ImageView::startModeless(image);
}
void HistoView::startModeless(const cv::Mat& image) {
    setHistogramImage(image);
    ImageView::startModeless(image);
}

void HistoView::updateModeless(ImageView& view) {
    if (!isActive() || !view.isActive()) return;
    const bool viewportChanged = view.hasViewportChanged();
    const bool optionsChanged = view.hasViewOptionChanged();
    if (viewportChanged || optionsChanged) {
        synchronizeViewOptions(view);
        const cv::Mat image = view.getViewportImage();
        setHistogramImage(image);
        ImageView::updateModeless(image, false);
    } else ImageView::updateModeless(cv::Mat(), false);
}

int HistoView::updateModeless(const cv::Mat& image) {
    if (!image.empty())
        setHistogramImage(image);
    return ImageView::updateModeless(image);
}

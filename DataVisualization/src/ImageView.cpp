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
            output << pixel[channel];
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
        case CV_16F: {
            std::ostringstream output;
            output << std::setprecision(10);
            const cv::float16_t* const pixel = image.ptr<cv::float16_t>(point.y) + point.x * image.channels();
            if (image.channels() > 1)
                output << '[';
            for (int channel = 0; channel < image.channels(); ++channel) {
                if (channel != 0)
                    output << ", ";
                output << static_cast<float>(pixel[channel]);
            }
            if (image.channels() > 1)
                output << ']';
            return output.str();
        }
        default:
            return "<unsupported depth>";
        }
    }
} // namespace

ImageView::ImageView(const std::string& windowHandle) : ViewBase(windowHandle) {
    if (cv::getVersionMajor() >= 4 && cv::getVersionMinor() >= 5)
        builtinColormapCount = 22;
    setSpectrumColorMap(cv::COLORMAP_JET);
    _viewOptionChange = false;
}

void ImageView::setShowValueSpectrum(bool show) {
    if (_showSpectrum == show) return;
    _showSpectrum = show;
    _viewOptionChange = true;
    invalidateView();
}

void ImageView::setSpectrumColorMap(int colormap, bool reverse) {
    colormap = std::clamp(colormap, 0, builtinColormapCount);
    cv::Mat ramp(256, 1, CV_8UC1);
    for (int i = 0; i < 256; ++i)
        ramp.at<uchar>(i, 0) = static_cast<uchar>(reverse ? 255 - i : i);
    cv::Mat map;
    cv::applyColorMap(ramp, map, colormap);
    setSpectrumColorMap(map);
}

void ImageView::setSpectrumColorMap(const cv::Mat& colormap) {
    if (colormap.type() != CV_8UC3 || colormap.total() != 256) return;
    cv::Mat normalized = colormap.reshape(3, 256).clone();           ////Why??
    if (!customColormap.empty() && cv::norm(normalized, customColormap, cv::NORM_INF) == 0.0) return;
    customColormap = normalized;
    _viewOptionChange = true;
    invalidateView();
}

void ImageView::setViewInColor(bool viewAsColor) {
    if (_viewAsColor == viewAsColor) return;
    _viewAsColor = viewAsColor;
    _viewOptionChange = true;
    invalidateView();
}

void ImageView::setViewInColorAsOriginal() {
    setViewInColor(!orig.empty() && orig.channels() >= 3);
}

void ImageView::setKeepAspect(bool keep) {
    if (_aspectLocked == keep) return;
    _aspectLocked = keep;
    if (!orig.empty()) {
        fitPlotToViewport();
        invalidateView();
    }
}

void ImageView::setMaximumWindowSize(cv::Size size) {
    if (size.width <= 0 || size.height <= 0) return;
    maxplotsize = size;
    if (!orig.empty()) fitPlotToViewport();
    invalidateView();
}

bool ImageView::hasAssociatedRawData() const noexcept {
    return pdata != nullptr && !pdata->empty();
}

const cv::Mat* ImageView::getAssociatedRawData() const noexcept {
    return hasAssociatedRawData() ? pdata : nullptr;
}

void ImageView::clearRightSelection() {
    clear(rightSelectionHistory);
    clear(rightSelectionRedo);
    invalidateView();
}

bool ImageView::printRawSelectionStatistics(std::ostream& output) const {
    if (pdata == nullptr || pdata->empty() || pdata->dims != 2 || viewport.empty()) {
        output << "Raw selection statistics unavailable: no compatible raw matrix is associated.\n";
        return false;
    }

    const cv::Rect requested = rightSelectionHistory.empty() ? viewport : rightSelectionHistory.top();
    const cv::Rect rawBounds(0, 0, pdata->cols, pdata->rows);
    const cv::Rect selection = requested & rawBounds;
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
        cv::Scalar mean;
        cv::Scalar standardDeviation;
        double minimum{};
        double maximum{};
        cv::minMaxLoc(channel, &minimum, &maximum);
        cv::meanStdDev(channel, mean, standardDeviation);
        output << "  channel " << channelIndex << ": mean=" << std::setprecision(10) << mean[0]
               << " stddev=" << standardDeviation[0] << " min=" << minimum << " max=" << maximum << '\n';
    }
    return true;
}

cv::Mat ImageView::getSpectrumColorMap() const {
    return customColormap.clone();
}
cv::Rect ImageView::getCurrentRightSelectRect() const {
    return rightSelectionHistory.empty() ? cv::Rect{} : rightSelectionHistory.top();
}
cv::Mat ImageView::getViewImage() const {
    return viewCache.empty() ? buildBaseView() : viewCache.clone();
}
cv::Mat ImageView::getViewportImage() const {
    return orig.empty() || viewport.empty() ? cv::Mat{} : orig(viewport).clone();
}

bool ImageView::hasViewportChanged() {
    const bool changed = _viewportChange;
    _viewportChange = false;
    return changed;
}
bool ImageView::hasViewOptionChanged() {
    const bool changed = _viewOptionChange;
    _viewOptionChange = false;
    return changed;
}

cv::Point ImageView::convertWindowToImageCoordinates(const cv::Point& point) const {
    if (viewport.empty() || plotsize.width <= 0 || plotsize.height <= 0) return {};
    return { viewport.x + point.x * viewport.width / plotsize.width,
    viewport.y + point.y * viewport.height / plotsize.height };
}

cv::Point ImageView::convertImageToWindowCoordinates(const cv::Point& point) const {
    if (viewport.empty()) return {};
    return { (point.x - viewport.x) * plotsize.width / viewport.width,
    (point.y - viewport.y) * plotsize.height / viewport.height };
}

cv::Mat ImageView::buildBaseView() const {
    if (orig.empty() || viewport.empty() || plotsize.width <= 0 || plotsize.height <= 0)
        return {};
    cv::Mat resized;
    cv::resize(orig(viewport), resized, plotsize, 0.0, 0.0, cv::INTER_NEAREST);
    // if (orig.channels() != 1 || !_viewAsColor)
    //     return resized;
    cv::Mat view;
    if (orig.channels() != 1 || !_viewAsColor) {
        view = resized;
    } else {
        cv::applyColorMap(resized, view, customColormap);
        if (_showSpectrum) {
            const int spectrumWidth = std::max(5, plotsize.width / 40);
            cv::Mat output(plotsize.height, plotsize.width + spectrumWidth, CV_8UC3);
            view.copyTo(output(cv::Rect(0, 0, view.cols, view.rows)));
            cv::Mat ramp(plotsize.height, spectrumWidth, CV_8UC1);
            for (int y = 0; y < ramp.rows; ++y)
                ramp.row(y).setTo(cv::Scalar(255 - (255 * y) / std::max(1, ramp.rows - 1)));
            cv::applyColorMap(ramp, output(cv::Rect(plotsize.width, 0, spectrumWidth, plotsize.height)),
                              customColormap);
            view = output;
        }
    }
    drawPersistentRightSelection(view);

    return view;
//    cv::Mat colored;
//    cv::applyColorMap(resized, colored, customColormap);
//    if (!_showSpectrum) return colored;
//
//    const int spectrumWidth = std::max(5, plotsize.width / 40);
//    cv::Mat output(plotsize.height, plotsize.width + spectrumWidth, CV_8UC3);
//    colored.copyTo(output(cv::Rect(0, 0, colored.cols, colored.rows)));
//    cv::Mat ramp(plotsize.height, spectrumWidth, CV_8UC1);
//    for (int y = 0; y < ramp.rows; ++y)
//        ramp.row(y).setTo(cv::Scalar(255 - (255 * y) / std::max(1, ramp.rows - 1)));
//    cv::applyColorMap(ramp, output(cv::Rect(plotsize.width, 0, spectrumWidth, plotsize.height)), customColormap);
//    return output;
}

void ImageView::drawPersistentRightSelection(cv::Mat& view) const {
    if (rightSelectionHistory.empty() || view.empty())
        return;
    const cv::Rect imageSelection = rightSelectionHistory.top();
    const cv::Rect windowSelection(convertImageToWindowCoordinates(imageSelection.tl()),
                                   convertImageToWindowCoordinates(imageSelection.br()));
    const cv::Rect plotBounds(0, 0, plotsize.width, plotsize.height);
    const cv::Rect visibleSelection = windowSelection & plotBounds;
    if (!visibleSelection.empty())
        cv::rectangle(view, visibleSelection, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

cv::Mat ImageView::buildOverlay() const {
    cv::Mat overlay = ViewBase::buildOverlay();
    if (_lDragging && !overlay.empty())
        cv::rectangle(overlay, cv::Rect(_lbtnLanding, _currPos) & cv::Rect(0, 0, plotsize.width, plotsize.height), cv::Scalar(255, 255, 255));
    if (_rDragging && !overlay.empty())
        cv::rectangle(overlay, cv::Rect(_rbtnLanding, _currPos) & cv::Rect(0, 0, plotsize.width, plotsize.height), cv::Scalar(0, 255, 255));
    return overlay;
}

cv::Rect ImageView::clippedImageRectangle(const cv::Point& first, const cv::Point& second) const {
    if (orig.empty()) return {};
    const cv::Point a = convertWindowToImageCoordinates(first);
    const cv::Point b = convertWindowToImageCoordinates(second);
    const cv::Rect raw(cv::Point(std::min(a.x, b.x), std::min(a.y, b.y)), cv::Point(std::max(a.x, b.x) + 1, std::max(a.y, b.y) + 1));
    return raw & cv::Rect(0, 0, orig.cols, orig.rows);
}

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
        _viewportChange = true;
        fitPlotToViewport();
        invalidateView();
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
        printRawSelectionStatistics(std::cout);
        invalidateView();
    }
    ViewBase::onRightDragDone();
}

void ImageView::onLeftClick() { ViewBase::onLeftClick(); }

void ImageView::onRightClick() { 
    if (pdata != nullptr && !rightClicks.empty()) {
        const cv::Point coordinate = rightClicks.back();
        setTitleAddOn("  Click: " + toString(coordinate) + " = " + formatRawValue(*pdata, coordinate));
    }
    ViewBase::onRightClick(); 
}

void ImageView::fitPlotToViewport() {
    plotsize = maxplotsize;
    if (_aspectLocked && !viewport.empty()) {
        const double scale = std::min(static_cast<double>(maxplotsize.width) / viewport.width, static_cast<double>(maxplotsize.height) / viewport.height);
        plotsize = { std::max(1,cvRound(viewport.width * scale)),std::max(1,cvRound(viewport.height * scale)) };
    }
    if (isActive()) cv::resizeWindow(_handle, plotsize);
}

void ImageView::resetBuffers() {
    viewport = { 0,0,orig.cols,orig.rows };
    clear(leftSelectionHistory);
    clear(leftSelectionRedo);
    clear(rightSelectionHistory);
    clear(rightSelectionRedo);
    fitPlotToViewport();
}

bool ImageView::undoLeft() {
    if (leftSelectionHistory.empty()) return false;
    leftSelectionRedo.push(viewport);
    viewport = leftSelectionHistory.top();
    leftSelectionHistory.pop();
    _viewportChange = true;
    fitPlotToViewport();
    invalidateView();
    return true;
}
bool ImageView::redoLeft() {
    if (leftSelectionRedo.empty()) return false;
    leftSelectionHistory.push(viewport);
    viewport = leftSelectionRedo.top();
    leftSelectionRedo.pop();
    _viewportChange = true;
    fitPlotToViewport();
    invalidateView();
    return true;
}
bool ImageView::undoRight() {
    if (rightSelectionHistory.empty()) return false;
    rightSelectionRedo.push(rightSelectionHistory.top());
    rightSelectionHistory.pop();
    return true;
}
bool ImageView::redoRight() {
    if (rightSelectionRedo.empty()) return false;
    rightSelectionHistory.push(rightSelectionRedo.top());
    rightSelectionRedo.pop();
    return true;
}

void ImageView::associateRawData(const cv::Mat* rawData) {
    pdata = rawData != nullptr && !rawData->empty() ? rawData : nullptr;
}

void ImageView::clearRawDataAssociation() noexcept {
    pdata = nullptr;
}

int ImageView::goModal(const cv::Mat& image) {
    if (image.empty() && orig.empty()) return -1;
    startModeless(image);
    int key = -1;
    while (isActive() && key == -1) key = updateModeless();
    endModeless();
    return key;
}

void ImageView::startModeless(const cv::Mat& image, bool initialDraw) {
    if (isActive()) return;
    if (!image.empty()) {
        orig = image.clone();
        setViewInColorAsOriginal();
        resetBuffers();
    }
    if (orig.empty()) return;
    cv::namedWindow(_handle, cv::WINDOW_NORMAL);
    markWindowCreated(true);
    cv::setWindowTitle(_handle, _title);
    cv::setMouseCallback(_handle, _processMouse ? mouseCallback : nullptr, _processMouse ? this : nullptr);
    fitPlotToViewport();
    if (initialDraw) {
        invalidateView();
        updateView();
    }
}

int ImageView::updateModeless(const cv::Mat& image, bool processKeyboard) {
    if (!isActive()) return -1;
    if (!image.empty()) {
        orig = image.clone();
        resetBuffers();
        _viewportChange = true;
        invalidateView();
    }
    fireMouseEvents();
    if (_redrawBase || _redrawOverlay || _lDragging || _rDragging) updateView();
    return processKeyboard ? cv::waitKey(10) : -1;
}

int ImageView::endModeless() {
    if (!isActive()) return -1;
    const int key = cv::waitKey(1);
    cv::destroyWindow(_handle);
    markWindowCreated(false);
    _redrawBase = _redrawOverlay = _mouseMoved = _lDragging = _rDragging = false;
    _lDraggingDone = _rDraggingDone = _lClick = _rClick = false;
    return key;
}

//ImageView::ImageView(const std::string& wndHandle)
//    : title(wndHandle)
//    , handle(wndHandle)
//    , _trackMouse(false)
//    , _showMouseTracking(false)
//    , maxplotsize(cv::Size(1600, 900))
//    , plotsize(cv::Size(1600, 900))
//    , isModal(false)
//    , aspectLocked(false)
//    , _viewAsColor(false)
//    , _showSpectrum(false)
//    , redrawBase(false)
//    , redrawOverlay(false)
//    , mouseMoved(false)
//    , lDragging(false)
//    , rDragging(false)
//    , lClick(false)
//    , rClick(false)
//    , _viewportChange(false)
//    , _viewOptionChange(false)
//{
//    customColormap.create(256, 1, CV_8UC3);
//    setSpectrumColorMap(0);
//}
//
//ImageView::~ImageView() {
//
//}
//void ImageView::_mcb(int e, int x, int y, int f, void* p) {
//    ImageView* pw = (ImageView*)p;
//    if (pw->_trackMouse) {
//        cv::Point pt(x, y);
//        cv::Point pti(pw->convertWindowToImageCoordinates(pt));
//        if (e == cv::EVENT_MOUSEMOVE) {
//            if (pw->_showMouseTracking) {  //Mouse location debug output on window title
//                cv::setWindowTitle(pw->handle, pw->title + " RAW: " + toString(pt) + " IMG: " + toString(pti));
//            }
//            else {  //Standard setting for descendant notification
//                pw->mouseMoved = true;
//            }
//            pw->currPos = pt;
//        }
//        else if (e == cv::EVENT_LBUTTONDOWN) {
//            pw->lbtnLanding = pt;
//            pw->lDraggingDone = false;
//            pw->lDragging = true;
//        }
//        else if (e == cv::EVENT_LBUTTONUP) {
//            pw->lDragging = false;
//            pw->redrawBase = true;
//            cv::Rect lrcti(normrect(pw->convertWindowToImageCoordinates(pw->lbtnLanding), pti));
//            if (lrcti.x < 0) lrcti.x = 0;
//            if (lrcti.y < 0) lrcti.y = 0;
//            if (lrcti.br().x >= pw->orig.cols) lrcti.width -= lrcti.br().x - pw->orig.cols + 1;
//            if (lrcti.br().y >= pw->orig.rows) lrcti.height -= lrcti.br().y - pw->orig.rows + 1;
//            //std::cout << pw->getTitle() << ": lrcti [" << lrcti.x << "," << lrcti.y << "," << lrcti.width << "," << lrcti.height << ":=" << toString(lrcti) << "\n";
//            if (lrcti.width >= 0 && lrcti.height >= 0) {
//                if (lrcti.width < 3 && lrcti.height < 3) {
//                    pw->lptLst.push_back(pt);
//                    pw->lClick = true;
//                }
//                else {
//                    while (!pw->lselectBuff.empty()) pw->lselectBuff.pop();
//                    pw->lselectHist.push(pw->viewport);
//                    pw->viewport = lrcti;
//                    pw->_viewportChange = true;
//                    pw->lDraggingDone = true;
//                }
//            }
//        }
//        else if (e == cv::EVENT_RBUTTONDOWN) {
//            pw->rbtnLanding = pt;
//            pw->rDraggingDone = false;
//            pw->rDragging = true;
//        }
//        else if (e == cv::EVENT_RBUTTONUP) {
//            //cv::Rect rrct(normrect(pw->rbtnLanding, pti));
//            pw->rDragging = false;
//            cv::Rect rrcti(normrect(pw->convertWindowToImageCoordinates(pw->rbtnLanding), pti));
//            if (rrcti.x < 0) rrcti.x = 0;
//            if (rrcti.y < 0) rrcti.y = 0;
//            if (rrcti.br().x >= pw->orig.cols) rrcti.width -= rrcti.br().x - pw->orig.cols + 1;
//            if (rrcti.br().y >= pw->orig.rows) rrcti.height -= rrcti.br().y - pw->orig.rows + 1;
//            if (rrcti.width >= 0 && rrcti.height >= 0) {
//                if (rrcti.width < 3 && rrcti.height < 3) {
//                    pw->rptLst.push_back(pt);
//                    pw->rClick = true;
//                }
//                else {
//                    while (!pw->rselectBuff.empty()) pw->rselectBuff.pop();
//                    pw->rselectHist.push(rrcti);
//                    pw->rDraggingDone = true;
//                }
//            }
//        }
//    }
//}
//
//cv::Mat ImageView::buildBaseView() const {
//    cv::Mat view;
//    if (orig.channels() == 1 && _viewAsColor) {
//        if (_showSpectrum) {
//            cv::Mat specgray(plotsize.height, (plotsize.width > 200 ? plotsize.width / 40 : 5), CV_8UC1);
//            for (int i = 0; i < specgray.rows; ++i) {
//                double pxval = 255.0 * i / specgray.rows;
//                cv::line(specgray, { 0,specgray.rows - i - 1 }, { specgray.cols - 1,specgray.rows - i - 1 }, { pxval });
//            }
//            view.create(plotsize.height, plotsize.width + specgray.cols, CV_8UC3);
//            cv::applyColorMap(specgray, view({ plotsize.width,0,specgray.cols,specgray.rows }), customColormap);
//        }
//        else view.create(plotsize, CV_8UC3);
//        cv::Mat viewplot;
//        cv::resize(orig(viewport), viewplot, plotsize);
//        cv::applyColorMap(viewplot, view({ 0,0,viewplot.cols,viewplot.rows }), customColormap);
//    }
//    else
//        cv::resize(orig(viewport), view, plotsize);
//    return view;
//}
//
//cv::Mat ImageView::buildOverlay() const {
//    cv::Mat over = viewCache.clone();
//    cv::rectangle(over, normrect(lbtnLanding, currPos), cv::Scalar(255, 255, 255));
//    return over;
//}
//
//void ImageView::updateView() {
//    if (!isActive()) return;
//    if (redrawBase) viewCache = buildBaseView();
//    redrawBase = false;
//
//    if (redrawOverlay) cv::imshow(handle, buildOverlay());
//    else cv::imshow(handle, viewCache);
//    //updateView(redraw, lDragging);
//    //redraw = false;
//}
//
//void ImageView::fireMouseEvents() {
//    if (mouseMoved) onMouseMove();
//    if (lClick) onLeftClick();
//    if (lDraggingDone) onLeftDragDone();
//    if (rClick) onRightClick();
//    if (rDraggingDone) onRightDragDone();
//}
//
//void ImageView::resetBuffers() {
//    viewport = cv::Rect(0, 0, orig.cols, orig.rows);
//    while (!lselectHist.empty()) lselectHist.pop();
//    while (!lselectBuff.empty()) lselectBuff.pop();
//    while (!rselectHist.empty()) rselectHist.pop();
//    while (!rselectBuff.empty()) rselectBuff.pop();
//    plotsize = maxplotsize;
//}
//
//cv::Rect ImageView::getCurrentRightSelectRect() const {
//    if (rselectHist.empty()) return cv::Rect();
//    return rselectHist.top();
//}
//
//void ImageView::setTitle(const std::string& wndTitle) {
//    title = wndTitle;
//    if (isActive()) cv::setWindowTitle(handle, title);
//}
//
//void ImageView::setTitleAddOn(const std::string& addon) const {
//    if (isActive()) cv::setWindowTitle(handle, title + addon);
//}
//
////void ImageView::setShowValueSpectrum(bool show) {
////    if (show != _showSpectrum) {
////        _viewOptionChange = true;
////        redrawBase = true;
////    }
////    _showSpectrum = show;
////}
//
//void ImageView::setSpectrumColorMap(int colormap, bool reverse) {
//    colormap = std::abs(colormap) % cv::COLORMAP_DEEPGREEN;
//    cv::Mat specgray(256, 1, CV_8UC1), spectrum;
//    for (uint i = 0; i < 256; i++) specgray.at<uchar>(i) = (uchar)(reverse ? (255 - i) : i);
//    cv::applyColorMap(specgray, spectrum, colormap);
//    setSpectrumColorMap(spectrum);
//}
//
//void ImageView::setSpectrumColorMap(cv::Mat colormap) {
//    if (colormap.empty() || colormap.rows != 256) return;
//    bool isnew = true;
//    for (int c = 0; c < 256; c++) {
//        if (colormap.at<cv::Vec3b>(c) != customColormap.at<cv::Vec3b>(c)) {
//            isnew = false;
//            customColormap.at<cv::Vec3b>(c) = colormap.at<cv::Vec3b>(c);
//        }
//    }
//    if (!isnew) {
//        _viewOptionChange = true;
//        //invalidateView();
//    }
//}
//
//void ImageView::setViewInColor(bool viewAsColor) {
//    if (viewAsColor != _viewAsColor) {
//        _viewOptionChange = true;
//        redraw = true;
//    }
//    _viewAsColor = viewAsColor;
//}
//
//void ImageView::setViewInColorAsOriginal() {
//    if (_viewAsColor != (orig.channels() >= 3)) {
//        _viewOptionChange = true;
//        redraw = true;
//    }
//    _viewAsColor = (orig.channels() >= 3);
//}
//
//void ImageView::setMouseInputProcessing(bool processMouseInput, bool showCoordinates) {
//    _showMouseTracking = showCoordinates;
//    _trackMouse = processMouseInput || showCoordinates;
//}
//
//bool ImageView::undoLeft() {
//    if (!lselectHist.empty()) {
//        lselectBuff.push(viewport);
//        viewport = lselectHist.top();
//
//        lselectHist.pop();
//        _viewportChange = true;
//        redraw = true;
//        return true;
//    }
//    return false;
//}
//bool ImageView::redoLeft() {
//    if (!lselectBuff.empty()) {
//        lselectHist.push(viewport);
//        viewport = lselectBuff.top();
//
//        lselectBuff.pop();
//        _viewportChange = true;
//        redraw = true;
//        return true;
//    }
//    return false;
//}
//bool ImageView::undoRight() {
//    if (!rselectHist.empty()) {
//        rselectBuff.push(rselectHist.top());
//        rselectHist.pop();
//        return true;
//    }
//    return false;
//}
//bool ImageView::redoRight() {
//    if (!rselectBuff.empty()) {
//        rselectHist.push(rselectBuff.top());
//        rselectBuff.pop();
//        return true;
//    }
//    return false;
//}
//
//bool ImageView::hasViewportChanged() {
//    if (_viewportChange) {
//        _viewportChange = false;
//        return true;
//    }
//    return false;
//}
//
//bool ImageView::hasViewOptionChanged() {
//    if (_viewOptionChange) {
//        _viewOptionChange = false;
//        return true;
//    }
//    return false;
//}
//
//int ImageView::goModal(cv::Mat img) {
//    if (orig.empty() && img.empty()) return -1;
//    isModal = true;
//    if (img.empty()) startModeless();
//    else startModeless(img);
//    int kk = -1;
//    do {
//        kk = updateModeless();
//    } while (kk == -1);
//    endModeless();
//    isModal = false;
//    return kk;
//}
//
//void ImageView::startModeless(cv::Mat img, bool doInitDraw) {
//    if (!isActive() && (!img.empty() || !orig.empty())) {
//        redraw = _viewportChange = _viewOptionChange = false;
//        cv::namedWindow(handle, cv::WINDOW_NORMAL);
//        if (_trackMouse && orig.empty()) cv::setMouseCallback(handle, _mcb, this);
//        if (!img.empty()) {
//            orig = img;
//            setViewInColorAsOriginal();
//            resetBuffers();
//        }
//        cv::setWindowTitle(handle, title);
//        if (doInitDraw) {
//            redraw = true;
//            updateView();
//        }
//    }
//}
//int ImageView::updateModeless(cv::Mat img, bool procKeyboard) {
//    if (isActive()) {
//        if (!img.empty()) {
//            orig = img;
//            resetBuffers();
//            _viewportChange = true;
//            redraw = true;
//            updateView();
//        }
//        else if (redraw || lDragging) {
//            updateView();
//        }
//        fireMouseEvents();
//        if (procKeyboard) return cv::waitKey(10);
//    }
//    return -1;
//}
//int ImageView::endModeless() {
//    int kk = -1;
//    if (isActive()) {
//        kk = cv::waitKey(10);
//        cv::destroyWindow(handle);
//    }
//    redraw = _viewOptionChange = _viewportChange = mouseMoved = false;
//    lDragging = lDraggingDone = lClick = rDragging = rDraggingDone = rClick = false;
//    return kk;
//}

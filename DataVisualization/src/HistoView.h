#pragma once
#include <array>
#include <iosfwd>
#include <optional>

#include "ImageView.h"

class HistoView final : public ImageView {

public:
    struct IntensityRange {
        int lower{ 0 };
        int upper{ 255 };
    };
    struct PopulationRange {
        std::size_t lower{ 0 };
        std::size_t upper{ 0 };
    };
    enum class SelectionBehavior {
        AutoIntensity,         // click=threshold, drag=intensity hysteresis
        IntensityThreshold,
        IntensityHysteresis,
        PopulationThreshold,
        PopulationHysteresis,
        BoxHysteresis
    };

    explicit HistoView(const std::string& windowHandle = "histoviewwindow");

    void setBackgroundColor(cv::Scalar color = cv::Scalar());
    cv::Scalar getBackgroundColor() const noexcept { return backgroundColor; }
    void setSolidForegroundColor(cv::Scalar color = cv::Scalar(255, 255, 255));
    cv::Scalar getSolidForegroundColor() const noexcept { return foregroundColor; }
    void setThickness(int value = 3);
    int getThickness() const noexcept { return thickness; }
    void drawConnectingLines(bool connected = true);
    bool isConnectedByLines() const noexcept { return !drawDots; }

    // A click selects [threshold, 255]; a drag selects an inclusive band.
    // When false, the selected range is gray and its complement is colorized.
    void setColorSelectedRange(bool colorSelected = true);
    bool isColoringSelectedRange() const noexcept { return colorSelectedRange; }
    void setThreshold(int bin);
    void setHysteresis(int lowerBin, int upperBin);
    void setPopulationThreshold(std::size_t count);
    void setPopulationHysteresis(std::size_t lowerCount, std::size_t upperCount);
    void setSelectionBehavior(SelectionBehavior behavior) noexcept { selectionBehavior = behavior; }
    SelectionBehavior getSelectionBehavior() const noexcept { return selectionBehavior; }
    void clearIntensitySelection();
    void clearPopulationSelection();
    void clearSelections();
    bool hasIntensitySelection() const noexcept { return selectedRange.has_value(); }
    bool hasPopulationSelection() const noexcept { return selectedPopulation.has_value(); }
    bool hasHysteresisSelection() const noexcept { return selectedRange.has_value() && selectionIsHysteresis; }
    std::optional<IntensityRange> getIntensitySelection() const noexcept { return selectedRange; }
    std::optional<PopulationRange> getPopulationSelection() const noexcept { return selectedPopulation; }
    // Prints raw data statistics for display pixels included by the current
    // histogram selection. The associated ImageView must provide raw data.
    bool printSelectedRawStatistics(std::ostream& output) const;

    int goModal(ImageView& view);
    int goModal(const cv::Mat& image = cv::Mat());
    void startModeless(ImageView& view);
    void startModeless(const cv::Mat& image = cv::Mat());
    void updateModeless(ImageView& view);
    int updateModeless(const cv::Mat& image = cv::Mat());

protected:
    cv::Mat buildBaseView() const override;
    cv::Mat buildOverlay() const override;
    cv::Point convertWindowToImageCoordinates(const cv::Point& point) const override;
    cv::Point convertImageToWindowCoordinates(const cv::Point& point) const override;
    void onMouseMove() override;
    void onLeftDragDone() override;

private:
    std::array<std::size_t, 256> histogram{};
    cv::Mat histogramSource;
    std::size_t maximumCount{ 0 };
    cv::Scalar backgroundColor{ 0,0,0 };
    cv::Scalar foregroundColor{ 255,255,255 };
    bool drawDots{ false };
    int thickness{ 3 };
    cv::Point2d pixelsPerUnit{ 1.0,1.0 };
    std::optional<IntensityRange> selectedRange;
    std::optional<PopulationRange> selectedPopulation;
    bool selectionIsHysteresis{ false };
    bool colorSelectedRange{ true };
    SelectionBehavior selectionBehavior{ SelectionBehavior::AutoIntensity };
    cv::Mat sourceColormap;
    cv::Mat lastAppliedColormap;
    ImageView* associatedView{ nullptr }; // non-owning; owner must outlive this view

    void computeHistogram(const cv::Mat& image);
    void synchronizeViewOptions(const ImageView& view);
    void setHistogramImage(const cv::Mat& image);
    bool isColorizedBin(int bin) const noexcept;
    bool isSelectedBin(int bin) const noexcept;
    int binAt(const cv::Point& point) const noexcept;
    std::size_t populationAt(const cv::Point& point) const noexcept;
    cv::Mat buildSelectionColorMap() const;
    void applyIntensitySelection();
    void reportSelectedRawStatistics() const;
};

//#include "ImageView.h"
//
//class HistoView : public ImageView {
//private:
//    template<typename T>
//    struct Hysteresis {
//        T lower;
//        T upper;
//    };
//
//    size_t hst[256];
//    int maxlocn;
//    cv::Scalar bgcolor;
//    cv::Scalar fgcolor;
//    bool drawDots;
//    int thickness;
//    cv::Point2d per;
//
//    std::vector<Hysteresis<int>> hysBin;
//    std::vector<Hysteresis<size_t>> hysPop;
//
//protected:
//    void computeHistogramView(cv::Mat img) {
//        for (int i = 0; i < 256; i++) hst[i] = 0;
//        if (!img.empty()) {
//            for (int r = 0; r < img.rows; ++r) {
//                for (int c = 0; c < img.cols; ++c) {
//                    hst[img.at<uchar>(r, c)]++;
//                }
//            }
//            for (int i = 0; i < 256; i++) if (hst[i] > hst[maxlocn]) maxlocn = i;
//            if (hst[maxlocn] > 0) {
//                per.x = (double)plotsize.width / 256.0;
//                per.y = (double)plotsize.height / (double)hst[maxlocn];
//            }
//        }
//    }
//
//    cv::Mat buildBaseView() const override {
//        if (orig.channels() > 1) return cv::Mat();
//        cv::Mat view(plotsize, CV_8UC3, bgcolor);
//        cv::Scalar color = fgcolor;
//        if (drawDots) {
//            for (int bin = 0; bin < 256; ++bin) {
//                if (isViewInColor()) color = customColormap.at<cv::Vec3b>(bin);
//                cv::circle(view, cv::Point((int)(per.x * bin), plotsize.height - (int)(per.y * hst[bin])), thickness / 2, color, -1);
//            }
//        }
//        else {
//            for (int bin = 0; bin < 255; ++bin) {
//                cv::Point pt[2] { 
//                    {(int)(per.x *  bin     ),plotsize.height - (int)(per.y * hst[bin    ])},
//                    {(int)(per.x * (bin + 1)),plotsize.height - (int)(per.y * hst[bin + 1])} 
//                };
//                if (isViewInColor()) {
//                    cv::Vec3f fc[2];
//                    cv::LineIterator lit(view, pt[0], pt[1]);
//                    int rad = thickness / 2;
//                    for (int i = 0; i < lit.count; ++i, ++lit) {
//                        float alpha = (float)i / (lit.count - 1);
//                        cv::Vec3b blend =
//                            customColormap.at<cv::Vec3b>(bin) * (1.0f - alpha) +
//                            customColormap.at<cv::Vec3b>(bin + 1) * alpha;
//                        //cv::circle(view, lit.pos(), rad, blend, -1); //draw by circles
//                        //cv::rectangle(view, lit.pos() - cv::Point(rad, rad), lit.pos() + cv::Point(rad, rad), blend, -1); //draw by rectangles
//                        cv::line(view, lit.pos(), lit.pos(), blend, thickness); //draw by 0-length lines
//                    }
//                }
//                else cv::line(view, pt[0], pt[1], color, thickness);
//            }
//        }
//        return view;
//    }
//
//    cv::Mat buildOverlay() const {
//        cv::Mat over = viewCache.clone();
//        cv::Point mloc = getMouseCurrentPosition();
//        cv::Point pos = convertWindowToImageCoordinates(mloc);
//        cv::LineIterator hg(over, { 0,mloc.y }, { plotsize.width - 1,mloc.y });
//        for (int i = 0; i < hg.count; ++i, ++hg) {
//            if (i % 4 == 0) cv::circle(over, hg.pos(), 2, cv::Scalar(255, 255, 255), -1);
//        }
//        cv::LineIterator vg(over, { mloc.x,0 }, { mloc.x,plotsize.height - 1 });
//        for (int i = 0; i < vg.count; ++i, ++vg) {
//            if (i % 4 == 0) cv::circle(over, vg.pos(), 2, cv::Scalar(255, 255, 255), -1);
//        }
//
//        return over;
//    }
//
//    void synchronizeViewOptions(const ImageView& wnd) {
//        customColormap = wnd.getSpectrumColorMap();
//        setViewInColor(wnd.isViewInColor());
//    }
//
//    cv::Point convertWindowToImageCoordinates(const cv::Point& pt) const override {
//        return cv::Point((int)((double)pt.x / per.x), (int)((double)(plotsize.height - pt.y) / per.y));
//    }
//    cv::Point convertImageToWindowCoordinates(const cv::Point& pt) const override {
//        return cv::Point((int)((double)pt.x * per.x), plotsize.height - (int)((double)pt.y * per.y));
//    }
//
//    void onMouseMove() {
//        cv::Point pos = convertWindowToImageCoordinates(getMouseCurrentPosition());
//        setTitleAddOn("  " + toString(pos));
//        invalidateView(false, true);
//
//        ImageView::onMouseMove();
//    }
//    void onLeftClick() {
//        ImageView::onLeftClick();
//    }
//    void onRightClick() {
//        ImageView::onRightClick();
//    }
//    void onLeftDragDone() {
//        ImageView::onLeftDragDone();
//    }
//    void onRightDragDone() {
//        ImageView::onRightDragDone();
//    }
//
//public:
//
//    HistoView(const std::string& wndHandle = "opencvhistowindow")
//        : ImageView(wndHandle)
//        , bgcolor(cv::Scalar(0,0,0))
//        , fgcolor(cv::Scalar(255,255,255))
//        , thickness(3)
//        , drawDots(false)
//        , maxlocn(0)
//        , hst{}
//    {}
//    ~HistoView() {}
//
//    void setBackgroundColor(cv::Scalar backgroundColor = cv::Scalar(0, 0, 0)) {
//        if (backgroundColor != bgcolor) {
//            bgcolor = backgroundColor;
//            ImageView::invalidateView();
//        }
//    }
//    cv::Scalar getBackgroundColor() const { return bgcolor; }
//
//    void setSolidForegroundColor(cv::Scalar solidForegroundColor = cv::Scalar(255, 255, 255)) {
//        if (solidForegroundColor != fgcolor) {
//            fgcolor = solidForegroundColor;
//            if(!isViewInColor()) ImageView::invalidateView();
//        }
//    }
//    cv::Scalar getSolidForegroundColor() const { return fgcolor; }
//
//    void setThickness(int newThickness = 3) {
//        if (newThickness != thickness) {
//            thickness = newThickness;
//            ImageView::invalidateView();
//        }
//    }
//    int getThickness() const { return thickness; }
//
//    void drawConnectingLines(bool connected = true) {
//        if (connected == drawDots) {
//            drawDots = !connected;
//            ImageView::invalidateView();
//        }
//    }
//    bool isConnectedByLines() const { return !drawDots; }
//
//    int goModal(const ImageView& wnd) {
//        return ImageView::goModal(wnd.getViewportImage());
//    }
//    int goModal(cv::Mat img = cv::Mat()) {
//        return ImageView::goModal(img);
//    }
//
//    //Start as a synchronized view
//    void startModeless(const ImageView& wnd) {
//        cv::Mat vpimg = wnd.getViewportImage();
//        synchronizeViewOptions(wnd);
//        computeHistogramView(vpimg);
//        ImageView::startModeless(vpimg);
//    }
//    void startModeless(cv::Mat img = cv::Mat()) {
//        ImageView::startModeless(img);
//    }
//
//    //Update as a synchronized view
//    void updateModeless(ImageView& wnd) {
//        if (isActive() && wnd.isActive()) {
//            if (wnd.hasViewportChanged() || wnd.hasViewOptionChanged()) {
//                synchronizeViewOptions(wnd);
//                cv::Mat vpimg = wnd.getViewportImage();
//                computeHistogramView(vpimg);
//                ImageView::updateModeless(vpimg, false);
//            }
//            else ImageView::updateModeless(cv::Mat(), false);
//        }
//    }
//    void updateModeless(cv::Mat img = cv::Mat()) {
//            ImageView::updateModeless(img);
//    }
//
//    cv::Mat getViewportImage() const { return buildBaseView(); }
//    cv::Mat getViewImage() const { return buildBaseView(); }
//};
//void drawCursorGuides(bool horizontal, bool vertical, bool showValues, cv::Scalar guideColor = cv::Scalar(255, 255, 255), unsigned char guideStyle = 0xff) {
//    _drawHorizontalCursorGuide = horizontal;
//    _drawVerticalCursorGuide = vertical;
//    _showCursorGuideValues = showValues;
//    _guideColor = guideColor;
//    for (int i = 0; i < 3; i++) _guideColorv[i] = (unsigned char)guideColor[i];
//    _guideStyle = guideStyle;
//}

        //auto drawGuide = [&](const cv::Point& p1, const cv::Point& p2) {
        //    if (_guideStyle == 0xff) cv::line(view, p1, p2, _guideColor);
        //    else {
        //        cv::LineIterator it(view, p1, p2);
        //        unsigned char msk{ 0x80 };
        //        for (int i = 0; i < it.count; ++i, ++it) {
        //            if ((_guideStyle & msk) != 0) view.at<cv::Vec3b>(it.pos()) = _guideColorv;
        //            if (msk == 1) msk = 0x80;
        //            else msk >>= 1;
        //        }
        //    }
        //};
        //if (_drawHorizontalCursorGuide) drawGuide({ 0, currPos.y }, { view.cols - 1, currPos.y });
        //if (_drawVerticalCursorGuide) drawGuide({ currPos.x,0 }, { currPos.x,view.rows - 1 });


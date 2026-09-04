#pragma once
#include <stack>
#include <iosfwd>
#include <vector>

#include "ViewBase.h"



class ImageView : public ViewBase {
private:
    std::vector<cv::Point> leftClicks;
    std::vector<cv::Point> rightClicks;
    std::stack<cv::Rect> leftSelectionHistory;
    std::stack<cv::Rect> leftSelectionRedo;
    std::stack<cv::Rect> rightSelectionHistory;
    std::stack<cv::Rect> rightSelectionRedo;
    bool _aspectLocked{ false };
    bool _viewAsColor{ false };
    bool _showSpectrum{ false };
    bool _viewportChange{ false };
    bool _viewOptionChange{ false };

    int builtinColormapCount{ 21 };

    const cv::Mat* pdata{nullptr};

public:
    explicit ImageView(const std::string& windowHandle = "imageview");
    ~ImageView() override = default;

//private:
//    std::vector<cv::Point> lptLst, rptLst; //list of mouse button clicks
//    std::stack<cv::Rect> lselectHist, lselectBuff; //left mouse button drag history and buffer (undo & redo)
//    std::stack<cv::Rect> rselectHist, rselectBuff; //right ...
//
//    //bool _trackMouse; //whether to process mouse messages
//    //bool _showMouseTracking; //whether to display real-time mouse location in window title
//    bool aspectLocked; //whether to lock the aspect ratio of the current viewport
//    //bool isModal; //determines if this context is a simple modal window
//    bool _viewAsColor; //apply false-color to grayscale images (ignored if source image is already color)
//    bool _showSpectrum; //plot spectrum on right of image if displaying false-color
//    //bool redrawBasel; //internal signal for a window drawing update; rebuilds viewCache
//    //bool redrawOverlay; //internal signal to draw the current overlay on top of viewCache
//    //bool mouseMoved; //onMouseMove flag for lossy tracking
//    //bool mouseDrag; //left mouse button down but not released yet; also signals for overlay drawing operations
//
//    //The following signals are for descendant views ONLY
//    bool _viewportChange; //external signal: change due to new image or zoom (either new drag-select or undo/redo)
//    bool _viewOptionChange; //external signal: change due to view options only
//    //bool lClick;
//    //bool rClick;
//    //bool lDragging;
//    //bool lDraggingDone;
//    //bool rDragging;
//    //bool rDraggingDone;


//private:

    //mouse callback fn for OpenCV window
    //static void _mcb(int e, int x, int y, int f, void* p);

    //the window view drawing fn, meant to be overwritten in descendants for their particular views
    //this standard view supports grayscale colorization and zooming to currently left-selected viewport
    //As implemented, only handles mouse drag events, such as zooming. Descendant expected to override this
    //virtual void updateView();
    //void fireMouseEvents();

//protected:
    //coordinate conversion helpers
    //virtual inline cv::Point convertWindowToImageCoordinates(const cv::Point& pt) const {
    //    return cv::Point(viewport.x + (int)((double)pt.x / (double)plotsize.width * (double)viewport.width)
    //        , viewport.y + (int)((double)pt.y / (double)plotsize.height * (double)viewport.height));
    //}
    //virtual inline cv::Point convertImageToWindowCoordinates(const cv::Point& pt) const {
    //    return cv::Point((int)((double)(pt.x - viewport.x) / (double)viewport.width * (double)plotsize.width)
    //        , (int)((double)(pt.y - viewport.y) / (double)viewport.height * (double)plotsize.height));
    //}
    //Remnant kept in to show current attempt at aspect-aware zooming
    //void zoom() {
    //    plotsize = maxplotsize;
    //    if (aspectLocked) {
    //        double vpar = (double)viewport.width / viewport.height;
    //        if (vpar < 1.0) plotsize.width = (int)(vpar * maxplotsize.width);
    //        else if (vpar > 1.0) plotsize.height = (int)((double)maxplotsize.height / vpar);
    //    }
    //    cv::resizeWindow(handle, plotsize);
    //    updateView();
    //}

    //operations
    //an intermediary update that just allows descendants to update what they according to their own context
    //void invalidateView(bool uBase, bool uOverlay) {
    //    if (!isActive()) return;
    //    redrawBasel = uBase;
    //    redrawOverlay = uOverlay;
    //    //if (uBase) viewCache = buildBaseView();
    //    //if (uOverlay) cv::imshow(handle, buildOverlay());
    //    //else cv::imshow(handle, viewCache);
    //}

    ////descendant messaging
    //virtual void onMouseMove()     { mouseMoved = false; }
    //virtual void onLeftClick()     { lClick = false; }
    //virtual void onRightClick()    { rClick = false; }
    //virtual void onLeftDragDone()  { lDraggingDone = false; }
    //virtual void onRightDragDone() { rDraggingDone = false; }

//public:


    //void invalidateView() {
    //    redraw = true;
    //}

    //setters
    //void setTitle(const std::string& wndTitle);
    //void setTitleAddOn(const std::string& addon) const;
    void setShowValueSpectrum(bool show);
    void setSpectrumColorMap(int colormap, bool reverse = false);
    void setSpectrumColorMap(const cv::Mat& colormap);
    void setViewInColor(bool viewAsColor);
    void setViewInColorAsOriginal();
    void setKeepAspect(bool keep);
    void setMaximumWindowSize(cv::Size size);

    void associateRawData(const cv::Mat* rawData);
    void clearRawDataAssociation() noexcept;
    bool hasAssociatedRawData() const noexcept;
    const cv::Mat* getAssociatedRawData() const noexcept;
    void clearRightSelection();
    // Uses the right-drag ROI when available; otherwise, uses the viewport.
    // Returns false when no compatible raw-data ROI is available.
    bool printRawSelectionStatistics(std::ostream& output) const;

    cv::Mat getSpectrumColorMap() const;
    cv::Rect getCurrentLeftSelectRect() const noexcept { return viewport; }
    cv::Rect getCurrentRightSelectRect() const;
    cv::Mat getViewImage() const;
    cv::Mat getViewportImage() const;
    bool isKeepAspect() const noexcept { return _aspectLocked; }
    bool isShowingValueSpectrum() const noexcept { return _showSpectrum; }
    bool isViewInColor() const noexcept { return _viewAsColor; }
    bool hasViewportChanged();
    bool hasViewOptionChanged();

    bool undoLeft();
    bool redoLeft();
    bool undoRight();
    bool redoRight();
    int goModal(const cv::Mat& image = cv::Mat());
    void startModeless(const cv::Mat& image = cv::Mat(), bool initialDraw = true);
    int updateModeless(const cv::Mat& image = cv::Mat(), bool processKeyboard = true);
    int endModeless();

protected:
    cv::Mat orig; //the image in its original form
    cv::Rect viewport; //currently selected viewport
    cv::Mat customColormap; //custom colormap spectrum for false-color

    cv::Mat buildBaseView() const override;
    cv::Mat buildOverlay() const override;
    cv::Point convertWindowToImageCoordinates(const cv::Point& point) const override;
    cv::Point convertImageToWindowCoordinates(const cv::Point& point) const override;

    void onLeftDragDone() override;
    void onRightDragDone() override;
    void onLeftClick() override;
    void onRightClick() override;
    void resetBuffers();
    void fitPlotToViewport();
    cv::Rect clippedImageRectangle(const cv::Point& first, const cv::Point& second) const;
    void drawPersistentRightSelection(cv::Mat& view) const;
};

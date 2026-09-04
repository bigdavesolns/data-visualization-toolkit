#pragma once
#include <string>

#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

// Owns the HighGUI window and the inexpensive, generic part of input dispatch.
// Derived views decide what image coordinates mean and how clicks/drags are used.
class ViewBase {
public:
    explicit ViewBase(const std::string& windowHandle = "viewbasewindow");
    virtual ~ViewBase() = default;

    void setTitle(const std::string& title);
    const std::string& getTitle() const noexcept { return _title; }
    void setTitleAddOn(const std::string& addOn) const;

    void setMouseInputProcessing(bool enabled = true, bool showCoordinates = false);
    bool isMouseInputProcessing() const noexcept { return _processMouse; }
    bool isActive() const;

protected:
	std::string _title; //window title
	std::string _handle; //internal window name
    cv::Point _lbtnLanding; //LBTNDOWN location
    cv::Point _rbtnLanding; //RBTNDOWN location
    cv::Point _currPos; //ONMOUSEMOVE reported location

    bool _processMouse{ false }; //whether to process mouse messages
    bool _showMousePosition{ false }; //whether to display real-time mouse location in window title
    bool _windowCreated{ false };
    bool _redrawBase{ false }; //internal signal for a window drawing update; rebuilds viewCache
    bool _redrawOverlay{ false }; //internal signal to draw the current overlay on top of viewCache
    bool _mouseMoved{ false }; //onMouseMove flag for lossy tracking
    bool _lClick{ false };
    bool _rClick{ false };
    bool _lDoubleClick{ false };
    bool _rDoubleClick{ false };
    bool _lDragging{ false };
    bool _lDraggingDone{ false };
    bool _rDragging{ false };
    bool _rDraggingDone{ false };

    cv::Mat viewCache; //caches the plain image view
    cv::Size maxplotsize{ 1600,900 }; //maximum size of window
    cv::Size plotsize{ 1600,900 }; //current size of window (in case of keeping aspect ratio)

    static void mouseCallback(int event, int x, int y, int flags, void* userData); //mouse callback to forward messages to descendants
    virtual cv::Mat buildBaseView() const = 0;
    virtual cv::Mat buildOverlay() const;
    virtual void updateView();
    void fireMouseEvents();

    virtual cv::Point convertWindowToImageCoordinates(const cv::Point& point) const = 0;
    virtual cv::Point convertImageToWindowCoordinates(const cv::Point& point) const = 0;

    //getters
    cv::Point getMouseCurrentPosition() const noexcept { return _currPos; }
    cv::Size getPlotSize() const noexcept { return plotsize; }
    bool isLeftDragging() const noexcept { return _lDragging; }
    bool isRightDragging() const noexcept { return _rDragging; }
    //bool isActive() const { return cv::getWindowProperty(_handle, cv::WND_PROP_VISIBLE) >= 1; }

    //void invalidateView(bool uBase, bool uOverlay) {
    //    if (!isActive()) return;
    //    _redrawBase = uBase;
    //    _redrawOverlay = uOverlay;
    //    //if (uBase) viewCache = buildBaseView();
    //    //if (uOverlay) cv::imshow(handle, buildOverlay());
    //    //else cv::imshow(handle, viewCache);
    //}
    void invalidateView(bool rebuildBase = true, bool rebuildOverlay = false);
    void markWindowCreated(bool created) noexcept { _windowCreated = created; }

    //descendant messaging
    //virtual void onMouseMove() { _mouseMoved = false; }
    //virtual void onLeftClick() { _lClick = false; }
    //virtual void onRightClick() { _rClick = false; }
    //virtual void onLeftDragDone() { _lDraggingDone = false; }
    //virtual void onRightDragDone() { _rDraggingDone = false; }
    virtual void onMouseMove();
    virtual void onLeftClick();
    virtual void onRightClick();
    virtual void onLeftDoubleClick();
    virtual void onRightDoubleClick();
    virtual void onLeftDragDone();
    virtual void onRightDragDone();
};


#pragma once

#include <chrono>
#include <memory>
#include <string>

#include <opencv2/core.hpp>

class ViewBase;

// What a view needs from the window toolkit, and nothing more. ViewBase and every view derived from it draw into a
// cv::Mat and know only this file; ViewPane.h / MainWindow.h implement it with Qt. Another program (or toolkit) can
// host the same views by implementing these two classes.
//
//      ImageView, HistoView, PlotView, ...  ->  ViewBase  ->  ViewSurface  <-  ViewPane    (one pane per view)
//                                              ViewManager ->  ViewHost    <-  MainWindow  (makes the panes)
//
// In the other direction, the toolkit side calls ViewBase::handleMouse(), ViewBase::setPaneSize() and
// ViewBase::queueKey().
class ViewSurface {
public:
    virtual ~ViewSurface() = default;

    virtual void show() = 0;
    virtual void hide() = 0;
    virtual bool isShown() const = 0; // false once hidden or closed by the user; true while behind another tab
    virtual cv::Size size() const = 0;

    virtual void setTitle(const std::string& title) = 0;
    virtual void setReadout(const std::string& text) = 0; // a passing remark, e.g. the position under the mouse
    virtual void setUserClosable(bool closable) = 0;

    // Shows 'frame' (8-bit BGR), copying it. A frame of the pane's size or smaller appears pixel for pixel, centred;
    // a larger one is scaled down to fit.
    virtual void present(const cv::Mat& frame) = 0;

    // Handles pending window events, waiting up to 'wait' for one. Only for ViewBase::runWithProgress(), which keeps
    // the program's windows alive while it waits for the work.
    virtual void processEvents(std::chrono::milliseconds wait) = 0;
};

class ViewHost {
public:
    virtual ~ViewHost() = default;
    virtual std::unique_ptr<ViewSurface> createSurface(ViewBase& view) = 0; // hidden at first
};
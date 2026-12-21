#pragma once

#include <iosfwd>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "FloatingWindow.h"

// The parts every view shares: one HighGUI window, its title, its mouse input, cached drawing, and a list of floating
// windows (caption, status, legends, ...) drawn over the content.
//
// Lifetime. A view is created closed. open() creates the window (if canOpen() agrees) and close() destroys it; the
// view keeps its state in between, so it can be closed and reopened at will. A ViewManager calls update() on every open
// view many times a second; that is where mouse events are delivered (the on...() hooks) and the window is redrawn.
// Views are neither copyable nor movable, since the window's mouse callback points at the view.
//
// Drawing. buildBaseView() draws the content; the floating windows go on top of it and the result is cached. While
// something changes quickly (a drag, a cursor guide) buildOverlay() draws over a copy of the cache instead of
// redrawing everything. invalidateView() asks for either on the next update(). renderView() hands out the picture as
// shown (content and floating windows), e.g. for a report.
//
// Floating windows. Any view can add FloatingWindow objects (addFloatingWindow) and lays them out over
// floatingArea(): docked ones by dock (see layoutFloatingWindows), placed ones at their coordinates, on top. Every view
// has two TextWindows of its own, both empty (and so not drawn) until given text:
//   - the caption, docked top right (setCaption): what the view shows;
//   - the status window, docked bottom right (showStatus): what just happened - progress, automatic reports, the
//     acknowledgement of a key. This is where status text goes instead of the console; the console gets it too only
//     when verbose (-v), or, for answers to a key, when the window is closed and so cannot show it.
// Mouse: a left click on a floating window goes to it first (FloatingWindow::onClick) and reaches the view only if it
// is not consumed; a right click on one hides it (if it is user-hideable) and never reaches the view. The backtick
// key reveals them all again (ViewManager takes it for every view at once).
//
// Keys. A ViewManager offers every key press to its views through handleKey(); a view returns true for the keys it
// acts on. printKeyHelp() describes them.
class ViewBase {
public:
    // How far status text reaches beyond the status window (see showStatus).
    enum class StatusKind {
        Automatic, // progress, automatic reports: the console only when verbose
        Answer,    // the response to a key: also the console whenever the window is closed, so it is never lost
    };

    explicit ViewBase(const std::string& windowHandle = "viewbasewindow");
    virtual ~ViewBase();
    ViewBase(const ViewBase&) = delete;
    ViewBase& operator=(const ViewBase&) = delete;

    // --- Window ---------------------------------------------------------------------------------------------------
    bool open();         // creates and shows the window; false when there is nothing to show yet (see canOpen)
    void close();        // destroys the window; the view keeps its state
    bool toggleOpen();   // open() when closed, close() when open; returns whether it is open afterwards
    bool isOpen() const; // false also once the user closes the window with its close button
    const std::string& getHandle() const noexcept {
        return _handle;
    }
    void setTitle(const std::string& title);
    const std::string& getTitle() const noexcept {
        return _title;
    }
    void setTitleAddOn(const std::string& addOn) const; // shown after the title, e.g. a cursor readout
    void setWindowSize(cv::Size size);                  // content size in pixels
    cv::Size getWindowSize() const noexcept {
        return plotsize;
    }

    void setMouseInputProcessing(bool enabled = true, bool showCoordinates = false);
    bool isMouseInputProcessing() const noexcept {
        return _processMouse;
    }

    // The picture as the window shows it (or would, when closed): content plus floating windows. A copy.
    cv::Mat renderView() const;

    // --- Driven by ViewManager ------------------------------------------------------------------------------------
    // One tick while open: poll(), pending mouse events, then a redraw if anything asked for one.
    void update();
    // Acts on 'key' if it is one of this view's keys; true when it did. The default takes none.
    virtual bool handleKey(int key);
    virtual void printKeyHelp(std::ostream& out) const;

    // --- Floating windows -----------------------------------------------------------------------------------------
    template <typename Window> std::shared_ptr<Window> addFloatingWindow(std::shared_ptr<Window> window) {
        attachFloatingWindow(window);
        return window;
    }
    void removeFloatingWindow(const std::shared_ptr<FloatingWindow>& window); // not the caption or status window
    const std::vector<std::shared_ptr<FloatingWindow>>& getFloatingWindows() const noexcept {
        return floatingWindows;
    }

    // The caption: a few lines in a box at the top-right corner (a TextWindow; see there for alignment, colours and
    // wrapping). An empty string removes it.
    void setCaption(const std::string& caption);
    std::string getCaption() const;
    TextWindow& captionBox() noexcept {
        return *caption;
    }

    // The status window (bottom right). Shows 'text' (one line per '\n'; empty clears it) and copies it to 'console'
    // as 'kind' says. The rich form takes styled lines; the console gets their plain text.
    void showStatus(const std::string& text, StatusKind kind = StatusKind::Automatic,
        std::ostream& console = std::cout);
    void showStatus(std::vector<TextWindow::Line> lines, StatusKind kind = StatusKind::Automatic,
        std::ostream& console = std::cout);
    void clearStatus();
    TextWindow& statusBox() noexcept {
        return *statusWindow;
    }

    // Shows or hides every floating window at once (caption, legend, ...). Hiding keeps their content.
    void setShowOverlays(bool show);
    bool isShowingOverlays() const noexcept {
        return _showOverlays;
    }
    // True when something with content is not drawn because of the user: overlays hidden, or a window hidden by a
    // right click.
    bool hasUserHiddenFloatingWindows() const;
    // Undoes every user hide: overlays on, every right-click-hidden window back (the backtick key).
    void revealFloatingWindows();

protected:
    // --- Hooks for derived views ----------------------------------------------------------------------------------
    virtual bool canOpen() const;              // default: always
    virtual void onOpened();                   // after the window exists, before its first drawing
    virtual void onClosed();                   // after the window is gone
    virtual void poll();                       // every tick while open, before mouse events (follow sources)
    virtual cv::Mat buildBaseView() const = 0; // the content, without floating windows
    virtual cv::Mat buildOverlay() const;      // over a copy of the cache; default: the cache unchanged
    virtual cv::Rect floatingArea(const cv::Size& view) const; // where floating windows go; default: the content
    virtual cv::Point convertWindowToImageCoordinates(const cv::Point& point) const; // default: unchanged
    virtual cv::Point convertImageToWindowCoordinates(const cv::Point& point) const; // default: unchanged

    // Mouse events, delivered from update(). Overrides call the base version last (it clears the event flag).
    virtual void onMouseMove();
    virtual void onLeftClick();
    virtual void onRightClick();
    virtual void onLeftDoubleClick();
    virtual void onRightDoubleClick();
    virtual void onLeftDragDone(); // button released; may also be a click (see isClick in helpers.h)
    virtual void onRightDragDone();

    // --- Services for derived views -------------------------------------------------------------------------------
    void invalidateView(bool rebuildBase = true, bool rebuildOverlay = false);
    void resizeWindow(cv::Size size); // sets plotsize and resizes the open window
    cv::Point getMouseCurrentPosition() const noexcept {
        return _currPos;
    }
    bool isLeftDragging() const noexcept {
        return _lDragging;
    }
    bool isRightDragging() const noexcept {
        return _rDragging;
    }
    // Where each shown floating window goes on a view of 'view' size, in drawing order (docked, then placed).
    //
    // Docked windows are arranged in three rows of three docks. In the top and bottom rows, the left dock's windows
    // are measured first, at the full width; the right dock's get what is left beside the widest of them, so they wrap
    // rather than overlap it; the centre dock's get the room between the two (centred), or, when that is too narrow,
    // the full width below the top corners (above the bottom ones). Windows sharing a dock stack away from the edge:
    // downward at the top, upward at the bottom. The middle row works the same way across, each dock's stack centred
    // vertically; it may overlap tall corner stacks.
    struct PlacedWindow {
        FloatingWindow* window;
        cv::Rect box;
    };
    std::vector<PlacedWindow> layoutFloatingWindows(const cv::Size& view) const;

    std::string _title;     // window title
    std::string _handle;    // internal window name
    cv::Point _lbtnLanding; // where the left button went down
    cv::Point _rbtnLanding; // where the right button went down
    cv::Point _currPos;     // last reported mouse position

    bool _processMouse{ false };      // whether to process mouse messages
    bool _showMousePosition{ false }; // whether to show the mouse location in the window title
    bool _redrawBase{ false };        // rebuild the cache on the next update
    bool _redrawOverlay{ false };     // draw the overlay over the cache on the next update
    bool _mouseMoved{ false };
    bool _lClick{ false };
    bool _rClick{ false };
    bool _lDoubleClick{ false };
    bool _rDoubleClick{ false };
    bool _lDragging{ false };
    bool _lDraggingDone{ false };
    bool _rDragging{ false };
    bool _rDraggingDone{ false };

    cv::Mat viewCache;               // content plus floating windows, as last shown
    cv::Size maxplotsize{ 1600, 900 }; // largest window size
    cv::Size plotsize{ 1600, 900 };    // current window size

private:
    static void mouseCallback(int event, int x, int y, int flags, void* userData);
    void attachFloatingWindow(const std::shared_ptr<FloatingWindow>& window);
    void fireMouseEvents();
    void updateView();
    cv::Mat composeView(std::vector<PlacedWindow>* layout) const;
    const PlacedWindow* floatingWindowAt(const cv::Point& point) const; // topmost, as last drawn
    bool deliverClickToFloatingWindow(const cv::Point& point);
    bool hideFloatingWindowAt(const cv::Point& point);
    void echoStatus(const std::string& text, StatusKind kind, std::ostream& console) const; // the console copy
    void resetMouseState() noexcept;

    bool _windowCreated{ false };
    bool _showOverlays{ true };
    std::shared_ptr<TextWindow> caption;
    std::shared_ptr<TextWindow> statusWindow;
    std::vector<std::shared_ptr<FloatingWindow>> floatingWindows;
    std::vector<PlacedWindow> lastLayout; // as drawn into viewCache, for hit testing
};
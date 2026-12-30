#pragma once

#include <chrono>
#include <functional>
#include <future>
#include <iosfwd>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "FloatingWindow.h"
#include "Journal.h"
#include "Progress.h"
#include "ProgressWindow.h"
#include "ViewSurface.h"

// The parts every view shares: one pane of the program's window, its title, its mouse input, cached drawing, and a
// list of floating windows (caption, status, legends, ...) drawn over the content.
//
// Toolkit. A view draws into a cv::Mat and knows nothing of Qt: its pane is a ViewSurface (see ViewSurface.h), given
// to it by the ViewManager. The pane calls handleMouse() and setPaneSize(), and keys go through queueKey(). A view
// without a surface cannot be opened, but works otherwise (renderView() gives its picture).
//
// Lifetime. A view is created closed. open() shows its pane (if canOpen() agrees) and close() hides it; the view keeps
// its state in between, so it can be closed and reopened at will. A ViewManager calls update() on every open view many
// times a second; that is where mouse events are delivered (the on...() hooks) and the pane is redrawn. Views are
// neither copyable nor movable, since the pane points at the view.
//
// Drawing. buildBaseView() draws the content at the size of the pane (plotsize); the floating windows go on top of it
// and the result is cached. While something changes quickly (a drag, a cursor guide) buildOverlay() draws over a copy
// of the cache instead of redrawing everything. invalidateView() asks for either on the next update(). renderView()
// hands out the picture as shown (content and floating windows), e.g. for a report.
//
// Floating windows. Any view can add FloatingWindow objects (addFloatingWindow) and lays them out over
// floatingArea(): docked ones by dock (see layoutFloatingWindows), placed ones at their coordinates, on top. Every view
// has two TextWindows of its own, both empty (and so not drawn) until given text:
//   - the caption, docked top right (setCaption): what the view shows;
//   - the status window, docked bottom right (showStatus): what just happened - progress, automatic reports, the
//     acknowledgement of a key. Answers to a key go to the journal instead when the pane is closed and so cannot show
//     them; the console gets a copy when verbose (-v).
// Mouse: a left click on a floating window goes to it first (FloatingWindow::onClick) and reaches the view only if it
// is not consumed; a right click on one hides it (if it is user-hideable) and never reaches the view. The backtick
// key reveals them all again (ViewManager takes it for every view at once).
//
// Reports. What a key exists to print (a table, statistics, the help) goes through report(), which makes it an entry of
// the program's journal (see Journal.h).
//
// Progress. Work that may take a while goes through runWithProgress(): an operation that takes, or is going to take,
// longer than a second gets a progress indicator (ProgressWindow) over the middle of the view until it is done, and
// Escape aborts it. The
// indicator is not one of the floating windows above: it is drawn over the finished picture, and neither a right
// click nor the backtick affects it.
//
// Keys. A ViewManager offers every key press to its views through handleKey(); a view returns true for the keys it
// acts on. printKeyHelp() describes them. Keys go to every view, whichever pane has the focus.
class ViewBase {
public:
    // How far status text reaches beyond the status window (see showStatus).
    enum class StatusKind {
        Automatic, // progress, automatic reports: only shown in the pane
        Answer,    // the response to a key: goes to the journal while the pane is closed, so it is never lost
    };
    enum class MouseInput {
        Move,
        LeftDown,
        LeftUp,
        LeftDoubleClick,
        RightDown,
        RightUp,
        RightDoubleClick,
    };

    explicit ViewBase(const std::string& windowHandle = "viewbasewindow");
    virtual ~ViewBase();
    ViewBase(const ViewBase&) = delete;
    ViewBase& operator=(const ViewBase&) = delete;

    // --- Pane -----------------------------------------------------------------------------------------------------
    bool open();         // shows the pane; false when there is nothing to show yet (see canOpen)
    void close();        // hides the pane; the view keeps its state
    bool toggleOpen();   // open() when closed, close() when open; returns whether it is open afterwards
    bool isOpen() const; // false also once the user closes the pane with its close button
    const std::string& getHandle() const noexcept {
        return _handle;
    }
    void setTitle(const std::string& title);
    const std::string& getTitle() const noexcept {
        return _title;
    }
    void setTitleAddOn(const std::string& addOn) const; // a passing readout, shown in the program's status bar
    void setUserClosable(bool closable); // off for a program's main view: its pane then has no close button
    // Content size in pixels. While the view is in a pane, the pane's size replaces it.
    void setWindowSize(cv::Size size);
    cv::Size getWindowSize() const noexcept {
        return plotsize;
    }

    void setMouseInputProcessing(bool enabled = true, bool showCoordinates = false);
    bool isMouseInputProcessing() const noexcept {
        return _processMouse;
    }

    // The picture as the pane shows it (or would, when closed): content plus floating windows. A copy.
    cv::Mat renderView() const;

    // --- Driven by the pane and its toolkit -------------------------------------------------------------------------
    void setSurface(std::unique_ptr<ViewSurface> surface); // by ViewManager, once, before the first open()
    bool hasSurface() const noexcept {
        return surface != nullptr;
    }
    void handleMouse(MouseInput input, const cv::Point& point); // 'point' in pixels of the picture shown
    void setPaneSize(cv::Size size);
    // Puts 'key' (a character code; Ctrl-A..Z are 1..26, Escape 27) behind the keys not yet handled.
    static void queueKey(int key);
    static int nextKey(); // the oldest of them, -1 when there is none
    // True while any view's runWithProgress() is waiting for its work.
    static bool isOperationRunning() noexcept;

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
    // when verbose. While the pane is closed, an Answer goes to the journal. The rich form takes styled lines; the
    // console gets their plain text.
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

    // --- Reports ----------------------------------------------------------------------------------------------------
    // Adds what 'write' writes to the journal, under 'title', which says what produced it. 'write' gets a stream that
    // understands colours (ink:: in Journal.h). Without a journal, it writes to the console.
    void report(const std::string& title, const std::function<void(std::ostream& out)>& write,
        JournalOptions options = {}) const;
    void report(const std::string& title, std::vector<TextWindow::Line> lines, JournalOptions options = {}) const;
    void setJournal(Journal* value) noexcept { // non-owning; by ViewManager
        journal = value;
    }

    // --- Progress indicator ---------------------------------------------------------------------------------------
    // Runs 'work' (called as work(const Progress& progress)) and returns its result, keeping the windows alive
    // meanwhile. If it takes longer than the progress delay, or its reports say it is going to, the indicator appears
    // over this view with 'text' and the percentage, and goes away when the work is done (also if it throws; the
    // exception is passed on).
    //
    // The work runs on another thread while this one shows it, so it must only compute: read what it needs, write
    // only its own results, and leave every view alone until it has returned. Call this from the thread that runs the
    // windows, not from inside another 'work'. Mouse clicks and keys arriving meanwhile are acted on afterwards.
    //
    // Escape, while the indicator is up, aborts: the work stops at its next report, OperationAborted is thrown to the
    // caller (who should catch it, say so in the status window, and leave things as they were), and the indicator
    // turns red and reads "ABORTED" for a second. An Escape in the second after an operation ended is ignored, so
    // that one typed just too late does not quit the program.
    template <typename Work>
    std::invoke_result_t<Work&, const Progress&> runWithProgress(const std::string& text, Work&& work) {
        ProgressState state;
        auto result = std::async(std::launch::async, [&work, &state] { return work(Progress(state)); });
        followProgress(text, state, [&result](std::chrono::milliseconds wait) {
            return result.wait_for(wait) == std::future_status::ready;
            });
        if (state.isAbortRequested())
            throw OperationAborted(); // even if the work got to its end first: the user was told it was aborted
        return result.get();
    }
    void setProgressDelay(double seconds) noexcept { // how long an operation must take to get an indicator (1 s)
        progressDelay = seconds;
    }
    // While this view is closed, its indicator appears over 'view' instead (if that is open). Non-owning.
    void setProgressFallback(ViewBase* view) noexcept {
        progressFallback = view;
    }

    // The indicator by hand, for work that is spread over program loops: it shows at once, follows setProgress(), and
    // disappears at 100% or on dismissProgress(). It is drawn by update().
    void showProgress(const std::string& text, double fraction = 0.0);
    void setProgress(double fraction);
    void dismissProgress();
    void abortProgress(); // turns the indicator showing into the red "ABORTED" notice, which goes away after a second
    bool isShowingProgress() const {
        return progressWindow->isShown();
    }
    ProgressWindow& progressBox() noexcept { // for its look: colours, bar size
        return *progressWindow;
    }

protected:
    // --- Hooks for derived views ----------------------------------------------------------------------------------
    virtual bool canOpen() const;               // default: always
    virtual void onOpened();                    // after the pane is shown, before its first drawing
    virtual void onClosed();                    // after the pane is gone
    virtual void onPaneResized(cv::Size size);  // default: setWindowSize(), so the content fills the pane
    virtual void poll();                        // every tick while open, before mouse events (follow sources)
    virtual cv::Mat buildBaseView() const = 0;  // the content, without floating windows
    virtual cv::Mat buildOverlay() const;       // over a copy of the cache; default: the cache unchanged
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
    void resizeWindow(cv::Size size); // sets plotsize, the size of the content; the pane keeps its own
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

    std::string _title;     // pane title
    std::string _handle;    // internal name
    cv::Point _lbtnLanding; // where the left button went down
    cv::Point _rbtnLanding; // where the right button went down
    cv::Point _currPos;     // last reported mouse position

    bool _processMouse{ false };      // whether to process mouse messages
    bool _showMousePosition{ false }; // whether to show the mouse location in the readout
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
    cv::Size maxplotsize{ 1600, 900 }; // room for the content: the pane's size once there is one
    cv::Size plotsize{ 1600, 900 };    // current content size

private:
    void attachFloatingWindow(const std::shared_ptr<FloatingWindow>& window);
    void fireMouseEvents();
    void updateView();
    cv::Mat composeView(std::vector<PlacedWindow>* layout) const;
    cv::Mat withProgress(const cv::Mat& frame); // 'frame' with the indicator over it, when it is showing
    void followProgress(const std::string& text, ProgressState& state,
        const std::function<bool(std::chrono::milliseconds)>& isDone);
    const PlacedWindow* floatingWindowAt(const cv::Point& point) const; // topmost, as last drawn
    bool deliverClickToFloatingWindow(const cv::Point& point);
    bool hideFloatingWindowAt(const cv::Point& point);
    void echoStatus(StatusKind kind, std::ostream& console) const; // the journal's or console's copy
    void resetMouseState() noexcept;

    std::unique_ptr<ViewSurface> surface; // the pane; none until setSurface()
    Journal* journal{ nullptr };
    bool _userClosable{ true };
    bool _opened{ false }; // open() succeeded and neither close() nor update() has seen the pane go since
    bool _showOverlays{ true };
    std::shared_ptr<TextWindow> caption;
    std::shared_ptr<TextWindow> statusWindow;
    std::shared_ptr<ProgressWindow> progressWindow; // not in floatingWindows, so nothing the user does hides it
    cv::Rect progressArea;                          // where it was last drawn; empty while it is not showing
    ViewBase* progressFallback{ nullptr };
    double progressDelay{ 1.0 };
    std::optional<std::chrono::steady_clock::time_point> progressNoticeEnd; // when the ABORTED notice goes away
    bool _redrawProgress{ false }; // redraw the indicator over the cache on the next update
    std::vector<std::shared_ptr<FloatingWindow>> floatingWindows;
    std::vector<PlacedWindow> lastLayout; // as drawn into viewCache, for hit testing
};
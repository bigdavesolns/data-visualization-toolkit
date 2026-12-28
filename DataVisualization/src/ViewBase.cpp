#include "ViewBase.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <deque>
#include <ostream>

#include "helpers.h"

namespace {
    // The status window wraps rather than reach across a wide view.
    constexpr int statusMaximumWidth = 460;

    // Keys typed while followProgress() ran the message loop, oldest first.
    std::deque<int> typedKeys;
    // An Escape typed just after an operation ended was most likely meant to abort it, not to quit the program, so for a
    // moment it is ignored.
    constexpr std::chrono::milliseconds escapeGuard{ 1000 };
    std::chrono::steady_clock::time_point escapeGuardEnd{};
    constexpr std::chrono::milliseconds abortNoticeTime{ 1000 };
    constexpr int escapeKey = 27;
    void queueKey(int key) {
        if (key != -1)
            typedKeys.push_back(key);
    }
} // namespace

ViewBase::ViewBase(const std::string& windowHandle)
    : _title(windowHandle), _handle(windowHandle),
    caption(std::make_shared<TextWindow>(FloatingWindow::Dock::TopRight)),
    statusWindow(std::make_shared<TextWindow>(FloatingWindow::Dock::BottomRight)),
    progressWindow(std::make_shared<ProgressWindow>()) {
    statusWindow->setMaximumWidth(statusMaximumWidth);
    statusWindow->setTextColor(cv::Scalar(200, 225, 235)); // a warmer white than the caption, so the two read apart
    attachFloatingWindow(caption);
    attachFloatingWindow(statusWindow);
    progressWindow->setVisible(false);
    progressWindow->onChanged = [this] { _redrawProgress = true; };
}

ViewBase::~ViewBase() {
    for (const auto& window : floatingWindows)
        window->onChanged = nullptr; // a window may outlive this view (shared_ptr held elsewhere)
    if (isOpen())
        cv::destroyWindow(_handle);
}

// =====================================================================================================================
// Window
// =====================================================================================================================

bool ViewBase::isOpen() const {
    return _windowCreated && cv::getWindowProperty(_handle, cv::WND_PROP_VISIBLE) >= 1.0;
}

bool ViewBase::open() {
    if (isOpen())
        return true;
    if (!canOpen())
        return false;
    resetMouseState();
    cv::namedWindow(_handle, cv::WINDOW_NORMAL);
    _windowCreated = true;
    cv::setWindowTitle(_handle, _title);
    cv::setMouseCallback(_handle, _processMouse ? mouseCallback : nullptr, _processMouse ? this : nullptr);
    cv::resizeWindow(_handle, plotsize);
    onOpened();
    poll();
    invalidateView();
    updateView();
    return true;
}

void ViewBase::close() {
    if (!_windowCreated)
        return;
    if (isOpen()) {
        cv::setMouseCallback(_handle, nullptr, nullptr);
        cv::destroyWindow(_handle);
        cv::waitKey(1); // lets HighGUI process the destruction
    }
    _windowCreated = false;
    resetMouseState();
    onClosed();
}

bool ViewBase::toggleOpen() {
    if (isOpen())
        close();
    else
        open();
    return isOpen();
}

void ViewBase::setTitle(const std::string& title) {
    _title = title;
    if (isOpen())
        cv::setWindowTitle(_handle, _title);
}

void ViewBase::setTitleAddOn(const std::string& addOn) const {
    if (isOpen())
        cv::setWindowTitle(_handle, _title + addOn);
}

void ViewBase::setWindowSize(cv::Size size) {
    if (size.width <= 0 || size.height <= 0)
        return;
    maxplotsize = size;
    resizeWindow(size);
}

void ViewBase::resizeWindow(cv::Size size) {
    plotsize = size;
    if (isOpen())
        cv::resizeWindow(_handle, plotsize);
    invalidateView();
}

void ViewBase::setMouseInputProcessing(bool enabled, bool showCoordinates) {
    _processMouse = enabled || showCoordinates;
    _showMousePosition = showCoordinates;
    if (isOpen())
        cv::setMouseCallback(_handle, _processMouse ? mouseCallback : nullptr, _processMouse ? this : nullptr);
}

void ViewBase::resetMouseState() noexcept {
    _redrawOverlay = _mouseMoved = _lDragging = _rDragging = false;
    _lDraggingDone = _rDraggingDone = _lClick = _rClick = _lDoubleClick = _rDoubleClick = false;
}

cv::Mat ViewBase::renderView() const {
    if (!_redrawBase && !viewCache.empty())
        return viewCache.clone();
    return composeView(nullptr).clone();
}

// =====================================================================================================================
// Hooks: defaults
// =====================================================================================================================

bool ViewBase::canOpen() const {
    return true;
}
void ViewBase::onOpened() {}
void ViewBase::onClosed() {}
void ViewBase::poll() {}
bool ViewBase::handleKey(int) {
    return false;
}
void ViewBase::printKeyHelp(std::ostream&) const {}
cv::Mat ViewBase::buildOverlay() const {
    return viewCache.clone();
}
cv::Rect ViewBase::floatingArea(const cv::Size& view) const {
    // plotsize rather than the image size keeps the boxes off anything a view adds beside its content (ImageView's
    // value spectrum strip, for instance).
    return { 0, 0, std::min(view.width, plotsize.width), std::min(view.height, plotsize.height) };
}
cv::Point ViewBase::convertWindowToImageCoordinates(const cv::Point& point) const {
    return point;
}
cv::Point ViewBase::convertImageToWindowCoordinates(const cv::Point& point) const {
    return point;
}

// =====================================================================================================================
// Update cycle
// =====================================================================================================================

void ViewBase::invalidateView(bool rebuildBase, bool rebuildOverlay) {
    _redrawBase = _redrawBase || rebuildBase;
    _redrawOverlay = _redrawOverlay || rebuildOverlay;
}

void ViewBase::update() {
    if (!isOpen()) {
        if (_windowCreated) { // closed by the user (window close button)
            _windowCreated = false;
            resetMouseState();
            onClosed();
        }
        return;
    }
    poll();
    fireMouseEvents();
    if (progressNoticeEnd && std::chrono::steady_clock::now() >= *progressNoticeEnd)
        dismissProgress();
    if (_redrawBase || _redrawOverlay || _redrawProgress)
        updateView();
}

void ViewBase::updateView() {
    if (!isOpen())
        return;
    if (_redrawBase) {
        std::vector<PlacedWindow> layout;
        viewCache = composeView(&layout);
        lastLayout = std::move(layout);
    }
    _redrawBase = false;
    if (viewCache.empty())
        return;
    const bool overlay = _redrawOverlay || _lDragging || _rDragging;
    cv::imshow(_handle, withProgress(overlay ? buildOverlay() : viewCache));
    _redrawOverlay = _redrawProgress = false;
}

// The base view with the floating windows on top. They go onto a copy, because buildBaseView() may hand back pixels
// that are shared with something else (an image's own data, say), and those must never be drawn into.
cv::Mat ViewBase::composeView(std::vector<PlacedWindow>* layout) const {
    cv::Mat view = buildBaseView();
    if (layout != nullptr)
        layout->clear();
    if (view.empty())
        return view;
    std::vector<PlacedWindow> placed = layoutFloatingWindows(view.size());
    if (placed.empty())
        return view;
    view = view.clone();
    for (const PlacedWindow& item : placed)
        item.window->draw(view, item.box);
    if (layout != nullptr)
        *layout = std::move(placed);
    return view;
}

std::vector<ViewBase::PlacedWindow> ViewBase::layoutFloatingWindows(const cv::Size& view) const {
    using Dock = FloatingWindow::Dock;
    std::vector<PlacedWindow> placed;
    if (!_showOverlays)
        return placed;
    const cv::Rect area = floatingArea(view) & cv::Rect(0, 0, view.width, view.height);
    if (area.empty())
        return placed;
    constexpr int gap = 12;            // between neighbouring stacks in the same row
    constexpr int minimumCentre = 120; // narrower than this, a centre stack moves out of the corners' way
    const int margin = FloatingWindow::margin;
    const int inner = std::max(1, area.width - 2 * margin);

    // Shown windows by dock (in the order they were added), and the placed ones.
    std::array<std::vector<FloatingWindow*>, 9> docked;
    std::vector<FloatingWindow*> free;
    for (const auto& window : floatingWindows) {
        if (!window->isShown())
            continue;
        if (window->getPlacement().isPlaced())
            free.push_back(window.get());
        else
            docked[static_cast<std::size_t>(window->getDock())].push_back(window.get());
    }

    struct Stack {
        std::vector<std::pair<FloatingWindow*, cv::Size>> boxes;
        int width{ 0 };  // widest box
        int height{ 0 }; // boxes plus the margins between them
    };
    const auto measure = [&](Dock dock, int maximumWidth) {
        Stack stack;
        for (FloatingWindow* window : docked[static_cast<std::size_t>(dock)]) {
            const cv::Size size = window->measure(std::max(1, maximumWidth));
            stack.height += (stack.boxes.empty() ? 0 : margin) + size.height;
            stack.width = std::max(stack.width, size.width);
            stack.boxes.emplace_back(window, size);
        }
        return stack;
        };
    // Column 0 left, 1 centre, 2 right. 'y' is the top of the stack (downward) or its bottom (upward).
    const auto columnX = [&](int column, int width) {
        return column == 0 ? area.x + margin
            : column == 2 ? area.br().x - margin - width
            : area.x + (area.width - width) / 2;
        };
    const auto emit = [&](const Stack& stack, int column, int y, bool downward) {
        for (const auto& [window, size] : stack.boxes) {
            const int top = downward ? y : y - size.height;
            const cv::Rect box = cv::Rect(columnX(column, size.width), top, size.width, size.height) & area;
            if (!box.empty())
                placed.push_back({ window, box });
            y = downward ? top + size.height + margin : top - margin;
        }
        };

    for (int row = 0; row < 3; ++row) {
        const auto dockAt = [row](int column) { return static_cast<Dock>(row * 3 + column); };
        const Stack left = measure(dockAt(0), inner);
        const Stack right = measure(dockAt(2), left.width > 0 ? inner - left.width - gap : inner);
        const int sides = std::max(left.width, right.width);
        const int between = sides > 0 ? inner - 2 * (sides + gap) : inner;
        const bool centreFits = between >= std::min(minimumCentre, inner);
        const Stack centre = measure(dockAt(1), centreFits ? between : inner);

        if (row == 1) { // middle row: each stack centred vertically
            for (const auto& [stack, column] : { std::pair{ &left, 0 }, std::pair{ &centre, 1 }, std::pair{ &right, 2 } })
                emit(*stack, column, area.y + (area.height - stack->height) / 2, true);
            continue;
        }
        const bool top = row == 0;
        const int edge = top ? area.y + margin : area.br().y - margin;
        emit(left, 0, edge, top);
        emit(right, 2, edge, top);
        // A centre stack that does not fit between the corners goes beyond the taller of them.
        const int corners = std::max(left.height, right.height);
        const int centreEdge = centreFits || corners == 0 ? edge
            : top ? edge + corners + margin
            : edge - corners - margin;
        emit(centre, 1, centreEdge, top);
    }

    // Placed windows, on top: the window's reference point 'offset' pixels inward from the area's, kept inside.
    for (FloatingWindow* window : free) {
        const FloatingWindow::Placement& placement = window->getPlacement();
        const int column = static_cast<int>(placement.dock) % 3;
        const int row = static_cast<int>(placement.dock) / 3;
        const cv::Point offset = *placement.offset;
        const cv::Size size = window->measure(std::max(1, inner - (column == 1 ? 0 : std::abs(offset.x))));
        int x = column == 0 ? area.x + offset.x
            : column == 2 ? area.br().x - size.width - offset.x
            : area.x + (area.width - size.width) / 2 + offset.x;
        int y = row == 0 ? area.y + offset.y
            : row == 2 ? area.br().y - size.height - offset.y
            : area.y + (area.height - size.height) / 2 + offset.y;
        x = std::clamp(x, area.x, std::max(area.x, area.br().x - size.width));
        y = std::clamp(y, area.y, std::max(area.y, area.br().y - size.height));
        const cv::Rect box = cv::Rect(x, y, size.width, size.height) & area;
        if (!box.empty())
            placed.push_back({ window, box });
    }
    return placed;
}

// =====================================================================================================================
// Progress indicator
// =====================================================================================================================

int ViewBase::nextKey(int key) {
    if (key != escapeKey || std::chrono::steady_clock::now() >= escapeGuardEnd)
        queueKey(key);
    if (typedKeys.empty())
        return -1;
    const int oldest = typedKeys.front();
    typedKeys.pop_front();
    return oldest;
}

void ViewBase::showProgress(const std::string& text, double fraction) {
    progressNoticeEnd.reset();
    progressWindow->setAborted(false);
    progressWindow->setLabel(text);
    progressWindow->setFraction(fraction);
    progressWindow->setVisible(fraction < 1.0);
}
void ViewBase::setProgress(double fraction) {
    progressWindow->setFraction(fraction);
    if (fraction >= 1.0)
        dismissProgress();
}
void ViewBase::dismissProgress() {
    progressNoticeEnd.reset();
    progressWindow->setVisible(false);
}
void ViewBase::abortProgress() {
    if (!isShowingProgress())
        return;
    progressWindow->setAborted(true);
    progressNoticeEnd = std::chrono::steady_clock::now() + abortNoticeTime; // update() takes it down
}

// The indicator goes over the finished frame, never into viewCache: updating it then costs a copy rather than a
// redraw of the content, and renderView() stays clean. The frame becomes 8-bit BGR, converted the way cv::imshow()
// would show it, so the bar keeps its colour over a grey image. Without an indicator the frame is returned as it is.
cv::Mat ViewBase::withProgress(const cv::Mat& frame) {
    progressArea = {};
    if (!progressWindow->isShown() || frame.empty())
        return frame;
    cv::Mat view;
    const double scale = frame.depth() == CV_16U ? 1.0 / 257.0
        : frame.depth() == CV_32F || frame.depth() == CV_64F ? 255.0
        : 1.0;
    frame.convertTo(view, CV_8U, scale); // a copy, whatever the depth
    if (view.channels() == 1)
        cv::cvtColor(view, view, cv::COLOR_GRAY2BGR);
    else if (view.channels() == 4)
        cv::cvtColor(view, view, cv::COLOR_BGRA2BGR);
    const cv::Rect area = floatingArea(view.size()) & cv::Rect(0, 0, view.cols, view.rows);
    const cv::Size size = progressWindow->measure(std::max(1, area.width - 2 * FloatingWindow::margin));
    progressArea = cv::Rect(area.x + (area.width - size.width) / 2, area.y + (area.height - size.height) / 2,
        size.width, size.height) &
        area;
    if (!progressArea.empty())
        progressWindow->draw(view, progressArea);
    return view;
}

// The showing side of runWithProgress: waits for the work, and once an indicator is due, keeps it up to date and the
// message loop running (so the windows repaint and do not count as hung). 'isDone' waits up to the given time.
//
// Escape, in any of the program's windows, asks the work to stop. The notice shows at once, but this returns only when
// the work has really stopped (at its next report), since it still uses the caller's data until then. The notice stays
// up for the rest of its second while the program carries on; update() removes it.
void ViewBase::followProgress(const std::string& text, ProgressState& state,
    const std::function<bool(std::chrono::milliseconds)>& isDone) {
    constexpr std::chrono::milliseconds pollInterval{ 20 };
    constexpr int frameMs = 30;
    const auto start = std::chrono::steady_clock::now();
    ViewBase* shownOn = nullptr;
    const auto takeDown = [&shownOn] {
        if (shownOn == nullptr)
            return;
        shownOn->dismissProgress();
        if (shownOn->isOpen()) { // repaint at once: whatever follows may keep this thread busy again
            shownOn->updateView();
            const int key = cv::waitKey(1);
            if (key != escapeKey)
                queueKey(key);
        }
        shownOn = nullptr;
        };
    bool due = false;
    for (;;) {
        ViewBase* host = isOpen() ? this
            : progressFallback != nullptr && progressFallback->isOpen() ? progressFallback
            : nullptr;
        // Until an indicator is due (or with no window to show it) just wait; after that, waitKey() does the waiting.
        if (isDone(due && host != nullptr ? std::chrono::milliseconds(0) : pollInterval))
            break;
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        due = due || progressIsDue(elapsed.count(), state.getFraction(), progressDelay);
        if (!due || host == nullptr)
            continue;
        if (shownOn != host)
            takeDown();
        if (!state.isAbortRequested()) {
            if (state.isDismissed()) {
                takeDown();
            }
            else {
                host->showProgress(text, std::min(state.getFraction(), 0.99)); // 100% is for when it has returned
                shownOn = host;
            }
        }
        if (host->_redrawProgress || host->_redrawBase)
            host->updateView();
        const int key = cv::waitKey(frameMs);
        if (key != escapeKey) {
            queueKey(key);
        }
        else if (!state.isAbortRequested()) {
            state.requestAbort();
            typedKeys.clear(); // whatever was typed ahead goes with it
            host->showProgress(text, std::min(state.getFraction(), 0.99)); // also if it had been dismissed
            host->abortProgress();
            host->updateView();
            shownOn = host;
        }
    }
    if (due)
        escapeGuardEnd = std::chrono::steady_clock::now() + escapeGuard;
    if (!state.isAbortRequested())
        takeDown();
}

// =====================================================================================================================
// Floating windows
// =====================================================================================================================

void ViewBase::attachFloatingWindow(const std::shared_ptr<FloatingWindow>& window) {
    if (!window || std::find(floatingWindows.begin(), floatingWindows.end(), window) != floatingWindows.end())
        return;
    window->onChanged = [this] { invalidateView(); };
    floatingWindows.push_back(window);
    invalidateView();
}

void ViewBase::removeFloatingWindow(const std::shared_ptr<FloatingWindow>& window) {
    const auto found = std::find(floatingWindows.begin(), floatingWindows.end(), window);
    if (found == floatingWindows.end() || window == caption || window == statusWindow)
        return;
    window->onChanged = nullptr;
    floatingWindows.erase(found);
    lastLayout.clear();
    invalidateView();
}

void ViewBase::setCaption(const std::string& text) {
    caption->setText(text);
}
std::string ViewBase::getCaption() const {
    return caption->getText();
}

void ViewBase::showStatus(const std::string& text, StatusKind kind, std::ostream& console) {
    statusWindow->setText(text);
    echoStatus(text, kind, console);
}
void ViewBase::showStatus(std::vector<TextWindow::Line> lines, StatusKind kind, std::ostream& console) {
    statusWindow->setLines(std::move(lines));
    echoStatus(statusWindow->getText(), kind, console);
}
void ViewBase::echoStatus(const std::string& text, StatusKind kind, std::ostream& console) const {
    if (!text.empty() && (isVerbose() || (kind == StatusKind::Answer && !isOpen())))
        console << text << (text.back() == '\n' ? "" : "\n");
}
void ViewBase::clearStatus() {
    statusWindow->clear();
}

void ViewBase::setShowOverlays(bool show) {
    if (show == _showOverlays)
        return;
    _showOverlays = show;
    invalidateView();
}

bool ViewBase::hasUserHiddenFloatingWindows() const {
    const auto hidden = [](const auto& window) {
        return window->isVisible() && window->isUserHidden() && window->hasContent();
        };
    const bool anyContent = std::any_of(floatingWindows.begin(), floatingWindows.end(),
        [](const auto& window) { return window->isVisible() && window->hasContent(); });
    return (!_showOverlays && anyContent) || std::any_of(floatingWindows.begin(), floatingWindows.end(), hidden);
}

void ViewBase::revealFloatingWindows() {
    for (const auto& window : floatingWindows)
        window->setUserHidden(false);
    setShowOverlays(true);
}

const ViewBase::PlacedWindow* ViewBase::floatingWindowAt(const cv::Point& point) const {
    for (auto item = lastLayout.rbegin(); item != lastLayout.rend(); ++item)
        if (item->box.contains(point))
            return &*item;
    return nullptr;
}

bool ViewBase::deliverClickToFloatingWindow(const cv::Point& point) {
    const PlacedWindow* item = floatingWindowAt(point);
    return item != nullptr && item->window->onClick(point - item->box.tl());
}

bool ViewBase::hideFloatingWindowAt(const cv::Point& point) {
    const PlacedWindow* item = floatingWindowAt(point);
    if (item == nullptr || !item->window->isUserHideable())
        return false;
    item->window->setUserHidden(true); // invalidates the view, which drops it from the next layout
    return true;
}

// =====================================================================================================================
// Mouse
// =====================================================================================================================

void ViewBase::fireMouseEvents() {
    if (_mouseMoved)
        onMouseMove();
    if (_lClick)
        onLeftClick();
    if (_rClick)
        onRightClick();
    if (_lDoubleClick)
        onLeftDoubleClick();
    if (_rDoubleClick)
        onRightDoubleClick();
    if (_lDraggingDone) {
        if (isClick(_lbtnLanding, _currPos) &&
            (progressArea.contains(_lbtnLanding) || deliverClickToFloatingWindow(_lbtnLanding)))
            _lDraggingDone = false; // consumed by a floating window (the progress indicator ignores clicks)
        else
            onLeftDragDone();
    }
    if (_rDraggingDone) {
        if (isClick(_rbtnLanding, _currPos) &&
            (progressArea.contains(_rbtnLanding) || hideFloatingWindowAt(_rbtnLanding)))
            _rDraggingDone = false; // a right click on a floating window hides it
        else
            onRightDragDone();
    }
}

void ViewBase::onMouseMove() {
    _mouseMoved = false;
}
void ViewBase::onLeftClick() {
    _lClick = false;
}
void ViewBase::onRightClick() {
    _rClick = false;
}
void ViewBase::onLeftDoubleClick() {
    _lDoubleClick = false;
}
void ViewBase::onRightDoubleClick() {
    _rDoubleClick = false;
}
void ViewBase::onLeftDragDone() {
    _lDraggingDone = false;
}
void ViewBase::onRightDragDone() {
    _rDraggingDone = false;
}

void ViewBase::mouseCallback(int event, int x, int y, int, void* userData) {
    auto* view = static_cast<ViewBase*>(userData);
    if (view == nullptr || !view->_processMouse)
        return;

    const cv::Point point(x, y);
    switch (event) {
    case cv::EVENT_MOUSEMOVE:
        view->_currPos = point;
        view->_mouseMoved = true;
        view->_redrawOverlay = view->_lDragging || view->_rDragging;
        if (view->_showMousePosition)
            view->setTitleAddOn("  RAW: " + toString(point) +
                "  IMG: " + toString(view->convertWindowToImageCoordinates(point)));
        break;
    case cv::EVENT_LBUTTONDOWN:
        view->_lbtnLanding = view->_currPos = point;
        view->_lDragging = true;
        break;
    case cv::EVENT_RBUTTONDOWN:
        view->_rbtnLanding = view->_currPos = point;
        view->_rDragging = true;
        break;
    case cv::EVENT_LBUTTONUP:
        view->_currPos = point;
        view->_lDragging = false;
        view->_lDraggingDone = true;
        view->_redrawOverlay = true; // remove the drag feedback
        break;
    case cv::EVENT_RBUTTONUP:
        view->_currPos = point;
        view->_rDragging = false;
        view->_rDraggingDone = true;
        view->_redrawOverlay = true;
        break;
    case cv::EVENT_LBUTTONDBLCLK:
        view->_currPos = point;
        view->_lDoubleClick = true;
        break;
    case cv::EVENT_RBUTTONDBLCLK:
        view->_currPos = point;
        view->_rDoubleClick = true;
        break;
    default:
        break;
    }
}
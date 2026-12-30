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

    // Keys not yet handled, oldest first.
    std::deque<int> typedKeys;
    // An Escape typed just after an operation ended was most likely meant to abort it, not to quit the program, so for a
    // moment it is ignored.
    constexpr std::chrono::milliseconds escapeGuard{ 1000 };
    std::chrono::steady_clock::time_point escapeGuardEnd{};
    constexpr std::chrono::milliseconds abortNoticeTime{ 1000 };
    constexpr int escapeKey = 27;

    int operationsRunning = 0; // followProgress() calls under way

    // Removes every waiting Escape; true when there was one.
    bool takeEscape() {
        const auto kept = std::remove(typedKeys.begin(), typedKeys.end(), escapeKey);
        const bool found = kept != typedKeys.end();
        typedKeys.erase(kept, typedKeys.end());
        return found;
    }

    // 'frame' as 8-bit BGR, the way it is to look on screen: 16-bit images show their high byte, float images 0..1.
    // Shares the pixels when it is 8-bit BGR already.
    cv::Mat toDisplay(const cv::Mat& frame) {
        cv::Mat view = frame;
        if (view.depth() != CV_8U) {
            const double scale = view.depth() == CV_16U ? 1.0 / 257.0
                : view.depth() == CV_32F || view.depth() == CV_64F ? 255.0
                : 1.0;
            frame.convertTo(view, CV_8U, scale);
        }
        if (view.channels() == 1)
            cv::cvtColor(view, view, cv::COLOR_GRAY2BGR);
        else if (view.channels() == 4)
            cv::cvtColor(view, view, cv::COLOR_BGRA2BGR);
        return view;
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
    surface.reset(); // first: the pane points at this view
    for (const auto& window : floatingWindows)
        window->onChanged = nullptr; // a window may outlive this view (shared_ptr held elsewhere)
}

// =====================================================================================================================
// Pane
// =====================================================================================================================

void ViewBase::setSurface(std::unique_ptr<ViewSurface> value) {
    surface = std::move(value);
    if (surface) {
        surface->setTitle(_title);
        surface->setUserClosable(_userClosable);
    }
}

bool ViewBase::isOpen() const {
    return _opened && surface && surface->isShown();
}

bool ViewBase::open() {
    if (isOpen())
        return true;
    if (!surface || !canOpen())
        return false;
    resetMouseState();
    _opened = true;
    surface->show();
    setPaneSize(surface->size());
    onOpened();
    poll();
    invalidateView();
    updateView();
    return true;
}

void ViewBase::close() {
    if (!_opened)
        return;
    surface->hide();
    _opened = false;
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
    if (surface)
        surface->setTitle(_title);
}

void ViewBase::setTitleAddOn(const std::string& addOn) const {
    if (isOpen())
        surface->setReadout(addOn);
}

void ViewBase::setUserClosable(bool closable) {
    _userClosable = closable;
    if (surface)
        surface->setUserClosable(closable);
}

void ViewBase::setWindowSize(cv::Size size) {
    if (size.width <= 0 || size.height <= 0)
        return;
    maxplotsize = size;
    resizeWindow(size);
}

void ViewBase::setPaneSize(cv::Size size) {
    if (size.width > 0 && size.height > 0 && size != maxplotsize)
        onPaneResized(size);
}

void ViewBase::resizeWindow(cv::Size size) {
    plotsize = size;
    invalidateView();
}

void ViewBase::setMouseInputProcessing(bool enabled, bool showCoordinates) {
    _processMouse = enabled || showCoordinates;
    _showMousePosition = showCoordinates;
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
void ViewBase::onPaneResized(cv::Size size) {
    setWindowSize(size);
}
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
        if (_opened) { // closed by the user (the pane's close button)
            _opened = false;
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
    surface->present(withProgress(overlay ? buildOverlay() : viewCache));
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
// Keys
// =====================================================================================================================

void ViewBase::queueKey(int key) {
    if (key == escapeKey && operationsRunning == 0 && std::chrono::steady_clock::now() < escapeGuardEnd)
        return;
    typedKeys.push_back(key);
}
int ViewBase::nextKey() {
    if (typedKeys.empty())
        return -1;
    const int oldest = typedKeys.front();
    typedKeys.pop_front();
    return oldest;
}

// =====================================================================================================================
// Progress indicator
// =====================================================================================================================

bool ViewBase::isOperationRunning() noexcept {
    return operationsRunning > 0;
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
// redraw of the content, and renderView() stays clean. The result is what the pane shows: 8-bit BGR, so the bar keeps
// its colour over a grey image.
cv::Mat ViewBase::withProgress(const cv::Mat& frame) {
    progressArea = {};
    cv::Mat view = toDisplay(frame);
    if (!progressWindow->isShown() || view.empty())
        return view;
    view = view.clone();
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
// The message loop runs inside the program's own step here, so MainWindow holds back further steps meanwhile (see
// isOperationRunning): views are not updated and keys not handled until this returns, only queued.
//
// Escape, in any of the program's windows, asks the work to stop. The notice shows at once, but this returns only when
// the work has really stopped (at its next report), since it still uses the caller's data until then. The notice stays
// up for the rest of its second while the program carries on; update() removes it.
void ViewBase::followProgress(const std::string& text, ProgressState& state,
    const std::function<bool(std::chrono::milliseconds)>& isDone) {
    constexpr std::chrono::milliseconds pollInterval{ 20 };
    constexpr std::chrono::milliseconds frameTime{ 30 };
    struct Running {
        Running() {
            ++operationsRunning;
        }
        ~Running() {
            --operationsRunning;
        }
    } running;
    const auto start = std::chrono::steady_clock::now();
    ViewBase* shownOn = nullptr;
    const auto takeDown = [&shownOn] {
        if (shownOn == nullptr)
            return;
        shownOn->dismissProgress();
        if (shownOn->isOpen()) { // repaint at once: whatever follows may keep this thread busy again
            shownOn->updateView();
            shownOn->surface->processEvents(std::chrono::milliseconds(1));
            takeEscape(); // too late to abort anything
        }
        shownOn = nullptr;
        };
    bool due = false;
    for (;;) {
        ViewBase* host = isOpen() ? this
            : progressFallback != nullptr && progressFallback->isOpen() ? progressFallback
            : nullptr;
        // Until an indicator is due (or with no pane to show it) just wait; after that, processEvents() does the
        // waiting.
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
        host->surface->processEvents(frameTime);
        if (takeEscape() && !state.isAbortRequested()) {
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
    echoStatus(kind, console);
}
void ViewBase::showStatus(std::vector<TextWindow::Line> lines, StatusKind kind, std::ostream& console) {
    statusWindow->setLines(std::move(lines));
    echoStatus(kind, console);
}
void ViewBase::echoStatus(StatusKind kind, std::ostream& console) const {
    const std::vector<TextWindow::Line>& lines = statusWindow->getLines();
    if (lines.empty())
        return;
    const bool unseen = kind == StatusKind::Answer && !isOpen();
    if (unseen && journal != nullptr)
        journal->add(lines.front().text(), lines, { true, true }); // the journal echoes it when verbose
    else if (unseen || isVerbose())
        console << statusWindow->getText() << "\n";
}
void ViewBase::clearStatus() {
    statusWindow->clear();
}

void ViewBase::report(const std::string& title, const std::function<void(std::ostream&)>& write,
    JournalOptions options) const {
    JournalText text;
    write(text);
    report(title, text.takeLines(), options);
}
void ViewBase::report(const std::string& title, std::vector<TextWindow::Line> lines, JournalOptions options) const {
    if (journal != nullptr) {
        journal->add(title, std::move(lines), options);
        return;
    }
    for (const TextWindow::Line& line : lines)
        std::cout << line.text() << "\n";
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

// Only notes what happened; update() acts on it.
void ViewBase::handleMouse(MouseInput input, const cv::Point& point) {
    if (!_processMouse)
        return;
    _currPos = point;
    switch (input) {
    case MouseInput::Move:
        _mouseMoved = true;
        _redrawOverlay = _lDragging || _rDragging;
        if (_showMousePosition)
            setTitleAddOn("  RAW: " + toString(point) + "  IMG: " + toString(convertWindowToImageCoordinates(point)));
        break;
    case MouseInput::LeftDown:
        _lbtnLanding = point;
        _lDragging = true;
        break;
    case MouseInput::RightDown:
        _rbtnLanding = point;
        _rDragging = true;
        break;
    case MouseInput::LeftUp:
        _lDragging = false;
        _lDraggingDone = true;
        _redrawOverlay = true; // remove the drag feedback
        break;
    case MouseInput::RightUp:
        _rDragging = false;
        _rDraggingDone = true;
        _redrawOverlay = true;
        break;
    case MouseInput::LeftDoubleClick:
        _lDoubleClick = true;
        break;
    case MouseInput::RightDoubleClick:
        _rDoubleClick = true;
        break;
    }
}
#pragma once

#include <iosfwd>
#include <memory>
#include <utility>
#include <vector>

#include "ViewBase.h"

// Runs every view of the program: owns (or borrows) the views, pumps the HighGUI message loop, delivers each view's
// mouse events and redraws, and offers key presses to the views before handing the rest to the program.
//
// Typical program loop:
//
//     ViewManager views;
//     auto& image = views.emplace<ImageView>();
//     auto& plot = views.emplace<RegressionView>();
//     image.setImage(picture);
//     image.open();
//     while (views.anyOpen()) {
//         const int key = views.processEvents(); // -1: no key, or a view acted on it
//         if (key == 27) break;
//         if (key == 'M') plot.toggleOpen();
//     }
//
// Views are updated in the order they were added, so a view that follows another (HistoView follows an ImageView)
// should be added after it; it then sees the other view's changes in the same tick. Keys go to the views in the same
// order; the first whose handleKey() returns true takes the key.
//
// The backtick key (`) belongs to the manager and works on every view at once (see toggleFloatingWindows): it brings
// back every caption, legend and status window the user hid with a right click, or, when none is hidden, hides them
// all for a clean picture.
class ViewManager {
public:
    static constexpr int floatingWindowKey = '`';

    ViewManager() = default;
    ~ViewManager();
    ViewManager(const ViewManager&) = delete;
    ViewManager& operator=(const ViewManager&) = delete;

    // Creates a view owned by the manager and returns it (the reference stays valid until it is removed).
    template <typename View, typename... Arguments> View& emplace(Arguments&&... arguments) {
        auto view = std::make_unique<View>(std::forward<Arguments>(arguments)...);
        View& reference = *view;
        add(std::move(view));
        return reference;
    }
    ViewBase& add(std::unique_ptr<ViewBase> view); // takes ownership
    void attach(ViewBase& view);                   // borrows: the caller keeps 'view' alive while it is attached
    void remove(ViewBase& view);                   // closes it; destroys it if owned

    std::size_t size() const noexcept {
        return views.size();
    }
    bool anyOpen() const;
    void closeAll();

    // One pass of the message loop: updates every open view, waits up to 'delayMs' for a key, and offers it to the
    // views (see setKeyDispatch). Returns the key when no view took it, otherwise -1.
    int processEvents(int delayMs = 10);
    int getLastKey() const noexcept { // the key read by the last processEvents(), whether or not a view took it
        return lastKey;
    }
    // Whether processEvents() offers keys to the views, the backtick included (on by default). Off: every key goes
    // to the program.
    void setKeyDispatch(bool enabled) noexcept {
        keyDispatch = enabled;
    }

    // Floating windows of every view (open or not, so a view opened later matches the others).
    void revealAllFloatingWindows(); // undo every right-click hide, overlays on
    void hideAllFloatingWindows();   // overlays off everywhere; content is kept
    // The backtick: reveal everything if anything is hidden by the user anywhere, otherwise hide everything. Returns
    // whether the windows are shown afterwards.
    bool toggleFloatingWindows();

    // Opens 'view' and runs the loop (all views stay live) until it is closed or a key reaches the program; closes
    // the view again and returns that key (-1 if it was closed, or could not be opened).
    int runModal(ViewBase& view, int delayMs = 10);

    // The manager's own keys, then every view's printKeyHelp(), in order.
    void printKeyHelp(std::ostream& out) const;

private:
    std::vector<ViewBase*> views;                 // update and key order
    std::vector<std::unique_ptr<ViewBase>> owned; // the ones the manager destroys
    bool keyDispatch{ true };
    int lastKey{ -1 };
};
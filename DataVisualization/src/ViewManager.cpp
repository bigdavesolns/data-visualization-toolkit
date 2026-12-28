#include "ViewManager.h"

#include <algorithm>
#include <chrono>
#include <ostream>
#include <thread>

ViewManager::~ViewManager() {
    closeAll();
}

ViewBase& ViewManager::add(std::unique_ptr<ViewBase> view) {
    ViewBase& reference = *view;
    owned.push_back(std::move(view));
    views.push_back(&reference);
    return reference;
}

void ViewManager::attach(ViewBase& view) {
    if (std::find(views.begin(), views.end(), &view) == views.end())
        views.push_back(&view);
}

void ViewManager::remove(ViewBase& view) {
    const auto found = std::find(views.begin(), views.end(), &view);
    if (found == views.end())
        return;
    view.close();
    views.erase(found);
    owned.erase(std::remove_if(owned.begin(), owned.end(), [&](const auto& item) { return item.get() == &view; }),
        owned.end());
}

bool ViewManager::anyOpen() const {
    return std::any_of(views.begin(), views.end(), [](const ViewBase* view) { return view->isOpen(); });
}

void ViewManager::closeAll() {
    for (ViewBase* view : views)
        view->close();
}

void ViewManager::revealAllFloatingWindows() {
    for (ViewBase* view : views)
        view->revealFloatingWindows();
}
void ViewManager::hideAllFloatingWindows() {
    for (ViewBase* view : views)
        view->setShowOverlays(false);
}
bool ViewManager::toggleFloatingWindows() {
    const bool anyHidden = std::any_of(views.begin(), views.end(),
        [](const ViewBase* view) { return view->hasUserHiddenFloatingWindows(); });
    if (anyHidden)
        revealAllFloatingWindows();
    else
        hideAllFloatingWindows();
    return anyHidden;
}

int ViewManager::processEvents(int delayMs) {
    for (ViewBase* view : views)
        view->update();
    if (anyOpen()) {
        lastKey = ViewBase::nextKey(cv::waitKey(std::max(1, delayMs))); // first any keys typed during an operation
    }
    else {
        // Without a window HighGUI returns at once; sleep so a loop over this does not spin.
        std::this_thread::sleep_for(std::chrono::milliseconds(std::max(1, delayMs)));
        lastKey = -1;
    }
    if (lastKey == -1)
        return -1;
    if (keyDispatch) {
        if (lastKey == floatingWindowKey) {
            toggleFloatingWindows();
            return -1;
        }
        for (ViewBase* view : views)
            if (view->handleKey(lastKey))
                return -1;
    }
    return lastKey;
}

int ViewManager::runModal(ViewBase& view, int delayMs) {
    const bool wasAttached = std::find(views.begin(), views.end(), &view) != views.end();
    if (!wasAttached)
        attach(view);
    int key = -1;
    if (view.open()) {
        while (view.isOpen() && key == -1)
            key = processEvents(delayMs);
        view.close();
    }
    if (!wasAttached)
        views.erase(std::find(views.begin(), views.end(), &view));
    return key;
}

void ViewManager::printKeyHelp(std::ostream& out) const {
    out << "Any window: right-click a caption, legend or status box to hide it; ` (backtick) - bring back every hidden "
        "box in all windows (with none hidden: hide them all, for a clean picture)\n";
    for (const ViewBase* view : views)
        view->printKeyHelp(out);
}
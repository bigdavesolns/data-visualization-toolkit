#pragma once

#include <functional>
#include <string>

#include <QDockWidget>

#include "ViewSurface.h"

class QKeyEvent;

// The pane a view is shown in: a dock widget of the main window, which the user can move, tab, resize, close, or pull
// out as a window of its own. It shows the view's frames and passes on mouse, size and keys; what they mean is the
// view's business.
//
// Ctrl-C copies the picture of the pane that has the focus (the one last clicked) to the clipboard.
//
// No Q_OBJECT here or in MainWindow: neither declares signals or slots, so the project needs no moc step.
class ViewPane final : public QDockWidget, public ViewSurface {
public:
    using ReadoutHandler = std::function<void(const std::string&)>;

    ViewPane(ViewBase& view, ReadoutHandler readout, QWidget* parent);

    // --- ViewSurface ------------------------------------------------------------------------------------------------
    void show() override;
    void hide() override;
    bool isShown() const override {
        return shown;
    }
    cv::Size size() const override;
    void setTitle(const std::string& title) override;
    void setReadout(const std::string& text) override;
    void setUserClosable(bool closable) override;
    void present(const cv::Mat& frame) override;
    void processEvents(std::chrono::milliseconds wait) override;

    // Queues the key for the views (ViewBase::queueKey) as the character code they expect: letters by case, Ctrl-A..Z
    // as 1..26, Escape as 27. False for keys without one (arrows, a bare Shift, Alt combinations).
    static bool queueKeyEvent(const QKeyEvent& event);

    std::function<void()> onShown; // set by MainWindow, to share out the space

protected:
    void closeEvent(QCloseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;

private:
    class Canvas;
    Canvas* canvas; // owned by Qt, as the dock's widget
    ReadoutHandler readoutHandler;
    bool shown{ false }; // our own flag: isVisible() also changes with the main window and with tabs
    bool closable{ true };
};
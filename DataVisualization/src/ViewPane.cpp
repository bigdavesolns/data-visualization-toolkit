#include "ViewPane.h"

#include <algorithm>
#include <cmath>

#include <QClipboard>
#include <QCloseEvent>
#include <QCoreApplication>
#include <QEventLoop>
#include <QGuiApplication>
#include <QImage>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QResizeEvent>
#include <QTimer>

#include "ViewBase.h"

// The drawing area inside the dock widget.
class ViewPane::Canvas final : public QWidget {
public:
    Canvas(ViewBase& target, QWidget* parent) : QWidget(parent), view(target) {
        setMouseTracking(true); // moves without a button, for the cursor readouts
        setFocusPolicy(Qt::StrongFocus);
        setContextMenuPolicy(Qt::PreventContextMenu); // right clicks belong to the view
        setAttribute(Qt::WA_OpaquePaintEvent);
        setMinimumSize(160, 120);
    }
    void setFrame(const cv::Mat& frame) {
        const QImage wrapped(frame.data, frame.cols, frame.rows, static_cast<qsizetype>(frame.step),
            QImage::Format_BGR888);
        image = wrapped.copy();
        update();
    }
    QSize sizeHint() const override {
        return { 640, 480 };
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.fillRect(rect(), QColor(24, 24, 24));
        if (image.isNull())
            return;
        const Fit f = fit();
        painter.setRenderHint(QPainter::SmoothPixmapTransform, f.scale < 1.0);
        painter.drawImage(QRectF(f.left, f.top, image.width() * f.scale, image.height() * f.scale), image);
    }
    void resizeEvent(QResizeEvent* event) override {
        view.setPaneSize({ event->size().width(), event->size().height() });
    }
    void mouseMoveEvent(QMouseEvent* event) override {
        view.handleMouse(ViewBase::MouseInput::Move, framePoint(*event));
    }
    void mousePressEvent(QMouseEvent* event) override {
        button(*event, ViewBase::MouseInput::LeftDown, ViewBase::MouseInput::RightDown);
    }
    void mouseReleaseEvent(QMouseEvent* event) override {
        button(*event, ViewBase::MouseInput::LeftUp, ViewBase::MouseInput::RightUp);
    }
    void mouseDoubleClickEvent(QMouseEvent* event) override {
        button(*event, ViewBase::MouseInput::LeftDoubleClick, ViewBase::MouseInput::RightDoubleClick);
    }
    void keyPressEvent(QKeyEvent* event) override {
        if (event->matches(QKeySequence::Copy)) {
            if (!image.isNull())
                QGuiApplication::clipboard()->setImage(image);
        }
        else if (!queueKeyEvent(*event)) {
            QWidget::keyPressEvent(event);
        }
    }

private:
    struct Fit {
        double scale, left, top;
    };
    Fit fit() const {
        const double scale = std::min({ 1.0, static_cast<double>(width()) / image.width(),
                                       static_cast<double>(height()) / image.height() });
        return { scale, std::floor((width() - image.width() * scale) / 2),
                std::floor((height() - image.height() * scale) / 2) };
    }
    // Pane position -> frame pixel. May lie outside the frame (margins, or a drag that left the pane).
    cv::Point framePoint(const QMouseEvent& event) const {
        const QPointF p = event.position();
        if (image.isNull())
            return { static_cast<int>(p.x()), static_cast<int>(p.y()) };
        const Fit f = fit();
        return { static_cast<int>(std::floor((p.x() - f.left) / f.scale)),
                static_cast<int>(std::floor((p.y() - f.top) / f.scale)) };
    }
    void button(const QMouseEvent& event, ViewBase::MouseInput left, ViewBase::MouseInput right) {
        if (event.button() == Qt::LeftButton)
            view.handleMouse(left, framePoint(event));
        else if (event.button() == Qt::RightButton)
            view.handleMouse(right, framePoint(event));
    }

    ViewBase& view;
    QImage image;
};

ViewPane::ViewPane(ViewBase& view, ReadoutHandler readout, QWidget* parent)
    : QDockWidget(parent), canvas(new Canvas(view, this)), readoutHandler(std::move(readout)) {
    setObjectName(QString::fromStdString(view.getHandle())); // identifies the pane if a layout is ever saved
    setWidget(canvas);
    setTitle(view.getTitle());
    QDockWidget::hide();
}

void ViewPane::show() {
    shown = true;
    QDockWidget::show();
    raise(); // to the front of its tabs
    if (onShown)
        onShown();
}
void ViewPane::hide() {
    shown = false;
    QDockWidget::hide();
}
void ViewPane::closeEvent(QCloseEvent* event) {
    if (!closable) {
        event->ignore();
        return;
    }
    shown = false; // the view notices in its next update()
    QDockWidget::closeEvent(event);
}

cv::Size ViewPane::size() const {
    return { canvas->width(), canvas->height() };
}
void ViewPane::setTitle(const std::string& title) {
    setWindowTitle(QString::fromStdString(title));
}
void ViewPane::setReadout(const std::string& text) {
    if (readoutHandler)
        readoutHandler(text);
}
void ViewPane::setUserClosable(bool value) {
    closable = value;
    setFeatures(features().setFlag(QDockWidget::DockWidgetClosable, value));
}
void ViewPane::present(const cv::Mat& frame) {
    canvas->setFrame(frame);
}

void ViewPane::processEvents(std::chrono::milliseconds wait) {
    // Runs for the whole wait, not just until the first event, so a stream of mouse moves does not turn the caller's
    // loop into a busy one.
    QEventLoop loop;
    QTimer::singleShot(wait, &loop, [&loop] { loop.quit(); });
    loop.exec();
}

bool ViewPane::queueKeyEvent(const QKeyEvent& event) {
    const Qt::KeyboardModifiers modifiers = event.modifiers();
    const bool control = modifiers.testFlag(Qt::ControlModifier), alt = modifiers.testFlag(Qt::AltModifier);
    int key = -1;
    if (control && !alt) {
        if (event.key() >= Qt::Key_A && event.key() <= Qt::Key_Z)
            key = event.key() - Qt::Key_A + 1;
    }
    else if (event.text().size() == 1 && (control || !alt)) { // Ctrl + Alt is AltGr, which types characters
        key = event.text().front().unicode();
    }
    if (key < 0)
        return false;
    ViewBase::queueKey(key);
    return true;
}
void ViewPane::keyPressEvent(QKeyEvent* event) { // a floating pane whose canvas does not have the focus
    if (!queueKeyEvent(*event))
        QDockWidget::keyPressEvent(event);
}
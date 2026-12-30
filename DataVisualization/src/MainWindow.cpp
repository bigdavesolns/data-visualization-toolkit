#include "MainWindow.h"

#include <algorithm>

#include <QApplication>
#include <QCloseEvent>
#include <QDockWidget>
#include <QLabel>
#include <QScreen>
#include <QStatusBar>
#include <QTimer>

#include "JournalView.h"
#include "ViewBase.h"
#include "ViewPane.h"

namespace {
    constexpr int stepIntervalMs = 10;
    constexpr int escapeKey = 27;
} // namespace

MainWindow::MainWindow(const std::string& title) : readout(new QLabel(this)) {
    setWindowTitle(QString::fromStdString(title));
    setDockNestingEnabled(true); // panes can be split either way
    statusBar()->addWidget(readout, 1);
    readout->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred); // a long readout must not widen the window
    const QSize available = QGuiApplication::primaryScreen()->availableSize();
    resize(std::min(1600, available.width() * 9 / 10), std::min(900, available.height() * 9 / 10));
}

std::unique_ptr<ViewSurface> MainWindow::createSurface(ViewBase& view) {
    auto pane = std::make_unique<ViewPane>(
        view, [this](const std::string& text) { readout->setText(QString::fromStdString(text).trimmed()); }, this);
    if (panes.size() < 2)
        addDockWidget(Qt::LeftDockWidgetArea, pane.get(), Qt::Horizontal);
    else
        splitDockWidget(panes.back(), pane.get(), Qt::Vertical);
    pane->hide(); // docking shows it
    pane->onShown = [this] { shareSpace(); };
    ViewPane* const added = pane.get();
    panes.push_back(added);
    connect(added, &QObject::destroyed, this,
        [this, added] { panes.erase(std::remove(panes.begin(), panes.end(), added), panes.end()); });
    return pane;
}

// The first time a pane joins the first one: a little more than half for the first. After that the user's sizes stay.
void MainWindow::shareSpace() {
    if (spaceShared || panes.size() < 2 || !panes.front()->isShown())
        return;
    for (std::size_t i = 1; i < panes.size(); ++i)
        if (panes[i]->isShown()) {
            spaceShared = true;
            resizeDocks({ panes.front(), panes[i] }, { width() * 55 / 100, width() * 45 / 100 }, Qt::Horizontal);
            return;
        }
}

void MainWindow::addJournal(Journal& journal) {
    if (journalPane != nullptr)
        return;
    auto* const view = new JournalView(journal);
    view->setKeyHandler(&ViewPane::queueKeyEvent);
    view->setRevealHandler([this] { showJournal(); });
    journalPane = new QDockWidget("Journal", this);
    journalPane->setObjectName("journal");
    journalPane->setWidget(view);
    // In the views' own area, below all of them. In the bottom area Qt would not keep to the sizes asked for, since this
    // window has no central widget.
    addDockWidget(Qt::LeftDockWidgetArea, journalPane, Qt::Vertical);
    journalPane->hide();
}

void MainWindow::showJournal() {
    if (journalPane->isHidden()) {
        // Its last height, which it keeps while hidden but would not get back by itself; a third of the window at first.
        const int wanted = journalPlaced ? journalPane->height() : height() / 3;
        journalPlaced = true;
        journalPane->show();
        if (!journalPane->isFloating())
            QTimer::singleShot(0, this, [this, wanted] { // once the new layout is in force, or it is only half obeyed
            resizeDocks({ journalPane }, { wanted }, Qt::Vertical);
                });
    }
    journalPane->raise();
}

void MainWindow::toggleJournal() {
    if (journalPane == nullptr)
        return;
    if (journalPane->isVisible() && !journalPane->visibleRegion().isEmpty()) // empty while behind another tab
        journalPane->hide();
    else
        showJournal();
}

int MainWindow::run(std::function<void()> step) {
    show();
    QTimer timer;
    connect(&timer, &QTimer::timeout, this, [this, &step] {
        if (stepping || ViewBase::isOperationRunning())
            return; // an operation inside the last step is running the message loop
        stepping = true;
        try {
            step();
        }
        catch (...) { // must not travel through Qt's event loop
            failure = std::current_exception();
            QCoreApplication::exit(1);
        }
        stepping = false;
        if (closeRequested)
            close();
        });
    timer.start(stepIntervalMs);
    const int code = QApplication::exec();
    if (failure)
        std::rethrow_exception(failure);
    return code;
}

void MainWindow::closeEvent(QCloseEvent* event) {
    if (ViewBase::isOperationRunning()) {
        closeRequested = true;
        ViewBase::queueKey(escapeKey);
        event->ignore();
        return;
    }
    event->accept();
    QCoreApplication::quit();
}

void MainWindow::keyPressEvent(QKeyEvent* event) { // no pane has the focus
    if (!ViewPane::queueKeyEvent(*event))
        QMainWindow::keyPressEvent(event);
}

QMenu* MainWindow::createPopupMenu() {
    return nullptr;
}
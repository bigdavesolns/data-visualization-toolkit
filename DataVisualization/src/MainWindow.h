#pragma once

#include <exception>
#include <functional>
#include <string>
#include <vector>

#include <QMainWindow>

#include "ViewSurface.h"

class Journal;
class QDockWidget;
class QLabel;
class ViewPane;

// The program's window: holds every view as a dockable pane (ViewPane) and runs the message loop. The first view
// gets the left side; the others share the right side, one above the other, until the user rearranges them. The status
// bar shows the latest readout of any view (the position and value under the mouse, a clicked value). The journal, if
// there is one, is a pane too (JournalView), along the bottom.
//
// Typical program:
//
//     QApplication application(argc, argv);
//     MainWindow window("My data");
//     ViewManager views(window);                 // declared after the window, so destroyed before it
//     auto& image = views.emplace<ImageView>();
//     image.setImage(picture);
//     image.open();
//     return window.run([&] {
//         if (views.tick() == 27)                // -1: no key, or a view acted on it
//             window.close();
//     });
class MainWindow final : public QMainWindow, public ViewHost {
public:
    explicit MainWindow(const std::string& title);

    std::unique_ptr<ViewSurface> createSurface(ViewBase& view) override;

    // Gives the window a journal pane, closed at first. It opens for every entry that asks to be seen (JournalOptions::
    // reveal), also when the user has closed it since. 'journal' must outlive the window. Once per
    // window, and after its views were added, so that it goes below them.
    void addJournal(Journal& journal);
    void toggleJournal(); // closes it when it can be seen, otherwise opens it (or brings it to the front of its tabs)

    // Shows the window and calls 'step' about a hundred times a second until the window is closed; returns the exit
    // code. 'step' is never entered twice: while an operation inside it keeps the windows alive
    // (ViewBase::runWithProgress), the next call waits. An exception thrown by 'step' ends the loop and is passed on.
    int run(std::function<void()> step);

protected:
    void closeEvent(QCloseEvent* event) override; // during an operation: aborts it first, then closes
    void keyPressEvent(QKeyEvent* event) override;
    QMenu* createPopupMenu() override; // none: it would show and hide panes behind the views' backs

private:
    void shareSpace();
    void showJournal();

    QLabel* readout; // owned by Qt
    std::vector<ViewPane*> panes; // in creation order; only used to place new ones
    QDockWidget* journalPane{ nullptr }; // owned by Qt
    bool journalPlaced{ false };
    bool spaceShared{ false };
    bool stepping{ false };
    bool closeRequested{ false };
    std::exception_ptr failure;
};
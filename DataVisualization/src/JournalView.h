#pragma once

#include <functional>
#include <vector>

#include <QWidget>

#include "Journal.h"

class QKeyEvent;
class QLabel;
class QListView;
class QModelIndex;

// Shows a Journal the way a mail program shows mail: the titles on the left (newest on top, unread ones bold), the
// selected message on the right. Needs only Journal and Qt, so any Qt program can use it: put it in a window or a
// dock widget.
//
// New entries. While the latest message is selected (or this widget is not on screen), a new one is selected at once;
// while an older one is being read, the new one only appears in the list, as unread.
//
// Copying. Text is selected with the mouse, or with Ctrl-A. Ctrl-C copies the selection, or the whole message when
// nothing is selected. The clipboard gets plain text plus a fixed-width version without colours, so tables stay
// aligned in a word processor and light text does not land on a white page.
//
// Keys. Arrows, Page Up / Down, Home / End, Ctrl-A and Ctrl-C work here; every other key goes to the key handler, so a
// program driven by single keys keeps working while the journal has the focus.
class JournalView final : public QWidget {
public:
    using KeyHandler = std::function<bool(const QKeyEvent& event)>; // true: handled

    explicit JournalView(Journal& journal, QWidget* parent = nullptr); // 'journal' must outlive this widget
    ~JournalView() override;

    void setKeyHandler(KeyHandler handler);
    // Called for a new entry that asks to be seen (JournalOptions::reveal), so the owner can bring this on screen.
    void setRevealHandler(std::function<void()> handler);

protected:
    void showEvent(QShowEvent* event) override; // the selected message now counts as read
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    class Model;
    class MessageText;

    void entryAdded(const Journal::Entry& entry);
    void showEntry(const QModelIndex& index);
    void copyMessage() const; // the whole message, whatever is selected

    Journal& journal;
    KeyHandler keyHandler;
    std::function<void()> revealHandler;
    Model* model; // these are owned by Qt
    QListView* list;
    QLabel* heading;
    MessageText* message;
};
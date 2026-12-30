#include "JournalView.h"

#include <algorithm>
#include <chrono>

#include <QAbstractListModel>
#include <QClipboard>
#include <QDateTime>
#include <QFontDatabase>
#include <QGuiApplication>
#include <QKeyEvent>
#include <QLabel>
#include <QListView>
#include <QMimeData>
#include <QScrollBar>
#include <QSplitter>
#include <QTextBlockFormat>
#include <QTextCharFormat>
#include <QTextCursor>
#include <QTextDocumentFragment>
#include <QTextEdit>
#include <QVBoxLayout>

namespace {
    const QColor paneColor(24, 24, 24); // as the views
    const QColor textColor(210, 210, 210);
    const QColor disabledColor(115, 115, 115);

    QColor toColor(const cv::Scalar& bgr) {
        return QColor(cv::saturate_cast<uchar>(bgr[2]), cv::saturate_cast<uchar>(bgr[1]), cv::saturate_cast<uchar>(bgr[0]));
    }
    QString timeOf(const Journal::Entry& entry) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(entry.time.time_since_epoch());
        return QDateTime::fromMSecsSinceEpoch(elapsed.count()).toString("HH:mm:ss");
    }
    QMimeData* clipboardData(const QString& text) {
        auto* data = new QMimeData;
        data->setText(text);
        data->setHtml("<pre style=\"font-family:Consolas,'Courier New',monospace\">" + text.toHtmlEscaped() + "</pre>");
        return data;
    }
} // namespace

// The titles, newest first: row 0 is the journal's last entry. No Q_OBJECT needed: it adds no signals or slots.
class JournalView::Model final : public QAbstractListModel {
public:
    Model(const Journal& source, QObject* parent)
        : QAbstractListModel(parent), journal(source), read(source.getEntries().size(), false) {}
    int rowCount(const QModelIndex& parent = {}) const override {
        return parent.isValid() ? 0 : static_cast<int>(read.size());
    }
    QVariant data(const QModelIndex& index, int role) const override {
        if (!index.isValid() || index.row() >= rowCount())
            return {};
        const Journal::Entry& entry = entryAt(index);
        switch (role) {
        case Qt::DisplayRole:
            return QString::fromStdString(entry.title) + "\n" + timeOf(entry);
        case Qt::ToolTipRole: // the pane may be too narrow for the title
            return QString::fromStdString(entry.title);
        case Qt::FontRole: {
            QFont font;
            font.setBold(!read[position(index)]);
            return font;
        }
        default:
            return {};
        }
    }
    const Journal::Entry& entryAt(const QModelIndex& index) const {
        return journal.getEntries()[position(index)];
    }
    void entryAdded() {
        beginInsertRows({}, 0, 0);
        read.push_back(false);
        endInsertRows();
    }
    void markRead(const QModelIndex& index) {
        if (!index.isValid() || read[position(index)])
            return;
        read[position(index)] = true;
        Q_EMIT dataChanged(index, index, { Qt::FontRole });
    }

private:
    std::size_t position(const QModelIndex& index) const { // in the journal
        return read.size() - 1 - static_cast<std::size_t>(index.row());
    }
    const Journal& journal;
    std::vector<bool> read; // per entry; its size is the number of rows the list knows about
};

class JournalView::MessageText final : public QTextEdit {
public:
    using QTextEdit::QTextEdit;

protected:
    QMimeData* createMimeDataFromSelection() const override {
        return clipboardData(textCursor().selection().toPlainText());
    }
};

JournalView::JournalView(Journal& source, QWidget* parent)
    : QWidget(parent), journal(source), model(new Model(source, this)), list(new QListView), heading(new QLabel),
    message(new MessageText) {
    QPalette colors = palette();
    colors.setColor(QPalette::Base, paneColor);
    colors.setColor(QPalette::Text, textColor);

    list->setModel(model);
    list->setPalette(colors);
    list->setUniformItemSizes(true);
    list->setTextElideMode(Qt::ElideRight);
    list->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    list->setSpacing(1);
    list->installEventFilter(this);

    message->setPalette(colors);
    message->setReadOnly(true);
    message->setTextInteractionFlags(Qt::TextSelectableByMouse | Qt::TextSelectableByKeyboard);
    QFont columns = QFontDatabase::systemFont(QFontDatabase::FixedFont); // tables are laid out in columns
    if (QFontDatabase::hasFamily("Consolas")) // easier to read than Courier, the default on Windows
        columns.setFamily("Consolas");
    message->setFont(columns);
    message->setPlaceholderText("Reports appear here: press ? for the list of commands");
    message->installEventFilter(this);

    heading->setTextFormat(Qt::PlainText);
    heading->setContentsMargins(6, 3, 6, 3);
    heading->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred); // a long title must not widen the pane
    QFont bold = heading->font();
    bold.setBold(true);
    heading->setFont(bold);

    auto* right = new QWidget;
    auto* rightLayout = new QVBoxLayout(right);
    rightLayout->setContentsMargins(0, 0, 0, 0);
    rightLayout->setSpacing(0);
    rightLayout->addWidget(heading);
    rightLayout->addWidget(message, 1);

    auto* splitter = new QSplitter(Qt::Horizontal);
    splitter->addWidget(list);
    splitter->addWidget(right);
    splitter->setStretchFactor(0, 1); // a quarter for the list, until the user drags the divider
    splitter->setStretchFactor(1, 3);
    splitter->setSizes({ 250, 750 });
    splitter->setChildrenCollapsible(false);
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->addWidget(splitter);

    connect(list->selectionModel(), &QItemSelectionModel::currentChanged, this,
        [this](const QModelIndex& current) { showEntry(current); });
    if (model->rowCount() > 0)
        list->setCurrentIndex(model->index(0));
    journal.setListener([this](const Journal::Entry& entry) { entryAdded(entry); });
}

JournalView::~JournalView() {
    journal.setListener({});
}

void JournalView::setKeyHandler(KeyHandler handler) {
    keyHandler = std::move(handler);
}
void JournalView::setRevealHandler(std::function<void()> handler) {
    revealHandler = std::move(handler);
}

void JournalView::entryAdded(const Journal::Entry& entry) {
    const bool follow = !isVisible() || list->currentIndex().row() <= 0; // row -1: nothing selected yet
    model->entryAdded();
    if (follow) {
        list->setCurrentIndex(model->index(0));
        list->scrollToTop();
    }
    if (entry.options.reveal && revealHandler)
        revealHandler();
}

void JournalView::showEntry(const QModelIndex& index) {
    message->clear();
    heading->clear();
    if (!index.isValid())
        return;
    const Journal::Entry& entry = model->entryAt(index);
    heading->setText(QString::fromStdString(entry.title) + "   " + timeOf(entry));
    message->setLineWrapMode(entry.options.wrap ? QTextEdit::WidgetWidth : QTextEdit::NoWrap);

    QTextCursor cursor(message->document());
    cursor.beginEditBlock();
    bool first = true;
    for (const TextWindow::Line& line : entry.lines) {
        QTextBlockFormat block;
        const TextWindow::HAlign alignment = line.horizontal.value_or(TextWindow::HAlign::Left);
        block.setAlignment(alignment == TextWindow::HAlign::Center ? Qt::AlignHCenter
            : alignment == TextWindow::HAlign::Right ? Qt::AlignRight
            : Qt::AlignLeft);
        if (first)
            cursor.setBlockFormat(block);
        else
            cursor.insertBlock(block);
        first = false;
        for (const TextWindow::Span& span : line.spans) {
            QTextCharFormat format;
            format.setForeground(!line.enabled ? disabledColor : span.color ? toColor(*span.color) : textColor);
            cursor.insertText(QString::fromStdString(span.text), format);
        }
    }
    cursor.endEditBlock();
    message->moveCursor(QTextCursor::Start);
    message->verticalScrollBar()->setValue(0);
    message->horizontalScrollBar()->setValue(0);
    if (isVisible())
        model->markRead(index);
}

void JournalView::showEvent(QShowEvent* event) {
    QWidget::showEvent(event);
    model->markRead(list->currentIndex());
}

void JournalView::copyMessage() const {
    const QModelIndex index = list->currentIndex();
    if (index.isValid())
        QGuiApplication::clipboard()->setMimeData(
            clipboardData(QString::fromStdString(model->entryAt(index).text())));
}

bool JournalView::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() != QEvent::KeyPress)
        return QWidget::eventFilter(watched, event);
    const auto& key = static_cast<const QKeyEvent&>(*event);
    if (key.matches(QKeySequence::Copy)) {
        if (watched == message && message->textCursor().hasSelection())
            return false; // the text widget copies its selection
        copyMessage();
        return true;
    }
    if (key.matches(QKeySequence::SelectAll)) {
        message->setFocus(); // so that Ctrl-C then copies the selection
        message->selectAll();
        return true;
    }
    switch (key.key()) {
    case Qt::Key_Return:
    case Qt::Key_Enter:
    case Qt::Key_Tab:
    case Qt::Key_Backtab:
    case Qt::Key_Backspace:
    case Qt::Key_Delete:
        return false;
    default:
        return keyHandler && keyHandler(key);
    }
}
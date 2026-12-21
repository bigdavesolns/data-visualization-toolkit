#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

// A small box drawn over a view's content: a caption, a legend, a status readout. Every view (see ViewBase) keeps a
// list of these and lays them out over its content area, so any descendant view can add one and they all look alike.
// A floating window says how big it wants to be, how it draws itself and where it would like to go (its Placement);
// the view does the arranging.
//
// Placement. Either docked to one of nine places (four corners, four sides, the centre), where windows sharing a dock
// stack away from the edge and keep clear of their neighbours in the same row, or put at a coordinate: an offset in
// pixels from one of those nine reference points, moving inward (see Placement::at). Placed windows are drawn on top
// of docked ones and take no part in stacking.
//
// Showing and hiding. Two independent switches: setVisible() is the program's (a legend that only belongs to one
// display mode), setUserHidden() is the user's (right-click on a window hides it; the backtick key reveals every one
// again, see ViewManager). A window is drawn only when both allow it and it hasContent().
//
// To make a new kind, derive from FloatingWindow and implement hasContent(), measure() and drawContent(); override
// drawBackground() or draw() to change the look, and onClick() to react to a left click. Call changed() after any
// change that should show, so the owning view redraws. TextWindow covers almost everything: it is the caption, the
// legends and the status windows.
class FloatingWindow {
public:
    // Where a docked window goes, or the reference point of a placed one.
    enum class Dock {
        TopLeft,
        Top,
        TopRight,
        Left,
        Center,
        Right,
        BottomLeft,
        Bottom,
        BottomRight,
    };
    using Anchor = Dock; // the older name; TopLeft, TopRight, BottomLeft and BottomRight mean what they did

    struct Placement {
        Dock dock{ Dock::TopRight };
        // Unset: docked (stacked with the others at 'dock'). Set: placed so that the window's 'dock' point sits this
        // many pixels from the area's 'dock' point, measured inward: x to the right from a left or centre reference
        // and to the left from a right one; y down from a top or middle reference and up from a bottom one. A placed
        // window is pushed back inside the area when the offset would put part of it outside.
        std::optional<cv::Point> offset;

        static Placement docked(Dock dock) {
            return { dock, std::nullopt };
        }
        static Placement at(cv::Point offset, Dock from = Dock::TopLeft) {
            return { from, offset };
        }
        bool isPlaced() const noexcept {
            return offset.has_value();
        }
        bool operator==(const Placement& other) const noexcept {
            return dock == other.dock && offset == other.offset;
        }
    };

    explicit FloatingWindow(Dock dock = Dock::TopRight);
    virtual ~FloatingWindow() = default;
    FloatingWindow(const FloatingWindow&) = delete;
    FloatingWindow& operator=(const FloatingWindow&) = delete;

    // --- Placement ------------------------------------------------------------------------------------------------
    const Placement& getPlacement() const noexcept {
        return placement;
    }
    void setPlacement(const Placement& placement);
    void dock(Dock where) {
        setPlacement(Placement::docked(where));
    }
    void placeAt(cv::Point offset, Dock from = Dock::TopLeft) {
        setPlacement(Placement::at(offset, from));
    }
    Dock getDock() const noexcept {
        return placement.dock;
    }
    // Older names, kept so existing code reads the same: the anchor is the dock.
    Dock getAnchor() const noexcept {
        return placement.dock;
    }
    void setAnchor(Dock anchor) {
        dock(anchor);
    }
    // Which column and row of the area the dock (or reference point) is in.
    bool isLeftDocked() const noexcept;
    bool isRightDocked() const noexcept;
    bool isTopDocked() const noexcept;
    bool isBottomDocked() const noexcept;
    bool isLeftAnchored() const noexcept { // older name
        return isLeftDocked();
    }
    bool isTopAnchored() const noexcept { // older name
        return isTopDocked();
    }

    // --- Showing and hiding ---------------------------------------------------------------------------------------
    bool isVisible() const noexcept { // the program's switch
        return visible;
    }
    void setVisible(bool visible);
    bool isUserHidden() const noexcept { // the user's switch (right-click hides, backtick reveals)
        return userHidden;
    }
    void setUserHidden(bool hidden);
    // Whether a right-click hides this window (on by default). Off for windows the user must always see.
    bool isUserHideable() const noexcept {
        return userHideable;
    }
    void setUserHideable(bool hideable) noexcept {
        userHideable = hideable;
    }
    // Drawn when both switches allow it and there is something to draw.
    bool isShown() const {
        return visible && !userHidden && hasContent();
    }

    // --- Hooks ----------------------------------------------------------------------------------------------------
    // False when there is nothing to draw (an empty caption): the window then takes no space.
    virtual bool hasContent() const = 0;
    // Size of the whole box, padding included, when at most 'maximumWidth' pixels are available. Content that cannot
    // be made that narrow may report more; the view clips the box to its area.
    virtual cv::Size measure(int maximumWidth) const = 0;
    // Draws the box into 'image' at 'box' (window coordinates): drawBackground(), then drawContent().
    virtual void draw(cv::Mat& image, const cv::Rect& box) const;
    virtual void drawBackground(cv::Mat& image, const cv::Rect& box) const; // shaded backing (see setBackground)
    virtual void drawContent(cv::Mat& image, const cv::Rect& box) const = 0;
    // A left click (button down and up in about the same place) at 'point', relative to the box's top-left corner.
    // Return true to consume it, so the view underneath does not also act on it.
    virtual bool onClick(const cv::Point& point);

    // --- Look -----------------------------------------------------------------------------------------------------
    // The backing: 'bgr' blended over the content at 'opacity' (0 = none, 1 = solid). Dark grey at .8 by default.
    void setBackground(cv::Scalar bgr, double opacity);
    // A one-pixel frame around the box; unset (the default) for none.
    void setBorder(std::optional<cv::Scalar> bgr);

    // --- Shared style ---------------------------------------------------------------------------------------------
    static constexpr double textScale = .45;       // cv::FONT_HERSHEY_SIMPLEX scale
    static constexpr int lineHeight = 18;          // line pitch in pixels
    static constexpr int padding = 6;              // space between a box's edge and its content
    static constexpr int margin = 4;               // space between a box and the edge of the area / the next box
    static int textWidth(const std::string& text); // width in pixels of one line in this font
    static void shadeBox(cv::Mat& image, const cv::Rect& box, const cv::Scalar& bgr = cv::Scalar(40, 40, 40),
        double opacity = .8);
    // Colours are given as they look on an 8-bit BGR image; this converts one for 'image' (grey level for one channel,
    // and the value cv::imshow() shows at the same brightness for 16-bit and float images).
    static cv::Scalar colorFor(const cv::Mat& image, const cv::Scalar& bgr);
    static void putText(cv::Mat& image, const std::string& text, const cv::Point& origin, const cv::Scalar& bgr);

protected:
    void changed() const; // asks the owning view to redraw

private:
    friend class ViewBase;
    Placement placement;
    bool visible{ true };
    bool userHidden{ false };
    bool userHideable{ true };
    cv::Scalar backgroundColor{ 40, 40, 40 };
    double backgroundOpacity{ .8 };
    std::optional<cv::Scalar> borderColor;
    std::function<void()> onChanged; // set by the owning view
};

// Lines of rich text: the caption, legends and status windows are all one of these.
//
// Lines. Each line is a run of spans (text with an optional colour of its own) and may carry:
//   - a horizontal alignment (left, centre, right; or automatic, which follows the dock: right in right-docked
//     windows, centred in top / centre / bottom ones, left otherwise), and a window-wide default for lines without;
//   - a vertical alignment (top, middle, bottom), which matters when the box is taller than its text (see
//     setMinimumSize): top lines stack from the top edge, bottom lines sit on the bottom edge, middle lines are
//     centred in between. Alignments must not go backwards down the window; a line that asks for an earlier one
//     ("top" after a "bottom" line) keeps the last valid alignment, as does a line that asks for none;
//   - a swatch: a short coloured bar before the text, as in a legend;
//   - an enabled flag: disabled lines are drawn grey with a thin swatch. With a toggle handler set, a left click on a
//     line flips it (the legend's way of switching curves or classes on and off).
//
// Colours. A character's colour is its span's colour, or the window's text colour; then every colour decorator, in
// the order added, may change it (one decorator could colour each character differently, another fade the old lines
// of a log). Disabled lines skip both and are grey.
//
// Wrapping. A line wider than the space allowed is wrapped, breaking after " + " separators first (so a name such as
// "3x Gaussian" is never split) and at spaces otherwise; the colours go with their characters. The box grows
// downward, never sideways past the allowed space; a single word too long to wrap is clipped to the box.
class TextWindow : public FloatingWindow {
public:
    enum class HAlign {
        Automatic,
        Left,
        Center,
        Right,
    };
    using Alignment = HAlign; // the older name
    enum class VAlign {
        Top,
        Middle,
        Bottom,
    };
    struct Span {
        std::string text;
        std::optional<cv::Scalar> color; // unset: the window's text colour
    };
    struct Swatch {
        cv::Scalar color;
        int thickness{ 2 }; // while the line is enabled; disabled lines get 1
    };
    struct Line {
        std::vector<Span> spans;
        std::optional<HAlign> horizontal; // unset: the window's default
        std::optional<VAlign> vertical;   // unset: as the line before (the first line: top)
        std::optional<Swatch> swatch;
        bool enabled{ true };

        Line() = default;
        Line(std::string text, std::optional<cv::Scalar> color = std::nullopt) {
            add(std::move(text), color);
        }
        Line(const char* text) : Line(std::string(text)) {}
        // Builders, so a line reads as one expression:
        //   TextWindow::Line("R^2 ").add("0.98", green).align(TextWindow::HAlign::Right)
        Line& add(std::string text, std::optional<cv::Scalar> color = std::nullopt) {
            spans.push_back({ std::move(text), color });
            return *this;
        }
        Line& align(HAlign value) {
            horizontal = value;
            return *this;
        }
        Line& align(VAlign value) {
            vertical = value;
            return *this;
        }
        Line& withSwatch(cv::Scalar color, int thickness = 2) {
            swatch = Swatch{ color, thickness };
            return *this;
        }
        Line& setEnabled(bool value) {
            enabled = value;
            return *this;
        }
        std::string text() const; // the spans' text, joined
    };
    // A character about to be drawn, for colour decorators. 'line' is the line's index in the window and 'column'
    // the character's position in that line's whole text (before wrapping); 'color' is what it would be drawn in.
    struct Glyph {
        std::size_t line;
        std::size_t column;
        char character;
        cv::Scalar color;
    };
    using ColorDecorator = std::function<cv::Scalar(const Glyph& glyph)>;
    using ToggleHandler = std::function<void(std::size_t line, bool enabled)>;

    explicit TextWindow(Dock dock = Dock::TopRight, std::string text = {});

    // --- Content --------------------------------------------------------------------------------------------------
    // Plain text: one line per '\n', every line in the text colour with the default alignments.
    void setText(const std::string& text);
    std::string getText() const; // the lines' text, joined by '\n'
    void setLines(std::vector<Line> lines);
    void addLine(Line line);
    void clear();
    const std::vector<Line>& getLines() const noexcept {
        return lines;
    }
    std::size_t getLineCount() const noexcept {
        return lines.size();
    }

    // --- Look -----------------------------------------------------------------------------------------------------
    void setTextColor(cv::Scalar bgr);
    cv::Scalar getTextColor() const noexcept {
        return textColor;
    }
    void setAlignment(HAlign alignment); // default for lines without their own
    // At least this big (padding included): extra height is what vertical alignment shares out, extra width what
    // horizontal alignment does. Capped by the space the view allows.
    void setMinimumSize(cv::Size size);
    // At most this wide (padding included), even with more room; 0 (the default) for no limit of its own.
    void setMaximumWidth(int width);
    void addColorDecorator(ColorDecorator decorator);
    void clearColorDecorators();

    // --- Enabling lines -------------------------------------------------------------------------------------------
    void setLineEnabled(std::size_t index, bool enabled);
    bool isLineEnabled(std::size_t index) const noexcept {
        return index < lines.size() && lines[index].enabled;
    }
    // Called after a line has been toggled by a click. Without a handler, clicks do not toggle and are not consumed.
    void setToggleHandler(ToggleHandler handler);
    // Line under 'point' (relative to the box, as last drawn): each row spans the line pitch around its text, so the
    // whole row, swatch and text, is clickable.
    std::optional<std::size_t> lineAt(const cv::Point& point) const;

    // --- FloatingWindow -------------------------------------------------------------------------------------------
    bool hasContent() const override;
    cv::Size measure(int maximumWidth) const override;
    void drawContent(cv::Mat& image, const cv::Rect& box) const override;
    bool onClick(const cv::Point& point) override;

    // Breaks one line into lines no wider than 'maximumWidth' pixels (see the class comment).
    static std::vector<std::string> wrapLine(const std::string& line, int maximumWidth);
    // The same, as [begin, end) character ranges of 'line' (trailing spaces left out).
    static std::vector<std::pair<std::size_t, std::size_t>> wrapRanges(const std::string& line, int maximumWidth);

    static constexpr int swatchLength = 22;
    static constexpr int swatchGap = 6; // between a swatch and its text
    static const cv::Scalar disabledColor;

private:
    // One drawn row: part of a line after wrapping, placed in a box of a given size.
    struct Row {
        std::size_t line;
        std::size_t begin, end; // characters of the line's text
        int x;                  // text start, relative to the box
        int baseline;           // relative to the box
        bool first;             // the line's first row (draws the swatch)
    };
    struct Layout {
        cv::Size size;
        std::vector<Row> rows;
    };
    Layout layout(int maximumWidth) const;
    HAlign effectiveAlignment(const Line& line) const noexcept;
    std::vector<cv::Scalar> glyphColors(std::size_t index, const std::string& text) const;

    std::vector<Line> lines;
    cv::Scalar textColor{ 210, 210, 210 };
    HAlign alignment{ HAlign::Automatic };
    cv::Size minimumSize{ 0, 0 };
    int maximumWidthLimit{ 0 };
    std::vector<ColorDecorator> decorators;
    ToggleHandler toggleHandler;
    mutable cv::Size lastBoxSize{ 0, 0 }; // as last drawn, for lineAt()
};

using TextBox = TextWindow; // the older name of the caption's class

// A TextWindow whose lines are legend entries: a swatch in the entry's colour, then its label. With a toggle handler
// set, clicking an entry switches it on or off. A thin layer over TextWindow, kept for its entry-based interface.
class Legend : public TextWindow {
public:
    struct Entry {
        std::string label;
        cv::Scalar color;
        bool enabled{ true };
        int thickness{ 2 }; // swatch line thickness while enabled
    };

    explicit Legend(Dock dock = Dock::TopLeft);

    void setEntries(const std::vector<Entry>& entries);
    std::size_t getEntryCount() const noexcept {
        return getLineCount();
    }
    void setEntryEnabled(std::size_t index, bool enabled) {
        setLineEnabled(index, enabled);
    }
    std::optional<std::size_t> entryAt(const cv::Point& point) const {
        return lineAt(point);
    }
};
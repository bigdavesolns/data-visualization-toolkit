#pragma once

// helpers.h : small, dependency-free utilities that any view or tool may need. Header-only on purpose: nothing here
// owns state, and everything is cheap enough to inline.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <sstream>
#include <string>

#include <opencv2/imgproc.hpp>

// ---------------------------------------------------------------------------------------------------------------------
// Verbosity
// ---------------------------------------------------------------------------------------------------------------------
//
// Two kinds of output:
//   - what the user asked for with a key (help, statistics, model tables, a report the key exists to print): an entry
//     in the journal (ViewBase::report, Journal.h), which copies it to the console when verbose (the -v option);
//   - status text: progress notes ("fitting..."), automatic reports (after a mouse selection, a zoom, a data switch),
//     acknowledgements of a key (a new setting, why a key could not do its job), and extra detail after a key's own
//     result. Shown in the status window of the view it concerns (ViewBase::showStatus), and copied to the console
//     when verbose. The answer to a key goes to the journal when that view's pane is closed and so cannot show it.
//     status() is the console side of this for text that has no view to go to.

inline bool& verbosityFlag() noexcept {
    static bool verbose = false;
    return verbose;
}
inline void setVerbose(bool verbose) noexcept {
    verbosityFlag() = verbose;
}
inline bool isVerbose() noexcept {
    return verbosityFlag();
}
// A stream that discards everything written to it (it has no buffer, so every write fails silently).
inline std::ostream& nullStream() {
    static std::ostream discard(nullptr);
    return discard;
}
// 'target' when verbose, otherwise nullStream(): where status text goes.
inline std::ostream& status(std::ostream& target = std::cout) {
    return isVerbose() ? target : nullStream();
}

// ---------------------------------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------------------------------

// Rectangle spanned by two corners given in any order.
inline cv::Rect normrect(const cv::Point& a, const cv::Point& b) {
    return cv::Rect(cv::Point(std::min(a.x, b.x), std::min(a.y, b.y)),
        cv::Point(std::max(a.x, b.x), std::max(a.y, b.y)));
}
inline cv::Rect normrect(const cv::Rect& r) {
    return normrect(r.tl(), r.br());
}
inline cv::Rect normrect(const cv::Point& point, const cv::Size& size) {
    return normrect(point, cv::Rect(point, size).br());
}
inline cv::Rect normrect(const cv::Point& point, int x, int y) {
    return normrect(point, cv::Point(x, y));
}

// 'point' moved to the nearest pixel inside an image of 'size'.
inline cv::Point clampToSize(const cv::Point& point, const cv::Size& size) {
    return { std::clamp(point.x, 0, std::max(0, size.width - 1)), std::clamp(point.y, 0, std::max(0, size.height - 1)) };
}

inline cv::Size toSize(const cv::Mat& image) {
    return { image.cols, image.rows };
}

// True when the button came up within 'tolerance' pixels of where it went down: a click rather than a drag.
inline bool isClick(const cv::Point& down, const cv::Point& up, int tolerance = 3) {
    return std::abs(up.x - down.x) < tolerance && std::abs(up.y - down.y) < tolerance;
}

// ---------------------------------------------------------------------------------------------------------------------
// Text
// ---------------------------------------------------------------------------------------------------------------------

inline std::ostream& operator<<(std::ostream& os, const cv::Point& p) {
    return os << "(" << p.x << "," << p.y << ")";
}
inline std::ostream& operator<<(std::ostream& os, const cv::Size& s) {
    return os << "[" << s.width << "x" << s.height << "]";
}
inline std::ostream& operator<<(std::ostream& os, const cv::Rect& r) {
    return os << r.tl() << "-" << r.br() << " " << r.size();
}
template <typename T> inline std::string toString(const T& value) {
    std::ostringstream stream;
    stream << value;
    return stream.str();
}

// Fixed-point with 'decimals' digits, or "n/a" for NaN / infinity (e.g. a metric that is undefined).
inline std::string formatFixed(double value, int decimals) {
    if (!std::isfinite(value))
        return "n/a";
    std::ostringstream out;
    out << std::fixed << std::setprecision(decimals) << value;
    return out.str();
}

// 'digits' significant digits, or "n/a": for scale-dependent values whose magnitude follows the data.
inline std::string formatSignificant(double value, int digits) {
    if (!std::isfinite(value))
        return "n/a";
    std::ostringstream out;
    out << std::setprecision(digits) << value;
    return out.str();
}

// ---------------------------------------------------------------------------------------------------------------------
// Color maps
// ---------------------------------------------------------------------------------------------------------------------

// Number of built-in cv::COLORMAP_* values (0 .. count - 1) in the OpenCV these headers belong to.
constexpr int builtinColormapCount() noexcept {
    return cv::COLORMAP_DEEPGREEN + 1;
}

// A color for category 'index' (BGR): 32 colours, light enough for dark backgrounds, one for each class up to
// classification::maximumClasses. The first few (blue, orange, green, red) are the most distinct, since most uses need
// only a handful; the later ones were picked by computer, each as far as possible from all before it. No two are closer
// than 14 in CIEDE2000 colour difference. Used for regression stages and classes alike, so the n-th of either gets the
// same colour.
inline cv::Scalar categoricalColor(std::size_t index) {
    static const cv::Scalar palette[] = {
        { 255, 170, 70 },  // blue
        { 40, 160, 255 },  // orange
        { 90, 215, 90 },   // green
        { 90, 90, 250 },   // red
        { 240, 120, 200 }, // violet
        { 70, 225, 240 },  // yellow
        { 230, 220, 60 },  // cyan
        { 190, 150, 255 }, // pink
        { 120, 170, 200 }, // tan
        { 210, 210, 210 }, // light grey
        { 60, 255, 180 },  // lime
        { 160, 160, 40 },  // teal
        { 255, 220, 160 }, // pale blue
        { 0, 120, 0 },     // dark green
        { 120, 105, 105 }, // slate
        { 30, 90, 135 },   // brown
        { 120, 0, 195 },   // raspberry
        { 255, 75, 30 },   // royal blue
        { 0, 30, 195 },    // brick red
        { 0, 150, 135 },   // olive
        { 225, 255, 210 }, // mint
        { 135, 135, 165 }, // dusty rose
        { 165, 120, 0 },   // deep sky blue
        { 255, 195, 210 }, // lavender
        { 90, 120, 120 },  // khaki grey
        { 180, 195, 255 }, // peach
        { 225, 0, 180 },   // purple
        { 75, 120, 195 },  // copper
        { 150, 180, 150 }, // sage
        { 195, 135, 120 }, // periwinkle
        { 150, 105, 150 }, // mauve
        { 90, 90, 135 },   // maroon
    };
    return palette[index % (sizeof(palette) / sizeof(palette[0]))];
}

inline const char* colormapName(int colormap) noexcept {
    switch (colormap) {
    case cv::COLORMAP_AUTUMN:
        return "Autumn";
    case cv::COLORMAP_BONE:
        return "Bone";
    case cv::COLORMAP_JET:
        return "Jet";
    case cv::COLORMAP_WINTER:
        return "Winter";
    case cv::COLORMAP_RAINBOW:
        return "Rainbow";
    case cv::COLORMAP_OCEAN:
        return "Ocean";
    case cv::COLORMAP_SUMMER:
        return "Summer";
    case cv::COLORMAP_SPRING:
        return "Spring";
    case cv::COLORMAP_COOL:
        return "Cool";
    case cv::COLORMAP_HSV:
        return "HSV";
    case cv::COLORMAP_PINK:
        return "Pink";
    case cv::COLORMAP_HOT:
        return "Hot";
    case cv::COLORMAP_PARULA:
        return "Parula";
    case cv::COLORMAP_MAGMA:
        return "Magma";
    case cv::COLORMAP_INFERNO:
        return "Inferno";
    case cv::COLORMAP_PLASMA:
        return "Plasma";
    case cv::COLORMAP_VIRIDIS:
        return "Viridis";
    case cv::COLORMAP_CIVIDIS:
        return "Cividis";
    case cv::COLORMAP_TWILIGHT:
        return "Twilight";
    case cv::COLORMAP_TWILIGHT_SHIFTED:
        return "Twilight Shifted";
    case cv::COLORMAP_TURBO:
        return "Turbo";
    case cv::COLORMAP_DEEPGREEN:
        return "DeepGreen";
    default:
        return "Unknown";
    }
}

inline std::ostream& ppColormap(std::ostream& os, int colormap) {
    return os << colormapName(colormap);
}

// A 256 x 1 CV_8UC3 lookup table for a built-in color map, optionally reversed (255 maps to the color of 0).
inline cv::Mat colormapTable(int colormap, bool reverse = false) {
    cv::Mat ramp(256, 1, CV_8UC1);
    for (int i = 0; i < 256; ++i)
        ramp.at<uchar>(i, 0) = static_cast<uchar>(reverse ? 255 - i : i);
    cv::Mat table;
    cv::applyColorMap(ramp, table, std::clamp(colormap, 0, builtinColormapCount() - 1));
    return table;
}
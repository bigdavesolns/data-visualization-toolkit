#include "PlotView.h"

#include <algorithm>
#include <cmath>
#include <ostream>

#include "helpers.h"

namespace {
    // Window margins around the plot area, leaving room for the axis extent labels.
    constexpr int marginLeft = 72, marginRight = 24, marginTop = 24, marginBottom = 48;
    const std::vector<cv::Point2d> noData;
    const PlotView::Function noFunction;
} // namespace

const cv::Scalar PlotView::backgroundColor(24, 24, 24);

PlotView::PlotView(const std::string& windowHandle) : ViewBase(windowHandle) {
    setMouseInputProcessing(true);
}

bool PlotView::finite(const cv::Point2d& point) noexcept {
    return std::isfinite(point.x) && std::isfinite(point.y);
}
std::string PlotView::formatValue(double value) {
    return formatFixed(value, 4);
}
void PlotView::sortFinite(std::vector<cv::Point2d>& points) {
    points.erase(std::remove_if(points.begin(), points.end(), [](const auto& p) { return !finite(p); }), points.end());
    std::stable_sort(points.begin(), points.end(), [](const auto& a, const auto& b) { return a.x < b.x; });
}

// =====================================================================================================================
// Plots
// =====================================================================================================================

std::size_t PlotView::addData(std::vector<cv::Point2d> points, const Style& style, const std::string& label) {
    sortFinite(points);
    plots.push_back({ std::move(points),{}, style, label, true });
    invalidateView();
    return plots.size() - 1;
}
std::size_t PlotView::addData(std::vector<cv::Point2d> points) {
    return addData(std::move(points), Style{});
}
std::size_t PlotView::addFunction(Function function, const Style& style, const std::string& label) {
    plots.push_back({ {}, std::move(function), style, label, true });
    invalidateView();
    return plots.size() - 1;
}
std::size_t PlotView::addFunction(Function function) {
    Style style;
    style.color = cv::Scalar(0, 255, 0);
    style.thickness = 2;
    return addFunction(std::move(function), style);
}
void PlotView::setData(std::size_t index, std::vector<cv::Point2d> points) {
    if (index >= plots.size())
        return;
    sortFinite(points);
    plots[index].data = std::move(points);
    plots[index].function = {};
    invalidateView();
}
void PlotView::setFunction(std::size_t index, Function function) {
    if (index >= plots.size())
        return;
    plots[index].function = std::move(function);
    plots[index].data.clear();
    invalidateView();
}
void PlotView::setStyle(std::size_t index, const Style& style) {
    if (index >= plots.size())
        return;
    plots[index].style = style;
    invalidateView();
}
void PlotView::setLabel(std::size_t index, const std::string& label) {
    if (index < plots.size())
        plots[index].label = label;
}
void PlotView::setPlotVisible(std::size_t index, bool visible) {
    if (index >= plots.size() || plots[index].visible == visible)
        return;
    plots[index].visible = visible;
    invalidateView();
}
void PlotView::clearPlots() {
    plots.clear();
    invalidateView();
}
const std::vector<cv::Point2d>& PlotView::getData(std::size_t index) const {
    return index < plots.size() ? plots[index].data : noData;
}
const PlotView::Function& PlotView::getFunction(std::size_t index) const {
    return index < plots.size() ? plots[index].function : noFunction;
}

// =====================================================================================================================
// Axes
// =====================================================================================================================

void PlotView::setXRange(double lo, double hi) {
    if (lo < hi) {
        xRange = Range{ lo, hi };
        invalidateView();
    }
}
void PlotView::clearXRange() {
    xRange.reset();
    invalidateView();
}
void PlotView::setYRange(double lo, double hi) {
    if (lo < hi) {
        yRange = Range{ lo, hi };
        invalidateView();
    }
}
void PlotView::clearYRange() {
    yRange.reset();
    invalidateView();
}
void PlotView::setShowCursorGuides(bool show) {
    showCursorGuides = show;
    invalidateView(false, true);
}

bool PlotView::handleKey(int key) {
    if (!isOpen() || (key != 'G' && key != 'g'))
        return false;
    setShowCursorGuides(key == 'G');
    return true;
}
void PlotView::printKeyHelp(std::ostream& out) const {
    out << "With " << getTitle() << " open: G/g - show/hide cursor guides\n";
}

PlotView::Range PlotView::expanded(double lo, double hi) {
    if (!std::isfinite(lo) || !std::isfinite(hi))
        return { -1, 1 };
    if (lo == hi) {
        const double d = std::max(1.0, std::abs(lo) * .1);
        return { lo - d, hi + d };
    }
    const double d = (hi - lo) * .05;
    return { lo - d, hi + d };
}

PlotView::Range PlotView::xExtent() const {
    if (xRange)
        return *xRange;
    double minX = INFINITY, maxX = -INFINITY;
    for (const Plot& plot : plots)
        if (plot.visible)
            for (const auto& point : plot.data) {
                minX = std::min(minX, point.x);
                maxX = std::max(maxX, point.x);
            }
    if (!std::isfinite(minX))
        return { 0.0, 1.0 }; // functions only (or nothing): a unit range until one is set
    return expanded(minX, maxX);
}

PlotView::Bounds PlotView::bounds() const {
    return autoBounds();
}

PlotView::Bounds PlotView::autoBounds() const {
    Bounds result{ xExtent(),{ -1.0, 1.0 } };
    double minY = INFINITY, maxY = -INFINITY;
    for (const Plot& plot : plots) {
        if (!plot.visible)
            continue;
        for (const auto& point : plot.data) {
            minY = std::min(minY, point.y);
            maxY = std::max(maxY, point.y);
        }
        for (const auto& point : sample(plot.function, result, 512)) {
            minY = std::min(minY, point.y);
            maxY = std::max(maxY, point.y);
        }
    }
    if (std::isfinite(minY))
        result.y = expanded(minY, maxY);
    if (yRange)
        result.y = *yRange;
    return result;
}

cv::Rect PlotView::area() const {
    return { marginLeft, marginTop, std::max(1, plotsize.width - marginLeft - marginRight),
            std::max(1, plotsize.height - marginTop - marginBottom) };
}
cv::Rect PlotView::floatingArea(const cv::Size&) const {
    return area();
}
cv::Mat PlotView::blankImage() const {
    return cv::Mat(plotsize, CV_8UC3, backgroundColor);
}

cv::Point PlotView::project(cv::Point2d p, const Bounds& b, const cv::Rect& r) const {
    return { r.x + cvRound((p.x - b.x.minimum) / (b.x.maximum - b.x.minimum) * (r.width - 1)),
            r.y + r.height - 1 - cvRound((p.y - b.y.minimum) / (b.y.maximum - b.y.minimum) * (r.height - 1)) };
}
cv::Point2d PlotView::unproject(cv::Point p, const Bounds& b, const cv::Rect& r) const {
    return { b.x.minimum + (p.x - r.x) / static_cast<double>(std::max(1, r.width - 1)) * (b.x.maximum - b.x.minimum),
            b.y.minimum + (r.y + r.height - 1 - p.y) / static_cast<double>(std::max(1, r.height - 1)) *
                              (b.y.maximum - b.y.minimum) };
}
std::vector<cv::Point2d> PlotView::sample(const Function& f, const Bounds& b, int count) const {
    std::vector<cv::Point2d> result;
    if (!f || count < 2)
        return result;
    result.reserve(count);
    for (int i = 0; i < count; ++i) {
        const double x = b.x.minimum + (b.x.maximum - b.x.minimum) * i / (count - 1);
        const double y = f(x);
        if (std::isfinite(y))
            result.emplace_back(x, y);
    }
    return result;
}

// =====================================================================================================================
// Drawing
// =====================================================================================================================

cv::Mat PlotView::buildBaseView() const {
    cv::Mat image = blankImage();
    const Bounds b = bounds();
    const cv::Rect r = area();
    drawAxes(image, b, r);
    for (const Plot& plot : plots)
        if (plot.visible)
            drawPlot(image, plot, b, r);
    return image;
}

// Plot border, x = 0 / y = 0 guide lines and the axis extent labels.
void PlotView::drawAxes(cv::Mat& image, const Bounds& b, const cv::Rect& r) const {
    cv::rectangle(image, r, cv::Scalar(92, 92, 92), 1, cv::LINE_AA);
    if (b.x.minimum <= 0 && b.x.maximum >= 0) {
        const int x = project({ 0, 0 }, b, r).x;
        cv::line(image, { x, r.y }, { x, r.br().y - 1 }, cv::Scalar(70, 70, 70), 1, cv::LINE_AA);
    }
    if (b.y.minimum <= 0 && b.y.maximum >= 0) {
        const int y = project({ 0, 0 }, b, r).y;
        cv::line(image, { r.x, y }, { r.br().x - 1, y }, cv::Scalar(70, 70, 70), 1, cv::LINE_AA);
    }
    const cv::Scalar labelColor(180, 180, 180);
    cv::putText(image, formatValue(b.x.minimum), { r.x, plotsize.height - 18 }, 0, .38, labelColor, 1, cv::LINE_AA);
    cv::putText(image, formatValue(b.x.maximum), { r.br().x - 65, plotsize.height - 18 }, 0, .38, labelColor, 1,
        cv::LINE_AA);
    cv::putText(image, formatValue(b.y.maximum), { 4, r.y + 10 }, 0, .38, labelColor, 1, cv::LINE_AA);
    cv::putText(image, formatValue(b.y.minimum), { 4, r.br().y - 2 }, 0, .38, labelColor, 1, cv::LINE_AA);
}

void PlotView::drawCurve(cv::Mat& image, const Function& function, const Bounds& b, const cv::Rect& r,
    const cv::Scalar& color, int thickness) const {
    const auto curve = sample(function, b, std::max(2, r.width));
    if (curve.size() < 2)
        return;
    cv::Mat plotArea = image(r);
    const cv::Point offset(-r.x, -r.y);
    for (std::size_t i = 1; i < curve.size(); ++i)
        cv::line(plotArea, project(curve[i - 1], b, r) + offset, project(curve[i], b, r) + offset, color, thickness,
            cv::LINE_AA);
}

void PlotView::drawPlot(cv::Mat& image, const Plot& plot, const Bounds& b, const cv::Rect& r) const {
    const Style& style = plot.style;
    if (plot.function) {
        drawCurve(image, plot.function, b, r, style.color, style.thickness);
        return;
    }
    if (style.showLine)
        for (std::size_t i = 1; i < plot.data.size(); ++i)
            cv::line(image, project(plot.data[i - 1], b, r), project(plot.data[i], b, r), style.color, style.thickness,
                cv::LINE_AA);
    for (const auto& p : plot.data) {
        const cv::Point q = project(p, b, r);
        if (style.showPoints)
            cv::circle(image, q, style.pointRadius, style.color, cv::FILLED, cv::LINE_AA);
        if (style.showLabels)
            cv::putText(image, "(" + formatValue(p.x) + "," + formatValue(p.y) + ")", q + cv::Point(5, -5), 0, .34,
                style.color, 1, cv::LINE_AA);
    }
}

cv::Mat PlotView::buildOverlay() const {
    cv::Mat image = ViewBase::buildOverlay();
    if (image.empty() || !showCursorGuides)
        return image;
    const cv::Rect r = area();
    const cv::Point p = getMouseCurrentPosition();
    if (p.inside(r)) {
        cv::line(image, { p.x, r.y }, { p.x, r.br().y - 1 }, cv::Scalar(190, 190, 190), 1, cv::LINE_AA);
        cv::line(image, { r.x, p.y }, { r.br().x - 1, p.y }, cv::Scalar(190, 190, 190), 1, cv::LINE_AA);
    }
    return image;
}

// =====================================================================================================================
// Mouse
// =====================================================================================================================

cv::Point PlotView::convertWindowToImageCoordinates(const cv::Point& p) const {
    const auto q = unproject(p, bounds(), area());
    return { cvRound(q.x), cvRound(q.y) };
}
cv::Point PlotView::convertImageToWindowCoordinates(const cv::Point& p) const {
    return project(cv::Point2d(p), bounds(), area());
}
std::string PlotView::cursorReadout(const cv::Point2d& q) const {
    return "  x=" + formatValue(q.x) + " y=" + formatValue(q.y);
}
void PlotView::onMouseMove() {
    const cv::Rect r = area();
    const cv::Point p = getMouseCurrentPosition();
    if (p.inside(r)) {
        setTitleAddOn(cursorReadout(unproject(p, bounds(), r)));
        invalidateView(false, showCursorGuides);
    }
    ViewBase::onMouseMove();
}
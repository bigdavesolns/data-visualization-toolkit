#include "PlotView.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace {
constexpr int left = 72, right = 24, top = 24, bottom = 48;
std::string fmt(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(4) << value;
    return out.str();
}
} // namespace

PlotView::PlotView(const std::string& windowHandle) : ViewBase(windowHandle) {
    setMouseInputProcessing(true);
}
bool PlotView::finite(const cv::Point2d& point) noexcept {
    return std::isfinite(point.x) && std::isfinite(point.y);
}

std::size_t PlotView::addPlot(std::vector<cv::Point2d> observations, Function model, Colors colors) {
    observations.erase(
        std::remove_if(observations.begin(), observations.end(), [](const auto& p) { return !PlotView::finite(p); }),
        observations.end());
    std::sort(observations.begin(), observations.end(), [](const auto& a, const auto& b) { return a.x < b.x; });
    plots.push_back({std::move(observations), std::move(model), colors});
    invalidateView();
    return plots.size() - 1;
}
void PlotView::clearPlots() {
    plots.clear();
    invalidateView();
}
PlotView::Pair& PlotView::primary() {
    if (plots.empty())
        plots.emplace_back();
    return plots.front();
}
void PlotView::setData(const std::vector<cv::Point2d>& samples) {
    Pair& p = primary();
    p.data = samples;
    p.data.erase(
        std::remove_if(p.data.begin(), p.data.end(), [](const auto& point) { return !PlotView::finite(point); }),
        p.data.end());
    std::sort(p.data.begin(), p.data.end(), [](const auto& a, const auto& b) { return a.x < b.x; });
    invalidateView();
}
void PlotView::clearData() {
    primary().data.clear();
    invalidateView();
}
void PlotView::setModel(Function function) {
    primary().model = std::move(function);
    invalidateView();
}
void PlotView::clearModel() {
    primary().model = {};
    invalidateView();
}
void PlotView::setColors(cv::Scalar data, cv::Scalar model, cv::Scalar residual) {
    primary().colors = {data, model, residual};
    invalidateView();
}
void PlotView::setXRange(double lo, double hi) {
    if (lo < hi) {
        xRange = Range{lo, hi};
        invalidateView();
    }
}
void PlotView::clearXRange() {
    xRange.reset();
    invalidateView();
}
void PlotView::setYRange(double lo, double hi) {
    if (lo < hi) {
        yRange = Range{lo, hi};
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
void PlotView::setShowDataPoints(bool show) {
    showDataPoints = show;
    invalidateView();
}
void PlotView::setShowDataLabels(bool show) {
    showDataLabels = show;
    invalidateView();
}

PlotView::Range PlotView::expanded(double lo, double hi) {
    if (!std::isfinite(lo) || !std::isfinite(hi))
        return {-1, 1};
    if (lo == hi) {
        const double d = std::max(1.0, std::abs(lo) * .1);
        return {lo - d, hi + d};
    }
    const double d = (hi - lo) * .05;
    return {lo - d, hi + d};
}
PlotView::Bounds PlotView::bounds() const {
    double minX = INFINITY, maxX = -INFINITY, minY = INFINITY, maxY = -INFINITY;
    for (const Pair& pair : plots)
        for (const auto& point : pair.data) {
            minX = std::min(minX, point.x);
            maxX = std::max(maxX, point.x);
            minY = std::min(minY, point.y);
            maxY = std::max(maxY, point.y);
        }
    Bounds result{expanded(minX, maxX), expanded(minY, maxY)};
    if (xRange)
        result.x = *xRange;
    for (const Pair& pair : plots)
        for (const auto& point : sample(pair.model, result, 512)) {
            minY = std::min(minY, point.y);
            maxY = std::max(maxY, point.y);
        }
    if (!yRange && std::isfinite(minY))
        result.y = expanded(minY, maxY);
    if (yRange)
        result.y = *yRange;
    return result;
}
cv::Rect PlotView::area() const {
    return {left, top, std::max(1, plotsize.width - left - right), std::max(1, plotsize.height - top - bottom)};
}
cv::Point PlotView::project(cv::Point2d p, const Bounds& b, const cv::Rect& r) const {
    return {r.x + cvRound((p.x - b.x.minimum) / (b.x.maximum - b.x.minimum) * (r.width - 1)),
            r.y + r.height - 1 - cvRound((p.y - b.y.minimum) / (b.y.maximum - b.y.minimum) * (r.height - 1))};
}
cv::Point2d PlotView::unproject(cv::Point p, const Bounds& b, const cv::Rect& r) const {
    return {b.x.minimum + (p.x - r.x) / static_cast<double>(std::max(1, r.width - 1)) * (b.x.maximum - b.x.minimum),
            b.y.minimum + (r.y + r.height - 1 - p.y) / static_cast<double>(std::max(1, r.height - 1)) *
                              (b.y.maximum - b.y.minimum)};
}
std::vector<cv::Point2d> PlotView::sample(const Function& f, const Bounds& b, int count) const {
    std::vector<cv::Point2d> result;
    if (!f)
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
std::optional<double> PlotView::interpolate(const Pair& p, double x) const {
    if (p.data.empty() || x < p.data.front().x || x > p.data.back().x)
        return {};
    const auto upper = std::lower_bound(p.data.begin(), p.data.end(), x,
                                        [](const auto& point, double value) { return point.x < value; });
    if (upper == p.data.begin())
        return upper->y;
    if (upper == p.data.end())
        return p.data.back().y;
    const auto lower = std::prev(upper);
    if (upper->x == lower->x)
        return upper->y;
    return lower->y + (x - lower->x) / (upper->x - lower->x) * (upper->y - lower->y);
}
std::optional<double> PlotView::getResidualAt(double x, std::size_t index) const {
    if (index >= plots.size() || !plots[index].model)
        return {};
    const auto observed = interpolate(plots[index], x);
    const double model = plots[index].model(x);
    return observed && std::isfinite(model) ? std::optional<double>(*observed - model) : std::nullopt;
}

cv::Mat PlotView::buildBaseView() const {
    cv::Mat image(plotsize, CV_8UC3, cv::Scalar(24, 24, 24));
    const Bounds b = bounds();
    const cv::Rect r = area();
    cv::rectangle(image, r, cv::Scalar(92, 92, 92), 1, cv::LINE_AA);
    if (b.x.minimum <= 0 && b.x.maximum >= 0) {
        const int x = project({0, 0}, b, r).x;
        cv::line(image, {x, r.y}, {x, r.br().y - 1}, cv::Scalar(70, 70, 70), 1, cv::LINE_AA);
    }
    if (b.y.minimum <= 0 && b.y.maximum >= 0) {
        const int y = project({0, 0}, b, r).y;
        cv::line(image, {r.x, y}, {r.br().x - 1, y}, cv::Scalar(70, 70, 70), 1, cv::LINE_AA);
    }
    cv::putText(image, fmt(b.x.minimum), {r.x, plotsize.height - 18}, 0, .38, cv::Scalar(180, 180, 180), 1,
                cv::LINE_AA);
    cv::putText(image, fmt(b.x.maximum), {r.br().x - 65, plotsize.height - 18}, 0, .38, cv::Scalar(180, 180, 180), 1,
                cv::LINE_AA);
    cv::putText(image, fmt(b.y.maximum), {4, r.y + 10}, 0, .38, cv::Scalar(180, 180, 180), 1, cv::LINE_AA);
    cv::putText(image, fmt(b.y.minimum), {4, r.br().y - 2}, 0, .38, cv::Scalar(180, 180, 180), 1, cv::LINE_AA);
    for (const Pair& pair : plots) {
        const auto model = sample(pair.model, b, std::max(2, r.width));
        if (!pair.data.empty() && !model.empty()) {
            std::vector<cv::Point> poly;
            for (const auto& p : pair.data)
                if (p.x >= b.x.minimum && p.x <= b.x.maximum)
                    poly.push_back(project(p, b, r));
            for (auto p = model.rbegin(); p != model.rend(); ++p)
                poly.push_back(project(*p, b, r));
            if (poly.size() >= 3) {
                cv::Mat fill = image.clone();
                cv::fillPoly(fill, std::vector<std::vector<cv::Point>>{poly}, pair.colors.residual, cv::LINE_AA);
                cv::addWeighted(fill, .22, image, .78, 0, image);
            }
        }
        for (std::size_t i = 1; i < pair.data.size(); ++i)
            cv::line(image, project(pair.data[i - 1], b, r), project(pair.data[i], b, r), pair.colors.data, 1,
                     cv::LINE_AA);
        for (const auto& p : pair.data) {
            const cv::Point q = project(p, b, r);
            if (showDataPoints)
                cv::circle(image, q, 2, pair.colors.data, cv::FILLED, cv::LINE_AA);
            if (showDataLabels)
                cv::putText(image, "(" + fmt(p.x) + "," + fmt(p.y) + ")", q + cv::Point(5, -5), 0, .34,
                            pair.colors.data, 1, cv::LINE_AA);
        }
        for (std::size_t i = 1; i < model.size(); ++i)
            cv::line(image, project(model[i - 1], b, r), project(model[i], b, r), pair.colors.model, 2, cv::LINE_AA);
    }
    return image;
}
cv::Mat PlotView::buildOverlay() const {
    cv::Mat image = ViewBase::buildOverlay();
    if (image.empty() || !showCursorGuides)
        return image;
    const cv::Rect r = area();
    const cv::Point p = getMouseCurrentPosition();
    if (p.inside(r)) {
        cv::line(image, {p.x, r.y}, {p.x, r.br().y - 1}, cv::Scalar(190, 190, 190), 1, cv::LINE_AA);
        cv::line(image, {r.x, p.y}, {r.br().x - 1, p.y}, cv::Scalar(190, 190, 190), 1, cv::LINE_AA);
    }
    return image;
}
cv::Point PlotView::convertWindowToImageCoordinates(const cv::Point& p) const {
    const auto q = unproject(p, bounds(), area());
    return {cvRound(q.x), cvRound(q.y)};
}
cv::Point PlotView::convertImageToWindowCoordinates(const cv::Point& p) const {
    return project(cv::Point2d(p), bounds(), area());
}
void PlotView::onMouseMove() {
    const cv::Rect r = area();
    const cv::Point p = getMouseCurrentPosition();
    if (p.inside(r)) {
        const auto q = unproject(p, bounds(), r);
        std::string title = "  x=" + fmt(q.x) + " y=" + fmt(q.y);
        std::size_t displayed = 0;
        for (std::size_t i = 0; i < plots.size(); ++i)
            if (const auto residual = getResidualAt(q.x, i)) {
                if (displayed++ < 4)
                    title += " r" + std::to_string(i + 1) + "=" + fmt(*residual);
            }
        if (plots.size() > 4)
            title += " ...";
        setTitleAddOn(title);
        invalidateView(false, showCursorGuides);
    }
    ViewBase::onMouseMove();
}
int PlotView::goModal() {
    startModeless();
    int key = -1;
    while (isActive() && key == -1)
        key = updateModeless();
    endModeless();
    return key;
}
void PlotView::startModeless(bool draw) {
    if (isActive())
        return;
    cv::namedWindow(_handle, cv::WINDOW_NORMAL);
    markWindowCreated(true);
    cv::setWindowTitle(_handle, _title);
    cv::setMouseCallback(_handle, mouseCallback, this);
    cv::resizeWindow(_handle, plotsize);
    if (draw) {
        invalidateView();
        updateView();
    }
}
int PlotView::updateModeless(bool keyboard) {
    if (!isActive())
        return -1;
    fireMouseEvents();
    if (_redrawBase || _redrawOverlay)
        updateView();
    return keyboard ? cv::waitKey(10) : -1;
}
int PlotView::endModeless() {
    if (!isActive())
        return -1;
    const int key = cv::waitKey(1);
    cv::destroyWindow(_handle);
    markWindowCreated(false);
    return key;
}

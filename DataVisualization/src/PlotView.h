#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "ViewBase.h"

// Axes, auto-scaled to hold every plot it contains. Each plot is independent of the others: either a data set (points,
// drawn as a line and/or markers) or a function y = f(x) (a curve sampled across the x range), with its own style.
//
// Scaling. x spans every visible data set (5% margin); y spans the data and every visible function sampled over that
// x range. Fixed ranges (setXRange / setYRange) override either axis. With only functions and no fixed x range, x is
// [0, 1].
//
// Derived views build on the protected parts: bounds() (the axes), buildBaseView() (what is drawn), cursorReadout()
// (the window title under the mouse), and the drawing blocks drawAxes() / drawPlot(). RegressionView is the example.
//
// Keys (while open): G / g show / hide cursor guides.
class PlotView : public ViewBase {
public:
    using Function = std::function<double(double)>;
    struct Range {
        double minimum{ 0.0 };
        double maximum{ 1.0 };
    };
    struct Style {
        cv::Scalar color{ 255, 220, 0 }; // BGR
        int thickness{ 1 };              // line / curve thickness
        bool showLine{ true };           // data: connect the points
        bool showPoints{ true };         // data: a dot at every point
        bool showLabels{ false };        // data: "(x,y)" next to every point
        int pointRadius{ 2 };
    };

    explicit PlotView(const std::string& windowHandle = "plotview");

    // --- Plots ----------------------------------------------------------------------------------------------------
    // Each returns the new plot's index. Non-finite points are dropped; data is kept sorted by x.
    std::size_t addData(std::vector<cv::Point2d> points, const Style& style, const std::string& label = {});
    std::size_t addData(std::vector<cv::Point2d> points);
    std::size_t addFunction(Function function, const Style& style, const std::string& label = {});
    std::size_t addFunction(Function function);
    void setData(std::size_t index, std::vector<cv::Point2d> points); // the plot becomes a data plot
    void setFunction(std::size_t index, Function function);           // the plot becomes a function plot
    void setStyle(std::size_t index, const Style& style);
    void setLabel(std::size_t index, const std::string& label);
    void setPlotVisible(std::size_t index, bool visible);
    void clearPlots();
    std::size_t getPlotCount() const noexcept {
        return plots.size();
    }
    bool isFunctionPlot(std::size_t index) const noexcept {
        return index < plots.size() && static_cast<bool>(plots[index].function);
    }
    const std::vector<cv::Point2d>& getData(std::size_t index) const;
    const Function& getFunction(std::size_t index) const;

    // --- Axes -----------------------------------------------------------------------------------------------------
    void setXRange(double minimum, double maximum);
    void clearXRange();
    void setYRange(double minimum, double maximum);
    void clearYRange();
    void setShowCursorGuides(bool show);
    bool isShowingCursorGuides() const noexcept {
        return showCursorGuides;
    }

    bool handleKey(int key) override;
    void printKeyHelp(std::ostream& out) const override;

protected:
    struct Plot {
        std::vector<cv::Point2d> data; // finite points, sorted by x (data plots)
        Function function;             // set for function plots
        Style style;
        std::string label;
        bool visible{ true };
    };
    struct Bounds {
        Range x;
        Range y;
    };

    // --- Hooks for derived views ----------------------------------------------------------------------------------
    virtual Bounds bounds() const;                                        // default: autoBounds()
    virtual std::string cursorReadout(const cv::Point2d& position) const; // default: "  x=... y=..."
    cv::Mat buildBaseView() const override;                               // background, drawAxes, every plot
    cv::Rect floatingArea(const cv::Size& view) const override;           // the plot area
    cv::Mat buildOverlay() const override;                                // cursor guides
    cv::Point convertWindowToImageCoordinates(const cv::Point& point) const override;
    cv::Point convertImageToWindowCoordinates(const cv::Point& point) const override;
    void onMouseMove() override;

    // --- Building blocks ------------------------------------------------------------------------------------------
    Bounds autoBounds() const;  // every visible plot (or the fixed ranges)
    Range xExtent() const;      // x range: the fixed one, or the visible data's extent with margin
    cv::Mat blankImage() const; // the background, window sized
    cv::Rect area() const;      // the plot area inside the axis-label margins
    cv::Point project(cv::Point2d point, const Bounds& bounds, const cv::Rect& area) const;
    cv::Point2d unproject(cv::Point point, const Bounds& bounds, const cv::Rect& area) const;
    std::vector<cv::Point2d> sample(const Function& function, const Bounds& bounds, int count) const;
    void drawAxes(cv::Mat& image, const Bounds& bounds, const cv::Rect& area) const; // frame, zero lines, extents
    void drawPlot(cv::Mat& image, const Plot& plot, const Bounds& bounds, const cv::Rect& area) const;
    void drawCurve(cv::Mat& image, const Function& function, const Bounds& bounds, const cv::Rect& area,
        const cv::Scalar& color, int thickness) const; // clipped to the plot area
    static bool finite(const cv::Point2d& point) noexcept;
    static Range expanded(double minimum, double maximum); // 5% margin; a zero-width range is widened
    static std::string formatValue(double value);          // fixed, 4 decimals: axis labels and readouts
    static void sortFinite(std::vector<cv::Point2d>& points);

    static const cv::Scalar backgroundColor;
    std::vector<Plot> plots;
    std::optional<Range> xRange, yRange;
    bool showCursorGuides{ false };
};
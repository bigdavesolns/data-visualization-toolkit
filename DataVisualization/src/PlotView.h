#pragma once

#include <functional>
#include <optional>
#include <vector>

#include "ViewBase.h"

class PlotView final : public ViewBase {
  public:
    using Function = std::function<double(double)>;
    struct Range {
        double minimum{0.0};
        double maximum{1.0};
    };
    struct Colors {
        cv::Scalar data{255, 220, 0};
        cv::Scalar model{0, 255, 0};
        cv::Scalar residual{0, 0, 220};
    };

    explicit PlotView(const std::string& windowHandle = "opencvplotwindow");

    // Adds one independent observation/model pair. Either input may be empty.
    std::size_t addPlot(std::vector<cv::Point2d> observations = {}, Function model = {}, Colors colors = {});
    void clearPlots();
    std::size_t getPlotCount() const noexcept {
        return plots.size();
    }

    // Backwards-compatible convenience functions for plot zero.
    void setData(const std::vector<cv::Point2d>& samples);
    void clearData();
    void setModel(Function function);
    void clearModel();
    void setColors(cv::Scalar data, cv::Scalar model, cv::Scalar residual = cv::Scalar(0, 0, 220));

    void setXRange(double minimum, double maximum);
    void clearXRange();
    void setYRange(double minimum, double maximum);
    void clearYRange();
    void setShowCursorGuides(bool show);
    void setShowDataPoints(bool show);
    void setShowDataLabels(bool show);
    bool isShowingDataLabels() const noexcept {
        return showDataLabels;
    }
    std::optional<double> getResidualAt(double x, std::size_t plotIndex = 0) const;

    int goModal();
    void startModeless(bool initialDraw = true);
    int updateModeless(bool processKeyboard = true);
    int endModeless();

  protected:
    cv::Mat buildBaseView() const override;
    cv::Mat buildOverlay() const override;
    cv::Point convertWindowToImageCoordinates(const cv::Point& point) const override;
    cv::Point convertImageToWindowCoordinates(const cv::Point& point) const override;
    void onMouseMove() override;

  private:
    struct Pair {
        std::vector<cv::Point2d> data;
        Function model;
        Colors colors;
    };
    struct Bounds {
        Range x;
        Range y;
    };

    static bool finite(const cv::Point2d& point) noexcept;
    static Range expanded(double minimum, double maximum);
    Bounds bounds() const;
    cv::Rect area() const;
    cv::Point project(cv::Point2d point, const Bounds& bounds, const cv::Rect& area) const;
    cv::Point2d unproject(cv::Point point, const Bounds& bounds, const cv::Rect& area) const;
    std::vector<cv::Point2d> sample(const Function& function, const Bounds& bounds, int count) const;
    std::optional<double> interpolate(const Pair& pair, double x) const;
    Pair& primary();

    std::vector<Pair> plots;
    std::optional<Range> xRange, yRange;
    bool showCursorGuides{false}, showDataPoints{true}, showDataLabels{false};
};

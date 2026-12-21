#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <optional>
#include <vector>

#include "ImageView.h"

// The 8-bit intensity histogram of an image: of an ImageView it follows (setSource; the histogram then tracks that
// view's zoom and colour map), or of an image given directly (setImage).
//
// Selections pick bins, and the picked range is shown in colour (or, with setColorSelectedRange(false), everything
// else is) both here and in the followed ImageView, whose false-colour map is replaced by the derived one; the caption
// names the selection. Raw-data statistics for the pixels a selection covers (from the followed view's associated raw
// data) appear in the status window after each new selection, and the s key prints them to the console. Changing the
// selection behaviour (1-5) is acknowledged in the status window too.
// How a left click / drag selects is the SelectionBehavior:
//   AutoIntensity         click: threshold [bin, 255]; drag: the band of bins between the two ends
//   IntensityThreshold    threshold at the release point
//   IntensityHysteresis   band of bins between the two ends
//   PopulationThreshold   bins whose count is at least the count at the release point
//   PopulationHysteresis  bins whose count lies between the counts at the two ends
//   BoxHysteresis         both bands at once: the dragged box
//
// Class bands. An intensity classification (Classification.h) can be shown behind the curve: each bin's column tinted
// with its class colour, plus optional curves over bins (e.g. the components of a mixture, in pixel counts).
//
// Keys (while open): 1-5 selection behaviour, s print the selection's raw statistics, i invert colouring, x clear
// selections (and the image's right selection), b background, f foreground colour, t line thickness, d dots / lines.
class HistoView final : public ViewBase {
public:
    struct IntensityRange {
        int lower{ 0 };
        int upper{ 255 };
    };
    struct PopulationRange {
        std::size_t lower{ 0 };
        std::size_t upper{ 0 };
    };
    enum class SelectionBehavior {
        AutoIntensity,
        IntensityThreshold,
        IntensityHysteresis,
        PopulationThreshold,
        PopulationHysteresis,
        BoxHysteresis
    };

    explicit HistoView(const std::string& windowHandle = "histoviewwindow");

    // --- Source ---------------------------------------------------------------------------------------------------
    void setSource(ImageView* view); // non-owning; follows it while both are open. nullptr: stop following
    ImageView* getSource() const noexcept {
        return source;
    }
    void setImage(const cv::Mat& image); // a fixed image instead of a followed view (converted to 8-bit grey)

    // --- Appearance -----------------------------------------------------------------------------------------------
    void setBackgroundColor(cv::Scalar color = cv::Scalar());
    cv::Scalar getBackgroundColor() const noexcept {
        return backgroundColor;
    }
    void setSolidForegroundColor(cv::Scalar color = cv::Scalar(255, 255, 255));
    cv::Scalar getSolidForegroundColor() const noexcept {
        return foregroundColor;
    }
    void setThickness(int value = 3);
    int getThickness() const noexcept {
        return thickness;
    }
    void drawConnectingLines(bool connected = true);
    bool isConnectedByLines() const noexcept {
        return !drawDots;
    }
    void setViewInColor(bool viewInColor); // standalone only; a followed view's setting wins
    bool isViewInColor() const noexcept {
        return viewInColor;
    }

    // --- Selections -----------------------------------------------------------------------------------------------
    // When false, the selected range is grey and its complement is colourized.
    void setColorSelectedRange(bool colorSelected = true);
    bool isColoringSelectedRange() const noexcept {
        return colorSelectedRange;
    }
    void setThreshold(int bin);
    void setHysteresis(int lowerBin, int upperBin);
    void setPopulationThreshold(std::size_t count);
    void setPopulationHysteresis(std::size_t lowerCount, std::size_t upperCount);
    void setSelectionBehavior(SelectionBehavior behavior) noexcept {
        selectionBehavior = behavior;
    }
    SelectionBehavior getSelectionBehavior() const noexcept {
        return selectionBehavior;
    }
    void clearIntensitySelection();
    void clearPopulationSelection();
    void clearSelections();
    bool hasIntensitySelection() const noexcept {
        return selectedRange.has_value();
    }
    bool hasPopulationSelection() const noexcept {
        return selectedPopulation.has_value();
    }
    bool hasHysteresisSelection() const noexcept {
        return selectedRange.has_value() && selectionIsHysteresis;
    }
    std::optional<IntensityRange> getIntensitySelection() const noexcept {
        return selectedRange;
    }
    std::optional<PopulationRange> getPopulationSelection() const noexcept {
        return selectedPopulation;
    }

    // --- Class bands ----------------------------------------------------------------------------------------------
    // 'binClass': class of each bin (-1 = none); 'colors': one per class.
    void setClassBands(const std::array<int, 256>& binClass, std::vector<cv::Scalar> colors);
    // Curves y = count at bin x, drawn over the histogram in the given colours.
    void setClassCurves(std::vector<std::function<double(double)>> curves, std::vector<cv::Scalar> colors);
    void clearClassBands(); // bands and curves

    // --- Results --------------------------------------------------------------------------------------------------
    // The bin counts currently shown (index = 8-bit display intensity 0..255). Read-only, so other views (e.g. the
    // regression plot) can work on the same histogram; getHistogramVersion() changes whenever the counts may have.
    const std::array<std::size_t, 256>& getHistogram() const noexcept {
        return histogram;
    }
    std::uint64_t getHistogramVersion() const noexcept {
        return histogramVersion;
    }
    // Raw data statistics for the pixels included by the current selection. The followed view must have raw data.
    bool printSelectedRawStatistics(std::ostream& output) const;

    bool handleKey(int key) override;
    void printKeyHelp(std::ostream& out) const override;

protected:
    bool canOpen() const override;
    void onOpened() override;
    void poll() override;
    cv::Mat buildBaseView() const override;
    cv::Mat buildOverlay() const override;
    cv::Point convertWindowToImageCoordinates(const cv::Point& point) const override;
    cv::Point convertImageToWindowCoordinates(const cv::Point& point) const override;
    void onMouseMove() override;
    void onLeftDragDone() override;

private:
    void synchronizeWithSource();
    void setHistogramImage(const cv::Mat& image);
    void computeHistogram(const cv::Mat& image);
    cv::Point2d pixelsPerUnit() const noexcept;
    bool isColorizedBin(int bin) const noexcept;
    bool isSelectedBin(int bin) const noexcept;
    int binAt(const cv::Point& point) const noexcept;
    std::size_t populationAt(const cv::Point& point) const noexcept;
    cv::Mat buildSelectionColorMap() const;
    void applyIntensitySelection();
    void reportSelectedRawStatistics(); // to the status window

    ImageView* source{ nullptr }; // non-owning; must outlive this view or be detached with setSource(nullptr)
    std::uint64_t seenViewportVersion{ 0 };
    std::uint64_t seenOptionVersion{ 0 };

    std::array<std::size_t, 256> histogram{};
    std::uint64_t histogramVersion{ 0 };
    cv::Mat histogramSource; // the 8-bit grey image the counts come from
    std::size_t maximumCount{ 0 };

    cv::Scalar backgroundColor{ 0, 0, 0 };
    cv::Scalar foregroundColor{ 255, 255, 255 };
    bool drawDots{ false };
    int thickness{ 3 };
    bool viewInColor{ false };
    cv::Mat colormap;            // what the histogram is drawn with (the selection-derived map)
    cv::Mat sourceColormap;      // the user's colour map, before selections grey parts of it
    cv::Mat lastAppliedColormap; // the derived map last pushed to the source view

    std::optional<IntensityRange> selectedRange;
    std::optional<PopulationRange> selectedPopulation;
    bool selectionIsHysteresis{ false };
    bool colorSelectedRange{ true };
    SelectionBehavior selectionBehavior{ SelectionBehavior::AutoIntensity };

    std::array<int, 256> bandClass{};
    std::vector<cv::Scalar> bandColors;
    std::vector<std::function<double(double)>> classCurves;
    std::vector<cv::Scalar> curveColors;
};
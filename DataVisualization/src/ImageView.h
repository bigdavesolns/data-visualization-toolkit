#pragma once

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <stack>
#include <string>
#include <vector>

#include "ViewBase.h"

// Shows an image (grey or colour), with zooming and selections:
//   - left drag zooms to the dragged rectangle (undo / redo with Ctrl-Z / Ctrl-Y);
//   - right drag marks a selection (kept as a white frame) and shows its raw-data statistics in the status window;
//     v puts them in the journal;
//   - right click shows the raw value under the mouse in the status bar and the status window (on a floating
//     window, a right click hides that window instead; see ViewBase);
//   - a grey image can be false-coloured with any colour map (built-in or custom), with an optional value spectrum
//     strip at the right edge;
//   - with keep-aspect on, the picture keeps the zoomed region's aspect ratio, centred in its pane; otherwise it
//     fills the pane.
//
// Raw data. The image shown is usually a display version of some data (normalized to 8 bits, say). associateRawData()
// links the original, same-sized matrix, so statistics and click readouts report the real values.
//
// Followers. Other views (HistoView) follow what this one shows: getViewportImage() is the zoomed region, and the
// version counters tell a follower that something changed since it last looked, without consuming the change, so
// any number of followers can watch the same view.
//
// Class map. A label image (one class per pixel, e.g. from Classification.h) can be drawn over the image, one colour
// per class, blended at an adjustable opacity, with a legend (a floating window, top left) whose entries switch
// classes on and off.
//
// Settings changed by key (aspect, colour map, opacity) are acknowledged in the status window.
//
// Keys (while open): A aspect, Ctrl-Z / Ctrl-Y undo / redo zoom, C false colour, c next colour map, R reverse it,
// S spectrum strip, O show / hide the class map, o class map opacity; to the journal: p the zoom history, v raw
// statistics, space colour map and viewport.
class ImageView : public ViewBase {
public:
    explicit ImageView(const std::string& windowHandle = "imageview");

    // --- Image ----------------------------------------------------------------------------------------------------
    // Replaces the image (copied), resets zoom and selections, and colours it as the original
    // (setViewInColorAsOriginal).
    void setImage(const cv::Mat& image);
    bool hasImage() const noexcept {
        return !orig.empty();
    }
    const cv::Mat& getImage() const noexcept { // the whole image, as given
        return orig;
    }
    void associateRawData(const cv::Mat* rawData); // non-owning; must stay alive (and the same size) while associated
    void clearRawDataAssociation() noexcept;
    bool hasAssociatedRawData() const noexcept;
    const cv::Mat* getAssociatedRawData() const noexcept;

    // --- View options ---------------------------------------------------------------------------------------------
    void setShowValueSpectrum(bool show);
    bool isShowingValueSpectrum() const noexcept {
        return _showSpectrum;
    }
    void setSpectrumColorMap(int colormap, bool reverse = false); // a built-in cv::COLORMAP_*
    void setSpectrumColorMap(const cv::Mat& colormap);            // 256 entries, CV_8UC3
    cv::Mat getSpectrumColorMap() const;
    int getColormapIndex() const noexcept { // the built-in map last chosen (also while a custom one is shown)
        return colormapIndex;
    }
    bool isColormapReversed() const noexcept {
        return colormapReversed;
    }
    void setViewInColor(bool viewAsColor);
    void setViewInColorAsOriginal();
    bool isViewInColor() const noexcept {
        return _viewAsColor;
    }
    void setKeepAspect(bool keep);
    bool isKeepAspect() const noexcept {
        return _aspectLocked;
    }
    void setMaximumWindowSize(cv::Size size); // the room for the picture; in a pane, the pane's size replaces it

    // --- Zoom and selections --------------------------------------------------------------------------------------
    cv::Rect getCurrentLeftSelectRect() const noexcept { // the viewport
        return viewport;
    }
    cv::Rect getCurrentRightSelectRect() const;
    bool undoLeft();
    bool redoLeft();
    bool undoRight();
    bool redoRight();
    void clearRightSelection();

    cv::Mat getViewImage() const;     // what the window shows
    cv::Mat getViewportImage() const; // the zoomed region of the image, unscaled

    // Change counters for followers: compare with the value seen last time.
    std::uint64_t getViewportVersion() const noexcept { // image or zoom
        return viewportVersion;
    }
    std::uint64_t getViewOptionVersion() const noexcept { // colour map, colouring, spectrum
        return viewOptionVersion;
    }

    // --- Class map ------------------------------------------------------------------------------------------------
    // 'labels': CV_32SC1, the image's size, class index per pixel (-1 = unclassified). 'names' label the legend (one
    // per class; the class count is names.size()); 'colors' default to categoricalColor (helpers.h). Shown at once.
    void setClassMap(const cv::Mat& labels, const std::vector<std::string>& names, std::vector<cv::Scalar> colors = {});
    void clearClassMap();
    bool hasClassMap() const noexcept {
        return !classLabels.empty();
    }
    const cv::Mat& getClassMap() const noexcept {
        return classLabels;
    }
    int getClassCount() const noexcept {
        return static_cast<int>(classNames.size());
    }
    const std::vector<cv::Scalar>& getClassColors() const noexcept {
        return classColors;
    }
    void setClassMapVisible(bool visible);
    bool isClassMapVisible() const noexcept {
        return classMapVisible;
    }
    void setClassOpacity(double opacity); // 0 (invisible) .. 1 (opaque)
    double getClassOpacity() const noexcept {
        return classOpacity;
    }
    void setClassVisible(std::size_t index, bool visible); // also the legend's click toggle
    bool isClassVisible(std::size_t index) const noexcept {
        return index < classHidden.size() && !classHidden[index];
    }

    // --- Reports --------------------------------------------------------------------------------------------------
    // Uses the right-drag selection when there is one, otherwise the viewport. False when no raw data is available.
    bool printRawSelectionStatistics(std::ostream& output) const;
    void printSelectionHistory(std::ostream& output); // the zoom undo stack, newest first
    void printStatus(std::ostream& output) const;     // colour map and viewport

    bool handleKey(int key) override;
    void printKeyHelp(std::ostream& out) const override;

protected:
    cv::Mat orig;           // the image as given
    cv::Rect viewport;      // the zoomed region
    cv::Mat customColormap; // 256 x 1 CV_8UC3 false-colour table

    bool canOpen() const override; // needs an image
    void onOpened() override;
    void onPaneResized(cv::Size size) override;
    cv::Mat buildBaseView() const override;
    cv::Mat buildOverlay() const override;
    cv::Point convertWindowToImageCoordinates(const cv::Point& point) const override;
    cv::Point convertImageToWindowCoordinates(const cv::Point& point) const override;
    void onLeftDragDone() override;
    void onRightDragDone() override;
    void onRightClick() override;

    void resetBuffers();
    void fitPlotToViewport();
    bool hasSpectrumStrip() const noexcept;
    static int spectrumWidth(int plotWidth) noexcept; // of the strip beside a picture this wide
    cv::Rect clippedImageRectangle(const cv::Point& first, const cv::Point& second) const;
    void drawPersistentRightSelection(cv::Mat& view) const;
    void viewportChanged();
    void viewOptionsChanged();
    void drawClassMap(cv::Mat& view) const;

private:
    std::vector<cv::Point> leftClicks;
    std::vector<cv::Point> rightClicks;
    std::stack<cv::Rect> leftSelectionHistory;
    std::stack<cv::Rect> leftSelectionRedo;
    std::stack<cv::Rect> rightSelectionHistory;
    std::stack<cv::Rect> rightSelectionRedo;
    bool _aspectLocked{ false };
    bool _viewAsColor{ false };
    bool _showSpectrum{ false };
    int colormapIndex{ cv::COLORMAP_JET };
    bool colormapReversed{ false };
    std::uint64_t viewportVersion{ 0 };
    std::uint64_t viewOptionVersion{ 0 };
    const cv::Mat* pdata{ nullptr };

    cv::Mat classLabels; // CV_32SC1, empty when no class map
    std::vector<std::string> classNames;
    std::vector<cv::Scalar> classColors;
    std::vector<bool> classHidden;
    bool classMapVisible{ true };
    double classOpacity{ 0.5 };
    std::shared_ptr<Legend> classLegend;
};
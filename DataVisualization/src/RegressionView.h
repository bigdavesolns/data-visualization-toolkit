#pragma once

#include <array>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "PlotView.h"
#include "Regression.h"

// Interactive regression analysis of one data series. A PlotView with two plots, the samples (plot 0) and the model
// on screen (plot 1), that fits the models of Regression.h to the samples and owns the whole fitting session the
// keyboard drives: which model is on screen, the side-by-side comparison, the iterative stage fit, stages kept by
// hand, and the selection criterion. Console reports go to the stream given to the constructor (std::cout by default):
// the reports keys ask for (F, I, k / u / U) always. Everything else goes to the window's status box (see ViewBase):
// the fit or stage summary after m / n, acknowledgements (B, a k or u that could not act) and automatic announcements
// (new data, entering or leaving stage mode); the console gets a copy when verbose (-v, see helpers.h), and also, for
// the acknowledgements, while the window is closed. The plot, its title and caption follow every step.
//
// Views (r cycles them; each shows the current model or stage):
//   DataAndModel  observations, the fit, and the shaded area between them.
//   Residuals     only the residuals r = observed - model, as stems from a zero line with the y axis centred on zero:
//                 dark green above, dark red below, and a sign-runs count. Random scatter means the model captured
//                 the trend; a bow, wave or funnel points to a better model.
//   Components    each stage of the fit as its own curve, in its own colour, with a legend (a floating window, top
//                 left). Clicking a legend entry hides or shows that stage; while any are hidden, the other two views
//                 use the sum of the visible stages, and the caption says how many are hidden.
//
// Keys (handleKey; printKeyHelp lists them):
//   m / n  next / previous model (in stage mode: next / previous stage)      r  cycle the views above
//   F      compare all models, show the best by the criterion
//   I      iterative stage fit; enter / leave stage mode                       B  switch criterion AICc <-> BIC
//   k      keep the fit as a manual stage (in stage mode: adopt stages so far) u / U  undo one / all kept stages
//   G / g  cursor guides on / off (PlotView)
// The caption, legend and status boxes hide with a right click and come back with the backtick (ViewManager).
//
// Slow fits show a progress indicator (ViewBase::runWithProgress), and Escape aborts them. After F or I the plot stays
// as it was; F keeps the models it had finished, so pressing it again only does the rest. After m / n the model is
// selected but has no curve, so the next m / n moves on past it; coming back to it, or F, tries it again.
class RegressionView final : public PlotView {
public:
    enum class DisplayMode {
        DataAndModel,
        Residuals,
        Components,
    };

    explicit RegressionView(const std::string& windowHandle = "regressionwindow", std::ostream& console = std::cout);

    // --- Data -------------------------------------------------------------------------------------------------------
    // Replaces the samples being analysed. 'source' names them in the console reports ("first CSV row"). Fits, the F
    // verdict, the iterative result and kept stages all describe the old data, so they are dropped; the selected model
    // stays and is refitted when shown. With 'announce', a line on the console says what is now plotted.
    void setSamples(std::vector<cv::Point2d> samples, const std::string& source, bool announce = true);
    const std::vector<cv::Point2d>& getSamples() const noexcept {
        return samples;
    }
    const std::string& getSource() const noexcept {
        return source;
    }

    // --- Keyboard ---------------------------------------------------------------------------------------------------
    // m, n, r (and G / g) change only what the window shows, so they are taken only while it is open; the others
    // work with it closed too, and the window shows their result once it is opened.
    bool handleKey(int key) override;
    void printKeyHelp(std::ostream& out) const override;

    // --- Session actions (what the keys do) -------------------------------------------------------------------------
    void showNext();         // m: next model, or next stage in stage mode
    void showPrevious();     // n: previous model, or previous stage in stage mode
    void compareModels();    // F: print every model side by side and show the best by the criterion
    void toggleStageMode();  // I: run (or reuse) the iterative fit and step through it; again to leave
    void toggleCriterion();  // B: AICc <-> BIC for F and I
    void keepStage();        // k: keep the fit shown as the next manual stage (stage mode: adopt stages up to here)
    void undoStage();        // u: drop the last kept stage
    void clearStages();      // U: drop every kept stage
    void cycleDisplayMode(); // r: data + model -> residuals -> stage curves -> data + model

    regression::Criterion getCriterion() const noexcept {
        return criterion;
    }

    // --- Display ----------------------------------------------------------------------------------------------------
    void setDisplayMode(DisplayMode mode);
    DisplayMode getDisplayMode() const noexcept {
        return displayMode;
    }
    // Residual stem colours (BGR). Defaults are dark green for r > 0 and dark red for r < 0.
    void setResidualColors(cv::Scalar positive, cv::Scalar negative);

    // Stage curves of the Components view (the session sets them). Visibility is the legend's click toggle; it
    // survives the session re-sending the curves for every stage whose label is unchanged at the same position.
    std::size_t getComponentCount() const noexcept {
        return components.size();
    }
    void setComponentVisible(std::size_t index, bool visible);
    bool isComponentVisible(std::size_t index) const noexcept {
        return index < componentHidden.size() && !componentHidden[index];
    }
    void showAllComponents();
    // The fits behind the stage curves, in legend order: the components of the stage shown, or the kept stages plus
    // the candidate. For using the fit elsewhere, e.g. one intensity class per fitted peak of a histogram.
    const std::vector<regression::Result>& getShownComponents() const noexcept {
        return shownComponents;
    }

protected:
    Bounds bounds() const override; // per display mode
    std::string cursorReadout(const cv::Point2d& position) const override;
    cv::Mat buildBaseView() const override;

private:
    struct Component {
        std::string label; // legend entry
        Function function;
    };
    static constexpr std::size_t dataPlot = 0, modelPlot = 1;

    // --- Session -------------------------------------------------------------------------------------------------
    const regression::Result& fitFor(std::size_t index); // model 'index' fitted to fitTarget (cached)
    void forgetAbortedFits();                            // so they are tried again when next needed
    regression::Result displayedFit(std::size_t index);  // ... plus the kept stages, scored on the samples
    void retarget();                                     // after keeping / dropping stages: fit what they leave
    void dropStages(bool all);                           // u / U
    void setStageCurves(const std::vector<regression::Result>& stages, const regression::Result* trying);
    std::string viewSuffix() const; // window-title suffix naming the view, when not data + model
    void showFit(bool announce);    // put the selected model (plus kept stages) on the plot, title and caption
    void showStage(bool announce);  // stage mode counterpart: the combined fit after stage 'stageIndex'
    void refreshPlot();             // showStage or showFit, whichever is active
    void stepModel(bool forward);   // m / n outside stage mode
    void stepStage(bool forward);   // m / n in stage mode

    std::vector<cv::Point2d> samples;
    std::string source;
    std::ostream& console;
    // Fits of every model, computed when first shown and cached until the fit target changes. The polynomial fits are
    // instant, but the others search their nonlinear parameters and can take a moment on very long rows.
    std::array<std::optional<regression::Result>, regression::allModels.size()> fits;
    std::array<bool, regression::allModels.size()> fitAborted{}; // the cached result only stands in for a stopped fit
    std::size_t fitIndex;                    // selected model, an index into regression::allModels (Linear at first)
    std::optional<std::size_t> bestFitIndex; // winner of the last F comparison, marked in the window title
    // Criterion for model selection (B toggles): F ranks by it, and the iterative fit selects and stops by it. AICc by
    // default; BIC penalizes each parameter by ln(n), so it keeps fewer components and is far less likely to model
    // noise on long rows.
    regression::Criterion criterion{ regression::Criterion::AICc };
    // Iterative fit (I), computed on first use and cached until the samples or the criterion change. While stageMode
    // is on, the plot shows stage 'stageIndex' of it.
    std::optional<regression::Iteration> iteration;
    bool stageMode{ false };
    std::size_t stageIndex{ 0 };
    // Manual stages (k / u / U), the hands-on counterpart of I: each records the components kept so far and their
    // combined fit. While any are kept, the models are fitted to what they leave over ('fitTarget'), and the plot shows
    // the kept components plus the candidate, always against the samples. Kept exactly as chosen (no backfitting), so
    // the sequence is the user's own decomposition.
    std::vector<regression::Stage> manualStages;
    std::vector<cv::Point2d> fitTarget; // the samples, or the residuals of the kept stages

    // --- Display -------------------------------------------------------------------------------------------------
    void setSessionModel(Function model);            // the model the session shows (before hiding stages)
    void setSessionCaption(const std::string& text); // the session's caption (before the hidden-stages note)
    void applyComponentVisibility();                 // model plot and caption after a visibility change
    void setComponents(std::vector<Component> components);
    void updateLegend();
    std::size_t hiddenComponentCount() const noexcept;
    static cv::Scalar componentColor(std::size_t index); // categoricalColor: the n-th stage gets the n-th colour
    Bounds residualBounds() const;
    Bounds componentBounds() const;
    // (x, observed - model) at every sample where the model on screen is finite; empty without a model.
    std::vector<cv::Point2d> residuals() const;
    std::optional<double> residualAt(double x) const; // observed (interpolated) - model at x
    void drawResidualShading(cv::Mat& image, const Bounds& bounds, const cv::Rect& area) const;
    void drawResiduals(cv::Mat& image, const Bounds& bounds, const cv::Rect& area) const;
    void drawComponents(cv::Mat& image, const Bounds& bounds, const cv::Rect& area) const;

    Function sessionModel;
    std::string sessionCaption;
    DisplayMode displayMode{ DisplayMode::DataAndModel };
    cv::Scalar residualShadeColor{ 0, 0, 220 };    // BGR: the area between data and model
    cv::Scalar positiveResidualColor{ 0, 100, 0 }; // BGR dark green
    cv::Scalar negativeResidualColor{ 0, 0, 139 }; // BGR dark red
    std::vector<Component> components;
    std::vector<bool> componentHidden;               // parallel to 'components'; true = toggled off from the legend
    std::shared_ptr<Legend> legend;                  // shown in the Components view
    std::vector<regression::Result> shownComponents; // the fits behind 'components'
};
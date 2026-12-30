#include "RegressionView.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <sstream>

#include "helpers.h"

namespace {

    // ---------------------------------------------------------------------------------------------------------------
    // Reports for the journal. All numbers come from Regression.h; this is presentation only. See the comment block at the
    // top of Regression.h for what each metric means and the rules of thumb used in the notes below.
    // formatFixed / formatSignificant (helpers.h) print "n/a" for undefined (NaN) metrics.
    // ---------------------------------------------------------------------------------------------------------------

    // Summary of a single fit for the status window, shown when cycling models with m/n: the model's name in the model
    // curve's colour, its scores, and its equation.
    std::vector<TextWindow::Line> fitSummary(const regression::Result& fit, const cv::Scalar& modelColor) {
        using Line = TextWindow::Line;
        Line heading(std::string(regression::name(fit.model)), modelColor);
        if (!fit.valid)
            return { heading.add(std::string(" not available (needs ") + regression::requirements(fit.model) + ")") };
        heading.add("  R^2 " + formatFixed(fit.rSquared, 6) + "  adj R^2 " + formatFixed(fit.adjustedRSquared, 6));
        return { heading,
                Line("RMSE " + formatSignificant(fit.rmse, 5) + "  AICc " + formatFixed(fit.aicc, 2) + "  BIC " +
                     formatFixed(fit.bic, 2) + "  DW " + formatFixed(fit.durbinWatson, 3)),
                Line(fit.equation) };
    }

    // Rough relative time to fit a model to a long row, so the progress of a comparison moves evenly.
    double fitCost(regression::Model model) noexcept {
        switch (model) {
        case regression::Model::Sinusoidal:
        case regression::Model::DampedSinusoidal:
            return 5.0;
        case regression::Model::GaussianLinear:
            return 3.0;
        case regression::Model::Gaussian:
        case regression::Model::Logistic:
            return 2.0;
        case regression::Model::Lorentzian:
            return 1.0;
        case regression::Model::Exponential:
        case regression::Model::PowerLaw:
            return 0.25;
        default:
            return 0.01; // solved directly
        }
    }

    // Side-by-side comparison of every model (F key), ranked by 'criterion' (AICc or BIC, the B key), followed by the
    // verdict on the last line. Both criteria are always shown; the delta column and the verdict use the selected one.
    // Returns the comparison so the caller can act on the verdict (the view switches to the best model).
    regression::Comparison printFitComparison(std::ostream& out, const std::vector<regression::Result>& fits,
        std::size_t sampleCount, const std::string& source,
        regression::Criterion criterion) {
        const regression::Comparison comparison = regression::compare(fits, criterion);
        const std::string criterionName = regression::name(criterion);

        out << "Regression fits for " << sampleCount << " samples (" << source << "); * marks the lowest " << criterionName
            << ":\n";
        out << ink::heading << std::left << std::setw(13) << "Model" << std::right << std::setw(10) << "R^2" << std::setw(11) << "adj R^2"
            << std::setw(12) << "RMSE" << std::setw(11) << "AICc" << std::setw(9) << ("d" + criterionName) << std::setw(11)
            << "BIC" << std::setw(8) << "DW" << "  Equation\n"
            << ink::plain;
        for (std::size_t i = 0; i < fits.size(); ++i) {
            const regression::Result& fit = fits[i];
            const bool isBest = comparison.best && *comparison.best == i;
            out << (isBest ? ink::good
                : fit.valid ? ink::plain
                : ink::dim)
                << std::left << std::setw(13) << (std::string(regression::name(fit.model)) + (isBest ? " *" : ""))
                << std::right;
            if (!fit.valid) {
                out << "not available (needs " << regression::requirements(fit.model) << ")\n";
                continue;
            }
            out << std::setw(10) << formatFixed(fit.rSquared, 6) << std::setw(11) << formatFixed(fit.adjustedRSquared, 6)
                << std::setw(12) << formatSignificant(fit.rmse, 5) << std::setw(11) << formatFixed(fit.aicc, 2)
                << std::setw(9) << formatFixed(comparison.delta[i], 2) << std::setw(11) << formatFixed(fit.bic, 2)
                << std::setw(8) << formatFixed(fit.durbinWatson, 3) << "  " << fit.equation << "\n";
        }

        out << ink::plain;
        if (!comparison.best) {
            out << (criterion == regression::Criterion::BIC
                ? "Best fit: undetermined (BIC needs at least p + 2 samples, i.e. 3 for constant up to 7 for the "
                "5-parameter models)\n"
                : "Best fit: undetermined (AICc needs at least p + 3 samples, i.e. 4 for constant up to 8 for the "
                "5-parameter models)\n");
            return comparison;
        }
        const regression::Result& best = fits[*comparison.best];

        // Notes go above the verdict so that "Best fit:" is always the last line.
        // 1) Close contenders. delta < 2 means the data cannot really tell the models apart; if one of them is simpler
        //    than the winner, it is usually the better choice.
        out << ink::note;
        if (!comparison.plausible.empty()) {
            out << "  note: also within 2 " << criterionName << " of the best (about as well supported):";
            std::string simpler;
            for (std::size_t i : comparison.plausible) {
                out << ' ' << regression::name(fits[i].model);
                if (fits[i].parameterCount < best.parameterCount && simpler.empty())
                    simpler = regression::name(fits[i].model);
            }
            out << "\n";
            if (!simpler.empty())
                out << "  note: " << simpler << " has fewer parameters and may be the better choice\n";
        }
        // 2) Shape check. The criterion only ranks the candidates offered; Durbin-Watson tells whether even the winner
        //    leaves a systematic pattern in its residuals, i.e. whether the right model family is missing from the list.
        //    Skipped below 15 samples: DW swings widely on short series (its published tables start at n = 15).
        constexpr std::size_t minimumSamplesForDurbinWatson = 15;
        if (sampleCount >= minimumSamplesForDurbinWatson && std::isfinite(best.durbinWatson) &&
            (best.durbinWatson < 1.5 || best.durbinWatson > 2.5))
            out << "  note: Durbin-Watson " << formatFixed(best.durbinWatson, 2)
            << (best.durbinWatson < 1.5 ? " (residuals run in streaks)" : " (residuals alternate sign)")
            << " - even the best model leaves a pattern; none of these may capture the shape\n";

        // The weight (Akaike weight for AICc, approximate posterior probability for BIC) is only informative when there was
        // a real choice; with a single rankable model (short rows, where the criterion is undefined for the larger models)
        // say that instead of printing a misleading 1.000.
        const auto rankedCount = std::count_if(comparison.delta.begin(), comparison.delta.end(),
            [](double delta) { return std::isfinite(delta); });
        out << ink::good << "Best fit: " << regression::name(best.model) << "  (" << criterionName << "="
            << formatFixed(regression::score(best, criterion), 2);
        if (rankedCount > 1)
            out << (criterion == regression::Criterion::BIC ? ", BIC weight=" : ", Akaike weight=")
            << formatFixed(comparison.weight[*comparison.best], 3);
        else
            out << ", only model with enough samples to rank";
        out << ", adj R^2=" << formatFixed(best.adjustedRSquared, 4) << ", DW=" << formatFixed(best.durbinWatson, 2)
            << ")  " << best.equation << "\n"
            << ink::plain;
        return comparison;
    }

    // Three-line plot caption shared by automatic stage mode and manual stages: a heading, the component models of the
    // combined fit, and how far that fit is from leaving random residuals.
    std::string fitCaption(const std::string& heading, const std::string& componentNames, const regression::Result& fit) {
        std::ostringstream caption;
        caption << heading << "\n"
            << componentNames << "\n"
            << "R^2 " << formatFixed(fit.rSquared, 4) << ", runs " << fit.runs.runs << " vs "
            << formatFixed(fit.runs.expected, 1) << " if random";
        return caption.str();
    }

    // One-line console summary for one stage of an iterative fit (stage mode, m/n keys).
    void printStageSummary(std::ostream& out, const regression::Iteration& iteration, std::size_t index) {
        const regression::Stage& stage = iteration.stages[index];
        out << "Stage " << stage.index << "/" << iteration.stages.size() << "  added " << std::left << std::setw(12)
            << regression::name(stage.component.model) << std::right << "R^2=" << formatFixed(stage.combined.rSquared, 6)
            << "  " << regression::name(iteration.criterion) << "="
            << formatFixed(regression::score(stage.combined, iteration.criterion), 2)
            << "  runs=" << stage.combined.runs.runs << " (expected " << formatFixed(stage.combined.runs.expected, 1)
            << ", z=" << formatFixed(stage.combined.runs.z, 2) << ")  DW=" << formatFixed(stage.combined.durbinWatson, 2)
            << "  " << stage.combined.equation << "\n";
    }

    // Stage-by-stage table (one row per stage, metrics of the combined model after that stage), followed by the
    // equations of the final components. Shared by the automatic (I) and manual (k / u) stage printouts; 'criterion' picks
    // the score column (the one the run was driven by: the I fit's criterion, or the B setting for manual stages).
    void printStageTable(std::ostream& out, const std::vector<regression::Stage>& stages, const std::string& lastColumn,
        regression::Criterion criterion) {
        out << ink::heading << std::left << std::setw(7) << "Stage" << std::setw(13) << "Added" << std::right << std::setw(10) << "R^2"
            << std::setw(11) << "adj R^2" << std::setw(11) << regression::name(criterion) << std::setw(7) << "runs"
            << std::setw(10) << "expected" << std::setw(8) << "z" << std::setw(7) << "DW" << "  " << lastColumn << "\n"
            << ink::plain;
        for (const regression::Stage& stage : stages) {
            const regression::Result& combined = stage.combined;
            out << std::left << std::setw(7) << stage.index << std::setw(13) << regression::name(stage.component.model)
                << std::right << std::setw(10) << formatFixed(combined.rSquared, 6) << std::setw(11)
                << formatFixed(combined.adjustedRSquared, 6) << std::setw(11)
                << formatFixed(regression::score(combined, criterion), 2) << std::setw(7) << combined.runs.runs
                << std::setw(10) << formatFixed(combined.runs.expected, 1) << std::setw(8)
                << formatFixed(combined.runs.z, 2) << std::setw(7) << formatFixed(combined.durbinWatson, 2) << "  "
                << combined.equation << "\n";
        }
        if (stages.empty())
            return;
        const regression::Stage& last = stages.back();
        out << ink::good << "Model: " << last.combined.equation << " (" << last.combined.parameterCount << " parameters)\n"
            << ink::plain;
        for (std::size_t i = 0; i < last.components.size(); ++i)
            out << "  " << i + 1 << ". " << std::left << std::setw(12) << regression::name(last.components[i].model)
            << std::right << last.components[i].equation << "\n";
    }

    // The full stage sequence of an iterative fit (I key), in order, ending with why it stopped.
    void printIteration(std::ostream& out, const regression::Iteration& iteration, std::size_t sampleCount,
        const std::string& source) {
        if (iteration.stages.empty()) {
            out << "Iterative fit: nothing to show - " << regression::describe(iteration.stopReason) << "\n";
            return;
        }
        out << "Iterative residual fit for " << sampleCount << " samples (" << source << "); started from "
            << regression::name(iteration.stages.front().component.model)
            << (iteration.startRank == 1 ? " (best single model by "
                : " (rank " + std::to_string(iteration.startRank) + " by ")
            << regression::name(iteration.criterion) << (iteration.startRank == 1 ? "" : ", lowest final score") << "):\n";
        printStageTable(out, iteration.stages, "Combined model (after backfitting)", iteration.criterion);
        if (iteration.rejected)
            out << ink::note << "  note: a further " << regression::name(iteration.rejected->model)
            << " stage was tried and dropped because it did not lower the combined "
            << regression::name(iteration.criterion) << "\n"
            << ink::plain;
        const regression::Stage& last = iteration.stages.back();
        out << "Stopped after stage " << last.index << ": " << regression::describe(iteration.stopReason) << " (runs "
            << last.combined.runs.runs << " vs " << formatFixed(last.combined.runs.expected, 1)
            << " expected, z=" << formatFixed(last.combined.runs.z, 2) << ")\n";
    }

    // The manually kept stages (k / u / U keys), in order, ending with whether the residuals now look random. Uses the
    // same runs test as the automatic mode, so the last line answers "should I keep going?".
    void printManualSequence(std::ostream& out, const std::vector<regression::Stage>& stages, std::size_t sampleCount,
        const std::string& source, regression::Criterion criterion) {
        if (stages.empty()) {
            out << "No kept stages: m/n/F fit the data itself again\n";
            return;
        }
        out << "Manual fit sequence for " << sampleCount << " samples (" << source << "):\n";
        printStageTable(out, stages, "Combined model", criterion);
        const regression::RunsTest& runs = stages.back().combined.runs;
        out << (runs.looksRandom() ? "Residuals look random (runs test passed): " : "Residuals still show a pattern: ")
            << "runs " << runs.runs << " vs " << formatFixed(runs.expected, 1) << " expected, z=" << formatFixed(runs.z, 2)
            << (runs.looksRandom() ? "; another stage is probably fitting noise\n"
                : "; m/n/F now fit what is left, k keeps the next stage, u undoes\n");
    }
} // namespace

// =====================================================================================================================
// Construction and data
// =====================================================================================================================

RegressionView::RegressionView(const std::string& windowHandle, std::ostream& consoleStream)
    : PlotView(windowHandle), console(consoleStream),
    fitIndex(static_cast<std::size_t>(
        std::find(regression::allModels.begin(), regression::allModels.end(), regression::Model::Linear) -
        regression::allModels.begin())) {
    setTitle("Data / model plot");

    Style dataStyle; // observations: light blue line with dots
    dataStyle.color = cv::Scalar(255, 220, 0);
    addData({}, dataStyle, "data");
    Style modelStyle; // model: green curve on top
    modelStyle.color = cv::Scalar(0, 255, 0);
    modelStyle.thickness = 2;
    addFunction({}, modelStyle, "model");

    legend = addFloatingWindow(std::make_shared<Legend>(FloatingWindow::Dock::TopLeft));
    legend->setVisible(false);
    legend->setToggleHandler([this](std::size_t index, bool enabled) { setComponentVisible(index, enabled); });
}

void RegressionView::setSamples(std::vector<cv::Point2d> newSamples, const std::string& newSource, bool announce) {
    samples = std::move(newSamples);
    source = newSource;
    manualStages.clear();
    iteration.reset();
    stageMode = false;
    retarget();
    setData(dataPlot, samples);
    showFit(false);
    if (announce)
        showStatus("Plot data: " + source + " (" + std::to_string(samples.size()) + " samples); fits and stages reset",
            StatusKind::Automatic, console);
}

// =====================================================================================================================
// Keyboard
// =====================================================================================================================

bool RegressionView::handleKey(int key) {
    // Keys that only change what the window shows. (The backtick, which hides and reveals the caption, legend and
    // status boxes, belongs to the ViewManager now and works on every view.)
    if (key == 'm' || key == 'n' || key == 'r') {
        if (!isOpen())
            return false;
        if (key == 'm')
            showNext();
        else if (key == 'n')
            showPrevious();
        else
            cycleDisplayMode();
        return true;
    }
    // Keys that change the analysis; they work with the window closed too.
    switch (key) {
    case 'F':
        compareModels();
        return true;
    case 'I':
        toggleStageMode();
        return true;
    case 'B':
        toggleCriterion();
        return true;
    case 'k':
        keepStage();
        return true;
    case 'u':
        undoStage();
        return true;
    case 'U':
        clearStages();
        return true;
    default:
        return PlotView::handleKey(key);
    }
}

void RegressionView::printKeyHelp(std::ostream& out) const {
    out << "With plot open: m/n - next/previous regression model (constant, linear, quadratic, cubic, exponential,\n"
        "    logarithmic, power law, logistic, sinusoidal, damped sine, Gaussian, Gaussian on a line, Lorentzian)\n";
    out << "With plot open: r - cycle the view: data + fit -> residuals (green above zero, red below) -> stage curves "
        "(each stage on its own, with legend)\n";
    out << "With plot open: G/g - show/hide cursor guides\n";
    out << "In the stage-curves view: click a legend entry to hide/show that stage (hidden entries are greyed)\n";
    out << "F - Compare all regression fits (R^2, adj R^2, RMSE, AICc, BIC, Durbin-Watson), name the best by the B "
        "criterion and show it in the plot\n";
    out << "I - Iterative residual fit: print the stage sequence and step the plot through it (m/n stages, r cycles "
        "views, I again to leave)\n";
    out << "B - Switch the model selection criterion for F and I between AICc and BIC (currently "
        << regression::name(criterion) << ")\n";
    out << "k - Keep the shown fit as a manual stage; m/n/F then fit what is left (in I stage mode: adopt stages up "
        "to the one shown)\n";
    out << "u - Undo the last kept stage; U - clear all kept stages\n";
}

// =====================================================================================================================
// Session actions
// =====================================================================================================================

void RegressionView::showNext() {
    if (stageMode)
        stepStage(true);
    else
        stepModel(true);
}
void RegressionView::showPrevious() {
    if (stageMode)
        stepStage(false);
    else
        stepModel(false);
}
// Cycles through every model, wrapping around at either end.
void RegressionView::stepModel(bool forward) {
    forgetAbortedFits();
    const std::size_t modelCount = regression::allModels.size();
    fitIndex = (fitIndex + (forward ? 1 : modelCount - 1)) % modelCount;
    showFit(true);
}
// Steps through the iterative fit in order. No wrap-around, so the sequence reads as a progression; at either end
// the stage is simply shown again.
void RegressionView::stepStage(bool forward) {
    if (forward && stageIndex + 1 < iteration->stages.size())
        ++stageIndex;
    else if (!forward && stageIndex > 0)
        --stageIndex;
    showStage(true);
}

// Compares every model on the samples and names the best by the criterion. Computes (and caches) any fit not yet
// viewed. With kept manual stages, each candidate is fitted to their residuals and the table compares the totals
// (kept + candidate) on the samples, so the criterion charges for every parameter in the model.
void RegressionView::compareModels() {
    forgetAbortedFits();
    std::vector<std::size_t> missing;
    double totalCost = 0.0;
    for (std::size_t i = 0; i < fits.size(); ++i)
        if (!fits[i]) {
            missing.push_back(i);
            totalCost += fitCost(regression::allModels[i]);
        }
    if (!missing.empty()) {
        std::vector<regression::Result> computed; // outside the work, so an abort leaves the ones already done
        bool aborted = false;
        try {
            runWithProgress("Comparing " + std::to_string(fits.size()) + " regression models",
                [&](const Progress& progress) {
                    double done = 0.0;
                    for (std::size_t i : missing) {
                        const double next = done + fitCost(regression::allModels[i]) / totalCost;
                        computed.push_back(regression::fit(fitTarget, regression::allModels[i],
                            progress.part(done, next)));
                        progress.report(next);
                        done = next;
                    }
                });
        }
        catch (const OperationAborted&) {
            aborted = true;
        }
        for (std::size_t k = 0; k < computed.size(); ++k)
            fits[missing[k]] = computed[k];
        if (aborted) {
            showStatus("Comparison aborted after " + std::to_string(computed.size()) + " of " +
                std::to_string(missing.size()) + " fits; F does the rest",
                StatusKind::Answer, console);
            return;
        }
    }
    std::vector<regression::Result> allFits;
    for (std::size_t i = 0; i < regression::allModels.size(); ++i)
        allFits.push_back(displayedFit(i));
    const regression::Comparison comparison = regression::compare(allFits, criterion);
    report(std::string("Model comparison: ") +
        (comparison.best ? std::string("best ") + regression::name(allFits[*comparison.best].model)
            : std::string("undetermined")),
        [&](std::ostream& out) {
            if (!manualStages.empty())
                out << "Next stage after kept: " << manualStages.back().combined.equation << "\n";
            printFitComparison(out, allFits, samples.size(), source, criterion);
        });
    // Put the winner on the plot. allFits is in allModels order, so its index is also the m/n position, and cycling
    // simply continues from the best model. showFit(false): the table already has this fit's numbers.
    bestFitIndex = comparison.best;
    stageMode = false; // F always returns to the single-model view
    if (comparison.best)
        fitIndex = *comparison.best;
    showFit(false);
}

// First press: compute the iterative fit (cached), print the stage sequence, and show stage 1 so the sequence can be
// stepped through with m / n. Pressing again returns to the single-model view.
void RegressionView::toggleStageMode() {
    if (stageMode) {
        stageMode = false;
        showFit(false);
        showStatus("Left stage mode; m/n cycle models again", StatusKind::Automatic, console);
        return;
    }
    if (!iteration) {
        status(console) << "Fitting stages by " << regression::name(criterion)
            << " (all models per stage, backfitting, 3 starting models)...\n"
            << std::flush;
        regression::IterationOptions options;
        options.criterion = criterion;
        try {
            iteration = runWithProgress(std::string("Iterative fit by ") + regression::name(criterion),
                [&](const Progress& progress) {
                    options.progress = progress;
                    return regression::fitIteratively(samples, options);
                });
        }
        catch (const OperationAborted&) {
            showStatus("Iterative fit aborted; m/n still cycle models", StatusKind::Answer, console);
            return;
        }
    }
    const std::size_t stageCount = iteration->stages.size();
    report(std::string("Iterative fit by ") + regression::name(criterion) + ": " + std::to_string(stageCount) +
        (stageCount == 1 ? " stage" : " stages"),
        [this](std::ostream& out) { printIteration(out, *iteration, samples.size(), source); });
    if (iteration->stages.empty())
        return;
    stageMode = true;
    stageIndex = 0;
    showStage(false);
    showStatus("Stage mode: m/n step through the stages, r cycles fit / residuals / stage curves, I leaves",
        StatusKind::Automatic, console);
}

// The cached iterative run and the last F verdict belong to the old criterion, so they are dropped (and stage mode
// left); the next F or I uses the new one.
void RegressionView::toggleCriterion() {
    criterion = criterion == regression::Criterion::AICc ? regression::Criterion::BIC : regression::Criterion::AICc;
    iteration.reset();
    bestFitIndex.reset();
    if (stageMode) {
        stageMode = false;
        showFit(false);
    }
    showStatus(std::string("F and I now select by ") + regression::name(criterion) +
        (criterion == regression::Criterion::BIC
            ? " (ln(n) penalty per parameter: simpler models, less noise-fitting)"
            : " (penalty of about 2 per parameter)"),
        StatusKind::Answer, console);
}

// Keeps the fit on screen as the next manual stage. In stage mode, adopts the automatic sequence up to the stage
// shown instead, so an automated result can be refined by hand from that point on.
void RegressionView::keepStage() {
    if (stageMode) {
        manualStages.assign(iteration->stages.begin(),
            iteration->stages.begin() + static_cast<std::ptrdiff_t>(stageIndex) + 1);
        stageMode = false;
        showStatus("Adopted automatic stages 1-" + std::to_string(stageIndex + 1) + " as manual stages",
            StatusKind::Automatic, console);
    }
    else {
        const regression::Result& candidate = fitFor(fitIndex);
        if (!candidate.valid) {
            showStatus(std::string("Nothing to keep: the ") + regression::name(candidate.model) +
                " fit is not available here",
                StatusKind::Answer, console);
            return;
        }
        std::vector<regression::Result> kept =
            manualStages.empty() ? std::vector<regression::Result>{} : manualStages.back().components;
        kept.push_back(candidate);
        regression::Result combined = regression::combine(samples, kept);
        manualStages.push_back({ manualStages.size() + 1, candidate, kept, std::move(combined) });
    }
    retarget();
    showFit(false);
    report("Kept stages: " + regression::summarizeComponents(manualStages.back().components),
        [this](std::ostream& out) { printManualSequence(out, manualStages, samples.size(), source, criterion); });
}

void RegressionView::undoStage() {
    dropStages(false);
}
void RegressionView::clearStages() {
    dropStages(true);
}
// m / n / F then fit what the remaining stages leave over.
void RegressionView::dropStages(bool all) {
    if (manualStages.empty()) {
        showStatus("No kept stages to undo", StatusKind::Answer, console);
        return;
    }
    if (all)
        manualStages.clear();
    else
        manualStages.pop_back();
    retarget();
    if (!stageMode)
        showFit(false);
    report(manualStages.empty()
        ? std::string("Kept stages: none left")
        : "Undid a stage; kept: " + regression::summarizeComponents(manualStages.back().components),
        [this](std::ostream& out) { printManualSequence(out, manualStages, samples.size(), source, criterion); });
}

// Every view follows m / n, F, I, k and u, so the same model or stage can be looked at three ways.
void RegressionView::cycleDisplayMode() {
    switch (displayMode) {
    case DisplayMode::DataAndModel:
        setDisplayMode(DisplayMode::Residuals);
        break;
    case DisplayMode::Residuals:
        setDisplayMode(DisplayMode::Components);
        break;
    default:
        setDisplayMode(DisplayMode::DataAndModel);
        break;
    }
    refreshPlot(); // the window title names the view
}

// =====================================================================================================================
// Session helpers
// =====================================================================================================================

const regression::Result& RegressionView::fitFor(std::size_t index) {
    if (!fits[index]) {
        const regression::Model model = regression::allModels[index];
        fitAborted[index] = false;
        try {
            fits[index] =
                runWithProgress(std::string("Fitting ") + regression::name(model), [&](const Progress& progress) {
                return regression::fit(fitTarget, model, progress);
                    });
        }
        catch (const OperationAborted&) {
            // An invalid result in its place: there is no curve to show, and asking again (drawing the plot does,
            // several times) must not start the fit over.
            regression::Result none;
            none.model = model;
            fits[index] = none;
            fitAborted[index] = true;
            showStatus(std::string("Fitting ") + regression::name(model) +
                " aborted, so it has no curve. m/n move on; coming back to it, or F, tries again",
                StatusKind::Answer, console);
        }
    }
    return *fits[index];
}

void RegressionView::forgetAbortedFits() {
    for (std::size_t i = 0; i < fits.size(); ++i)
        if (fitAborted[i]) {
            fits[i].reset();
            fitAborted[i] = false;
        }
}

// What the plot and the console show for model 'index': the plain fit, or with kept stages, the kept components
// plus this candidate, scored on the samples. Its model is the candidate's, and its equation names the kept
// components followed by the candidate's own equation in brackets.
regression::Result RegressionView::displayedFit(std::size_t index) {
    const regression::Result& candidate = fitFor(index);
    if (manualStages.empty() || !candidate.valid)
        return candidate;
    std::vector<regression::Result> parts = manualStages.back().components;
    parts.push_back(candidate);
    regression::Result total = regression::combine(samples, parts);
    total.model = candidate.model;
    total.equation = manualStages.back().combined.equation + " + [" + candidate.equation + "]";
    return total;
}

// After keeping or dropping stages: fit the new residuals from scratch (cached fits and the F verdict belong to the
// old target).
void RegressionView::retarget() {
    fitTarget = manualStages.empty() ? samples : regression::residualsOf(samples, manualStages.back().components);
    for (auto& cached : fits)
        cached.reset();
    bestFitIndex.reset();
}

// Stage curves for the Components view: each stage on its own, labelled by stage number and model, in stage order so
// a stage keeps its colour as later ones are added. 'trying' (if valid) is the candidate for the next manual stage.
void RegressionView::setStageCurves(const std::vector<regression::Result>& stages, const regression::Result* trying) {
    std::vector<Component> curves;
    shownComponents = stages;
    if (trying && trying->valid)
        shownComponents.push_back(*trying);
    for (std::size_t i = 0; i < stages.size(); ++i)
        curves.push_back(
            { "Stage " + std::to_string(i + 1) + ": " + regression::name(stages[i].model), stages[i].function });
    if (trying && trying->valid)
        curves.push_back({ "Stage " + std::to_string(stages.size() + 1) + ": " + regression::name(trying->model) +
                              " (trying, k keeps)",
                          trying->function });
    setComponents(std::move(curves));
}

std::string RegressionView::viewSuffix() const {
    switch (displayMode) {
    case DisplayMode::Residuals:
        return " - residuals only";
    case DisplayMode::Components:
        return " - stage curves";
    default:
        return "";
    }
}

// Puts the selected fit on the plot, and its name, R^2, F verdict and view in the window title. With kept stages,
// the caption names the stage being tried and the models so far.
void RegressionView::showFit(bool announce) {
    const regression::Result fit = displayedFit(fitIndex);
    if (fit.valid)
        setSessionModel(fit.function);
    else if (!manualStages.empty())
        setSessionModel(manualStages.back().combined.function); // candidate failed: still show what is kept
    else
        setSessionModel(Function{});

    std::ostringstream title;
    if (manualStages.empty()) {
        setSessionCaption("");
        title << "Data / model plot - " << regression::name(fit.model);
    }
    else {
        const std::string stageName = "Manual stage " + std::to_string(manualStages.size() + 1);
        // Kept components plus the candidate, condensed ("Sinusoidal + 4x Gaussian"); the caption wraps it if long.
        std::vector<regression::Result> shown = manualStages.back().components;
        shown.push_back(fitFor(fitIndex));
        setSessionCaption(fitCaption(stageName + ": trying " + regression::name(fit.model) + " (k keeps it)",
            regression::summarizeComponents(shown),
            fit.valid ? fit : manualStages.back().combined));
        title << stageName << " - kept " << manualStages.back().combined.equation << " + trying "
            << regression::name(fit.model);
    }
    if (fit.valid)
        title << " fit, R^2=" << std::fixed << std::setprecision(4) << fit.rSquared;
    else
        title << (fitAborted[fitIndex] ? " fit aborted" : " fit unavailable");
    if (bestFitIndex && *bestFitIndex == fitIndex)
        title << " (best by " << regression::name(criterion) << ")";
    title << viewSuffix();
    setTitle(title.str());

    // Stage view: the kept manual stages plus the candidate being tried; without kept stages, the fit alone.
    const regression::Result& candidate = fitFor(fitIndex);
    setStageCurves(manualStages.empty() ? std::vector<regression::Result>{} : manualStages.back().components,
        & candidate);
    if (announce && !fitAborted[fitIndex]) // an aborted fit has announced itself (see fitFor)
        showStatus(fitSummary(fit, plots[modelPlot].style.color), StatusKind::Automatic, console);
}

// Stage mode counterpart of showFit: the combined model after stage 'stageIndex', with the stage in the caption and
// the window title. The residual view then shows exactly what that stage left over.
void RegressionView::showStage(bool announce) {
    const regression::Stage& stage = iteration->stages[stageIndex];
    setSessionModel(stage.combined.function);
    setSessionCaption(fitCaption("Stage " + std::to_string(stage.index) + " of " +
        std::to_string(iteration->stages.size()) + ": added " +
        regression::name(stage.component.model),
        stage.combined.equation, stage.combined));
    std::ostringstream title;
    title << "Iterative fit - stage " << stage.index << "/" << iteration->stages.size() << ": "
        << stage.combined.equation << ", R^2=" << std::fixed << std::setprecision(4) << stage.combined.rSquared
        << viewSuffix();
    setTitle(title.str());
    setStageCurves(stage.components, nullptr); // the components as they stand after this stage's backfitting
    if (announce) {
        std::ostringstream summary;
        printStageSummary(summary, *iteration, stageIndex);
        showStatus(summary.str(), StatusKind::Automatic, console);
    }
}

void RegressionView::refreshPlot() {
    if (stageMode)
        showStage(false);
    else
        showFit(false);
}

// =====================================================================================================================
// Display state
// =====================================================================================================================

void RegressionView::setDisplayMode(DisplayMode mode) {
    if (mode == displayMode)
        return;
    displayMode = mode;
    legend->setVisible(displayMode == DisplayMode::Components);
    invalidateView();
}
void RegressionView::setResidualColors(cv::Scalar positive, cv::Scalar negative) {
    positiveResidualColor = positive;
    negativeResidualColor = negative;
    if (displayMode == DisplayMode::Residuals)
        invalidateView();
}

void RegressionView::setSessionModel(Function model) {
    sessionModel = std::move(model);
    applyComponentVisibility();
}
void RegressionView::setSessionCaption(const std::string& text) {
    sessionCaption = text;
    applyComponentVisibility();
}

// The model drawn (plot 1) is normally the session's own; but while stages are toggled off in the legend, it is the
// sum of the visible stages instead, so the data + model and residual views show the cumulative effect of exactly
// the stages left on (with every stage hidden the sum is 0, and the residuals are the data itself). The caption gets
// a note, since its statistics still describe the whole fit.
void RegressionView::applyComponentVisibility() {
    const std::size_t hidden = hiddenComponentCount();
    if (hidden == 0) {
        setFunction(modelPlot, sessionModel);
        setCaption(sessionCaption);
        return;
    }
    std::vector<Function> visible;
    for (std::size_t i = 0; i < components.size(); ++i)
        if (isComponentVisible(i))
            visible.push_back(components[i].function);
    setFunction(modelPlot, [visible](double x) {
        double sum = 0.0;
        for (const Function& part : visible)
            sum += part(x);
        return sum;
        });

    const std::size_t shown = components.size() - hidden;
    const std::string showing = shown == 0 ? "none" : shown == 1 ? "1 stage" : std::to_string(shown) + " stages";
    std::ostringstream note;
    note << hidden << " of " << components.size() << (components.size() == 1 ? " stage" : " stages")
        << " hidden: showing " << showing;
    if (!sessionCaption.empty())
        note << "\n(statistics above are for all stages)";
    setCaption(sessionCaption + (sessionCaption.empty() ? "" : "\n") + note.str());
}

void RegressionView::setComponents(std::vector<Component> list) {
    list.erase(std::remove_if(list.begin(), list.end(), [](const Component& c) { return !c.function; }), list.end());
    // Keep an entry's visibility when the same label is still at the same position, so stepping through stages or
    // models (which re-sends the list) does not undo the user's isolation; anything new or changed starts visible.
    std::vector<bool> hidden(list.size(), false);
    for (std::size_t i = 0; i < list.size() && i < components.size(); ++i)
        if (list[i].label == components[i].label)
            hidden[i] = componentHidden[i];
    components = std::move(list);
    componentHidden = std::move(hidden);
    updateLegend();
    applyComponentVisibility();
}
void RegressionView::setComponentVisible(std::size_t index, bool visible) {
    if (index >= componentHidden.size() || componentHidden[index] == !visible)
        return;
    componentHidden[index] = !visible;
    legend->setEntryEnabled(index, visible);
    applyComponentVisibility();
}
void RegressionView::showAllComponents() {
    for (std::size_t i = 0; i < componentHidden.size(); ++i)
        setComponentVisible(i, true);
}
std::size_t RegressionView::hiddenComponentCount() const noexcept {
    return static_cast<std::size_t>(std::count(componentHidden.begin(), componentHidden.end(), true));
}
void RegressionView::updateLegend() {
    std::vector<Legend::Entry> entries;
    for (std::size_t i = 0; i < components.size(); ++i)
        entries.push_back({ components[i].label, componentColor(i), isComponentVisible(i) });
    legend->setEntries(std::move(entries));
}

cv::Scalar RegressionView::componentColor(std::size_t index) {
    return categoricalColor(index); // helpers.h: the n-th stage and the n-th class share a colour
}

// =====================================================================================================================
// Axes and readouts
// =====================================================================================================================

PlotView::Bounds RegressionView::bounds() const {
    switch (displayMode) {
    case DisplayMode::Residuals:
        return residualBounds();
    case DisplayMode::Components:
        return componentBounds();
    default:
        return autoBounds();
    }
}
// Residual view: x as in the data + model view, so the two line up when switching; y is symmetric around zero, sized
// to the largest visible |residual|, so the zero line always runs through the middle and the balance of green above
// against red below can be judged by eye.
PlotView::Bounds RegressionView::residualBounds() const {
    Bounds result{ xExtent(),{ -1.0, 1.0 } };
    double largest = 0.0;
    for (const auto& r : residuals())
        if (r.x >= result.x.minimum && r.x <= result.x.maximum)
            largest = std::max(largest, std::abs(r.y));
    if (largest > 0.0 && std::isfinite(largest))
        result.y = { -1.08 * largest, 1.08 * largest };
    return result;
}
// Stage view: same x as the other views; y ranges over the visible stage curves sampled across that x range. Zero is
// pulled into the range when it is close to the curves (within half their span), so a peak sitting on zero shows its
// base, while curves far from zero (a baseline of 1000) are not squashed flat to include it. No headroom is reserved
// for the legend: the curves use the full height and the legend's box sits over them (a right click on the legend
// hides it when it is in the way; the backtick brings it back).
PlotView::Bounds RegressionView::componentBounds() const {
    Bounds result{ xExtent(),{ -1.0, 1.0 } };
    double minY = INFINITY, maxY = -INFINITY;
    // Visible components only (all of them if every one is hidden, so the axes stay put).
    const bool anyVisible = hiddenComponentCount() < components.size();
    for (std::size_t i = 0; i < components.size(); ++i) {
        if (anyVisible && !isComponentVisible(i))
            continue;
        for (const auto& point : sample(components[i].function, result, 512)) {
            minY = std::min(minY, point.y);
            maxY = std::max(maxY, point.y);
        }
    }
    if (!std::isfinite(minY))
        return result;
    const double span = maxY - minY;
    if (minY > 0.0 && minY <= 0.5 * span)
        minY = 0.0;
    if (maxY < 0.0 && -maxY <= 0.5 * span)
        maxY = 0.0;
    result.y = expanded(minY, maxY);
    return result;
}

// Residuals are taken exactly at the samples (not interpolated), so they match the fit statistics printed on the
// console. The plot data is already sorted by x, so the result is too.
std::vector<cv::Point2d> RegressionView::residuals() const {
    std::vector<cv::Point2d> result;
    const Function& model = getFunction(modelPlot);
    if (!model)
        return result;
    for (const auto& p : getData(dataPlot)) {
        const double value = model(p.x);
        if (std::isfinite(value))
            result.emplace_back(p.x, p.y - value);
    }
    return result;
}

// Observed minus model at x, with the observations interpolated linearly between samples; empty outside the data or
// without a model.
std::optional<double> RegressionView::residualAt(double x) const {
    const Function& model = getFunction(modelPlot);
    const std::vector<cv::Point2d>& data = getData(dataPlot);
    if (!model || data.empty() || x < data.front().x || x > data.back().x)
        return std::nullopt;
    const auto upper =
        std::lower_bound(data.begin(), data.end(), x, [](const auto& point, double value) { return point.x < value; });
    double observed = upper->y;
    if (upper != data.begin() && upper->x != x) {
        const auto lower = std::prev(upper);
        if (upper->x != lower->x)
            observed = lower->y + (x - lower->x) / (upper->x - lower->x) * (upper->y - lower->y);
    }
    const double value = model(x);
    return std::isfinite(value) ? std::optional<double>(observed - value) : std::nullopt;
}

// Under the mouse: the position on the axes (in the residual view, y is the residual axis), then the residual at that
// x; in the stage view instead each stage's own value at that x, c1, c2, ... in legend order.
std::string RegressionView::cursorReadout(const cv::Point2d& q) const {
    const auto residual = residualAt(q.x);
    const std::string residualText = residual ? " r=" + formatValue(*residual) : "";
    if (displayMode == DisplayMode::DataAndModel)
        return PlotView::cursorReadout(q) + residualText;
    if (displayMode == DisplayMode::Residuals)
        return "  x=" + formatValue(q.x) + " residual axis=" + formatValue(q.y) + residualText;
    std::string text = PlotView::cursorReadout(q);
    for (std::size_t i = 0; i < components.size() && i < 6; ++i)
        text += " c" + std::to_string(i + 1) + "=" + formatValue(components[i].function(q.x));
    if (components.size() > 6)
        text += " ...";
    return text;
}

// =====================================================================================================================
// Drawing
// =====================================================================================================================

cv::Mat RegressionView::buildBaseView() const {
    cv::Mat image = blankImage();
    const Bounds b = bounds();
    const cv::Rect r = area();
    drawAxes(image, b, r);
    switch (displayMode) {
    case DisplayMode::DataAndModel:
        drawResidualShading(image, b, r);
        for (const Plot& plot : plots) // data, then the model on top
            if (plot.visible)
                drawPlot(image, plot, b, r);
        break;
    case DisplayMode::Residuals:
        drawResiduals(image, b, r);
        break;
    case DisplayMode::Components:
        drawComponents(image, b, r);
        break;
    }
    return image;
}

// The area between the observations and the model, lightly shaded, so the residuals show at a glance.
void RegressionView::drawResidualShading(cv::Mat& image, const Bounds& b, const cv::Rect& r) const {
    const std::vector<cv::Point2d>& data = getData(dataPlot);
    const auto model = sample(getFunction(modelPlot), b, std::max(2, r.width));
    if (data.empty() || model.empty())
        return;
    std::vector<cv::Point> polygon;
    for (const auto& p : data)
        if (p.x >= b.x.minimum && p.x <= b.x.maximum)
            polygon.push_back(project(p, b, r));
    for (auto p = model.rbegin(); p != model.rend(); ++p)
        polygon.push_back(project(*p, b, r));
    if (polygon.size() < 3)
        return;
    cv::Mat fill = image.clone();
    cv::fillPoly(fill, std::vector<std::vector<cv::Point>>{polygon}, residualShadeColor, cv::LINE_AA);
    cv::addWeighted(fill, .22, image, .78, 0, image);
}

// Residual-only view: one stem per sample from the zero line to its residual, coloured by sign.
//
// What to look for:
//   - random scatter, colours mixed evenly    -> the model has captured the trend; what is left is noise;
//   - long same-colour streaks / a smooth arc -> the model has the wrong shape (an arc after a linear fit suggests
//     a quadratic or exponential; a wave suggests a periodic term);
//   - stems growing along x (a funnel)        -> the noise level changes with x, which least squares does not model.
// A sign-runs count is printed in the corner to put a number on the streaks: far fewer runs than expected for
// random signs means the residuals are clumped, i.e. the pattern is real.
void RegressionView::drawResiduals(cv::Mat& image, const Bounds& b, const cv::Rect& r) const {
    // Brighter zero reference than the general y = 0 guide, since everything here is measured against it.
    const int zeroY = project({ 0.0, 0.0 }, b, r).y;
    cv::line(image, { r.x, zeroY }, { r.br().x - 1, zeroY }, cv::Scalar(150, 150, 150), 1, cv::LINE_AA);
    cv::putText(image, "residual = observed - model", { r.x + 8, r.br().y - 10 }, 0, .42, cv::Scalar(150, 150, 150), 1,
        cv::LINE_AA);

    const auto points = residuals();
    if (points.empty()) {
        cv::putText(image, "no model set - nothing to show residuals for", { r.x + 8, r.y + 18 }, 0, .42,
            cv::Scalar(180, 180, 180), 1, cv::LINE_AA);
        return;
    }
    const Style& dataStyle = plots[dataPlot].style;

    // A faint line through consecutive residuals makes slow trends (arcs, waves) easier to see than the stems alone;
    // it stays dim so the sign colours remain the main signal.
    for (std::size_t i = 1; i < points.size(); ++i)
        cv::line(image, project(points[i - 1], b, r), project(points[i], b, r), cv::Scalar(85, 85, 85), 1, cv::LINE_AA);

    std::size_t positives = 0, negatives = 0, runs = 0;
    int previousSign = 0;
    for (const auto& p : points) {
        if (p.x < b.x.minimum || p.x > b.x.maximum)
            continue;
        const int sign = (p.y > 0.0) - (p.y < 0.0);
        const cv::Scalar color = sign > 0 ? positiveResidualColor
            : sign < 0 ? negativeResidualColor
            : cv::Scalar(150, 150, 150);
        const cv::Point q = project(p, b, r);
        cv::line(image, { q.x, zeroY }, q, color, 2, cv::LINE_AA);
        if (dataStyle.showPoints)
            cv::circle(image, q, 3, color, cv::FILLED, cv::LINE_AA);
        if (dataStyle.showLabels)
            cv::putText(image, "(" + formatValue(p.x) + "," + formatValue(p.y) + ")",
                q + cv::Point(5, sign >= 0 ? -5 : 12), 0, .34, color, 1, cv::LINE_AA);
        // Exact zeros neither count toward either side nor break a run.
        if (sign != 0) {
            (sign > 0 ? positives : negatives) += 1;
            if (sign != previousSign)
                ++runs;
            previousSign = sign;
        }
    }

    // Wald-Wolfowitz runs: with n+ positive and n- negative signs in random order, the expected number of runs is
    // 1 + 2*n+*n- / (n+ + n-).
    std::ostringstream summary;
    summary << positives << " above, " << negatives << " below, " << runs << " sign runs";
    if (positives > 0 && negatives > 0) {
        const double expected = 1.0 + 2.0 * positives * negatives / static_cast<double>(positives + negatives);
        summary << " (about " << std::fixed << std::setprecision(1) << expected << " if random)";
    }
    cv::putText(image, summary.str(), { r.x + 8, r.y + 18 }, 0, .42, cv::Scalar(180, 180, 180), 1, cv::LINE_AA);
}

// Stage view: every visible stage curve on its own, in its palette colour (the legend floating window names them).
// Curves are drawn in stage order, so later stages sit on top where they overlap.
void RegressionView::drawComponents(cv::Mat& image, const Bounds& b, const cv::Rect& r) const {
    if (components.empty()) {
        cv::putText(image, "no components to show", { r.x + 8, r.y + 18 }, 0, .42, cv::Scalar(180, 180, 180), 1,
            cv::LINE_AA);
        return;
    }
    for (std::size_t i = 0; i < components.size(); ++i)
        if (isComponentVisible(i))
            drawCurve(image, components[i].function, b, r, componentColor(i), 2);
}
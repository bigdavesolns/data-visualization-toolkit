#pragma once

// Regression.h : least-squares curve fitting for PlotView models.
//
// PlotView is deliberately model-agnostic: it draws any double(double) function next to the observations and
// shades the residual between them. This module is the other half of that contract. It turns a set of
// observations into such a function, plus the goodness-of-fit numbers needed to compare models.
//
// Typical use:
//
//     const regression::Result fit = regression::fit(samples, regression::Model::Cubic);
//     if (fit.valid)
//         plot.setModel(fit.function);   // Result::function converts directly to PlotView::Function
//
// Supported models (parameters are reported in the order listed, in Result::parameters):
//
//     Constant     y = c                                             parameters: c
//     Linear       y = a0 + a1*x                                     parameters: a0, a1
//     Quadratic    y = a0 + a1*x + a2*x^2                            parameters: a0, a1, a2
//     Cubic        y = a0 + a1*x + a2*x^2 + a3*x^3                   parameters: a0, a1, a2, a3
//     Exponential  y = A*exp(B*x) + C                                parameters: A, B, C
//     Logarithmic  y = a + b*ln(x)                          (x > 0)  parameters: a, b
//     Power law    y = a*x^b + c                            (x > 0)  parameters: a, b, c
//     Logistic     y = C + A/(1 + exp(-k*(x - x0)))                  parameters: A, k, x0, C
//     Sinusoidal   y = A*sin(w*x + phi) + C                          parameters: A, w, phi, C
//     Damped sine  y = A*exp(-lambda*x)*sin(w*x + phi) + C           parameters: A, lambda, w, phi, C
//     Gaussian     y = alpha*exp(-(x - mu)^2 / (2*sigma^2)) + C      parameters: alpha, mu, sigma, C
//     Gauss+line   y = alpha*exp(-(x - mu)^2 / (2*sigma^2)) + a + b*x parameters: alpha, mu, sigma, a, b
//     Lorentzian   y = A/(1 + ((x - x0)/gamma)^2) + C                parameters: A, x0, gamma, C
//
// All fits minimize the ordinary (unweighted) sum of squared vertical residuals. How each is solved:
//   - Constant, Linear, Quadratic, Cubic and Logarithmic are linear least squares, solved directly (Logarithmic is a
//     line in ln(x)).
//   - Exponential and Sinusoidal are nonlinear in one parameter (B or w): a 1-D search over it, with the rest solved
//     exactly for each trial value. Power law is the exponential model in ln(x) (x^b = exp(b*ln x)).
//   - Logistic, Gaussian, Gauss+line and Lorentzian are nonlinear in a position and a width/steepness: a 2-D grid
//     (with the linear parameters solved exactly per cell) finds a start, and Levenberg-Marquardt refines everything.
//   - Damped sine starts from the Sinusoidal frequency, scans the damping rate, then Levenberg-Marquardt.
//
// Model notes:
//   - Peaks (Gaussian, Gauss+line, Lorentzian): the amplitude is the peak height above the baseline (negative fits a
//     dip), sigma / gamma > 0 the width. For data that return to zero, such as histograms, the baseline comes out
//     near 0. The Lorentzian has much heavier tails than the Gaussian; AICc between the two says which shape fits.
//   - Logistic: a smooth step from C to C + A, midpoint x0, steepness k > 0 (A < 0 for a falling step).
//   - Damped sine: lambda > 0 decays, lambda < 0 grows.
//   - Logarithmic and Power law are undefined for x <= 0; any such sample makes them unavailable (valid == false),
//     and requirements() says so.
//   - Constant is the null model: when nothing beats it by AICc, the data (or a residual) has no structure left. The
//     converse is weaker: the searched models (frequency, peak or step position) try many candidate values, which
//     AICc does not charge for, so on long noisy series they can edge out Constant or Linear by a few AICc units
//     (BIC, with its larger ln(n) penalty, much less often; see Criterion).
//   - Peak widths are at least one median sample spacing: a narrower "peak" just absorbs a single outlier.
//
// Goodness-of-fit metrics reported in Result (n = samples used, p = model parameters from the table above):
//
//     R^2           1 - SSE/SST. Always rises as parameters are added, so it cannot compare models on its own.
//     adjusted R^2  1 - (1 - R^2)(n - 1)/(n - p). Penalizes extra parameters a little; can go down when a term
//                   does not pull its weight.
//     AICc          Akaike information criterion with the small-sample correction. Only differences between
//                   models fitted to the same data mean anything: use compare() to get delta-AICc. Rule of thumb:
//                   delta < 2 is "about as good", 4-7 "clearly worse", > 10 "essentially ruled out".
//     BIC           Bayesian information criterion. Like AICc, but its penalty grows with ln(n), so it leans harder
//                   toward the simpler model on long series.
//     Durbin-Watson Sum((e[i] - e[i-1])^2) / Sum(e[i]^2) over residuals ordered by x. About 2 when residuals look
//                   like independent noise; well below 2 (roughly < 1.5) means neighbouring residuals share a sign,
//                   i.e. the curve runs systematically above and then below the data, a sign the model has the
//                   wrong shape. Well above 2 (> 2.5) means residuals alternate sign more than noise would.
//
// For AICc and BIC the noise variance counts as one more estimated parameter (k = p + 1), as is standard for least
// squares. That does not change differences between models for AIC/BIC, but it does matter for the AICc correction.

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "Progress.h"

namespace regression {

    enum class Model {
        Constant,
        Linear,
        Quadratic,
        Cubic,
        Exponential,
        Logarithmic,
        PowerLaw,
        Logistic,
        Sinusoidal,
        DampedSinusoidal,
        Gaussian,
        GaussianLinear,
        Lorentzian,
    };

    // Every supported model, in menu order (grouped: polynomials, monotone curves, oscillations, peaks). Handy for cycling
    // through fits in the UI.
    inline constexpr std::array allModels{
        Model::Constant,    Model::Linear,         Model::Quadratic, Model::Cubic,      Model::Exponential,
        Model::Logarithmic, Model::PowerLaw,       Model::Logistic,  Model::Sinusoidal, Model::DampedSinusoidal,
        Model::Gaussian,    Model::GaussianLinear, Model::Lorentzian };

    // Wald-Wolfowitz runs test on the signs of residuals taken in order of increasing x. A "run" is a maximal stretch of
    // residuals with the same sign. With n+ positive and n- negative residuals in random order the number of runs R has
    //     mean     E[R]   = 1 + 2 n+ n- / N                      (N = n+ + n-)
    //     variance Var[R] = 2 n+ n- (2 n+ n- - N) / (N^2 (N - 1))
    // Far fewer runs than expected means same-signed residuals clump together, i.e. the model left a shape behind.
    // Exact zeros are ignored, the same way PlotView's residual view counts them.
    struct RunsTest {
        std::size_t positives{};
        std::size_t negatives{};
        std::size_t runs{};
        double expected{}; // E[R]; NaN unless both signs occur
        double z{};        // (R - E[R]) / sqrt(Var[R]); negative = fewer runs than chance. NaN when undefined

        // One-sided test for clumping. The default -1.645 is the 5% level: residuals that really are random noise fall
        // below it only 5% of the time, so passing means "no evidence of a pattern left". Residuals that are all one
        // sign never pass (unless there are none left at all), and a series too short to test passes by default.
        bool looksRandom(double criticalZ = -1.645) const;
    };

    // Runs test for residuals already in increasing-x order.
    RunsTest runsTest(const std::vector<double>& residualsInXOrder);

    struct Result {
        Model model{ Model::Linear };
        bool valid{ false };                      // false: too few points, no x spread, or numerically degenerate data
        std::vector<double> parameters;         // model-specific, see the table at the top of this file
        double sse{};                           // sum of squared residuals
        double rmse{};                          // sqrt(sse / n)
        double rSquared{};                      // 1 - sse / total variation; NaN when every y is identical
        double adjustedRSquared{};              // R^2 penalized for parameter count; NaN when n <= p
        double aicc{};                          // corrected Akaike information criterion; NaN when n < p + 3
        double bic{};                           // Bayesian information criterion; NaN when n <= p + 1
        double durbinWatson{};                  // residual autocorrelation (2 = none); NaN when residuals are ~0
        RunsTest runs;                          // sign runs of the residuals in x order
        std::size_t parameterCount{};           // p, the number of fitted model parameters
        std::size_t count{};                    // number of finite samples actually used
        std::function<double(double)> function; // evaluates the fitted curve; empty when !valid
        std::string equation;                   // human-readable formula with fitted values, e.g. for the console
    };

    // Short display name, e.g. "Quadratic".
    const char* name(Model model) noexcept;

    // Number of fitted parameters p, from 1 (Constant) to 5 (Damped sine, Gauss+line); see the table at the top.
    std::size_t parameterCount(Model model) noexcept;

    // Minimum number of distinct samples a model needs to be fitted at all (equal to its parameter count).
    // AICc needs more: at least p + 3 samples.
    std::size_t minimumSamples(Model model) noexcept;

    // What the data must satisfy for the model to be fitted, for messages: e.g. "at least 3 samples with distinct x, and
    // every x > 0". A fit can still fail on degenerate data that meets these.
    std::string requirements(Model model);

    // Fits one model. Non-finite samples are ignored; ordering does not matter. The models that search report to
    // 'progress', which is also where an abort stops them (as everywhere in this module: see Progress.h).
    Result fit(const std::vector<cv::Point2d>& samples, Model model, const Progress& progress = {});

    // Fits every model in allModels order. Invalid fits are still returned (with valid == false) so indices line up.
    std::vector<Result> fitAll(const std::vector<cv::Point2d>& samples, const Progress& progress = {});

    // Information criterion used to rank models (lower is better for both).
    //   AICc  aims at the best predictive model. Its per-parameter penalty is about 2, independent of n.
    //   BIC   aims at the true model among the candidates. Its per-parameter penalty is ln(n), which is larger from n = 8
    //         on (5.3 at n = 200). That also makes it much less prone than AICc to picking a searched model (Sinusoidal,
    //         the peaks, Logistic) on noise, because those gain a little by chance from trying many positions or
    //         frequencies, a gain that grows with n roughly like 2*ln(n).
    enum class Criterion {
        AICc,
        BIC,
    };
    const char* name(Criterion criterion) noexcept;                   // "AICc" / "BIC"
    double score(const Result& result, Criterion criterion) noexcept; // result.aicc or result.bic (NaN when unavailable)

    // Ranks fits of the same data against each other by an information criterion. All vectors line up with the input.
    struct Comparison {
        Criterion criterion{ Criterion::AICc };
        std::vector<double> delta;       // score minus the lowest score; 0 for the best; NaN when unavailable
        std::vector<double> weight;      // exp(-delta/2), normalized to sum to 1 over the ranked fits: Akaike weights for
        // AICc, approximate posterior model probabilities for BIC. Roughly the
        // probability that each model is the best of this set; NaN when unranked
        std::optional<std::size_t> best; // index of the lowest score; empty if no fit has one
        std::vector<std::size_t> plausible; // other indices with delta < 2, i.e. about as well supported as the best
    };

    // Invalid fits, and fits with too few samples for the criterion, are left out of the ranking. On an exact tie the
    // model with fewer parameters wins.
    Comparison compare(const std::vector<Result>& results, Criterion criterion = Criterion::AICc);

    // ---------------------------------------------------------------------------------------------------------------
    // Iterative (stagewise) residual fitting
    // ---------------------------------------------------------------------------------------------------------------
    //
    // Builds a model as a sum of simple components, one per stage:
    //   stage 1 fits every model to the data and keeps the winner;
    //   stage k fits every model to the residuals left after stages 1..k-1 and keeps that winner;
    // "winner" and every other comparison below use IterationOptions::criterion (AICc by default, or BIC);
    // the combined model after stage k is the sum of the k components, and it is always judged against the original data.
    //
    // It stops at the first of:
    //   - ResidualsRandom       the combined model's residuals pass the runs test (no pattern left to model);
    //   - RunsStalled           a stage added fewer runs than minimumRunGain * expected runs (pattern not shrinking);
    //   - CriterionStoppedImproving  the next stage would not lower the combined criterion (its extra parameters buy too
    //                                little; the candidate is reported in Iteration::rejected but not kept);
    //   - StageLimit            maximumStages reached;
    //   - NoFit                 no model could be ranked on the current input (too few samples).
    //
    // Backfitting. Adding components one at a time is greedy: an early stage picks whatever single model explains the
    // most at that moment, which is not always a true component (two separate peaks are first matched by one sine wave
    // that covers both). So after each new component is added, every component is revisited: it is refitted to the data
    // minus all the other components, choosing again among all models, and the refit is kept only if it lowers the
    // combined criterion. In the two-peak case the sine turns into a Gaussian once the second stage has taken the other
    // peak. This is the backfitting algorithm for additive models (Hastie & Tibshirani), with model re-selection added. A
    // stage's snapshot shows the components as they stood after that stage's backfitting, so earlier components can
    // change type from one stage to the next.
    //
    // Multi-start. Backfitting swaps one component at a time, so it can still get stuck: two peaks first matched by a
    // sine wave tend to end up as a stack of sines rather than two Gaussians, because no single swap helps on its own. So
    // the whole run is repeated from each of the best 'startingModels' stage-1 models (ranked by the criterion on the
    // data), and the run whose final combined model scores lowest is returned. Iteration::startRank says which start won
    // (1 = the best single model by that criterion, i.e. the F-table winner when F uses the same criterion).
    //
    // Every component carries its own constant term (polynomial a0, exponential/sinusoidal/Gaussian C); these are
    // redundant with each other, so the parameter count used for the combined score is slightly generous (conservative).
    struct Stage {
        std::size_t index{};            // 1-based stage number
        Result component;               // the component this stage added, fitted to the previous stage's residuals
        std::vector<Result> components; // all components after this stage's backfitting, in the order they were added
        Result combined; // sum of 'components', evaluated against the original data (metrics, runs, function);
        // its equation lists the component models, e.g. "Linear + Sinusoidal"
    };

    struct IterationOptions {
        std::size_t maximumStages{ 8 };
        double criticalZ{ -1.645 };             // runs-test level for ResidualsRandom (one-sided 5%)
        double minimumRunGain{ 0.05 };          // a stage must add at least this fraction of the expected run count
        std::size_t backfitSweeps{ 3 };         // passes over all components after each new stage; 0 = purely greedy
        std::size_t startingModels{ 3 };        // multi-start: how many of the best stage-1 models to try; 1 = single run
        bool lookahead{ false };                // choose each stage's model by combined score after backfitting (slower)
        Criterion criterion{ Criterion::AICc }; // what every comparison in the run uses (see Criterion)
        std::function<void(const Stage&)> onStage; // optional: called once per stage of the chosen run, in order
        Progress progress; // optional: measured against maximumStages, so a run that stops earlier ends ahead of it
    };

    enum class StopReason {
        ResidualsRandom,
        RunsStalled,
        CriterionStoppedImproving,
        StageLimit,
        NoFit,
    };
    const char* describe(StopReason reason) noexcept;

    struct Iteration {
        std::vector<Stage> stages; // accepted stages, in order
        StopReason stopReason{ StopReason::StageLimit };
        std::optional<Result> rejected; // with CriterionStoppedImproving: the component that would have been the next stage
        std::size_t startRank{ 1 };       // which multi-start won: 1 = started from the best single model, 2 = runner-up, ...
        Criterion criterion{ Criterion::AICc }; // the criterion the run used
    };

    Iteration fitIteratively(const std::vector<cv::Point2d>& samples, const IterationOptions& options = {});

    // Building blocks for assembling a sum-of-components model by hand (procData's manual stages, k / u / U keys), scored
    // exactly like the stages of fitIteratively():
    //   combine()     the sum of 'components' as one Result, evaluated against 'samples' (metrics, runs, function); its
    //                 equation is summarizeComponents(components), and parameterCount is the total over the components;
    //   residualsOf() 'samples' minus the sum of 'components' at each finite sample: what the next component should fit.
    Result combine(const std::vector<cv::Point2d>& samples, const std::vector<Result>& components);

    // The component model names in order, joined by " + ", with consecutive repeats of one model condensed to a count:
    // Sinusoidal, Gaussian, Gaussian, Gaussian, Linear -> "Sinusoidal + 3x Gaussian + Linear". Only adjacent repeats are
    // merged, so the order of the stages can still be read off. This is the equation of every combined Result (stages of
    // fitIteratively() and combine()).
    std::string summarizeComponents(const std::vector<Result>& components);
    std::vector<cv::Point2d> residualsOf(const std::vector<cv::Point2d>& samples, const std::vector<Result>& components);

} // namespace regression
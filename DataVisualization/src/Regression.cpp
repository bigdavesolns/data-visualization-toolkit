#include "Regression.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <limits>
#include <numbers>
#include <sstream>

namespace regression {
    namespace {

        constexpr double notANumber = std::numeric_limits<double>::quiet_NaN();
        constexpr double infinity = std::numeric_limits<double>::infinity();

        // ---------------------------------------------------------------------------------------------------------------
        // Input preparation
        // ---------------------------------------------------------------------------------------------------------------

        // Finite samples split into columns, plus the x extent. Every model centers x on the middle of this extent before
        // building its basis, which keeps powers and exponentials well scaled even when x is far from zero (for example,
        // timestamps). Fitted parameters are converted back to plain x before they are reported.
        struct Samples {
            std::vector<double> x, y;
            double xMinimum{ infinity }, xMaximum{ -infinity };

            double center() const {
                return 0.5 * (xMinimum + xMaximum);
            }
            double span() const {
                return xMaximum - xMinimum;
            }
        };

        // Median gap between neighbouring distinct x values: the data's typical resolution along x. Used to bound the
        // sinusoidal frequency search (Nyquist) and the narrowest Gaussian worth trying. 0 when there are no two distinct x.
        double medianSpacing(const Samples& s) {
            std::vector<double> sorted = s.x;
            std::sort(sorted.begin(), sorted.end());
            std::vector<double> spacings;
            for (std::size_t i = 1; i < sorted.size(); ++i)
                if (sorted[i] > sorted[i - 1])
                    spacings.push_back(sorted[i] - sorted[i - 1]);
            if (spacings.empty())
                return 0.0;
            std::nth_element(spacings.begin(), spacings.begin() + spacings.size() / 2, spacings.end());
            return spacings[spacings.size() / 2];
        }

        Samples finiteSamples(const std::vector<cv::Point2d>& points) {
            Samples s;
            s.x.reserve(points.size());
            s.y.reserve(points.size());
            for (const auto& p : points) {
                if (!std::isfinite(p.x) || !std::isfinite(p.y))
                    continue;
                s.x.push_back(p.x);
                s.y.push_back(p.y);
                s.xMinimum = std::min(s.xMinimum, p.x);
                s.xMaximum = std::max(s.xMaximum, p.x);
            }
            return s;
        }

        // ---------------------------------------------------------------------------------------------------------------
        // Linear least squares
        // ---------------------------------------------------------------------------------------------------------------

        // Solves min |design * solution - rhs| for a row-major design matrix (rows x cols, rows >= cols) using Householder
        // QR. QR is used instead of the normal equations (design' * design) because the normal equations square the
        // condition number, which visibly hurts cubic fits. Columns are scaled to unit length first so the rank test below
        // is meaningful no matter how differently the basis functions are scaled.
        //
        // Returns false when the design is numerically rank deficient (e.g. a cubic through only three distinct x values).
        bool leastSquares(std::vector<double> design, std::vector<double> rhs, std::size_t rows, std::size_t cols,
            std::vector<double>& solution) {
            auto at = [&](std::size_t r, std::size_t c) -> double& { return design[r * cols + c]; };

            std::vector<double> columnScale(cols);
            for (std::size_t c = 0; c < cols; ++c) {
                double norm = 0.0;
                for (std::size_t r = 0; r < rows; ++r)
                    norm += at(r, c) * at(r, c);
                norm = std::sqrt(norm);
                if (!(norm > 0.0) || !std::isfinite(norm))
                    return false;
                columnScale[c] = norm;
                for (std::size_t r = 0; r < rows; ++r)
                    at(r, c) /= norm;
            }

            // Householder reflections. The reflector for column k is stored in place, below and on the diagonal, and the
            // resulting R diagonal entry is kept in 'diagonal'.
            std::vector<double> diagonal(cols);
            for (std::size_t k = 0; k < cols; ++k) {
                double norm = 0.0;
                for (std::size_t r = k; r < rows; ++r)
                    norm += at(r, k) * at(r, k);
                norm = std::sqrt(norm);
                const double alpha = at(k, k) > 0.0 ? -norm : norm; // sign chosen to avoid cancellation
                at(k, k) -= alpha;
                double reflectorNorm = 0.0;
                for (std::size_t r = k; r < rows; ++r)
                    reflectorNorm += at(r, k) * at(r, k);
                if (reflectorNorm > 0.0) {
                    for (std::size_t c = k + 1; c < cols; ++c) {
                        double dot = 0.0;
                        for (std::size_t r = k; r < rows; ++r)
                            dot += at(r, k) * at(r, c);
                        const double factor = 2.0 * dot / reflectorNorm;
                        for (std::size_t r = k; r < rows; ++r)
                            at(r, c) -= factor * at(r, k);
                    }
                    double dot = 0.0;
                    for (std::size_t r = k; r < rows; ++r)
                        dot += at(r, k) * rhs[r];
                    const double factor = 2.0 * dot / reflectorNorm;
                    for (std::size_t r = k; r < rows; ++r)
                        rhs[r] -= factor * at(r, k);
                }
                diagonal[k] = alpha;
            }

            // Rank test relative to unit-length columns.
            constexpr double rankTolerance = 1e-10;
            for (double d : diagonal)
                if (!(std::abs(d) > rankTolerance))
                    return false;

            // Back substitution on R (upper triangle of 'design', diagonal in 'diagonal'), then undo the column scaling.
            solution.assign(cols, 0.0);
            for (std::size_t k = cols; k-- > 0;) {
                double sum = rhs[k];
                for (std::size_t c = k + 1; c < cols; ++c)
                    sum -= at(k, c) * solution[c];
                solution[k] = sum / diagonal[k];
            }
            for (std::size_t c = 0; c < cols; ++c)
                solution[c] /= columnScale[c];
            return std::all_of(solution.begin(), solution.end(), [](double v) { return std::isfinite(v); });
        }

        // Fits y as a linear combination of 'cols' basis functions. 'basis(x, row)' writes the basis values at x into
        // row[0..cols). On success, fills the coefficients and the resulting sum of squared residuals.
        template <typename Basis>
        bool linearCombinationFit(const Samples& s, std::size_t cols, Basis basis, std::vector<double>& coefficients,
            double& sse) {
            const std::size_t rows = s.x.size();
            if (rows < cols)
                return false;
            std::vector<double> design(rows * cols);
            for (std::size_t r = 0; r < rows; ++r)
                basis(s.x[r], &design[r * cols]);
            if (!leastSquares(design, s.y, rows, cols, coefficients))
                return false;

            // Residuals are recomputed directly rather than read from the QR, so 'sse' is exactly what the user sees.
            sse = 0.0;
            std::vector<double> row(cols);
            for (std::size_t r = 0; r < rows; ++r) {
                basis(s.x[r], row.data());
                double predicted = 0.0;
                for (std::size_t c = 0; c < cols; ++c)
                    predicted += coefficients[c] * row[c];
                const double error = s.y[r] - predicted;
                sse += error * error;
            }
            return std::isfinite(sse);
        }

        // ---------------------------------------------------------------------------------------------------------------
        // One-dimensional search for the nonlinear parameter (exponential rate, sinusoidal frequency)
        // ---------------------------------------------------------------------------------------------------------------

        // Golden-section minimization of 'objective' on [lower, upper]. Same algorithm as goldenSectionSearch() in
        // DataVisualization.cpp, written generically so both nonlinear models can share it.
        template <typename Objective> double goldenSection(Objective objective, double lower, double upper) {
            constexpr double inversePhi = 0.6180339887498948482;
            double leftInterior = upper - inversePhi * (upper - lower);
            double rightInterior = lower + inversePhi * (upper - lower);
            double leftValue = objective(leftInterior);
            double rightValue = objective(rightInterior);
            for (int iteration = 0; iteration < 200; ++iteration) {
                if (upper - lower <= 1e-12 * (std::abs(lower) + std::abs(upper)) + 1e-300)
                    break;
                if (leftValue < rightValue) {
                    upper = rightInterior;
                    rightInterior = leftInterior;
                    rightValue = leftValue;
                    leftInterior = upper - inversePhi * (upper - lower);
                    leftValue = objective(leftInterior);
                }
                else {
                    lower = leftInterior;
                    leftInterior = rightInterior;
                    leftValue = rightValue;
                    rightInterior = lower + inversePhi * (upper - lower);
                    rightValue = objective(rightInterior);
                }
            }
            return 0.5 * (lower + upper);
        }

        // Golden-section search alone is only safe on a unimodal function, and neither nonlinear model guarantees that
        // over its whole range (the sinusoidal error surface in particular has a local minimum at almost every alias of
        // the true frequency). So: evaluate on an evenly spaced grid first, then refine only inside the two grid cells
        // around the best grid point. Returns NaN if no grid point produced a usable fit.
        template <typename Objective>
        double scanThenRefine(Objective objective, double lower, double upper, int steps, const Progress& progress = {}) {
            steps = std::max(steps, 3);
            auto gridPoint = [&](int i) { return lower + (upper - lower) * i / (steps - 1); };
            int bestIndex = -1;
            double bestValue = infinity;
            for (int i = 0; i < steps; ++i) {
                const double value = objective(gridPoint(i));
                if (value < bestValue) {
                    bestValue = value;
                    bestIndex = i;
                }
                progress.report(static_cast<double>(i + 1) / steps); // the refinement is a small fraction of the scan
            }
            if (bestIndex < 0)
                return notANumber;
            const double refined =
                goldenSection(objective, gridPoint(std::max(bestIndex - 1, 0)), gridPoint(std::min(bestIndex + 1, steps - 1)));
            // Refinement should only ever improve on the grid, but keep the grid point if it did not.
            return objective(refined) <= bestValue ? refined : gridPoint(bestIndex);
        }

        // ---------------------------------------------------------------------------------------------------------------
        // Levenberg-Marquardt: general nonlinear least squares, for models with more than one nonlinear parameter
        // ---------------------------------------------------------------------------------------------------------------

        // Solves the small dense system a * x = b (a is size x size, row-major) by Gaussian elimination with partial
        // pivoting. Only used for the m x m systems inside Levenberg-Marquardt, where m is the parameter count (3-4).
        bool solveSmallSystem(std::vector<double> a, std::vector<double> b, std::vector<double>& x) {
            const std::size_t size = b.size();
            for (std::size_t column = 0; column < size; ++column) {
                std::size_t pivot = column;
                for (std::size_t row = column + 1; row < size; ++row)
                    if (std::abs(a[row * size + column]) > std::abs(a[pivot * size + column]))
                        pivot = row;
                if (!(std::abs(a[pivot * size + column]) > 0.0))
                    return false;
                if (pivot != column) {
                    for (std::size_t c = 0; c < size; ++c)
                        std::swap(a[column * size + c], a[pivot * size + c]);
                    std::swap(b[column], b[pivot]);
                }
                for (std::size_t row = column + 1; row < size; ++row) {
                    const double factor = a[row * size + column] / a[column * size + column];
                    for (std::size_t c = column; c < size; ++c)
                        a[row * size + c] -= factor * a[column * size + c];
                    b[row] -= factor * b[column];
                }
            }
            x.assign(size, 0.0);
            for (std::size_t row = size; row-- > 0;) {
                double sum = b[row];
                for (std::size_t c = row + 1; c < size; ++c)
                    sum -= a[row * size + c] * x[c];
                x[row] = sum / a[row * size + row];
            }
            return std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); });
        }

        // Minimizes sum_i (y[i] - f(x[i]; p))^2 over the parameter vector p, starting from 'parameters' (updated in place).
        //
        // 'evaluate(x, p, gradient)' must return f(x; p) and write the partial derivatives df/dp[k] into gradient[k].
        // Analytic derivatives are used rather than finite differences: they are exact, cheap for the closed-form models
        // here, and keep the solver free of step-size tuning.
        //
        // Each iteration solves (J'J + lambda * diag(J'J)) * step = J'r, where J is the Jacobian and r the residuals.
        // Small lambda gives a Gauss-Newton step (fast near the minimum); large lambda a short, scaled gradient step (safe far
        // from it). lambda shrinks after every step that lowers the SSE and grows after every one that does not, so the method
        // moves between the two by itself. The diag(J'J) scaling (Marquardt's form) makes the damping independent of how
        // differently the parameters are scaled, which matters here: alpha is in y units, mu in x units.
        //
        // LM only finds the minimum nearest its start, so callers must supply a good starting point (see fitGaussian).
        // Returns the final SSE, or infinity if the model cannot be evaluated at the start.
        template <typename Evaluate>
        double levenbergMarquardt(const Samples& s, std::vector<double>& parameters, Evaluate evaluate,
            int maximumIterations = 200) {
            const std::size_t count = parameters.size();
            std::vector<double> gradient(count);
            auto sumOfSquares = [&](const std::vector<double>& p) {
                double sse = 0.0;
                for (std::size_t i = 0; i < s.x.size(); ++i) {
                    const double error = s.y[i] - evaluate(s.x[i], p, gradient.data());
                    sse += error * error;
                }
                return std::isfinite(sse) ? sse : infinity;
                };

            double sse = sumOfSquares(parameters);
            if (!std::isfinite(sse))
                return infinity;
            double lambda = 1e-3;
            std::vector<double> normal(count * count), rightSide(count), step, trial(count);
            for (int iteration = 0; iteration < maximumIterations && sse > 0.0; ++iteration) {
                // Accumulate J'J and J'r at the current parameters.
                std::fill(normal.begin(), normal.end(), 0.0);
                std::fill(rightSide.begin(), rightSide.end(), 0.0);
                for (std::size_t i = 0; i < s.x.size(); ++i) {
                    const double residual = s.y[i] - evaluate(s.x[i], parameters, gradient.data());
                    for (std::size_t r = 0; r < count; ++r) {
                        rightSide[r] += gradient[r] * residual;
                        for (std::size_t c = 0; c < count; ++c)
                            normal[r * count + c] += gradient[r] * gradient[c];
                    }
                }

                // Raise lambda until a step lowers the SSE, or give up when steps have become vanishingly small.
                bool improved = false;
                while (!improved && lambda < 1e12) {
                    std::vector<double> damped = normal;
                    for (std::size_t k = 0; k < count; ++k) {
                        const double diagonal = normal[k * count + k];
                        damped[k * count + k] = diagonal > 0.0 ? diagonal * (1.0 + lambda) : lambda;
                    }
                    if (solveSmallSystem(damped, rightSide, step)) {
                        for (std::size_t k = 0; k < count; ++k)
                            trial[k] = parameters[k] + step[k];
                        const double trialSse = sumOfSquares(trial);
                        if (trialSse < sse) {
                            const bool converged = sse - trialSse <= 1e-12 * sse;
                            parameters = trial;
                            sse = trialSse;
                            lambda = std::max(lambda * 0.1, 1e-12);
                            improved = true;
                            if (converged)
                                return sse;
                            continue;
                        }
                    }
                    lambda *= 10.0;
                }
                if (!improved)
                    break; // no downhill step at any damping: at a minimum (to rounding)
            }
            return sse;
        }

        // ---------------------------------------------------------------------------------------------------------------
        // Formatting helpers for Result::equation
        // ---------------------------------------------------------------------------------------------------------------

        std::string number(double value, int significantDigits = 6) {
            std::ostringstream out;
            out.precision(significantDigits);
            out << value;
            return out.str();
        }

        // " + 3.2" / " - 3.2", so equations read naturally instead of "+ -3.2".
        std::string signedTerm(double value, int significantDigits = 6) {
            return (value < 0.0 ? " - " : " + ") + number(std::abs(value), significantDigits);
        }

        // ---------------------------------------------------------------------------------------------------------------
        // Models
        // ---------------------------------------------------------------------------------------------------------------

        // Linear, quadratic and cubic: ordinary polynomial least squares of the given degree.
        //
        // The fit is done in t = (x - center) / halfSpan, which maps the data onto [-1, 1]. Without this, a cubic on x in
        // the hundreds would mix columns of size 1 and 10^6+ and lose most of its precision. The curve is evaluated in t as
        // well (Horner's rule); the plain-x coefficients reported in Result::parameters are found by binomial expansion.
        bool fitPolynomial(const Samples& s, int degree, Result& result) {
            const double center = s.center();
            const double halfSpan = 0.5 * s.span();
            if (!(halfSpan > 0.0))
                return false;
            const std::size_t terms = static_cast<std::size_t>(degree) + 1;

            std::vector<double> c; // coefficients in t
            double sse{};
            const bool solved = linearCombinationFit(
                s, terms,
                [&](double x, double* row) {
                    const double t = (x - center) / halfSpan;
                    row[0] = 1.0;
                    for (std::size_t k = 1; k < terms; ++k)
                        row[k] = row[k - 1] * t;
                },
                c, sse);
            if (!solved)
                return false;

            // Expand sum_k c[k] * ((x - center) / halfSpan)^k into sum_j a[j] * x^j for reporting.
            std::vector<double> a(terms, 0.0);
            for (std::size_t k = 0; k < terms; ++k) {
                const double scaled = c[k] / std::pow(halfSpan, static_cast<double>(k));
                double binomial = 1.0; // C(k, j), updated incrementally
                for (std::size_t j = 0; j <= k; ++j) {
                    a[j] += scaled * binomial * std::pow(-center, static_cast<double>(k - j));
                    binomial = binomial * static_cast<double>(k - j) / static_cast<double>(j + 1);
                }
            }

            result.parameters = a;
            result.sse = sse;
            result.function = [c, center, halfSpan](double x) {
                const double t = (x - center) / halfSpan;
                double value = 0.0;
                for (std::size_t k = c.size(); k-- > 0;)
                    value = value * t + c[k];
                return value;
                };
            std::string equation = "y = " + number(a[0]);
            for (std::size_t j = 1; j < terms; ++j)
                equation += signedTerm(a[j]) + (j == 1 ? "*x" : "*x^" + std::to_string(j));
            result.equation = equation;
            return true;
        }

        // Exponential: y = A*exp(B*x) + C.
        //
        // The constant offset C is included because real data rarely decays to exactly zero (the board-temperature fits in
        // DataVisualization.cpp have the same shape for the same reason). With B fixed, y is linear in A and C, so for any
        // trial B we can solve A and C exactly; only B needs searching. That is variable projection, the same trick
        // fitForN() uses for its N parameter.
        //
        // B is searched as u = B * span, the total growth exponent across the data, over u in [-40, 40]. Since x is centered,
        // the basis then never exceeds exp(20) at either end, which keeps the solve well conditioned. If the data are close
        // to a straight line the best u tends toward zero, where exp() and the constant become indistinguishable; the fit
        // still works but A and B become large and strongly correlated, and the linear model is the better description.
        bool fitExponential(const Samples& s, Result& result, const Progress& progress = {}) {
            const double center = s.center();
            const double span = s.span();
            if (!(span > 0.0))
                return false;

            std::vector<double> coefficients;
            double sse{};
            auto solveForRate = [&](double rate) {
                return linearCombinationFit(
                    s, 2,
                    [&](double x, double* row) {
                        row[0] = std::exp(rate * (x - center));
                        row[1] = 1.0;
                    },
                    coefficients, sse);
                };
            auto objective = [&](double growth) { return solveForRate(growth / span) ? sse : infinity; };

            constexpr double maximumGrowth = 40.0;
            const double growth = scanThenRefine(objective, -maximumGrowth, maximumGrowth, 161, progress);
            if (!std::isfinite(growth) || !solveForRate(growth / span))
                return false;

            const double rate = growth / span;
            const double centeredAmplitude = coefficients[0]; // amplitude at x == center
            const double offset = coefficients[1];
            const double amplitude = centeredAmplitude * std::exp(-rate * center); // amplitude at x == 0

            result.parameters = { amplitude, rate, offset };
            result.sse = sse;
            result.function = [centeredAmplitude, rate, center, offset](double x) {
                return centeredAmplitude * std::exp(rate * (x - center)) + offset;
                };
            // Report the familiar A*exp(B*x) form unless A at x = 0 under/overflows (x far from zero with a steep rate),
            // in which case fall back to the centered form that the curve is actually evaluated in.
            if (std::isfinite(amplitude) && amplitude != 0.0)
                result.equation = "y = " + number(amplitude) + "*exp(" + number(rate) + "*x)" + signedTerm(offset);
            else
                result.equation = "y = " + number(centeredAmplitude) + "*exp(" + number(rate) + "*(x" + signedTerm(-center) +
                "))" + signedTerm(offset);
            return true;
        }

        // Sinusoidal: y = A*sin(w*x + phi) + C.
        //
        // With the angular frequency w fixed, A*sin(w*x + phi) = a*sin(w*x) + b*cos(w*x), so (a, b, C) is again a linear
        // least-squares problem and only w is searched. The error as a function of w is very bumpy, so the scan is dense:
        //   - lowest w : half a cycle across the data (anything slower looks like a polynomial, not a wave);
        //   - highest w: the Nyquist limit for the median x spacing (anything faster is aliased and meaningless);
        //   - step     : 1/8 of the frequency resolution 2*pi/span, so the true peak cannot fall between grid points.
        // The grid is capped at 4000 points to bound the cost for long series (each point is one O(n) solve).
        bool fitSinusoidal(const Samples& s, Result& result, const Progress& progress = {}) {
            const double center = s.center();
            const double span = s.span();
            const double spacing = medianSpacing(s);
            if (!(span > 0.0) || !(spacing > 0.0))
                return false;

            constexpr double pi = std::numbers::pi;
            const double lowestFrequency = pi / span;
            const double highestFrequency = std::max(pi / spacing, 2.0 * lowestFrequency);
            const double step = pi / (4.0 * span);
            const int steps =
                static_cast<int>(std::clamp(std::ceil((highestFrequency - lowestFrequency) / step) + 1.0, 16.0, 4000.0));

            std::vector<double> coefficients;
            double sse{};
            auto solveForFrequency = [&](double frequency) {
                return linearCombinationFit(
                    s, 3,
                    [&](double x, double* row) {
                        const double angle = frequency * (x - center);
                        row[0] = std::sin(angle);
                        row[1] = std::cos(angle);
                        row[2] = 1.0;
                    },
                    coefficients, sse);
                };
            auto objective = [&](double frequency) { return solveForFrequency(frequency) ? sse : infinity; };

            const double frequency = scanThenRefine(objective, lowestFrequency, highestFrequency, steps, progress);
            if (!std::isfinite(frequency) || !solveForFrequency(frequency))
                return false;

            // a*sin(t) + b*cos(t) == amplitude*sin(t + centeredPhase), with t = w*(x - center).
            const double amplitude = std::hypot(coefficients[0], coefficients[1]);
            const double centeredPhase = std::atan2(coefficients[1], coefficients[0]);
            const double offset = coefficients[2];
            // Phase for the plain w*x + phi form, wrapped into [-pi, pi].
            const double phase = std::remainder(centeredPhase - frequency * center, 2.0 * pi);

            result.parameters = { amplitude, frequency, phase, offset };
            result.sse = sse;
            // Evaluate in centered form: w*x can be large when x is far from zero, and adding phi to it afterwards would
            // throw away precision that the centered angle keeps.
            result.function = [amplitude, frequency, centeredPhase, center, offset](double x) {
                return amplitude * std::sin(frequency * (x - center) + centeredPhase) + offset;
                };
            result.equation = "y = " + number(amplitude) + "*sin(" + number(frequency) + "*x" + signedTerm(phase) + ")" +
                signedTerm(offset) + "   [period " + number(2.0 * pi / frequency) + "]";
            return true;
        }

        // ---------------------------------------------------------------------------------------------------------------
        // Shared helpers for models with a localized feature (a peak or a step) on a baseline
        // ---------------------------------------------------------------------------------------------------------------

        // Candidate positions for a feature (peak centre, step midpoint): every distinct x, thinned to 'maximum' evenly spaced
        // ones on long series, plus the x of the largest and of the smallest y. The extremes guarantee that a narrow peak (or
        // dip) is tried exactly where it is, even when thinning would step over it.
        std::vector<double> candidatePositions(const Samples& s, std::size_t maximum) {
            std::vector<double> sortedX = s.x;
            std::sort(sortedX.begin(), sortedX.end());
            sortedX.erase(std::unique(sortedX.begin(), sortedX.end()), sortedX.end());
            std::vector<double> positions;
            if (sortedX.size() <= maximum)
                positions = sortedX;
            else
                for (std::size_t k = 0; k < maximum; ++k)
                    positions.push_back(sortedX[k * (sortedX.size() - 1) / (maximum - 1)]);
            const auto [lowest, highest] = std::minmax_element(s.y.begin(), s.y.end());
            positions.push_back(s.x[static_cast<std::size_t>(highest - s.y.begin())]);
            positions.push_back(s.x[static_cast<std::size_t>(lowest - s.y.begin())]);
            return positions;
        }

        // 'count' log-spaced values from 'smallest' to 'largest': the widths (or steepnesses) a grid search tries.
        std::vector<double> logSpaced(double smallest, double largest, int count) {
            std::vector<double> values(static_cast<std::size_t>(count));
            for (int k = 0; k < count; ++k)
                values[static_cast<std::size_t>(k)] = smallest * std::pow(largest / smallest, k / (count - 1.0));
            return values;
        }

        // Running sums of the data that every grid cell below reuses.
        struct DataSums {
            double n{}, y{}, yy{};
            explicit DataSums(const Samples& s) : n(static_cast<double>(s.x.size())) {
                for (double value : s.y) {
                    y += value;
                    yy += value * value;
                }
            }
        };

        // For a fixed shape g(x) (a peak or a step whose position and width are known), the best y ~ alpha*g + C has a
        // closed form. The normal equations are
        //     [ sum(g^2)  sum(g) ] [alpha]   [ sum(y*g) ]
        //     [ sum(g)    n      ] [  C  ] = [ sum(y)   ]
        // and at their solution SSE = sum(y^2) - alpha*sum(y*g) - C*sum(y). That one-pass form can lose digits to
        // cancellation when the fit is nearly perfect, which is harmless because a grid only has to rank cells roughly;
        // Levenberg-Marquardt recomputes the SSE directly. Returns infinity when g is (nearly) the same at every sample (a
        // feature far wider than the data, or missing every sample): det = n^2 * variance of g, and alpha and C cannot be
        // told apart then.
        template <typename Shape>
        double shapeOnBaseline(const Samples& s, const DataSums& sums, Shape shape, double& alpha, double& baseline) {
            double sumG = 0.0, sumGG = 0.0, sumYG = 0.0;
            for (std::size_t i = 0; i < s.x.size(); ++i) {
                const double g = shape(s.x[i]);
                sumG += g;
                sumGG += g * g;
                sumYG += s.y[i] * g;
            }
            const double determinant = sums.n * sumGG - sumG * sumG;
            if (!(determinant > 1e-12 * sums.n * sumGG))
                return infinity;
            alpha = (sums.n * sumYG - sumG * sums.y) / determinant;
            baseline = (sumGG * sums.y - sumG * sumYG) / determinant;
            return sums.yy - alpha * sumYG - baseline * sums.y;
        }

        // Logistic function 1 / (1 + exp(-z)), written so that neither branch can overflow.
        double sigmoid(double z) {
            if (z >= 0.0)
                return 1.0 / (1.0 + std::exp(-z));
            const double e = std::exp(z);
            return e / (1.0 + e);
        }

        // Digits for printing a feature position: about 1/10000 of the feature's width rather than a fixed 6 significant
        // digits, which would show a peak at x = 1000040 as 1.00004e+06. Typical data still gets 6 digits.
        int positionDigits(double position, double width) {
            return std::clamp(static_cast<int>(std::ceil(std::log10(std::abs(position) / (width * 1e-4) + 1.0))) + 1, 6, 15);
        }

        // Narrowest peak the peak models may fit: one median sample spacing (sigma for the Gaussians, the half width gamma
        // for the Lorentzian). A peak narrower than the sampling cannot be resolved: it fits one sample exactly and its
        // neighbours hardly at all, which amounts to "remove the largest outlier". Without this floor, Gauss+line beat Linear
        // on most noisy straight lines by parking such a spike on the biggest noise excursion. Widths are searched as
        // q = ln(width - floor), which keeps them above the floor without constraints; the grid starts just above it.
        double minimumPeakWidth(double spacing) {
            return spacing;
        }

        // Gaussian: y = alpha*exp(-(x - mu)^2 / (2*sigma^2)) + C.
        //
        // Only alpha and the baseline C enter linearly, so unlike the exponential and sinusoidal models a 1-D search is not
        // enough: both the position mu and the spread sigma have to be searched. The fit runs in two stages.
        //
        // Stage 1, starting point. For fixed (mu, sigma) the shape g(x) = exp(-(x - mu)^2 / (2 sigma^2)) is known and
        // (alpha, C) follow from a 2 x 2 linear least-squares solve built from five running sums. So a grid over
        // (mu, sigma) costs one pass over the data per cell and needs no starting guess at all:
        //   - mu: every distinct x (thinned to 200 evenly spaced ones on long series), plus the x of the largest and the
        //     smallest y. The extremes guarantee that a narrow peak (or dip) is tried exactly where it is, even when
        //     thinning would step over it;
        //   - sigma: 30 log-spaced values from just above minimumPeakWidth() (a peak only a couple of samples wide) up to
        //     twice the data span (a bump wider than the data, which looks like a gentle curve).
        //
        // Stage 2, refinement. Levenberg-Marquardt polishes alpha, mu, sigma and C together from the best grid cell. sigma is
        // searched as q = ln(sigma - floor), which keeps it above minimumPeakWidth() without constraints and makes steps
        // roughly proportional to its size.
        //
        // Why not the classic shortcut of fitting a parabola to ln(y) (Caruana's method)? It needs every y > 0 and no
        // baseline, so it cannot handle an offset, noise around zero on the flanks or a negative alpha (a dip), and taking
        // logs inflates the noise of the small flank values, which biases sigma. The grid works for any data and only needs
        // to be roughly right, because LM does the precise work.
        //
        // On data that really does return to zero (e.g. a histogram), C simply comes out near 0. It still costs one
        // parameter in AICc, which is the price of handling the general case.
        bool fitGaussian(const Samples& s, Result& result, const Progress& progress = {}) {
            const double span = s.span();
            const double spacing = medianSpacing(s);
            if (!(span > 0.0) || !(spacing > 0.0))
                return false;

            // --- Stage 1: grid search over (mu, sigma) with alpha and C solved exactly (shapeOnBaseline) --------------
            const DataSums sums(s);
            const std::vector<double> centers = candidatePositions(s, 200);
            double bestSse = infinity, bestAlpha = 0.0, bestMu = 0.0, bestSigma = 0.0, bestBaseline = 0.0;
            const double floor = minimumPeakWidth(spacing);
            int tried = 0;
            for (double sigma : logSpaced(1.05 * floor, std::max(2.0 * span, 2.0 * floor), 30)) {
                progress.report(tried++ / 30.0);
                for (double mu : centers) {
                    double alpha = 0.0, baseline = 0.0;
                    const double sse = shapeOnBaseline(
                        s, sums,
                        [mu, sigma](double x) {
                            const double z = (x - mu) / sigma;
                            return std::exp(-0.5 * z * z);
                        },
                        alpha, baseline);
                    if (sse < bestSse) {
                        bestSse = sse;
                        bestAlpha = alpha;
                        bestMu = mu;
                        bestSigma = sigma;
                        bestBaseline = baseline;
                    }
                }
            }
            if (!std::isfinite(bestSse))
                return false;

            // --- Stage 2: Levenberg-Marquardt on (alpha, mu, ln sigma, C) -----------------------------------------
            // With z = (x - mu) / sigma and g = exp(-z^2 / 2), f = alpha*g + C and:
            //   df/dalpha      = g
            //   df/dmu         = alpha*g * (x - mu) / sigma^2   = alpha*g * z / sigma
            //   df/dq          = alpha*g * z^2 / sigma * dsigma/dq,  with sigma = floor + exp(q)
            //   df/dC          = 1
            std::vector<double> parameters{ bestAlpha, bestMu, std::log(bestSigma - floor), bestBaseline };
            const double sse =
                levenbergMarquardt(s, parameters, [floor](double x, const std::vector<double>& p, double* gradient) {
                const double excess = std::exp(p[2]);
                const double sigma = floor + excess;
                const double z = (x - p[1]) / sigma;
                const double g = std::exp(-0.5 * z * z);
                const double peak = p[0] * g;
                gradient[0] = g;
                gradient[1] = peak * z / sigma;
                gradient[2] = peak * z * z * excess / sigma;
                gradient[3] = 1.0;
                return peak + p[3];
                    });
            const double alpha = parameters[0];
            const double mu = parameters[1];
            const double sigma = floor + std::exp(parameters[2]);
            const double baseline = parameters[3];
            if (!std::isfinite(sse) || !std::isfinite(alpha) || !std::isfinite(mu) || !(sigma > 0.0) || !std::isfinite(sigma) ||
                !std::isfinite(baseline))
                return false;

            result.parameters = { alpha, mu, sigma, baseline };
            result.sse = sse;
            result.function = [alpha, mu, sigma, baseline](double x) {
                const double z = (x - mu) / sigma;
                return alpha * std::exp(-0.5 * z * z) + baseline;
                };
            // Two derived numbers people usually want from a peak fit: the full width at half maximum, 2*sqrt(2 ln 2)*sigma,
            // and the area between the peak and the baseline, alpha*sigma*sqrt(2*pi).
            const double fullWidthHalfMaximum = 2.0 * std::sqrt(2.0 * std::numbers::ln2) * sigma;
            const double area = alpha * sigma * std::sqrt(2.0 * std::numbers::pi);
            // A baseline that is only rounding noise next to the peak (exact histogram-style data) prints as 0, not 5e-30.
            const double shownBaseline = std::abs(baseline) > 1e-12 * std::abs(alpha) ? baseline : 0.0;
            result.equation = "y = " + number(alpha) + "*exp(-(x" + signedTerm(-mu, positionDigits(mu, sigma)) + ")^2/(2*" +
                number(sigma) + "^2))" + signedTerm(shownBaseline) + "   [FWHM " + number(fullWidthHalfMaximum) +
                ", area " + number(area) + "]";
            return true;
        }

        // Constant: y = c. The "nothing here" model: no trend, no shape, just a level plus noise. It gives AICc a null to
        // compare against. Caveat: the searched models (Sinusoidal's frequency, the peaks' position) try hundreds of
        // candidate values, a freedom AICc does not charge for, so on long noise series one of them often edges out Constant
        // anyway. Read a narrow AICc win of such a model over Constant with that in mind; BIC is much less affected.
        bool fitConstant(const Samples& s, Result& result) {
            double mean = 0.0;
            for (double y : s.y)
                mean += y;
            mean /= static_cast<double>(s.y.size());
            result.parameters = { mean };
            result.function = [mean](double) { return mean; };
            result.equation = "y = " + number(mean);
            return true;
        }

        // ln(x) of every sample, for the models that are ordinary fits in ln(x). False when any x <= 0, where they are
        // undefined.
        bool logarithmOfX(const Samples& s, Samples& out) {
            out = s;
            for (double& x : out.x) {
                if (!(x > 0.0))
                    return false;
                x = std::log(x);
            }
            out.xMinimum = std::log(s.xMinimum);
            out.xMaximum = std::log(s.xMaximum);
            return true;
        }

        // Logarithmic: y = a + b*ln(x). A straight line in ln(x), so the linear fit does the work on transformed samples.
        bool fitLogarithmic(const Samples& s, Result& result) {
            Samples logarithmic;
            Result inner;
            if (!logarithmOfX(s, logarithmic) || !fitPolynomial(logarithmic, 1, inner))
                return false;
            const double a = inner.parameters[0], b = inner.parameters[1];
            result.parameters = { a, b };
            result.function = [a, b](double x) { return x > 0.0 ? a + b * std::log(x) : notANumber; };
            result.equation = "y = " + number(a) + signedTerm(b) + "*ln(x)";
            return true;
        }

        // Power law: y = a*x^b + c. Since x^b = exp(b*ln(x)), this is exactly the exponential model in ln(x): the same 1-D
        // search over the exponent with (a, c) solved exactly, run on transformed samples. a is the curve's height above c at
        // x = 1.
        bool fitPowerLaw(const Samples& s, Result& result, const Progress& progress = {}) {
            Samples logarithmic;
            Result inner;
            if (!logarithmOfX(s, logarithmic) || !fitExponential(logarithmic, inner, progress))
                return false;
            const double a = inner.parameters[0], b = inner.parameters[1], c = inner.parameters[2];
            if (!std::isfinite(a))
                return false; // amplitude at x = 1 overflows: only possible for absurd exponents over an enormous x range
            result.parameters = { a, b, c };
            const auto curve = inner.function; // evaluated in ln(x), centred, exactly as fitted
            result.function = [curve](double x) { return x > 0.0 ? curve(std::log(x)) : notANumber; };
            result.equation = "y = " + number(a) + "*x^" + number(b) + signedTerm(c);
            return true;
        }

        // Logistic (sigmoid): y = C + A / (1 + exp(-k*(x - x0))).
        //
        // A smooth step from C to C + A centred on x0, with steepness k > 0 (a falling step has A < 0). Covers saturation and
        // growth curves and the edges in image profiles. Same two-stage approach as the Gaussian: for a fixed (x0, k) the
        // shape is known and (A, C) come from shapeOnBaseline(), so a grid over midpoints (candidatePositions) and
        // steepnesses (log-spaced from about one gentle step across the whole span to a step under one sample wide) gives the
        // start, and Levenberg-Marquardt refines all four parameters, with k searched as ln(k) to keep it positive.
        bool fitLogistic(const Samples& s, Result& result, const Progress& progress = {}) {
            const double span = s.span();
            const double spacing = medianSpacing(s);
            if (!(span > 0.0) || !(spacing > 0.0))
                return false;

            const DataSums sums(s);
            const std::vector<double> midpoints = candidatePositions(s, 150);
            double bestSse = infinity, bestAmplitude = 0.0, bestSteepness = 0.0, bestMidpoint = 0.0, bestBaseline = 0.0;
            int tried = 0;
            for (double growth : logSpaced(1.0, std::max(8.0 * span / spacing, 2.0), 30)) {
                progress.report(tried++ / 30.0);
                const double steepness = growth / span; // growth = k*span: how many "e-folds" the step spans across the data
                for (double midpoint : midpoints) {
                    double amplitude = 0.0, baseline = 0.0;
                    const double sse = shapeOnBaseline(
                        s, sums, [steepness, midpoint](double x) { return sigmoid(steepness * (x - midpoint)); }, amplitude,
                        baseline);
                    if (sse < bestSse) {
                        bestSse = sse;
                        bestAmplitude = amplitude;
                        bestSteepness = steepness;
                        bestMidpoint = midpoint;
                        bestBaseline = baseline;
                    }
                }
            }
            if (!std::isfinite(bestSse))
                return false;

            // LM on (A, ln k, x0, C). With u = sigmoid(k*(x - x0)) and du/dz = u*(1 - u):
            //   df/dA = u,  df/d(ln k) = A*u*(1-u)*k*(x - x0),  df/dx0 = -A*u*(1-u)*k,  df/dC = 1
            std::vector<double> p{ bestAmplitude, std::log(bestSteepness), bestMidpoint, bestBaseline };
            const double sse = levenbergMarquardt(s, p, [](double x, const std::vector<double>& q, double* gradient) {
                const double k = std::exp(q[1]);
                const double u = sigmoid(k * (x - q[2]));
                const double slope = q[0] * u * (1.0 - u) * k;
                gradient[0] = u;
                gradient[1] = slope * (x - q[2]);
                gradient[2] = -slope;
                gradient[3] = 1.0;
                return q[0] * u + q[3];
                });
            const double amplitude = p[0], steepness = std::exp(p[1]), midpoint = p[2], baseline = p[3];
            if (!std::isfinite(sse) || !std::isfinite(amplitude) || !(steepness > 0.0) || !std::isfinite(steepness) ||
                !std::isfinite(midpoint) || !std::isfinite(baseline))
                return false;

            result.parameters = { amplitude, steepness, midpoint, baseline };
            result.function = [amplitude, steepness, midpoint, baseline](double x) {
                return baseline + amplitude * sigmoid(steepness * (x - midpoint));
                };
            // The 10-90% rise width, 2*ln(9)/k, is the usual way to quote how sharp a step is.
            const double riseWidth = 2.0 * std::log(9.0) / steepness;
            result.equation = "y = " + number(baseline) + signedTerm(amplitude) + "/(1 + exp(-" + number(steepness) + "*(x" +
                signedTerm(-midpoint, positionDigits(midpoint, riseWidth)) + ")))   [10-90% width " +
                number(riseWidth) + "]";
            return true;
        }

        // Damped sinusoid: y = A*exp(-lambda*x)*sin(w*x + phi) + C.
        //
        // Ringing, and oscillations that die out (lambda > 0) or build up (lambda < 0). Three parameters enter nonlinearly
        // (lambda, w and the phase), so the start is built in steps:
        //   1) w: the undamped sinusoidal fit's frequency scan. Damping broadens the frequency peak but barely moves it, so
        //      this is a good starting frequency;
        //   2) lambda: with w fixed, writing A*sin(w*t + phi) as a*sin(w*t) + b*cos(w*t) makes (a, b, C) linear, so lambda is
        //      scanned exactly like the exponential rate (as lambda*span in [-20, 20], with t = x - centre);
        //   3) Levenberg-Marquardt refines (a, b, lambda, w, C) together. Working with (a, b) rather than (A, phi) avoids
        //      the phase wrapping around during the search; A and phi are computed from them at the end.
        bool fitDampedSinusoidal(const Samples& s, Result& result, const Progress& progress = {}) {
            Result undamped;
            if (!fitSinusoidal(s, undamped, progress.part(0.0, 0.9)))
                return false;
            const double center = s.center();
            const double span = s.span();
            const double startFrequency = undamped.parameters[1];

            std::vector<double> coefficients;
            double sse{};
            auto solveForDamping = [&](double damping) {
                return linearCombinationFit(
                    s, 3,
                    [&](double x, double* row) {
                        const double t = x - center;
                        const double envelope = std::exp(-damping * t);
                        row[0] = envelope * std::sin(startFrequency * t);
                        row[1] = envelope * std::cos(startFrequency * t);
                        row[2] = 1.0;
                    },
                    coefficients, sse);
                };
            const double decay =
                scanThenRefine([&](double growth) { return solveForDamping(growth / span) ? sse : infinity; }, -20.0, 20.0, 81,
                    progress.part(0.9, 1.0));
            if (!std::isfinite(decay) || !solveForDamping(decay / span))
                return false;

            // LM on (a, b, lambda, w, C), t = x - centre, E = exp(-lambda*t), f = E*(a*sin(w*t) + b*cos(w*t)) + C:
            //   df/da = E*sin,  df/db = E*cos,  df/dlambda = -t*E*(a*sin + b*cos),  df/dw = t*E*(a*cos - b*sin),  df/dC = 1
            std::vector<double> p{ coefficients[0], coefficients[1], decay / span, startFrequency, coefficients[2] };
            const double finalSse =
                levenbergMarquardt(s, p, [center](double x, const std::vector<double>& q, double* gradient) {
                const double t = x - center;
                const double envelope = std::exp(-q[2] * t);
                const double sine = std::sin(q[3] * t), cosine = std::cos(q[3] * t);
                const double wave = q[0] * sine + q[1] * cosine;
                gradient[0] = envelope * sine;
                gradient[1] = envelope * cosine;
                gradient[2] = -t * envelope * wave;
                gradient[3] = t * envelope * (q[0] * cosine - q[1] * sine);
                gradient[4] = 1.0;
                return envelope * wave + q[4];
                    });
            const double a = p[0], b = p[1], damping = p[2], frequency = p[3], offset = p[4];
            if (!std::isfinite(finalSse) || !std::all_of(p.begin(), p.end(), [](double v) { return std::isfinite(v); }) ||
                !(frequency > 0.0))
                return false;

            constexpr double pi = std::numbers::pi;
            const double centeredAmplitude = std::hypot(a, b); // amplitude at x = centre
            const double centeredPhase = std::atan2(b, a);     // a*sin + b*cos == amplitude*sin(. + phase)
            const double amplitude = centeredAmplitude * std::exp(damping * center); // amplitude at x = 0
            const double phase = std::remainder(centeredPhase - frequency * center, 2.0 * pi);

            result.parameters = { amplitude, damping, frequency, phase, offset };
            result.function = [a, b, damping, frequency, center, offset](double x) {
                const double t = x - center;
                return std::exp(-damping * t) * (a * std::sin(frequency * t) + b * std::cos(frequency * t)) + offset;
                };
            const std::string timescale = damping >= 0.0 ? ", half-life " + number(std::log(2.0) / damping)
                : ", doubling time " + number(std::log(2.0) / -damping);
            const std::string annotation =
                "   [period " + number(2.0 * pi / frequency) + (damping != 0.0 ? timescale : "") + "]";
            // Report the plain-x form unless the data sit far from x = 0 relative to the decay length: then the amplitude
            // extrapolated back to x = 0 is astronomically large or small and says nothing, so the centred form is clearer.
            if (std::abs(damping * center) < std::log(1e6) && amplitude != 0.0)
                result.equation = "y = " + number(amplitude) + "*exp(" + number(-damping) + "*x)*sin(" + number(frequency) +
                "*x" + signedTerm(phase) + ")" + signedTerm(offset) + annotation;
            else
                result.equation = "y = " + number(centeredAmplitude) + "*exp(" + number(-damping) + "*(x" +
                signedTerm(-center) + "))*sin(" + number(frequency) + "*(x" + signedTerm(-center) + ")" +
                signedTerm(centeredPhase) + ")" + signedTerm(offset) + annotation;
            return true;
        }

        // Lorentzian (Cauchy) peak: y = A / (1 + ((x - x0)/gamma)^2) + C, with gamma the half width at half maximum.
        //
        // Same height and width as a Gaussian can have, but much heavier tails: it falls off as 1/x^2 instead of exp(-x^2).
        // Comparing the two by AICc on the same data says which peak shape the data really has (spectral lines, resonances
        // and scattering profiles are often Lorentzian). Fitted exactly like the Gaussian: grid over (x0, gamma) with (A, C)
        // from shapeOnBaseline(), then Levenberg-Marquardt on (A, x0, ln gamma, C).
        bool fitLorentzian(const Samples& s, Result& result, const Progress& progress = {}) {
            const double span = s.span();
            const double spacing = medianSpacing(s);
            if (!(span > 0.0) || !(spacing > 0.0))
                return false;

            const DataSums sums(s);
            const std::vector<double> centers = candidatePositions(s, 200);
            double bestSse = infinity, bestAmplitude = 0.0, bestCenter = 0.0, bestWidth = 0.0, bestBaseline = 0.0;
            const double floor = minimumPeakWidth(spacing);
            int tried = 0;
            for (double width : logSpaced(1.05 * floor, std::max(2.0 * span, 2.0 * floor), 30)) {
                progress.report(tried++ / 30.0);
                for (double center : centers) {
                    double amplitude = 0.0, baseline = 0.0;
                    const double sse = shapeOnBaseline(
                        s, sums,
                        [center, width](double x) {
                            const double u = (x - center) / width;
                            return 1.0 / (1.0 + u * u);
                        },
                        amplitude, baseline);
                    if (sse < bestSse) {
                        bestSse = sse;
                        bestAmplitude = amplitude;
                        bestCenter = center;
                        bestWidth = width;
                        bestBaseline = baseline;
                    }
                }
            }
            if (!std::isfinite(bestSse))
                return false;

            // With u = (x - x0)/gamma and L = 1/(1 + u^2), f = A*L + C and:
            //   df/dA = L,  df/dx0 = A*L * 2u*L/gamma,  df/dC = 1,
            //   df/dq = A*L * 2u^2*L * exp(q)/gamma  (gamma = floor + exp(q))
            std::vector<double> p{ bestAmplitude, bestCenter, std::log(bestWidth - floor), bestBaseline };
            const double sse = levenbergMarquardt(s, p, [floor](double x, const std::vector<double>& q, double* gradient) {
                const double excess = std::exp(q[2]);
                const double width = floor + excess;
                const double u = (x - q[1]) / width;
                const double shape = 1.0 / (1.0 + u * u);
                const double peak = q[0] * shape;
                gradient[0] = shape;
                gradient[1] = peak * 2.0 * u * shape / width;
                gradient[2] = peak * 2.0 * u * u * shape * excess / width;
                gradient[3] = 1.0;
                return peak + q[3];
                });
            const double amplitude = p[0], center = p[1], width = floor + std::exp(p[2]), baseline = p[3];
            if (!std::isfinite(sse) || !std::isfinite(amplitude) || !std::isfinite(center) || !(width > 0.0) ||
                !std::isfinite(width) || !std::isfinite(baseline))
                return false;

            result.parameters = { amplitude, center, width, baseline };
            result.function = [amplitude, center, width, baseline](double x) {
                const double u = (x - center) / width;
                return amplitude / (1.0 + u * u) + baseline;
                };
            const double shownBaseline = std::abs(baseline) > 1e-12 * std::abs(amplitude) ? baseline : 0.0;
            result.equation = "y = " + number(amplitude) + "/(1 + ((x" + signedTerm(-center, positionDigits(center, width)) +
                ")/" + number(width) + ")^2)" + signedTerm(shownBaseline) + "   [FWHM " + number(2.0 * width) +
                ", area " + number(amplitude * std::numbers::pi * width) + "]";
            return true;
        }

        // Gaussian on a sloped baseline: y = alpha*exp(-(x - mu)^2 / (2*sigma^2)) + a + b*x.
        //
        // The plain Gaussian's flat baseline C cannot follow a trend, so a peak on a slope used to need a separate Linear
        // component, and the automatic iteration often failed to find that split (the Gaussian's baseline would absorb part
        // of the slope). Here the baseline is a line from the start. Three parameters are linear (alpha, a, b), so each grid
        // cell solves a 3 x 3 system built from running sums, with x centred and scaled to t = (x - centre)/halfSpan in
        // [-1, 1] to keep it well conditioned; Levenberg-Marquardt then refines (alpha, mu, ln sigma, a', b') in that same
        // t scale, and a, b are converted back to plain x for reporting. Widths stop at the data span: a Gaussian much wider
        // than the data is nearly a parabola, which the line plus a wide peak cannot tell apart from curvature; the narrowest
        // is minimumPeakWidth().
        bool fitGaussianLinear(const Samples& s, Result& result, const Progress& progress = {}) {
            const double span = s.span();
            const double spacing = medianSpacing(s);
            if (!(span > 0.0) || !(spacing > 0.0))
                return false;
            const double center = s.center();
            const double halfSpan = 0.5 * span;

            const DataSums sums(s);
            double sumT = 0.0, sumTT = 0.0, sumYT = 0.0;
            std::vector<double> t(s.x.size());
            for (std::size_t i = 0; i < s.x.size(); ++i) {
                t[i] = (s.x[i] - center) / halfSpan;
                sumT += t[i];
                sumTT += t[i] * t[i];
                sumYT += s.y[i] * t[i];
            }
            // For fixed (mu, sigma): normal equations of y ~ alpha*g + a' + b'*t, and SSE = sum(y^2) - theta . rhs.
            auto gridCell = [&](double mu, double sigma, std::vector<double>& theta) {
                double sumG = 0.0, sumGG = 0.0, sumGT = 0.0, sumYG = 0.0;
                for (std::size_t i = 0; i < s.x.size(); ++i) {
                    const double z = (s.x[i] - mu) / sigma;
                    const double g = std::exp(-0.5 * z * z);
                    sumG += g;
                    sumGG += g * g;
                    sumGT += g * t[i];
                    sumYG += s.y[i] * g;
                }
                if (!(sums.n * sumGG - sumG * sumG > 1e-12 * sums.n * sumGG))
                    return infinity; // g is the same everywhere: indistinguishable from the baseline
                const std::vector<double> normal{ sumGG, sumG, sumGT, sumG, sums.n, sumT, sumGT, sumT, sumTT };
                const std::vector<double> rightSide{ sumYG, sums.y, sumYT };
                if (!solveSmallSystem(normal, rightSide, theta))
                    return infinity;
                return sums.yy - theta[0] * sumYG - theta[1] * sums.y - theta[2] * sumYT;
                };

            const std::vector<double> centers = candidatePositions(s, 200);
            double bestSse = infinity, bestMu = 0.0, bestSigma = 0.0;
            std::vector<double> bestTheta, theta;
            const double floor = minimumPeakWidth(spacing);
            int tried = 0;
            for (double sigma : logSpaced(1.05 * floor, std::max(span, 2.0 * floor), 30)) {
                progress.report(tried++ / 30.0);
                for (double mu : centers) {
                    const double sse = gridCell(mu, sigma, theta);
                    if (sse < bestSse) {
                        bestSse = sse;
                        bestMu = mu;
                        bestSigma = sigma;
                        bestTheta = theta;
                    }
                }
            }
            if (!std::isfinite(bestSse))
                return false;

            // LM on (alpha, mu, ln sigma, a', b'), f = alpha*g + a' + b'*t:
            //   df/dalpha = g, df/dmu = alpha*g*z/sigma, df/dq = alpha*g*z^2 * exp(q)/sigma (sigma = floor + exp(q)),
            //   df/da' = 1, df/db' = t
            std::vector<double> p{ bestTheta[0], bestMu, std::log(bestSigma - floor), bestTheta[1], bestTheta[2] };
            const double sse =
                levenbergMarquardt(s, p, [center, halfSpan, floor](double x, const std::vector<double>& q, double* gradient) {
                const double excess = std::exp(q[2]);
                const double sigma = floor + excess;
                const double z = (x - q[1]) / sigma;
                const double peak = q[0] * std::exp(-0.5 * z * z);
                const double tt = (x - center) / halfSpan;
                gradient[0] = std::exp(-0.5 * z * z);
                gradient[1] = peak * z / sigma;
                gradient[2] = peak * z * z * excess / sigma;
                gradient[3] = 1.0;
                gradient[4] = tt;
                return peak + q[3] + q[4] * tt;
                    });
            if (!std::isfinite(sse) || !std::all_of(p.begin(), p.end(), [](double v) { return std::isfinite(v); }))
                return false;
            const double alpha = p[0], mu = p[1], sigma = floor + std::exp(p[2]);
            const double slope = p[4] / halfSpan;           // b
            const double intercept = p[3] - slope * center; // a: baseline value at x = 0
            const double scaledIntercept = p[3], scaledSlope = p[4];

            result.parameters = { alpha, mu, sigma, intercept, slope };
            result.function = [alpha, mu, sigma, scaledIntercept, scaledSlope, center, halfSpan](double x) {
                const double z = (x - mu) / sigma;
                return alpha * std::exp(-0.5 * z * z) + scaledIntercept + scaledSlope * (x - center) / halfSpan;
                };
            const double fullWidthHalfMaximum = 2.0 * std::sqrt(2.0 * std::numbers::ln2) * sigma;
            result.equation = "y = " + number(alpha) + "*exp(-(x" + signedTerm(-mu, positionDigits(mu, sigma)) + ")^2/(2*" +
                number(sigma) + "^2))" + signedTerm(intercept) + signedTerm(slope) + "*x   [FWHM " +
                number(fullWidthHalfMaximum) + ", area " +
                number(alpha * sigma * std::sqrt(2.0 * std::numbers::pi)) + "]";
            return true;
        }

        // Fills every goodness-of-fit metric of 'result' from its function and parameterCount, against the samples 's'.
        // Shared by single-model fits and by the combined models of fitIteratively(), so both are scored identically. The SSE
        // is recomputed from the function rather than taken from the fitter, which keeps it exact for combined models too.
        void evaluateFit(const Samples& s, Result& result) {
            result.count = s.x.size();
            // Residuals in increasing-x order: needed for Durbin-Watson and the runs test. stable_sort keeps the input order
            // for repeated x, so a series that is already in order (the usual case) is used exactly as given.
            std::vector<std::size_t> order(s.x.size());
            for (std::size_t i = 0; i < order.size(); ++i)
                order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return s.x[a] < s.x[b]; });
            std::vector<double> residuals(order.size());
            result.sse = 0.0;
            for (std::size_t i = 0; i < order.size(); ++i) {
                residuals[i] = s.y[order[i]] - result.function(s.x[order[i]]);
                result.sse += residuals[i] * residuals[i];
            }

            // Goodness of fit, computed the same way for every model so the numbers are directly comparable.
            // Keep in mind R^2 always improves as parameters are added (cubic >= quadratic >= linear on the same data),
            // so a higher R^2 alone does not mean the more complex model is the right one.
            double mean = 0.0;
            for (double y : s.y)
                mean += y;
            mean /= static_cast<double>(s.y.size());
            double totalVariation = 0.0;
            for (double y : s.y)
                totalVariation += (y - mean) * (y - mean);
            const double n = static_cast<double>(result.count);
            const double p = static_cast<double>(result.parameterCount);
            result.rmse = std::sqrt(result.sse / n);
            result.rSquared = totalVariation > 0.0 ? 1.0 - result.sse / totalVariation : notANumber;

            // Adjusted R^2: rescales the unexplained fraction by (n - 1)/(n - p), the ratio of degrees of freedom.
            result.adjustedRSquared =
                (n > p && std::isfinite(result.rSquared)) ? 1.0 - (1.0 - result.rSquared) * (n - 1.0) / (n - p) : notANumber;

            // SSE below this is treated as "fits exactly, to rounding error". Without a floor, noise-free data would give
            // ln(SSE) of roughly -60 for every model that can pass through the points, and AICc would then rank them by
            // whichever happened to accumulate the least floating-point noise. With the floor they tie on fit quality and
            // the parameter penalty decides, so a straight line is reported as Linear rather than Cubic. 1e-20 * SST is a
            // relative residual of about 1e-10, far below any real measurement noise. The second term covers data with
            // little or no variation riding on a large value (SST tiny or 0), where the rounding noise scales with |y|
            // rather than with the spread; 1e-12 * max|y| per sample is still far below float precision (~6e-8), which
            // is what procData() reads CSV values as.
            double largestMagnitude = 0.0;
            for (double y : s.y)
                largestMagnitude = std::max(largestMagnitude, std::abs(y));
            const double sseFloor =
                std::max({ totalVariation * 1e-20, n * (1e-12 * largestMagnitude) * (1e-12 * largestMagnitude),
                          n * std::numeric_limits<double>::min() });
            const double fitTerm = n * std::log(std::max(result.sse, sseFloor) / n); // -2 ln(likelihood), up to a constant

            // Information criteria. k counts the noise variance as an estimated parameter, see Regression.h.
            const double k = p + 1.0;
            result.aicc = (n - k - 1.0 > 0.0) ? fitTerm + 2.0 * k + 2.0 * k * (k + 1.0) / (n - k - 1.0) : notANumber;
            result.bic = (n > k) ? fitTerm + k * std::log(n) : notANumber;

            // Durbin-Watson. When the residuals are pure rounding noise the ratio is meaningless, so report NaN instead.
            double successiveDifferences = 0.0;
            for (std::size_t i = 1; i < residuals.size(); ++i)
                successiveDifferences += (residuals[i] - residuals[i - 1]) * (residuals[i] - residuals[i - 1]);
            result.durbinWatson = result.sse > sseFloor ? successiveDifferences / result.sse : notANumber;

            result.runs = runsTest(residuals);

            result.valid = true;
        }

    } // namespace

    const char* name(Model model) noexcept {
        switch (model) {
        case Model::Constant:
            return "Constant";
        case Model::Linear:
            return "Linear";
        case Model::Quadratic:
            return "Quadratic";
        case Model::Cubic:
            return "Cubic";
        case Model::Exponential:
            return "Exponential";
        case Model::Logarithmic:
            return "Logarithmic";
        case Model::PowerLaw:
            return "Power law";
        case Model::Logistic:
            return "Logistic";
        case Model::Sinusoidal:
            return "Sinusoidal";
        case Model::DampedSinusoidal:
            return "Damped sine";
        case Model::Gaussian:
            return "Gaussian";
        case Model::GaussianLinear:
            return "Gauss+line";
        case Model::Lorentzian:
            return "Lorentzian";
        }
        return "Unknown";
    }

    std::size_t parameterCount(Model model) noexcept {
        switch (model) {
        case Model::Constant:
            return 1; // c
        case Model::Linear:
        case Model::Logarithmic:
            return 2; // a, b
        case Model::Quadratic:
        case Model::Exponential:
        case Model::PowerLaw:
            return 3; // a0..a2 / A, B, C / a, b, c
        case Model::Cubic:
        case Model::Sinusoidal:
        case Model::Logistic:
        case Model::Gaussian:
        case Model::Lorentzian:
            return 4; // a0..a3 / A, w, phi, C (the searched frequency counts) / A, k, x0, C / peak, centre, width, C
        case Model::DampedSinusoidal:
        case Model::GaussianLinear:
            return 5; // A, lambda, w, phi, C / alpha, mu, sigma, a, b
        }
        return 0;
    }

    std::size_t minimumSamples(Model model) noexcept {
        return parameterCount(model);
    }

    std::string requirements(Model model) {
        const std::size_t count = minimumSamples(model);
        if (model == Model::Constant)
            return "at least 1 sample";
        std::string text = "at least " + std::to_string(count) + " samples with distinct x";
        if (model == Model::Logarithmic || model == Model::PowerLaw)
            text += ", and every x > 0";
        return text;
    }

    Result fit(const std::vector<cv::Point2d>& points, Model model, const Progress& progress) {
        Result result;
        result.model = model;
        const Samples s = finiteSamples(points);
        result.count = s.x.size();
        if (result.count < minimumSamples(model))
            return result;

        // Each model fills parameters, function and equation (evaluateFit() computes the SSE and every metric from the
        // function). Adding a new model means a case here, an entry in Model / allModels / name() / parameterCount()
        // (and requirements() if it has a domain restriction), and a fitXxx() function above.
        bool solved = false;
        switch (model) {
        case Model::Constant:
            solved = fitConstant(s, result);
            break;
        case Model::Linear:
            solved = fitPolynomial(s, 1, result);
            break;
        case Model::Quadratic:
            solved = fitPolynomial(s, 2, result);
            break;
        case Model::Cubic:
            solved = fitPolynomial(s, 3, result);
            break;
        case Model::Exponential:
            solved = fitExponential(s, result, progress);
            break;
        case Model::Logarithmic:
            solved = fitLogarithmic(s, result);
            break;
        case Model::PowerLaw:
            solved = fitPowerLaw(s, result, progress);
            break;
        case Model::Logistic:
            solved = fitLogistic(s, result, progress);
            break;
        case Model::Sinusoidal:
            solved = fitSinusoidal(s, result, progress);
            break;
        case Model::DampedSinusoidal:
            solved = fitDampedSinusoidal(s, result, progress);
            break;
        case Model::Gaussian:
            solved = fitGaussian(s, result, progress);
            break;
        case Model::GaussianLinear:
            solved = fitGaussianLinear(s, result, progress);
            break;
        case Model::Lorentzian:
            solved = fitLorentzian(s, result, progress);
            break;
        }
        if (!solved) {
            Result failed;
            failed.model = model;
            failed.count = result.count;
            return failed;
        }
        result.parameterCount = parameterCount(model);
        evaluateFit(s, result);
        return result;
    }

    std::vector<Result> fitAll(const std::vector<cv::Point2d>& samples, const Progress& progress) {
        // The models are independent and fit() touches no shared state, so they run concurrently. The Gaussian and
        // sinusoidal searches dominate the cost, so the wall time is roughly that of the slowest model rather than the sum.
        // Results are collected in allModels order regardless of finishing order.
        // On an abort every fit stops by itself; the first get() passes the exception on, after which the futures wait for
        // the others as they are destroyed.
        const std::vector<Progress> parts = progress.split(allModels.size());
        std::array<std::future<Result>, allModels.size()> pending;
        for (std::size_t i = 0; i < allModels.size(); ++i)
            pending[i] = std::async(std::launch::async, [&samples, model = allModels[i], part = parts[i]] {
            Result result = fit(samples, model, part);
            part.report(1.0);
            return result;
                });
        std::vector<Result> results;
        results.reserve(allModels.size());
        for (auto& future : pending)
            results.push_back(future.get());
        return results;
    }

    const char* name(Criterion criterion) noexcept {
        return criterion == Criterion::BIC ? "BIC" : "AICc";
    }

    double score(const Result& result, Criterion criterion) noexcept {
        return criterion == Criterion::BIC ? result.bic : result.aicc;
    }

    Comparison compare(const std::vector<Result>& results, Criterion criterion) {
        Comparison comparison;
        comparison.criterion = criterion;
        comparison.delta.assign(results.size(), notANumber);
        comparison.weight.assign(results.size(), notANumber);

        auto ranked = [&](std::size_t i) { return results[i].valid && std::isfinite(score(results[i], criterion)); };

        // Lowest score wins; on an exact tie, the simpler model (this is what happens with noise-free data, see fit()).
        for (std::size_t i = 0; i < results.size(); ++i) {
            if (!ranked(i))
                continue;
            if (!comparison.best) {
                comparison.best = i;
                continue;
            }
            const Result& current = results[*comparison.best];
            const double value = score(results[i], criterion), currentValue = score(current, criterion);
            if (value < currentValue || (value == currentValue && results[i].parameterCount < current.parameterCount))
                comparison.best = i;
        }
        if (!comparison.best)
            return comparison;

        // Weights: exp(-delta/2) normalized over the ranked models.
        const double bestScore = score(results[*comparison.best], criterion);
        double weightSum = 0.0;
        for (std::size_t i = 0; i < results.size(); ++i) {
            if (!ranked(i))
                continue;
            comparison.delta[i] = score(results[i], criterion) - bestScore;
            weightSum += std::exp(-0.5 * comparison.delta[i]);
            if (i != *comparison.best && comparison.delta[i] < 2.0)
                comparison.plausible.push_back(i);
        }
        for (std::size_t i = 0; i < results.size(); ++i)
            if (ranked(i))
                comparison.weight[i] = std::exp(-0.5 * comparison.delta[i]) / weightSum;
        return comparison;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Runs test
    // ---------------------------------------------------------------------------------------------------------------

    RunsTest runsTest(const std::vector<double>& residualsInXOrder) {
        RunsTest test;
        int previousSign = 0;
        for (double residual : residualsInXOrder) {
            const int sign = (residual > 0.0) - (residual < 0.0);
            if (sign == 0)
                continue;
            (sign > 0 ? test.positives : test.negatives) += 1;
            if (sign != previousSign)
                ++test.runs;
            previousSign = sign;
        }
        test.expected = notANumber;
        test.z = notANumber;
        if (test.positives > 0 && test.negatives > 0) {
            const double plus = static_cast<double>(test.positives);
            const double minus = static_cast<double>(test.negatives);
            const double total = plus + minus;
            test.expected = 1.0 + 2.0 * plus * minus / total;
            const double variance = 2.0 * plus * minus * (2.0 * plus * minus - total) / (total * total * (total - 1.0));
            if (variance > 0.0)
                test.z = (static_cast<double>(test.runs) - test.expected) / std::sqrt(variance);
        }
        return test;
    }

    bool RunsTest::looksRandom(double criticalZ) const {
        if (positives + negatives == 0)
            return true; // nothing left: the model reproduces every sample
        if (positives == 0 || negatives == 0)
            return false; // every residual on one side: the model is offset from the data
        if (!std::isfinite(z))
            return true; // too short to test (one residual of each sign)
        return z >= criticalZ;
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Iterative residual fitting
    // ---------------------------------------------------------------------------------------------------------------

    const char* describe(StopReason reason) noexcept {
        switch (reason) {
        case StopReason::ResidualsRandom:
            return "residuals look random (runs test passed)";
        case StopReason::RunsStalled:
            return "sign runs stopped improving";
        case StopReason::CriterionStoppedImproving:
            return "another stage would not lower the combined information criterion";
        case StopReason::StageLimit:
            return "stage limit reached";
        case StopReason::NoFit:
            return "no model could be ranked (too few samples)";
        }
        return "unknown";
    }

    namespace {

        // The sum of a list of components as one Result, scored against the original data. Scoring the sum rather than the
        // latest component keeps every stage's numbers directly comparable with each other and with a single-model fit.
        Result combineComponents(const Samples& data, const std::vector<Result>& components) {
            std::vector<std::function<double(double)>> parts;
            Result combined;
            combined.parameterCount = 0;
            for (const Result& component : components) {
                parts.push_back(component.function);
                combined.parameterCount += component.parameterCount;
            }
            combined.equation = summarizeComponents(components);
            if (!components.empty())
                combined.model = components.back().model;
            combined.function = [parts](double x) {
                double sum = 0.0;
                for (const auto& part : parts)
                    sum += part(x);
                return sum;
                };
            evaluateFit(data, combined);
            return combined;
        }

        // (x, y - sum of all components except 'skip') at every sample. With skip == components.size() nothing is skipped,
        // which gives the ordinary residuals of the combined model.
        std::vector<cv::Point2d> partialResiduals(const Samples& data, const std::vector<Result>& components,
            std::size_t skip) {
            std::vector<cv::Point2d> points(data.x.size());
            for (std::size_t i = 0; i < data.x.size(); ++i) {
                double value = data.y[i];
                for (std::size_t j = 0; j < components.size(); ++j)
                    if (j != skip)
                        value -= components[j].function(data.x[i]);
                points[i] = cv::Point2d(data.x[i], value);
            }
            return points;
        }

        // True when 'trial' scores lower than 'current' by more than a rounding-level margin, so that ties cannot count as
        // progress and keep backfitting looping.
        bool improves(const Result& trial, const Result& current, Criterion criterion) {
            const double reference = score(current, criterion);
            return score(trial, criterion) < reference - 1e-9 * (1.0 + std::abs(reference));
        }

        // Baseline consolidation: a move for sums with more than one baseline. Gauss+line carries its own line (a + b*x),
        // which duplicates whatever baseline the other components already provide. With two such peaks the baseline gets
        // split between the two lines in an arbitrary proportion, and ordinary backfitting cannot undo that: swapping either
        // peak alone for a plain Gaussian leaves its share of the slope unmodelled until the other component is refitted, so
        // that single swap always scores worse and is rejected. This makes the changes as one move:
        //   1) hand component j's line over: fit a plain Gaussian to what the other components leave over MINUS j's own line
        //      (with the line still in, the slope would bend the Gaussian's width and height out of shape);
        //   2) refit one other component k (all models, winner by 'criterion') to what is left after that, so it takes on
        //      the whole baseline, including the line j gave up;
        //   3) polish: refit j and k alternately to each other's residuals a few times, keeping their model types, so the
        //      two settle jointly;
        // and keep the result only if the combined score goes down. Each k is tried in turn; the first that helps is kept.
        // Typical outcome: two peaks on a flat baseline (or a histogram) end up with one shared baseline instead of two
        // lines, and two peaks on a slope with exactly one line. Returns true when the components changed.
        // 'progress' is only for aborting (see Progress::quiet).
        bool consolidateBaseline(const Samples& data, std::vector<Result>& components, Result& combined, std::size_t j,
            Criterion criterion, const Progress& progress) {
            if (components.size() < 2 || components[j].model != Model::GaussianLinear || components[j].parameters.size() < 5)
                return false;
            const double intercept = components[j].parameters[3], slope = components[j].parameters[4];
            std::vector<cv::Point2d> peakOnly = partialResiduals(data, components, j);
            for (cv::Point2d& point : peakOnly)
                point.y -= intercept + slope * point.x;
            const Result plainPeak = fit(peakOnly, Model::Gaussian, progress);
            if (!plainPeak.valid)
                return false;

            constexpr int polishPasses = 3;
            for (std::size_t k = 0; k < components.size(); ++k) {
                if (k == j)
                    continue;
                std::vector<Result> trial = components;
                trial[j] = plainPeak;
                const std::vector<Result> candidates = fitAll(partialResiduals(data, trial, k), progress);
                const Comparison comparison = compare(candidates, criterion);
                if (!comparison.best)
                    continue;
                trial[k] = candidates[*comparison.best];
                for (int pass = 0; pass < polishPasses; ++pass) {
                    const Result peak = fit(partialResiduals(data, trial, j), Model::Gaussian, progress);
                    if (!peak.valid)
                        break;
                    trial[j] = peak;
                    const Result partner = fit(partialResiduals(data, trial, k), trial[k].model, progress);
                    if (!partner.valid)
                        break;
                    trial[k] = partner;
                }
                Result trialCombined = combineComponents(data, trial);
                if (improves(trialCombined, combined, criterion)) {
                    components = std::move(trial);
                    combined = std::move(trialCombined);
                    return true;
                }
            }
            return false;
        }

        // Backfitting with model re-selection: each component in turn is refitted (all models, winner by 'criterion') to what
        // the other components leave over, and the refit replaces it only if the combined score goes down. Stops after
        // 'sweeps' passes or as soon as a full pass changes nothing. The combined score can only fall, so this never undoes the
        // stage it follows.
        //
        // Each examined component also gets the baseline consolidation move above when it is a Gauss+line.
        //
        // Refitting a component costs a full fitAll(), so components whose input has not changed are skipped. Component j's
        // input is the data minus every OTHER component; it only needs another look if one of those changed since j was last
        // examined. The newest component (last in the list) was just fitted to exactly that input, so it starts out examined.
        void backfit(const Samples& data, std::vector<Result>& components, Result& combined, std::size_t sweeps,
            Criterion criterion, const Progress& progress) {
            if (components.size() < 2)
                return;
            std::size_t clock = 1;                                     // advances on every accepted change
            std::vector<std::size_t> changedAt(components.size(), 0);  // when each component last changed
            std::vector<std::size_t> examinedAt(components.size(), 0); // when each component was last refitted/checked
            examinedAt.back() = clock;
            changedAt.back() = clock; // the newest component is what the older ones have not yet seen
            for (std::size_t sweep = 0; sweep < sweeps; ++sweep) {
                bool changed = false;
                for (std::size_t j = 0; j < components.size(); ++j) {
                    progress.report((sweep + static_cast<double>(j) / components.size()) / sweeps);
                    bool inputChanged = false;
                    for (std::size_t i = 0; i < components.size(); ++i)
                        inputChanged = inputChanged || (i != j && changedAt[i] >= examinedAt[j] && changedAt[i] > 0);
                    if (!inputChanged)
                        continue;
                    examinedAt[j] = ++clock;
                    const std::vector<Result> candidates = fitAll(partialResiduals(data, components, j), progress.quiet());
                    const Comparison comparison = compare(candidates, criterion);
                    if (!comparison.best)
                        continue;
                    std::vector<Result> trial = components;
                    trial[j] = candidates[*comparison.best];
                    Result trialCombined = combineComponents(data, trial);
                    if (improves(trialCombined, combined, criterion)) {
                        components = std::move(trial);
                        combined = std::move(trialCombined);
                        changedAt[j] = ++clock;
                        changed = true;
                    }
                    if (consolidateBaseline(data, components, combined, j, criterion, progress.quiet())) {
                        for (std::size_t i = 0; i < components.size(); ++i)
                            changedAt[i] = ++clock; // j and the component that took the baseline both changed
                        changed = true;
                    }
                }
                if (!changed)
                    break;
            }
        }

        // One greedy-plus-backfitting run whose first stage is forced to 'firstComponent' (already fitted to the data).
        // Later stages pick the winner (options.criterion) on the residuals as usual. Stage callbacks are left to the caller.
        Iteration runFrom(const Samples& data, const Result& firstComponent, const IterationOptions& options,
            const Progress& progress) {
            Iteration iteration;
            std::vector<Result> components;
            std::vector<cv::Point2d> input; // what the next stage fits: the residuals of the combined model so far
            iteration.stopReason = StopReason::StageLimit;

            for (std::size_t index = 1; index <= options.maximumStages; ++index) {
                const Progress stageProgress = progress.part((index - 1.0) / options.maximumStages,
                    static_cast<double>(index) / options.maximumStages);
                // 1) This stage's component: the given start for stage 1, otherwise chosen among the models fitted to the
                //    residuals, then 2) added and backfitted (every component re-adjusts to the others).
                Result component = firstComponent;
                std::vector<Result> trial;
                Result combined;
                if (index == 1) {
                    trial = { component };
                    combined = combineComponents(data, trial);
                }
                else {
                    const std::vector<Result> candidates = fitAll(input, stageProgress.part(0.0, 0.2));
                    const Comparison comparison = compare(candidates, options.criterion);
                    if (!comparison.best) {
                        iteration.stopReason = StopReason::NoFit;
                        break;
                    }
                    std::vector<std::size_t> choices{ *comparison.best };
                    if (options.lookahead) {
                        choices.clear();
                        for (std::size_t i = 0; i < candidates.size(); ++i)
                            if (std::isfinite(comparison.delta[i]))
                                choices.push_back(i);
                    }
                    for (std::size_t choice : choices) {
                        std::vector<Result> option = components;
                        option.push_back(candidates[choice]);
                        Result optionCombined = combineComponents(data, option);
                        backfit(data, option, optionCombined, options.backfitSweeps, options.criterion,
                            stageProgress.part(0.2, 1.0));
                        if (trial.empty() || score(optionCombined, options.criterion) < score(combined, options.criterion)) {
                            component = candidates[choice];
                            trial = std::move(option);
                            combined = std::move(optionCombined);
                        }
                    }
                }

                // 3) Overfitting guard: from stage 2 on, the extra parameters must pay for themselves in the combined score.
                //    The candidate is reported but not kept. (A NaN score - too few samples for this many parameters - also
                //    stops.)
                if (!iteration.stages.empty() &&
                    !(score(combined, options.criterion) < score(iteration.stages.back().combined, options.criterion))) {
                    iteration.stopReason = StopReason::CriterionStoppedImproving;
                    iteration.rejected = component;
                    break;
                }

                // 4) Accept the stage.
                const std::size_t previousRuns = iteration.stages.empty() ? 0 : iteration.stages.back().combined.runs.runs;
                components = trial;
                iteration.stages.push_back({ index, component, trial, combined });

                // 5) Stop checks, in order of how decisive they are.
                const RunsTest& runs = iteration.stages.back().combined.runs;
                if (runs.looksRandom(options.criticalZ)) {
                    iteration.stopReason = StopReason::ResidualsRandom;
                    break;
                }
                if (index > 1) {
                    // Runs can also go down; a negative gain is a stall too. With a single sign left, expected is NaN and the
                    // comparison is false, so iteration continues (the next component can still remove an offset).
                    const double gain = static_cast<double>(runs.runs) - static_cast<double>(previousRuns);
                    if (gain < options.minimumRunGain * runs.expected) {
                        iteration.stopReason = StopReason::RunsStalled;
                        break;
                    }
                }

                // 6) Next stage fits what this combined model leaves over.
                input = partialResiduals(data, components, components.size());
            }
            return iteration;
        }

    } // namespace

    std::string summarizeComponents(const std::vector<Result>& components) {
        std::string summary;
        for (std::size_t i = 0; i < components.size();) {
            // Length of the run of identical models starting at i.
            std::size_t run = 1;
            while (i + run < components.size() && components[i + run].model == components[i].model)
                ++run;
            if (!summary.empty())
                summary += " + ";
            if (run > 1)
                summary += std::to_string(run) + "x ";
            summary += name(components[i].model);
            i += run;
        }
        return summary;
    }

    Result combine(const std::vector<cv::Point2d>& samples, const std::vector<Result>& components) {
        return combineComponents(finiteSamples(samples), components);
    }

    std::vector<cv::Point2d> residualsOf(const std::vector<cv::Point2d>& samples, const std::vector<Result>& components) {
        return partialResiduals(finiteSamples(samples), components, components.size());
    }

    Iteration fitIteratively(const std::vector<cv::Point2d>& points, const IterationOptions& options) {
        const Samples data = finiteSamples(points);

        // Rank the models on the raw data by the criterion (as the F table does when it uses the same one).
        const std::vector<Result> firstStage = fitAll(points, options.progress.part(0.0, 0.05));
        const Comparison comparison = compare(firstStage, options.criterion);
        if (!comparison.best) {
            Iteration none;
            none.stopReason = StopReason::NoFit;
            none.criterion = options.criterion;
            return none;
        }
        std::vector<std::size_t> starts;
        for (std::size_t i = 0; i < firstStage.size(); ++i)
            if (std::isfinite(comparison.delta[i]))
                starts.push_back(i);
        std::stable_sort(starts.begin(), starts.end(),
            [&](std::size_t a, std::size_t b) { return comparison.delta[a] < comparison.delta[b]; });
        starts.resize(std::min(starts.size(), std::max<std::size_t>(options.startingModels, 1)));

        // Multi-start: one full run per starting model, run concurrently (they share nothing but read-only inputs); keep
        // the run whose final combined model scores lowest. A finite score always beats NaN, and on a tie the
        // better-ranked start (listed first) is kept, so the result does not depend on which thread finishes first.
        const std::vector<Progress> parts = options.progress.part(0.05, 1.0).split(starts.size());
        std::vector<std::future<Iteration>> runs;
        for (std::size_t i = 0; i < starts.size(); ++i)
            runs.push_back(std::async(std::launch::async, [&data, &options, first = firstStage[starts[i]], part = parts[i]] {
            Iteration run = runFrom(data, first, options, part);
            part.report(1.0); // it may have stopped well before the last stage
            return run;
                }));
        Iteration best;
        double bestScore = notANumber;
        for (std::size_t rank = 0; rank < runs.size(); ++rank) {
            Iteration run = runs[rank].get();
            if (run.stages.empty())
                continue;
            run.startRank = rank + 1;
            const double value = score(run.stages.back().combined, options.criterion);
            if (best.stages.empty() || (std::isfinite(value) && (!std::isfinite(bestScore) || value < bestScore))) {
                best = std::move(run);
                bestScore = value;
            }
        }
        if (best.stages.empty())
            best.stopReason = StopReason::NoFit;
        best.criterion = options.criterion;

        // Report the chosen run's stages in order (the callback is not fired for the runs that were discarded).
        if (options.onStage)
            for (const Stage& stage : best.stages)
                options.onStage(stage);
        return best;
    }
} // namespace regression
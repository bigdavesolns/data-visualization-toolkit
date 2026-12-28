#include "Classification.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>

#include <opencv2/imgproc.hpp>

#include "DifferentialImageTransform.h"

namespace classification {
    namespace {

        constexpr double notANumber = std::numeric_limits<double>::quiet_NaN();
        constexpr double negativeInfinity = -std::numeric_limits<double>::infinity();
        constexpr std::size_t maximumTrainingSamples = 20000;
        constexpr int randomSeed = 20261212; // fixed, so the same data always gives the same classes

        // ---------------------------------------------------------------------------------------------------------------------
        // Intensity helpers
        // ---------------------------------------------------------------------------------------------------------------------

        double totalCount(const Histogram& histogram) {
            return static_cast<double>(std::accumulate(histogram.begin(), histogram.end(), std::size_t{ 0 }));
        }

        // First / last bin of each class, and the separability (between-class over total variance of the intensities).
        void finish(IntensityClasses& result, const Histogram& histogram) {
            const int k = result.classCount;
            result.firstBin.assign(k, 256);
            result.lastBin.assign(k, -1);
            std::vector<double> mass(k, 0.0), sum(k, 0.0);
            double total = 0.0, totalSum = 0.0, totalSquares = 0.0;
            for (int bin = 0; bin < 256; ++bin) {
                const int c = result.binClass[bin];
                const double count = static_cast<double>(histogram[bin]);
                total += count;
                totalSum += count * bin;
                totalSquares += count * bin * static_cast<double>(bin);
                if (c < 0)
                    continue;
                result.firstBin[c] = std::min(result.firstBin[c], bin);
                result.lastBin[c] = std::max(result.lastBin[c], bin);
                mass[c] += count;
                sum[c] += count * bin;
            }
            result.contiguous = true;
            for (int bin = 1; bin < 256; ++bin)
                if (result.binClass[bin] < result.binClass[bin - 1])
                    result.contiguous = false;
            if (result.centers.empty()) // class means, unless the method has better centres (mixture means, peak centres)
                for (int c = 0; c < k; ++c)
                    result.centers.push_back(mass[c] > 0.0 ? sum[c] / mass[c] : 0.5 * (result.firstBin[c] + result.lastBin[c]));
            if (total <= 0.0)
                return;
            const double mean = totalSum / total;
            const double totalVariance = totalSquares / total - mean * mean;
            double between = 0.0;
            for (int c = 0; c < k; ++c)
                if (mass[c] > 0.0)
                    between += mass[c] / total * std::pow(sum[c] / mass[c] - mean, 2);
            result.separability = totalVariance > 0.0 ? between / totalVariance : notANumber;
        }

        IntensityClasses invalidIntensity(const char* method) {
            IntensityClasses result;
            result.binClass.fill(-1);
            result.method = method;
            return result;
        }

        // EM for a 1-D Gaussian mixture over histogram bins, from 'components' (updated in place). Returns the log-likelihood
        // of the pixels (each pixel's intensity treated as a draw from the mixture density).
        double fitHistogramEM(const Histogram& histogram, std::vector<MixtureComponent>& components) {
            constexpr double minimumSigma = 0.5; // half a bin: keeps the density finite on single-bin spikes
            const double total = totalCount(histogram);
            const std::size_t k = components.size();
            std::vector<double> responsibility(k);
            double previous = negativeInfinity, logLikelihood = negativeInfinity;
            for (int iteration = 0; iteration < 500; ++iteration) {
                std::vector<double> mass(k, 0.0), sum(k, 0.0), squares(k, 0.0);
                logLikelihood = 0.0;
                for (int bin = 0; bin < 256; ++bin) {
                    const double count = static_cast<double>(histogram[bin]);
                    if (count == 0.0)
                        continue;
                    double density = 0.0;
                    for (std::size_t j = 0; j < k; ++j)
                        density += responsibility[j] = components[j].density(bin);
                    if (!(density > 0.0)) { // far from every component: give it to the nearest
                        std::size_t nearest = 0;
                        for (std::size_t j = 1; j < k; ++j)
                            if (std::abs(bin - components[j].mean) < std::abs(bin - components[nearest].mean))
                                nearest = j;
                        std::fill(responsibility.begin(), responsibility.end(), 0.0);
                        responsibility[nearest] = density = 1.0;
                        logLikelihood += count * std::log(std::numeric_limits<double>::min());
                    }
                    else {
                        logLikelihood += count * std::log(density);
                    }
                    for (std::size_t j = 0; j < k; ++j) {
                        const double r = count * responsibility[j] / density;
                        mass[j] += r;
                        sum[j] += r * bin;
                        squares[j] += r * bin * static_cast<double>(bin);
                    }
                }
                for (std::size_t j = 0; j < k; ++j) {
                    if (mass[j] <= 0.0)
                        continue; // keep a component that lost every pixel where it was; it will not win any bin
                    components[j].weight = mass[j] / total;
                    components[j].mean = sum[j] / mass[j];
                    components[j].sigma = std::max(
                        minimumSigma, std::sqrt(std::max(0.0, squares[j] / mass[j] - std::pow(components[j].mean, 2))));
                }
                if (std::abs(logLikelihood - previous) <= 1e-9 * std::abs(logLikelihood))
                    break;
                previous = logLikelihood;
            }
            return logLikelihood;
        }

        // Mixture components started from the classes of a multi-level Otsu split.
        std::vector<MixtureComponent> componentsFromOtsu(const Histogram& histogram, const IntensityClasses& split) {
            const double total = totalCount(histogram);
            std::vector<MixtureComponent> components(split.classCount);
            for (int c = 0; c < split.classCount; ++c) {
                double mass = 0.0, sum = 0.0, squares = 0.0;
                for (int bin = split.firstBin[c]; bin <= split.lastBin[c]; ++bin) {
                    mass += static_cast<double>(histogram[bin]);
                    sum += static_cast<double>(histogram[bin]) * bin;
                    squares += static_cast<double>(histogram[bin]) * bin * static_cast<double>(bin);
                }
                const double mean = mass > 0.0 ? sum / mass : 0.5 * (split.firstBin[c] + split.lastBin[c]);
                components[c] = { mass / total, mean,
                                 std::max(1.0, std::sqrt(std::max(0.0, squares / std::max(mass, 1.0) - mean * mean))) };
            }
            return components;
        }

        // ---------------------------------------------------------------------------------------------------------------------
        // Clustering helpers
        // ---------------------------------------------------------------------------------------------------------------------

        bool isPosition(const std::vector<Feature>& features, std::size_t plane) {
            return plane < features.size() && (features[plane] == Feature::PositionX || features[plane] == Feature::PositionY);
        }

        // Training samples (subsampled on a regular grid when the region is large), and every plane standardized with the
        // training mean and standard deviation (position planes then scaled by 'positionWeight').
        struct Prepared {
            cv::Mat samples;                   // n x F, CV_32F, standardized
            std::vector<cv::Mat> standardized; // the planes, standardized, image sized
        };

        bool prepare(const std::vector<cv::Mat>& planes, const cv::Rect& training, double positionWeight,
            const std::vector<Feature>& features, Prepared& out) {
            if (planes.empty() || planes.front().empty())
                return false;
            const cv::Rect region = training & cv::Rect(0, 0, planes.front().cols, planes.front().rows);
            if (region.empty())
                return false;
            const int stride = std::max(
                1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(region.area()) / maximumTrainingSamples))));
            std::vector<cv::Point> points;
            for (int y = region.y; y < region.br().y; y += stride)
                for (int x = region.x; x < region.br().x; x += stride)
                    points.emplace_back(x, y);

            const int featureCount = static_cast<int>(planes.size());
            out.samples.create(static_cast<int>(points.size()), featureCount, CV_32F);
            out.standardized.resize(planes.size());
            for (int f = 0; f < featureCount; ++f) {
                double sum = 0.0, squares = 0.0;
                for (const cv::Point& p : points) {
                    const double v = planes[f].at<float>(p);
                    sum += v;
                    squares += v * v;
                }
                const double mean = sum / points.size();
                const double deviation = std::sqrt(std::max(0.0, squares / points.size() - mean * mean));
                const double scale =
                    (deviation > 1e-12 ? 1.0 / deviation : 1.0) * (isPosition(features, f) ? positionWeight : 1.0);
                planes[f].convertTo(out.standardized[f], CV_32F, scale, -mean * scale);
                for (int i = 0; i < static_cast<int>(points.size()); ++i)
                    out.samples.at<float>(i, f) = out.standardized[f].at<float>(points[i]);
            }
            return true;
        }

        // Renumbers classes by increasing mean of 'intensity' over the image; reorders the rows of 'centers' to match.
        void orderByIntensity(cv::Mat& labels, const cv::Mat& intensity, int classCount, cv::Mat& centers) {
            std::vector<double> sum(classCount, 0.0), count(classCount, 0.0);
            for (int y = 0; y < labels.rows; ++y) {
                const int* row = labels.ptr<int>(y);
                const float* value = intensity.ptr<float>(y);
                for (int x = 0; x < labels.cols; ++x)
                    if (row[x] >= 0) {
                        sum[row[x]] += value[x];
                        count[row[x]] += 1.0;
                    }
            }
            std::vector<int> order(classCount);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                const double ma = count[a] > 0 ? sum[a] / count[a] : std::numeric_limits<double>::max();
                const double mb = count[b] > 0 ? sum[b] / count[b] : std::numeric_limits<double>::max();
                return ma < mb;
                });
            std::vector<int> rank(classCount);
            for (int i = 0; i < classCount; ++i)
                rank[order[i]] = i;
            for (int y = 0; y < labels.rows; ++y) {
                int* row = labels.ptr<int>(y);
                for (int x = 0; x < labels.cols; ++x)
                    if (row[x] >= 0)
                        row[x] = rank[row[x]];
            }
            if (!centers.empty()) {
                cv::Mat sorted(centers.size(), centers.type());
                for (int i = 0; i < classCount; ++i)
                    centers.row(order[i]).copyTo(sorted.row(i));
                centers = sorted;
            }
        }

        std::vector<double> shares(const cv::Mat& labels, int classCount) {
            const std::vector<std::size_t> counts = classCounts(labels, classCount);
            std::vector<double> result(classCount, 0.0);
            const double total = static_cast<double>(labels.total());
            for (int c = 0; c < classCount; ++c)
                result[c] = total > 0 ? counts[c] / total : 0.0;
            return result;
        }

        // A Gaussian mixture with diagonal covariances, in standardized feature units.
        struct DiagonalMixture {
            std::vector<double> weight;   // k
            cv::Mat mean;                 // k x F, CV_64F
            cv::Mat variance;             // k x F, CV_64F
            std::vector<double> constant; // log(weight) - sum of log(2 pi variance) / 2, per component (see refresh)
            cv::Mat halfInverseVariance;  // k x F: 1 / (2 variance)

            void refresh() { // after weights or variances change
                const int k = mean.rows;
                constant.assign(k, 0.0);
                halfInverseVariance.create(k, mean.cols, CV_64F);
                for (int c = 0; c < k; ++c) {
                    constant[c] = std::log(std::max(weight[c], 1e-300));
                    for (int f = 0; f < mean.cols; ++f) {
                        const double v = variance.at<double>(c, f);
                        constant[c] -= 0.5 * std::log(2.0 * std::numbers::pi * v);
                        halfInverseVariance.at<double>(c, f) = 0.5 / v;
                    }
                }
            }
            // log(weight * density) of one sample for component c; 'x' has F values
            double logScore(int c, const float* x) const {
                double score = constant[c];
                const double* m = mean.ptr<double>(c);
                const double* h = halfInverseVariance.ptr<double>(c);
                for (int f = 0; f < mean.cols; ++f) {
                    const double d = x[f] - m[f];
                    score -= d * d * h[f];
                }
                return score;
            }
        };

        // Fits a diagonal-covariance Gaussian mixture to the samples by EM, started from k-means. Written out rather than
        // using cv::ml::EM, which is two orders of magnitude slower here (seconds per fit on 10000 samples). False when the
        // fit fails (too few samples for the components).
        bool fitMixture(const cv::Mat& samples, int classes, DiagonalMixture& model, double& logLikelihood,
            const Progress& progress) {
            constexpr double minimumVariance = 1e-3; // standardized units: no component may collapse onto one value
            const int n = samples.rows, featureCount = samples.cols;
            if (n < classes * 2 || classes < 1)
                return false;

            // Start: k-means clusters (or everything, for one component).
            cv::Mat start(n, 1, CV_32S, cv::Scalar(0));
            if (classes > 1) {
                cv::setRNGSeed(randomSeed);
                cv::Mat centers;
                cv::kmeans(samples, classes, start, cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 50, 1e-4),
                    2, cv::KMEANS_PP_CENTERS, centers);
            }
            constexpr double startShare = 0.15; // of the progress, for the k-means start
            progress.report(startShare);
            model.weight.assign(classes, 0.0);
            model.mean = cv::Mat::zeros(classes, featureCount, CV_64F);
            model.variance = cv::Mat::zeros(classes, featureCount, CV_64F);
            std::vector<double> responsibility(static_cast<std::size_t>(n) * classes, 0.0); // n x k, row-major
            for (int i = 0; i < n; ++i)
                responsibility[static_cast<std::size_t>(i) * classes + start.at<int>(i)] = 1.0;

            std::vector<double> scores(classes);
            double previous = negativeInfinity;
            double firstGain = 0.0;
            for (int iteration = 0; iteration < 300; ++iteration) {
                // M step: weights, means and variances from the responsibilities.
                for (int c = 0; c < classes; ++c) {
                    double mass = 0.0;
                    double* m = model.mean.ptr<double>(c);
                    double* v = model.variance.ptr<double>(c);
                    std::fill(m, m + featureCount, 0.0);
                    std::fill(v, v + featureCount, 0.0);
                    for (int i = 0; i < n; ++i) {
                        const double r = responsibility[static_cast<std::size_t>(i) * classes + c];
                        if (r == 0.0)
                            continue;
                        mass += r;
                        const float* x = samples.ptr<float>(i);
                        for (int f = 0; f < featureCount; ++f) {
                            m[f] += r * x[f];
                            v[f] += r * x[f] * x[f];
                        }
                    }
                    model.weight[c] = mass / n;
                    for (int f = 0; f < featureCount; ++f) {
                        m[f] = mass > 0.0 ? m[f] / mass : 0.0;
                        v[f] = std::max(minimumVariance, mass > 0.0 ? v[f] / mass - m[f] * m[f] : 1.0);
                    }
                }
                model.refresh();
                // E step, with the log-sum-exp trick for numerical safety.
                logLikelihood = 0.0;
                for (int i = 0; i < n; ++i) {
                    const float* x = samples.ptr<float>(i);
                    double largest = negativeInfinity;
                    for (int c = 0; c < classes; ++c)
                        largest = std::max(largest, scores[c] = model.logScore(c, x));
                    double sum = 0.0;
                    for (int c = 0; c < classes; ++c)
                        sum += scores[c] = std::exp(scores[c] - largest);
                    logLikelihood += largest + std::log(sum);
                    for (int c = 0; c < classes; ++c)
                        responsibility[static_cast<std::size_t>(i) * classes + c] = scores[c] / sum;
                }
                if (!std::isfinite(logLikelihood))
                    return false;
                const double gain = logLikelihood - previous, tolerance = 1e-6 * std::abs(logLikelihood);
                if (gain <= tolerance)
                    break;
                // The gain shrinks roughly geometrically toward the tolerance, so its logarithm says how far along the fit is;
                // the iteration limit covers fits that never get there.
                if (std::isfinite(gain) && tolerance > 0.0) {
                    firstGain = std::max(firstGain, gain);
                    const double converged =
                        firstGain > tolerance ? std::log(firstGain / gain) / std::log(firstGain / tolerance) : 0.0;
                    progress.report(startShare + (1.0 - startShare) * std::max(converged, iteration / 300.0));
                }
                previous = logLikelihood;
            }
            return true;
        }

        double mixtureBic(double logLikelihood, int classes, int features, std::size_t samples) {
            const double parameters = classes * 2.0 * features + (classes - 1.0); // means, variances, weights
            return -2.0 * logLikelihood + parameters * std::log(static_cast<double>(samples));
        }

    } // namespace

    // =====================================================================================================================
    // Intensity classes
    // =====================================================================================================================

    double MixtureComponent::density(double x) const {
        const double z = (x - mean) / sigma;
        return weight * std::exp(-0.5 * z * z) / (sigma * std::sqrt(2.0 * std::numbers::pi));
    }

    double Peak::at(double x) const {
        const double u = (x - center) / width;
        return shape == Shape::Gaussian ? amplitude * std::exp(-0.5 * u * u) : amplitude / (1.0 + u * u);
    }

    Histogram histogramOf(const cv::Mat& image) {
        Histogram histogram{};
        if (image.empty() || image.type() != CV_8UC1)
            return histogram;
        for (int y = 0; y < image.rows; ++y) {
            const uchar* row = image.ptr<uchar>(y);
            for (int x = 0; x < image.cols; ++x)
                ++histogram[row[x]];
        }
        return histogram;
    }

    // Exact multi-level Otsu by dynamic programming. With cumulative mass P and first moment S, a class [a, b] contributes
    // (S(b) - S(a-1))^2 / (P(b) - P(a-1)) to the between-class variance (up to a constant), and the best split into j
    // classes ending at b is the best split into j-1 classes ending before some a, plus class [a, b]. O(classes * 256^2).
    IntensityClasses otsu(const Histogram& histogram, int classes) {
        IntensityClasses result = invalidIntensity("Otsu");
        const double total = totalCount(histogram);
        const int occupied =
            static_cast<int>(std::count_if(histogram.begin(), histogram.end(), [](auto c) { return c > 0; }));
        if (classes < 2 || classes > maximumClasses || total <= 0.0 || occupied < classes)
            return result;

        std::array<double, 257> mass{}, moment{}; // prefix sums, index b + 1 covers bins 0..b
        for (int bin = 0; bin < 256; ++bin) {
            mass[bin + 1] = mass[bin] + histogram[bin] / total;
            moment[bin + 1] = moment[bin] + bin * (histogram[bin] / total);
        }
        auto classScore = [&](int a, int b) { // bins a..b inclusive; empty classes are not allowed
            const double p = mass[b + 1] - mass[a];
            if (p <= 1e-15)
                return negativeInfinity;
            const double s = moment[b + 1] - moment[a];
            return s * s / p;
            };

        // best[j][b]: best score splitting bins 0..b into j + 1 classes; start[j][b]: first bin of the last class.
        std::vector<std::array<double, 256>> best(classes);
        std::vector<std::array<int, 256>> start(classes);
        for (int b = 0; b < 256; ++b) {
            best[0][b] = classScore(0, b);
            start[0][b] = 0;
        }
        for (int j = 1; j < classes; ++j)
            for (int b = 0; b < 256; ++b) {
                best[j][b] = negativeInfinity;
                start[j][b] = -1;
                for (int a = j; a <= b; ++a) {
                    if (best[j - 1][a - 1] == negativeInfinity)
                        continue;
                    const double score = best[j - 1][a - 1] + classScore(a, b);
                    if (score > best[j][b]) {
                        best[j][b] = score;
                        start[j][b] = a;
                    }
                }
            }
        if (best[classes - 1][255] == negativeInfinity)
            return result;

        std::vector<int> firsts(classes);
        for (int j = classes - 1, b = 255; j >= 0; --j) {
            firsts[j] = start[j][b];
            b = firsts[j] - 1;
        }
        for (int j = 0; j < classes; ++j) {
            const int last = j + 1 < classes ? firsts[j + 1] - 1 : 255;
            for (int bin = firsts[j]; bin <= last; ++bin)
                result.binClass[bin] = j;
        }
        result.valid = true;
        result.classCount = classes;
        finish(result, histogram);
        return result;
    }

    IntensityClasses histogramMixture(const Histogram& histogram, int classes) {
        IntensityClasses result = invalidIntensity("Histogram mixture");
        const IntensityClasses start = otsu(histogram, classes);
        if (!start.valid)
            return result;
        std::vector<MixtureComponent> components = componentsFromOtsu(histogram, start);
        const double logLikelihood = fitHistogramEM(histogram, components);
        std::sort(components.begin(), components.end(), [](const auto& a, const auto& b) { return a.mean < b.mean; });

        for (int bin = 0; bin < 256; ++bin) {
            int winner = 0;
            for (int j = 1; j < classes; ++j)
                if (components[j].density(bin) > components[winner].density(bin))
                    winner = j;
            result.binClass[bin] = winner;
        }
        result.valid = std::isfinite(logLikelihood);
        result.classCount = classes;
        result.components = components;
        for (const auto& component : components)
            result.centers.push_back(component.mean);
        result.logLikelihood = logLikelihood;
        result.bic = -2.0 * logLikelihood + (3.0 * classes - 1.0) * std::log(totalCount(histogram));
        finish(result, histogram);
        return result;
    }

    std::vector<ScanRow> scanHistogramMixture(const Histogram& histogram, const Progress& progress) {
        std::vector<ScanRow> rows;
        const double total = totalCount(histogram);
        for (int k = 1; k <= maximumClasses; ++k) {
            ScanRow row{ k, notANumber, notANumber };
            if (k == 1) { // a single Gaussian: the sample mean and deviation
                double sum = 0.0, squares = 0.0;
                for (int bin = 0; bin < 256; ++bin) {
                    sum += histogram[bin] * static_cast<double>(bin);
                    squares += histogram[bin] * static_cast<double>(bin) * bin;
                }
                if (total > 0) {
                    const double mean = sum / total;
                    std::vector<MixtureComponent> one{
                        { 1.0, mean, std::max(0.5, std::sqrt(std::max(0.0, squares / total - mean * mean))) } };
                    row.logLikelihood = fitHistogramEM(histogram, one);
                    row.bic = -2.0 * row.logLikelihood + 2.0 * std::log(total);
                }
            }
            else {
                const IntensityClasses fit = histogramMixture(histogram, k);
                if (fit.valid) {
                    row.logLikelihood = fit.logLikelihood;
                    row.bic = fit.bic;
                }
            }
            rows.push_back(row);
            progress.report(std::pow(static_cast<double>(k) / maximumClasses, 2.0)); // the cost of a fit grows with k
        }
        return rows;
    }

    IntensityClasses fromPeaks(const std::vector<Peak>& input, const Histogram& histogram) {
        IntensityClasses result = invalidIntensity("Peaks");
        std::vector<Peak> peaks;
        for (const Peak& peak : input)
            if (peak.amplitude > 0.0 && peak.width > 0.0 && std::isfinite(peak.center))
                peaks.push_back(peak);
        if (peaks.empty() || static_cast<int>(peaks.size()) > maximumClasses)
            return result;
        std::sort(peaks.begin(), peaks.end(), [](const Peak& a, const Peak& b) { return a.center < b.center; });
        for (int bin = 0; bin < 256; ++bin) {
            int winner = 0;
            for (int j = 1; j < static_cast<int>(peaks.size()); ++j)
                if (peaks[j].at(bin) > peaks[winner].at(bin))
                    winner = j;
            result.binClass[bin] = winner;
        }
        result.valid = true;
        result.classCount = static_cast<int>(peaks.size());
        for (const Peak& peak : peaks)
            result.centers.push_back(peak.center);
        finish(result, histogram);
        return result;
    }

    cv::Mat applyBinClasses(const cv::Mat& image, const BinClasses& binClass) {
        cv::Mat labels(image.size(), CV_32SC1, cv::Scalar(-1));
        if (image.type() != CV_8UC1)
            return labels;
        for (int y = 0; y < image.rows; ++y) {
            const uchar* source = image.ptr<uchar>(y);
            int* target = labels.ptr<int>(y);
            for (int x = 0; x < image.cols; ++x)
                target[x] = binClass[source[x]];
        }
        return labels;
    }

    // =====================================================================================================================
    // Features
    // =====================================================================================================================

    const char* name(Feature feature) noexcept {
        switch (feature) {
        case Feature::Intensity:
            return "intensity";
        case Feature::LocalMean:
            return "local mean";
        case Feature::LocalStdDev:
            return "local std dev";
        case Feature::GradientMagnitude:
            return "gradient";
        case Feature::EdgeDensity:
            return "DIT edge density";
        case Feature::PositionX:
            return "x";
        case Feature::PositionY:
            return "y";
        }
        return "unknown";
    }

    std::vector<cv::Mat> computeFeatures(const cv::Mat& raw, const cv::Mat& display, const std::vector<Feature>& features,
        const FeatureOptions& options, const Progress& progress) {
        std::vector<cv::Mat> planes;
        if (raw.empty())
            return planes;
        cv::Mat gray;
        if (raw.channels() == 3 || raw.channels() == 4) {
            cv::Mat converted;
            raw.convertTo(converted, CV_32F);
            cv::cvtColor(converted, gray, raw.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
        }
        else if (raw.channels() == 1) {
            raw.convertTo(gray, CV_32F);
        }
        else {
            cv::Mat first;
            cv::extractChannel(raw, first, 0);
            first.convertTo(gray, CV_32F);
        }
        const int window = std::max(3, options.window | 1);
        const cv::Size box(window, window);

        cv::Mat localMean; // shared by local mean and local deviation
        auto mean = [&]() -> const cv::Mat& {
            if (localMean.empty())
                cv::blur(gray, localMean, box, cv::Point(-1, -1), cv::BORDER_REFLECT);
            return localMean;
            };
        for (Feature feature : features) {
            cv::Mat plane;
            switch (feature) {
            case Feature::Intensity:
                plane = gray.clone();
                break;
            case Feature::LocalMean:
                plane = mean().clone();
                break;
            case Feature::LocalStdDev: {
                cv::Mat squares;
                cv::blur(gray.mul(gray), squares, box, cv::Point(-1, -1), cv::BORDER_REFLECT);
                cv::Mat variance = squares - mean().mul(mean());
                cv::max(variance, 0.0, variance);
                cv::sqrt(variance, plane);
                break;
            }
            case Feature::GradientMagnitude: {
                cv::Mat smooth, dx, dy;
                cv::GaussianBlur(gray, smooth, cv::Size(3, 3), 0);
                cv::Sobel(smooth, dx, CV_32F, 1, 0, 3, 1, 0, cv::BORDER_REFLECT);
                cv::Sobel(smooth, dy, CV_32F, 0, 1, 3, 1, 0, cv::BORDER_REFLECT);
                cv::magnitude(dx, dy, plane);
                break;
            }
            case Feature::EdgeDensity: {
                cv::Mat source = display;
                if (source.empty() || source.type() != CV_8UC1 || source.size() != gray.size())
                    cv::normalize(gray, source, 0, 255, cv::NORM_MINMAX, CV_8UC1);
                cv::Mat edges =
                    DifferentialImageTransform(source, options.ditBlur, options.ditOffset,
                        static_cast<unsigned char>(std::clamp(options.ditThreshold, 0, 255)), false);
                cv::Mat fraction;
                edges.convertTo(fraction, CV_32F, 1.0 / 255.0);
                cv::blur(fraction, plane, box, cv::Point(-1, -1), cv::BORDER_REFLECT);
                break;
            }
            case Feature::PositionX:
            case Feature::PositionY:
                plane.create(gray.size(), CV_32F);
                for (int y = 0; y < plane.rows; ++y) {
                    float* row = plane.ptr<float>(y);
                    for (int x = 0; x < plane.cols; ++x)
                        row[x] = static_cast<float>(feature == Feature::PositionX ? x : y);
                }
                break;
            }
            planes.push_back(plane);
            progress.report(static_cast<double>(planes.size()) / features.size());
        }
        return planes;
    }

    // =====================================================================================================================
    // Clustering
    // =====================================================================================================================

    Clustering kMeans(const std::vector<cv::Mat>& planes, const cv::Rect& training, int classes, std::size_t intensityPlane,
        double positionWeight, const std::vector<Feature>& features, const Progress& progress) {
        Clustering result;
        result.method = "k-means";
        Prepared prepared;
        if (classes < 1 || classes > maximumClasses || !prepare(planes, training, positionWeight, features, prepared) ||
            prepared.samples.rows < classes)
            return result;

        progress.report(0.1);

        // Best of three attempts, run one at a time so each can be reported. The generator carries on from one to the
        // next, so the result is the one a single call with three attempts gives.
        constexpr int attempts = 3;
        cv::setRNGSeed(randomSeed);
        cv::Mat centers;
        double compactness = std::numeric_limits<double>::max();
        for (int attempt = 0; attempt < attempts; ++attempt) {
            cv::Mat attemptLabels, attemptCenters;
            const double value =
                cv::kmeans(prepared.samples, classes, attemptLabels,
                    cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 100, 1e-4), 1,
                    cv::KMEANS_PP_CENTERS, attemptCenters);
            if (value < compactness) {
                compactness = value;
                centers = attemptCenters;
            }
            progress.report(0.1 + 0.5 * (attempt + 1) / attempts);
        }
        const double totalSquares = cv::norm(prepared.samples, cv::NORM_L2SQR);

        // Every pixel to its nearest centre.
        const int featureCount = static_cast<int>(planes.size());
        const cv::Size size = planes.front().size();
        result.labels.create(size, CV_32SC1);
        std::vector<const float*> rows(featureCount);
        for (int y = 0; y < size.height; ++y) {
            for (int f = 0; f < featureCount; ++f)
                rows[f] = prepared.standardized[f].ptr<float>(y);
            int* labelRow = result.labels.ptr<int>(y);
            for (int x = 0; x < size.width; ++x) {
                int bestClass = 0;
                double bestDistance = std::numeric_limits<double>::max();
                for (int c = 0; c < classes; ++c) {
                    const float* center = centers.ptr<float>(c);
                    double distance = 0.0;
                    for (int f = 0; f < featureCount; ++f)
                        distance += (rows[f][x] - center[f]) * (rows[f][x] - center[f]);
                    if (distance < bestDistance) {
                        bestDistance = distance;
                        bestClass = c;
                    }
                }
                labelRow[x] = bestClass;
            }
            progress.report(0.6 + 0.4 * (y + 1) / size.height);
        }
        orderByIntensity(result.labels, planes[std::min(intensityPlane, planes.size() - 1)], classes, centers);
        result.valid = true;
        result.classCount = classes;
        result.centers = centers;
        result.share = shares(result.labels, classes);
        result.trainingSamples = static_cast<std::size_t>(prepared.samples.rows);
        result.withinSumOfSquares = compactness;
        result.explainedVariance = totalSquares > 0.0 ? 1.0 - compactness / totalSquares : notANumber;
        return result;
    }

    Clustering gaussianMixture(const std::vector<cv::Mat>& planes, const cv::Rect& training, int classes,
        std::size_t intensityPlane, double positionWeight, const std::vector<Feature>& features,
        const Progress& progress) {
        Clustering result;
        result.method = "Gaussian mixture";
        Prepared prepared;
        if (classes < 1 || classes > maximumClasses || !prepare(planes, training, positionWeight, features, prepared))
            return result;
        progress.report(0.05);
        double logLikelihood = 0.0;
        DiagonalMixture model;
        if (!fitMixture(prepared.samples, classes, model, logLikelihood, progress.part(0.05, 0.6)))
            return result;

        // Every pixel to the component with the highest weighted density.
        const int featureCount = static_cast<int>(planes.size());
        const cv::Size size = planes.front().size();
        result.labels.create(size, CV_32SC1);
        std::vector<const float*> rows(featureCount);
        std::vector<float> pixel(featureCount);
        for (int y = 0; y < size.height; ++y) {
            for (int f = 0; f < featureCount; ++f)
                rows[f] = prepared.standardized[f].ptr<float>(y);
            int* labelRow = result.labels.ptr<int>(y);
            for (int x = 0; x < size.width; ++x) {
                for (int f = 0; f < featureCount; ++f)
                    pixel[f] = rows[f][x];
                int bestClass = 0;
                double bestScore = negativeInfinity;
                for (int c = 0; c < classes; ++c) {
                    const double score = model.logScore(c, pixel.data());
                    if (score > bestScore) {
                        bestScore = score;
                        bestClass = c;
                    }
                }
                labelRow[x] = bestClass;
            }
            progress.report(0.6 + 0.4 * (y + 1) / size.height);
        }
        cv::Mat centers;
        model.mean.convertTo(centers, CV_32F);
        orderByIntensity(result.labels, planes[std::min(intensityPlane, planes.size() - 1)], classes, centers);
        result.valid = true;
        result.classCount = classes;
        result.centers = centers;
        result.share = shares(result.labels, classes);
        result.trainingSamples = static_cast<std::size_t>(prepared.samples.rows);
        result.logLikelihood = logLikelihood;
        result.bic = mixtureBic(logLikelihood, classes, featureCount, result.trainingSamples);
        return result;
    }

    std::vector<ScanRow> scanGaussianMixture(const std::vector<cv::Mat>& planes, const cv::Rect& training,
        double positionWeight, const std::vector<Feature>& features,
        const Progress& progress) {
        // Share of the scan spent before the fit with 'classes' classes: later fits have more to compute per iteration
        // and need more iterations.
        const auto before = [](int classes) { return std::pow((classes - 1.0) / maximumClasses, 3.0); };
        std::vector<ScanRow> rows;
        Prepared prepared;
        const bool ready = prepare(planes, training, positionWeight, features, prepared);
        for (int k = 1; k <= maximumClasses; ++k) {
            ScanRow row{ k, notANumber, notANumber };
            double logLikelihood = 0.0;
            DiagonalMixture model;
            if (ready &&
                fitMixture(prepared.samples, k, model, logLikelihood, progress.part(before(k), before(k + 1)))) {
                row.logLikelihood = logLikelihood;
                row.bic = mixtureBic(logLikelihood, k, static_cast<int>(planes.size()),
                    static_cast<std::size_t>(prepared.samples.rows));
            }
            rows.push_back(row);
        }
        return rows;
    }

    int bestByBic(const std::vector<ScanRow>& rows) {
        int best = 0;
        double lowest = std::numeric_limits<double>::infinity();
        for (const ScanRow& row : rows)
            if (std::isfinite(row.bic) && row.bic < lowest) {
                lowest = row.bic;
                best = row.classes;
            }
        return best;
    }

    // =====================================================================================================================
    // Statistics
    // =====================================================================================================================

    std::vector<std::size_t> classCounts(const cv::Mat& labels, int classCount) {
        std::vector<std::size_t> counts(std::max(0, classCount), 0);
        for (int y = 0; y < labels.rows; ++y) {
            const int* row = labels.ptr<int>(y);
            for (int x = 0; x < labels.cols; ++x)
                if (row[x] >= 0 && row[x] < classCount)
                    ++counts[row[x]];
        }
        return counts;
    }

    std::vector<ClassStatistics> statistics(const cv::Mat& labels, const cv::Mat& raw, int classCount, cv::Rect region) {
        const int channels = raw.empty() ? 1 : raw.channels();
        std::vector<ClassStatistics> result(std::max(0, classCount));
        for (ClassStatistics& s : result) {
            s.channels.resize(channels);
            s.minimum.assign(channels, std::numeric_limits<double>::infinity());
            s.maximum.assign(channels, -std::numeric_limits<double>::infinity());
        }
        if (labels.empty() || raw.empty() || labels.size() != raw.size())
            return result;
        if (region.empty())
            region = cv::Rect(0, 0, labels.cols, labels.rows);
        region &= cv::Rect(0, 0, labels.cols, labels.rows);
        cv::Mat values;
        raw(region).convertTo(values, CV_MAKETYPE(CV_64F, channels));
        for (int y = 0; y < region.height; ++y) {
            const int* labelRow = labels.ptr<int>(region.y + y);
            const double* valueRow = values.ptr<double>(y);
            for (int x = 0; x < region.width; ++x) {
                const int c = labelRow[region.x + x];
                if (c < 0 || c >= classCount)
                    continue;
                for (int ch = 0; ch < channels; ++ch) {
                    const double v = valueRow[x * channels + ch];
                    result[c].channels[ch].addSample(v);
                    result[c].minimum[ch] = std::min(result[c].minimum[ch], v);
                    result[c].maximum[ch] = std::max(result[c].maximum[ch], v);
                }
            }
        }
        return result;
    }

} // namespace classification
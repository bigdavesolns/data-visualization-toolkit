#pragma once

// Classification.h : assigning every pixel of an image to one of a few classes. No window code: the views show what
// this module computes (ImageView's class map, HistoView's class bands), and ClassificationSession connects the two.
//
// Two families of methods:
//
// 1. Intensity classes, from the 256-bin histogram of an 8-bit display image. Each method returns a BinClasses table
//    (display intensity -> class), which applyBinClasses() turns into a label image.
//      otsu()              multi-level Otsu: the thresholds that maximize the between-class variance, found exactly by
//                          dynamic programming (any class count 2..maximumClasses, not only 2).
//      histogramMixture()  a Gaussian mixture fitted to the histogram by EM, started from the Otsu classes; each bin
//                          goes to the component most likely to have produced it. Unlike Otsu, classes may differ in
//                          width and share, and the fit has a likelihood, so BIC can choose the class count
//                          (scanHistogramMixture()).
//      fromPeaks()         one class per peak of a fitted curve (e.g. the Gaussian / Lorentzian stages of a regression
//                          fit of the histogram); each bin goes to the peak that is highest there.
//
// 2. Clustering on per-pixel features (intensity alone often cannot tell two regions apart; texture or edges can).
//      computeFeatures()   one plane per Feature: intensity, local mean, local standard deviation, gradient
//                          magnitude, DIT edge density, x and y position.
//      kMeans()            k-means (k-means++ starts, best of several attempts) on the standardized features.
//      gaussianMixture()   a Gaussian mixture (diagonal covariances) fitted by EM (started from k-means); has a
//                          likelihood, so BIC can choose the class count (scanGaussianMixture()).
//    Both are trained on the pixels of a region (the viewport, say; large regions are subsampled) and then applied to
//    every pixel of the image, so a model fitted where you look labels the whole image consistently.
//
// Every method numbers its classes by increasing mean intensity, so class 0 is always the darkest and colours stay
// meaningful from run to run. Label images are CV_32SC1 with -1 for unclassified pixels.
//
// statistics() summarizes the raw data of each class with Welford accumulators (count, mean, standard deviation)
// plus minimum and maximum.
//
// The functions that can take long on large images or many classes report how far along they are to an optional
// Progress (see Progress.h).

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "Progress.h"
#include "Welford.h"

namespace classification {

    using Histogram = std::array<std::size_t, 256>;
    using BinClasses = std::array<int, 256>; // class of each 8-bit intensity, -1 = none

    constexpr int maximumClasses = 32;

    // ---------------------------------------------------------------------------------------------------------------------
    // Intensity classes
    // ---------------------------------------------------------------------------------------------------------------------

    // One component of a 1-D mixture over display intensity (0..255).
    struct MixtureComponent {
        double weight{};
        double mean{};
        double sigma{};
        double density(double x) const; // weight * normal pdf at x
    };

    struct IntensityClasses {
        bool valid{ false };
        int classCount{ 0 };
        BinClasses binClass{};                    // filled with -1 when invalid
        std::vector<int> firstBin;                // lowest bin of each class (only meaningful when classes are contiguous)
        std::vector<int> lastBin;                 // highest bin of each class
        std::vector<double> centers;              // per class: mean intensity (Otsu), component mean (mixture), peak centre
        bool contiguous{ true };                    // every class is one unbroken run of bins (always so for Otsu)
        std::vector<MixtureComponent> components; // histogramMixture() only, one per class, same order
        double separability{};                    // between-class / total variance of the intensities (0..1)
        double logLikelihood{};                   // histogramMixture() only
        double bic{};                             // histogramMixture() only
        std::string method;                       // "Otsu", "Histogram mixture", "Peaks"
    };

    // Multi-level Otsu with 'classes' classes (2..maximumClasses). Invalid when the histogram has fewer occupied bins than
    // classes.
    IntensityClasses otsu(const Histogram& histogram, int classes);

    // Gaussian mixture with 'classes' components fitted to the histogram by EM (started from otsu()).
    IntensityClasses histogramMixture(const Histogram& histogram, int classes);

    // A peak of a fitted curve over display intensity.
    struct Peak {
        enum class Shape {
            Gaussian,   // amplitude * exp(-(x - center)^2 / (2 width^2))
            Lorentzian, // amplitude / (1 + ((x - center) / width)^2)
        };
        Shape shape{ Shape::Gaussian };
        double amplitude{};
        double center{};
        double width{};
        double at(double x) const;
    };

    // One class per peak (peaks with amplitude <= 0 are ignored), ordered by centre.
    IntensityClasses fromPeaks(const std::vector<Peak>& peaks, const Histogram& histogram);

    // Labels for an 8-bit, one-channel image.
    cv::Mat applyBinClasses(const cv::Mat& image, const BinClasses& binClass);

    // ---------------------------------------------------------------------------------------------------------------------
    // Features and clustering
    // ---------------------------------------------------------------------------------------------------------------------

    enum class Feature {
        Intensity,         // the raw value
        LocalMean,         // mean over the window
        LocalStdDev,       // standard deviation over the window: texture / roughness
        GradientMagnitude, // Sobel gradient of the lightly smoothed image: edges
        EdgeDensity,       // fraction of DIT edge pixels in the window: how busy the neighbourhood is
        PositionX,         // column: makes clusters spatially compact
        PositionY,         // row
    };
    const char* name(Feature feature) noexcept;

    struct FeatureOptions {
        int window{ 7 };              // odd neighbourhood size for the local features
        int ditBlur{ 3 };             // DifferentialImageTransform g
        int ditOffset{ 1 };           // DifferentialImageTransform k
        int ditThreshold{ 12 };       // DifferentialImageTransform t (on the 8-bit display image)
        double positionWeight{ 1.0 }; // scale of the position features after standardization
    };

    // One CV_32FC1 plane per feature, the size of 'raw'. 'raw' is the data (any depth, one channel); 'display' its 8-bit
    // version, used for the DIT. Planes are not yet standardized (clustering does that on its training pixels).
    std::vector<cv::Mat> computeFeatures(const cv::Mat& raw, const cv::Mat& display, const std::vector<Feature>& features,
        const FeatureOptions& options = {}, const Progress& progress = {});

    struct Clustering {
        bool valid{ false };
        int classCount{ 0 };
        cv::Mat labels;            // CV_32SC1, the whole image
        cv::Mat centers;           // classCount x features, in standardized feature units
        std::vector<double> share; // fraction of the image in each class
        std::size_t trainingSamples{};
        double withinSumOfSquares{}; // kMeans(): sum of squared distances to the centres (training samples)
        double explainedVariance{};  // 1 - within / total sum of squares on the training samples (0..1)
        double logLikelihood{};      // gaussianMixture(): total on the training samples
        double bic{};                // gaussianMixture()
        std::string method;          // "k-means", "Gaussian mixture"
    };

    // 'planes' from computeFeatures(); 'training' is the region the model is fitted on; 'intensityPlane' is the index of
    // the plane used to order the classes (normally the Intensity feature, 0 when absent).
    Clustering kMeans(const std::vector<cv::Mat>& planes, const cv::Rect& training, int classes,
        std::size_t intensityPlane = 0, double positionWeight = 1.0,
        const std::vector<Feature>& features = {}, const Progress& progress = {});
    Clustering gaussianMixture(const std::vector<cv::Mat>& planes, const cv::Rect& training, int classes,
        std::size_t intensityPlane = 0, double positionWeight = 1.0,
        const std::vector<Feature>& features = {}, const Progress& progress = {});

    // BIC for 1..maximumClasses components (NaN where the fit failed); lower is better.
    struct ScanRow {
        int classes{};
        double logLikelihood{};
        double bic{};
    };
    std::vector<ScanRow> scanHistogramMixture(const Histogram& histogram, const Progress& progress = {});
    std::vector<ScanRow> scanGaussianMixture(const std::vector<cv::Mat>& planes, const cv::Rect& training,
        double positionWeight = 1.0, const std::vector<Feature>& features = {},
        const Progress& progress = {});
    int bestByBic(const std::vector<ScanRow>& rows); // classes of the lowest finite BIC, 0 when none

    // ---------------------------------------------------------------------------------------------------------------------
    // Statistics
    // ---------------------------------------------------------------------------------------------------------------------

    struct ClassStatistics {
        std::vector<WelfordScalar> channels; // one per channel of the raw data
        std::vector<double> minimum, maximum;
        std::size_t count() const {
            return channels.empty() ? 0 : channels.front().count();
        }
    };

    // Statistics of 'raw' for each class of 'labels' (same size) inside 'region' (empty: the whole image).
    std::vector<ClassStatistics> statistics(const cv::Mat& labels, const cv::Mat& raw, int classCount,
        cv::Rect region = {});

    // Per-class pixel counts of a label image.
    std::vector<std::size_t> classCounts(const cv::Mat& labels, int classCount);

    // Histogram of an 8-bit, one-channel image.
    Histogram histogramOf(const cv::Mat& image);

} // namespace classification
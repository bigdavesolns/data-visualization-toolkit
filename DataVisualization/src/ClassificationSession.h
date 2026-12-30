#pragma once

#include <cstdint>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "Classification.h"
#include "HistoView.h"
#include "ImageView.h"

// The classification session the keyboard drives: runs the methods of Classification.h on what an ImageView shows,
// puts the result on that view as a class map (with legend and caption), shows intensity classes as bands in a
// HistoView, and prints per-class statistics of the raw data. Not a window itself; the program passes it the keys
// the views did not take (handleKey) and calls poll() once per loop.
//
// Intensity methods (classes from the histogram of the image view's viewport, applied to the whole image):
//   T  multi-level Otsu          Y  Gaussian mixture on the histogram       P  one class per fitted peak (from the
//                                                                              regression plot of the histogram)
// Otsu and the histogram mixture follow the zoom: every new viewport re-runs them on its histogram.
//
// Clustering on per-pixel features (trained on the viewport, or on the right-drag selection inside it, then applied
// to the whole image; press the key again after zooming to retrain):
//   K  k-means                   E  Gaussian mixture (EM)
//   J  next feature set          W  next window size for the local features
//
// Both: + / - class count (2..classification::maximumClasses) and re-run;  L  choose the class count by BIC (mixtures;
// k-means uses the mixture's choice);  X  print per-class statistics;  Q  clear the class map.
//
// Every run and the BIC scan go through the image view's runWithProgress(), so a slow one shows a progress indicator
// over the image, and Escape aborts it. The class map then stays as it was; a setting changed by the key (class count,
// feature set, window size) stays changed, for the next run.
//
// Output. The image view's status window shows each run's one-line summary, the acknowledgement of a setting (+ / -,
// J, W), why a key could not act, and the re-runs that follow the zoom (see ViewBase::showStatus). The journal gets
// what a key exists to print, L's BIC table and X's statistics, and opens for it. It also gets the details of every run
// a key started (thresholds, components, cluster centres, the statistics table), without opening for them. When verbose
// (-v, see helpers.h), 'console' gets a copy of the status text, and progress notes.
class ClassificationSession {
public:
    enum class Method {
        None,
        Otsu,
        HistogramMixture,
        Peaks,
        KMeans,
        GaussianMixture,
    };
    // Peaks of a curve fitted to the histogram, over display intensity 0..255; empty when there is no such fit.
    using PeakSource = std::function<std::vector<classification::Peak>()>;

    explicit ClassificationSession(ImageView& image, std::ostream& console = std::cout);

    void setHistogramView(HistoView* view); // optional: shows the class bands
    void setPeakSource(PeakSource source);  // needed for P

    bool handleKey(int key); // true when 'key' is one of the session's keys
    void printKeyHelp(std::ostream& out) const;
    void poll(); // once per program loop: follows the zoom for Otsu and the histogram mixture

    void run(Method method, bool announce = true);
    void setClassCount(int count); // 2..classification::maximumClasses; re-runs the current method
    int getClassCount() const noexcept {
        return classCount;
    }
    void chooseClassCountByBic();
    void cycleFeatureSet();
    void cycleWindowSize();
    void printStatistics() const; // X: to the journal
    void clear();
    Method getMethod() const noexcept {
        return method;
    }

private:
    struct FeatureSet {
        const char* name;
        std::vector<classification::Feature> features;
    };
    static const std::vector<FeatureSet>& featureSets();
    static const char* name(Method method) noexcept;
    static bool isIntensityMethod(Method method) noexcept;

    const cv::Mat& rawData() const;    // the associated raw data, or the image itself
    cv::Rect trainingRegion() const;   // viewport, narrowed to the right selection when there is one
    double rawAtBin(double bin) const; // display intensity -> raw value (the display is the raw range scaled to 8 bits)
    const std::vector<cv::Mat>& featurePlanes(const Progress& progress = {}); // cached per feature set and window size
    std::vector<classification::ScanRow> scanClassCounts(); // the BIC scan of L; throws OperationAborted
    bool runIntensity(Method method, bool announce);        // these two as well
    bool runClustering(Method method, bool announce);
    void publish(const cv::Mat& labels, int classes, const std::vector<std::string>& names, const std::string& caption);
    void showClusterHistograms(const cv::Mat& labels, int classes);
    void printClusterCenters(std::ostream& out, const classification::Clustering& clustering) const;
    void writeStatistics(std::ostream& out) const; // of the class map shown

    ImageView& image;
    HistoView* histogram{ nullptr };
    PeakSource peakSource;
    std::ostream& console;

    Method method{ Method::None };
    int classCount{ 3 };
    std::size_t featureSetIndex{ 0 };
    classification::FeatureOptions options;
    std::uint64_t seenViewport{ 0 };
    double rawMinimum{ 0.0 }, rawMaximum{ 255.0 };

    std::vector<cv::Mat> planes; // feature cache
    std::size_t planesSet{ static_cast<std::size_t>(-1) };
    int planesWindow{ 0 };
    const uchar* planesSource{ nullptr };

    cv::Mat labels; // the class map shown
    int shownClasses{ 0 };
    std::vector<std::string> shownNames;
};
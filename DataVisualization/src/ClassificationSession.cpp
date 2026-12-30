#include "ClassificationSession.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>

#include <opencv2/imgproc.hpp>

#include "helpers.h"

namespace {
    using classification::Feature;

    // An 8-bit, one-channel version of an image, as the histogram methods need.
    cv::Mat toGray8(const cv::Mat& image) {
        cv::Mat gray;
        if (image.empty() || (image.channels() == 1 && image.depth() == CV_8U))
            return image;
        if (image.channels() == 1)
            image.convertTo(gray, CV_8U);
        else
            cv::cvtColor(image, gray, image.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
        return gray;
    }

    std::string percent(double share) {
        return formatFixed(100.0 * share, 1) + "%";
    }
} // namespace

ClassificationSession::ClassificationSession(ImageView& view, std::ostream& consoleStream)
    : image(view), console(consoleStream) {}

void ClassificationSession::setHistogramView(HistoView* view) {
    histogram = view;
}
void ClassificationSession::setPeakSource(PeakSource source) {
    peakSource = std::move(source);
}

// =====================================================================================================================
// Settings
// =====================================================================================================================

const std::vector<ClassificationSession::FeatureSet>& ClassificationSession::featureSets() {
    // The first feature of each set orders the classes (darkest / smoothest first).
    static const std::vector<FeatureSet> sets{
        { "intensity + texture",{ Feature::Intensity, Feature::LocalMean, Feature::LocalStdDev } },
        { "intensity + texture + edges",
         { Feature::Intensity, Feature::LocalMean, Feature::LocalStdDev, Feature::GradientMagnitude } },
        { "intensity + texture + edges + DIT edge density",
         { Feature::Intensity, Feature::LocalMean, Feature::LocalStdDev, Feature::GradientMagnitude,
          Feature::EdgeDensity } },
        { "texture only (brightness ignored)",{ Feature::LocalStdDev, Feature::GradientMagnitude, Feature::EdgeDensity } },
        { "intensity + position (compact regions)",
         { Feature::Intensity, Feature::LocalMean, Feature::PositionX, Feature::PositionY } },
    };
    return sets;
}

const char* ClassificationSession::name(Method m) noexcept {
    switch (m) {
    case Method::Otsu:
        return "Otsu";
    case Method::HistogramMixture:
        return "Histogram mixture";
    case Method::Peaks:
        return "Peaks";
    case Method::KMeans:
        return "k-means";
    case Method::GaussianMixture:
        return "Gaussian mixture";
    default:
        return "none";
    }
}
bool ClassificationSession::isIntensityMethod(Method m) noexcept {
    return m == Method::Otsu || m == Method::HistogramMixture || m == Method::Peaks;
}

void ClassificationSession::setClassCount(int count) {
    count = std::clamp(count, 2, classification::maximumClasses);
    if (count == classCount && method != Method::None)
        return;
    classCount = count;
    image.showStatus("Classes: " + std::to_string(classCount), ViewBase::StatusKind::Answer, console);
    if (method != Method::None && method != Method::Peaks)
        run(method);
}

void ClassificationSession::cycleFeatureSet() {
    featureSetIndex = (featureSetIndex + 1) % featureSets().size();
    image.showStatus(std::string("Feature set: ") + featureSets()[featureSetIndex].name, ViewBase::StatusKind::Answer,
        console);
    if (method == Method::KMeans || method == Method::GaussianMixture)
        run(method);
}

void ClassificationSession::cycleWindowSize() {
    static const int sizes[] = { 3, 5, 7, 11, 15, 21, 31 };
    const int* next = std::upper_bound(std::begin(sizes), std::end(sizes), options.window);
    options.window = next == std::end(sizes) ? sizes[0] : *next;
    image.showStatus("Local feature window: " + std::to_string(options.window) + " x " + std::to_string(options.window),
        ViewBase::StatusKind::Answer, console);
    if (method == Method::KMeans || method == Method::GaussianMixture)
        run(method);
}

// =====================================================================================================================
// Keys
// =====================================================================================================================

bool ClassificationSession::handleKey(int key) {
    switch (key) {
    case 'T':
        run(Method::Otsu);
        return true;
    case 'Y':
        run(Method::HistogramMixture);
        return true;
    case 'P':
        run(Method::Peaks);
        return true;
    case 'K':
        run(Method::KMeans);
        return true;
    case 'E':
        run(Method::GaussianMixture);
        return true;
    case '+':
    case '=':
        setClassCount(classCount + 1);
        return true;
    case '-':
    case '_':
        setClassCount(classCount - 1);
        return true;
    case 'L':
        chooseClassCountByBic();
        return true;
    case 'J':
        cycleFeatureSet();
        return true;
    case 'W':
        cycleWindowSize();
        return true;
    case 'X':
        printStatistics();
        return true;
    case 'Q':
        clear();
        return true;
    default:
        return false;
    }
}

void ClassificationSession::printKeyHelp(std::ostream& out) const {
    out << "Classification (class map over the image view, legend top left; bands in the histogram view):\n";
    out << "  T - Multi-level Otsu on the viewport histogram (follows the zoom)\n";
    out << "  Y - Gaussian mixture on the viewport histogram (follows the zoom)\n";
    out << "  P - One class per fitted peak: open the histogram (H) and plot (M), fit peaks (I, or k stages), then P\n";
    out << "  K - k-means clustering on pixel features; E - Gaussian-mixture clustering (trained on the viewport, or "
        "the right selection; press again after zooming)\n";
    out << "  J - Next feature set (now " << featureSets()[featureSetIndex].name << "); W - local window size (now "
        << options.window << ")\n";
    out << "  + / - - Class count (now " << classCount << ", 2-" << classification::maximumClasses
        << "); L - choose the class count by BIC\n";
    out << "  X - Print per-class statistics; Q - Clear the class map\n";
}

// =====================================================================================================================
// Running
// =====================================================================================================================

const cv::Mat& ClassificationSession::rawData() const {
    const cv::Mat* raw = image.getAssociatedRawData();
    return raw != nullptr && raw->size() == image.getImage().size() ? *raw : image.getImage();
}

cv::Rect ClassificationSession::trainingRegion() const {
    cv::Rect region = image.getCurrentLeftSelectRect();
    const cv::Rect right = image.getCurrentRightSelectRect();
    if (!right.empty() && !(region & right).empty())
        region &= right;
    return region;
}

double ClassificationSession::rawAtBin(double bin) const {
    if (image.getAssociatedRawData() == nullptr)
        return bin;
    return rawMinimum + bin / 255.0 * (rawMaximum - rawMinimum);
}

void ClassificationSession::poll() {
    if (method != Method::Otsu && method != Method::HistogramMixture)
        return;
    if (image.getViewportVersion() == seenViewport)
        return;
    run(method, false);
}

void ClassificationSession::run(Method requested, bool announce) {
    if (!image.hasImage()) {
        image.showStatus("Classification: no image", ViewBase::StatusKind::Answer, console);
        return;
    }
    cv::minMaxLoc(rawData().channels() == 1 ? rawData() : rawData().reshape(1), &rawMinimum, &rawMaximum);
    seenViewport = image.getViewportVersion();
    try {
        const bool done =
            isIntensityMethod(requested) ? runIntensity(requested, announce) : runClustering(requested, announce);
        if (done)
            method = requested;
    }
    catch (const OperationAborted&) {
        image.showStatus(std::string(name(requested)) + " aborted" +
            (labels.empty() ? "" : ": the class map shown is still the previous one"),
            ViewBase::StatusKind::Answer, console);
    }
}

bool ClassificationSession::runIntensity(Method requested, bool announce) {
    std::vector<classification::Peak> peaks;
    if (requested == Method::Peaks) {
        if (peakSource)
            peaks = peakSource();
        if (peaks.empty()) {
            image.showStatus("Peaks: no fitted peaks. Open the histogram (H) and the plot (M), fit the histogram with I "
                "(or keep stages with k) so it has Gaussian or Lorentzian components, then press P",
                ViewBase::StatusKind::Answer, console);
            return false;
        }
    }
    cv::Mat viewport, result;
    classification::IntensityClasses classes;
    std::vector<std::size_t> pixelCounts;
    const std::string label =
        name(requested) + (requested == Method::Peaks ? std::string() : ": " + std::to_string(classCount) + " classes");
    image.runWithProgress(label, [&](const Progress& progress) {
        const cv::Mat display = toGray8(image.getImage());
        viewport = toGray8(image.getViewportImage());
        const classification::Histogram counts = classification::histogramOf(viewport);
        progress.report(0.3);
        if (requested == Method::Otsu)
            classes = classification::otsu(counts, classCount);
        else if (requested == Method::HistogramMixture)
            classes = classification::histogramMixture(counts, classCount);
        else
            classes = classification::fromPeaks(peaks, counts);
        progress.report(0.5);
        if (!classes.valid)
            return;
        result = classification::applyBinClasses(display, classes.binClass);
        progress.report(0.8);
        pixelCounts = classification::classCounts(result, classes.classCount);
        });
    if (!classes.valid) {
        image.showStatus(std::string(name(requested)) +
            ": no classification (the viewport has fewer distinct intensities than " +
            std::to_string(classCount) + " classes?)",
            ViewBase::StatusKind::Answer, console);
        return false;
    }

    std::vector<std::string> names;
    for (int c = 0; c < classes.classCount; ++c) {
        std::ostringstream label;
        label << "Class " << c + 1 << ": ";
        if (requested == Method::Otsu && classes.contiguous)
            label << formatSignificant(rawAtBin(classes.firstBin[c]), 4) << " - "
            << formatSignificant(rawAtBin(classes.lastBin[c]), 4);
        else
            label << (requested == Method::Peaks ? "peak at " : "mean ")
            << formatSignificant(rawAtBin(classes.centers[c]), 4);
        label << " (" << percent(static_cast<double>(pixelCounts[c]) / result.total()) << ")";
        names.push_back(label.str());
    }
    std::ostringstream caption;
    caption << name(requested) << ": " << classes.classCount << " intensity classes\n"
        << "separability " << formatFixed(classes.separability, 3);
    if (requested == Method::HistogramMixture)
        caption << ", BIC " << formatFixed(classes.bic, 1);
    caption << "\nfrom the viewport histogram";
    publish(result, classes.classCount, names, caption.str());

    if (histogram != nullptr) {
        histogram->setClassBands(classes.binClass, image.getClassColors());
        std::vector<std::function<double(double)>> curves;
        if (requested == Method::HistogramMixture) {
            const double total = static_cast<double>(viewport.total());
            for (const auto& component : classes.components)
                curves.push_back([component, total](double bin) { return total * component.density(bin); });
        }
        histogram->setClassCurves(std::move(curves), image.getClassColors());
    }

    if (!announce) {
        image.showStatus(std::string(name(requested)) + " re-run on the new viewport: separability " +
            formatFixed(classes.separability, 3),
            ViewBase::StatusKind::Automatic, console);
        return true;
    }
    // The run's summary: the status window (the caption already says most of it).
    std::ostringstream summary;
    summary << name(requested) << ", " << classes.classCount << " classes from the viewport histogram ("
        << viewport.total() << " pixels): separability (between / total variance) "
        << formatFixed(classes.separability, 4);
    if (requested == Method::HistogramMixture)
        summary << ", log-likelihood " << formatFixed(classes.logLikelihood, 1) << ", BIC "
        << formatFixed(classes.bic, 1);
    image.showStatus(summary.str(), ViewBase::StatusKind::Answer, nullStream()); // the entry below has it too
    // The details behind the summary line: thresholds, peaks or components, and the statistics table. A journal entry
    // that does not open the journal by itself (X shows the table on demand).
    JournalText detail;
    detail << summary.str() << "\n";
    if (requested != Method::HistogramMixture) {
        if (requested == Method::Peaks)
            for (int c = 0; c < classes.classCount; ++c)
                detail << "  peak " << c + 1 << " at " << formatSignificant(rawAtBin(classes.centers[c]), 6)
                << " (raw)\n";
        if (classes.contiguous) {
            detail << "  thresholds (raw):";
            for (int c = 1; c < classes.classCount; ++c)
                detail << " " << formatSignificant(rawAtBin(classes.firstBin[c] - 0.5), 6);
            detail << "\n";
        }
        else {
            detail << "  note: a wide peak also wins the far tails, so its class is not one unbroken intensity "
                "range\n";
        }
    }
    else {
        for (int c = 0; c < classes.classCount; ++c)
            detail << "  component " << c + 1 << ": weight " << formatFixed(classes.components[c].weight, 3)
            << ", mean " << formatSignificant(rawAtBin(classes.components[c].mean), 6) << ", sigma "
            << formatSignificant(rawAtBin(classes.components[c].sigma) - rawAtBin(0), 4) << " (raw units)\n";
    }
    writeStatistics(detail);
    image.report(std::string(name(requested)) + ": " + std::to_string(classes.classCount) + " classes",
        detail.takeLines(), { false, false });
    return true;
}

const std::vector<cv::Mat>& ClassificationSession::featurePlanes(const Progress& progress) {
    const cv::Mat& raw = rawData();
    if (planesSet != featureSetIndex || planesWindow != options.window || planesSource != raw.data || planes.empty() ||
        planes.front().size() != raw.size()) {
        planes = classification::computeFeatures(raw, toGray8(image.getImage()),
            featureSets()[featureSetIndex].features, options, progress);
        planesSet = featureSetIndex;
        planesWindow = options.window;
        planesSource = raw.data;
    }
    return planes;
}

bool ClassificationSession::runClustering(Method requested, bool announce) {
    const FeatureSet& set = featureSets()[featureSetIndex];
    const cv::Rect region = trainingRegion();
    status(console) << name(requested) << ": " << classCount << " classes on " << set.name << " (window "
        << options.window << "), trained on " << region << "...\n"
        << std::flush;
    classification::Clustering clustering;
    std::vector<classification::ClassStatistics> stats;
    image.runWithProgress(
        std::string(name(requested)) + ": " + std::to_string(classCount) + " classes", [&](const Progress& progress) {
            const std::vector<cv::Mat>& features = featurePlanes(progress.part(0.0, 0.15));
            const Progress fitting = progress.part(0.15, 0.95);
            clustering = requested == Method::KMeans
                ? classification::kMeans(features, region, classCount, 0, options.positionWeight,
                    set.features, fitting)
                : classification::gaussianMixture(features, region, classCount, 0, options.positionWeight,
                    set.features, fitting);
            if (clustering.valid)
                stats = classification::statistics(clustering.labels, rawData(), clustering.classCount);
        });
    if (!clustering.valid) {
        image.showStatus(std::string(name(requested)) + ": clustering failed (too few pixels in " + toString(region) +
            " for " + std::to_string(classCount) + " classes?)",
            ViewBase::StatusKind::Answer, console);
        return false;
    }

    std::vector<std::string> names;
    for (int c = 0; c < clustering.classCount; ++c) {
        std::ostringstream label;
        label << "Cluster " << c + 1 << ": mean "
            << formatSignificant(stats[c].count() ? stats[c].channels[0].mean() : std::nan(""), 4) << " ("
            << percent(clustering.share[c]) << ")";
        names.push_back(label.str());
    }
    std::ostringstream caption;
    caption << name(requested) << ": " << clustering.classCount << " clusters\n" << set.name << "\n";
    if (requested == Method::KMeans)
        caption << "explained variance " << formatFixed(clustering.explainedVariance, 3);
    else
        caption << "BIC " << formatFixed(clustering.bic, 1);
    publish(clustering.labels, clustering.classCount, names, caption.str());
    showClusterHistograms(clustering.labels, clustering.classCount);

    std::ostringstream summary; // the run's summary: the status window
    summary << name(requested) << " on " << clustering.trainingSamples << " training pixels: ";
    if (requested == Method::KMeans)
        summary << "within-cluster sum of squares " << formatSignificant(clustering.withinSumOfSquares, 6)
        << ", explained variance " << formatFixed(clustering.explainedVariance, 4);
    else
        summary << "log-likelihood " << formatFixed(clustering.logLikelihood, 1) << ", BIC "
        << formatFixed(clustering.bic, 1);
    image.showStatus(summary.str(), ViewBase::StatusKind::Answer, nullStream()); // the entry below has it too
    if (announce) { // the details, for the journal, without opening it
        JournalText detail;
        detail << summary.str() << "\n"
            << "  features: " << set.name << " (window " << options.window << "), trained on " << region << "\n";
        printClusterCenters(detail, clustering);
        writeStatistics(detail);
        image.report(std::string(name(requested)) + ": " + std::to_string(clustering.classCount) + " classes",
            detail.takeLines(), { false, false });
    }
    return true;
}

// Each cluster's own intensity histogram (over the viewport) as a curve in the histogram view: where the curves
// overlap, intensity alone could not have told those clusters apart.
void ClassificationSession::showClusterHistograms(const cv::Mat& clusterLabels, int classes) {
    if (histogram == nullptr)
        return;
    histogram->clearClassBands();
    const cv::Rect viewport = image.getCurrentLeftSelectRect();
    const cv::Mat display = toGray8(image.getImage());
    if (display.empty() || viewport.empty())
        return;
    auto counts = std::make_shared<std::vector<classification::Histogram>>(classes);
    for (int y = viewport.y; y < viewport.br().y; ++y) {
        const uchar* value = display.ptr<uchar>(y);
        const int* label = clusterLabels.ptr<int>(y);
        for (int x = viewport.x; x < viewport.br().x; ++x)
            if (label[x] >= 0 && label[x] < classes)
                ++(*counts)[label[x]][value[x]];
    }
    std::vector<std::function<double(double)>> curves;
    for (int c = 0; c < classes; ++c)
        curves.push_back([counts, c](double bin) {
        const int lower = std::clamp(static_cast<int>(std::floor(bin)), 0, 255);
        const int upper = std::min(lower + 1, 255);
        const double t = bin - lower;
        return (1.0 - t) * (*counts)[c][lower] + t * (*counts)[c][upper];
            });
    histogram->setClassCurves(std::move(curves), image.getClassColors());
}

void ClassificationSession::publish(const cv::Mat& result, int classes, const std::vector<std::string>& names,
    const std::string& caption) {
    labels = result;
    shownClasses = classes;
    shownNames = names;
    image.setClassMap(result, names);
    image.setCaption(caption);
}

std::vector<classification::ScanRow> ClassificationSession::scanClassCounts() {
    std::vector<classification::ScanRow> rows;
    const bool clustering = method == Method::KMeans || method == Method::GaussianMixture;
    if (clustering) {
        status(console) << "BIC scan: Gaussian mixtures on " << featureSets()[featureSetIndex].name << ", 1-"
            << classification::maximumClasses << " classes...\n"
            << std::flush;
        const cv::Rect region = trainingRegion();
        rows = image.runWithProgress("BIC scan: 1-" + std::to_string(classification::maximumClasses) + " classes",
            [&](const Progress& progress) {
                const std::vector<cv::Mat>& features = featurePlanes(progress.part(0.0, 0.05));
                return classification::scanGaussianMixture(
                    features, region, options.positionWeight,
                    featureSets()[featureSetIndex].features, progress.part(0.05, 1.0));
            });
    }
    else {
        status(console) << "BIC scan: Gaussian mixtures on the viewport histogram\n";
        rows = image.runWithProgress("BIC scan: 1-" + std::to_string(classification::maximumClasses) + " classes",
            [&](const Progress& progress) {
                return classification::scanHistogramMixture(
                    classification::histogramOf(toGray8(image.getViewportImage())), progress);
            });
    }
    return rows;
}

void ClassificationSession::chooseClassCountByBic() {
    std::vector<classification::ScanRow> rows;
    try {
        rows = scanClassCounts();
    }
    catch (const OperationAborted&) {
        image.showStatus("BIC scan aborted: still " + std::to_string(classCount) + " classes",
            ViewBase::StatusKind::Answer, console);
        return;
    }
    const int best = classification::bestByBic(rows);
    double lowest = 0.0;
    for (const auto& row : rows)
        if (row.classes == best)
            lowest = row.bic;
    if (best >= 2) {
        // Mixture methods and Otsu keep their method with the new count; with none (or peaks, whose count is the
        // number of peaks) the histogram mixture the scan just fitted is shown. Before the report, so that the table
        // L was pressed for is the journal's latest entry, not this run's details.
        classCount = best;
        run(method == Method::None || method == Method::Peaks ? Method::HistogramMixture : method);
    }
    const std::string title =
        "Class count by BIC: " + (best > 0 ? std::to_string(best) : std::string("the scan failed"));
    image.report(title, [&](std::ostream& out) {
        out << ink::heading << std::setw(9) << "classes" << std::setw(16) << "log-likelihood" << std::setw(14) << "BIC"
            << std::setw(10) << "dBIC" << ink::plain << "\n";
        for (const auto& row : rows)
            out << (row.classes == best ? ink::good : ink::plain) << std::setw(9)
            << (std::to_string(row.classes) + (row.classes == best ? " *" : "  ")) << std::setw(16)
            << formatFixed(row.logLikelihood, 1) << std::setw(14) << formatFixed(row.bic, 1) << std::setw(10)
            << formatFixed(row.bic - lowest, 1) << "\n";
        if (best >= 2)
            out << ink::good << "BIC chooses " << best << " classes\n";
        else
            out << ink::note
            << (best == 1 ? "BIC prefers a single class: no structure to split on these features\n"
                : "BIC scan failed\n");
        out << ink::plain;
        });
}

void ClassificationSession::printClusterCenters(std::ostream& out, const classification::Clustering& clustering) const {
    const FeatureSet& set = featureSets()[featureSetIndex];
    out << "  cluster centres (standardized: 0 = training mean, units of standard deviation)\n"
        << ink::heading << "  " << std::setw(9) << "cluster";
    for (Feature feature : set.features)
        out << std::setw(18) << classification::name(feature);
    out << ink::plain << "\n";
    for (int c = 0; c < clustering.classCount; ++c) {
        out << "  " << std::setw(9) << c + 1;
        for (int f = 0; f < clustering.centers.cols; ++f)
            out << std::setw(18) << formatFixed(clustering.centers.at<float>(c, f), 3);
        out << "\n";
    }
}

void ClassificationSession::printStatistics() const {
    if (labels.empty()) {
        image.showStatus("No class map: run a classification first (T, Y, P, K or E)", ViewBase::StatusKind::Answer,
            console);
        return;
    }
    image.report(std::string("Class statistics: ") + name(method) + ", " + std::to_string(shownClasses) + " classes",
        [this](std::ostream& out) { writeStatistics(out); });
}

// Each class number in the colour the class has on the image.
void ClassificationSession::writeStatistics(std::ostream& out) const {
    const cv::Mat& raw = rawData();
    const auto stats = classification::statistics(labels, raw, shownClasses);
    const std::vector<cv::Scalar>& colors = image.getClassColors();
    out << "Per-class statistics of the " << (image.hasAssociatedRawData() ? "raw data" : "image")
        << " (whole image):\n";
    out << ink::heading << std::setw(8) << "class" << std::setw(11) << "pixels" << std::setw(8) << "share";
    if (raw.channels() > 1)
        out << std::setw(5) << "ch";
    out << std::setw(14) << "mean" << std::setw(14) << "std dev" << std::setw(14) << "min" << std::setw(14) << "max"
        << ink::plain << "\n";
    const double total = static_cast<double>(labels.total());
    for (int c = 0; c < shownClasses; ++c)
        for (int ch = 0; ch < raw.channels(); ++ch) {
            const auto& s = stats[c];
            const std::size_t index = static_cast<std::size_t>(c);
            out << (index < colors.size() ? Ink{ colors[index] } : ink::plain) << std::setw(8)
                << (ch == 0 ? std::to_string(c + 1) : "") << ink::plain << std::setw(11)
                << (ch == 0 ? std::to_string(s.count()) : "") << std::setw(8)
                << (ch == 0 ? percent(s.count() / total) : "");
            if (raw.channels() > 1)
                out << std::setw(5) << ch;
            if (s.count() == 0) {
                out << std::setw(14) << "-" << "\n";
                continue;
            }
            out << std::setw(14) << formatSignificant(s.channels[ch].mean(), 6) << std::setw(14)
                << formatSignificant(s.channels[ch].stddev_sample(), 6) << std::setw(14)
                << formatSignificant(s.minimum[ch], 6) << std::setw(14) << formatSignificant(s.maximum[ch], 6) << "\n";
        }
}

void ClassificationSession::clear() {
    method = Method::None;
    labels.release();
    shownClasses = 0;
    shownNames.clear();
    image.clearClassMap();
    image.setCaption("");
    if (histogram != nullptr)
        histogram->clearClassBands();
    image.showStatus("Class map cleared", ViewBase::StatusKind::Automatic, console);
}
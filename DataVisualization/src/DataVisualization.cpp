// DataVisualization.cpp : program entry. Reads a CSV matrix and explores it in several views at once.
//
// The views are dockable panes of one window (MainWindow, on Qt). The window runs the message loop and calls the
// program's step many times a second; the ViewManager updates the views there and offers each key press to them first;
// the keys none of them take come back here. See printHelp() for the full list ('?' prints it).
//
// Output: what a key is pressed to print appears in the journal, a pane of its own (JournalView). Status text (hints,
// progress, automatic reports, acknowledgements) appears in the status box of the pane it concerns. The console gets a
// copy of everything with -v, and otherwise only the loading bar of a slow file and startup errors (see main()). Every caption, legend and status box hides with a right click; the backtick brings them
// all back (ViewManager).

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include <QApplication>

#include "ClassificationSession.h"
#include "ConsoleProgress.h"
#include "HistoView.h"
#include "ImageView.h"
#include "Journal.h"
#include "MainWindow.h"
#include "RegressionView.h"
#include "ViewManager.h"
#include "helpers.h"

namespace {

    // A CSV file as a matrix of floats. Rows that do not start with a number (headers, comments, blank lines) are skipped.
    // Short rows are padded with zeros to the widest row; a cell that does not parse as a number reads as 0. 'inputBytes'
    // is the size of the input, for the progress reports (0: unknown, no reports).
    cv::Mat readCsvMatrix(std::istream& input, std::uintmax_t inputBytes = 0, const Progress& progress = {}) {
        std::vector<std::vector<float>> rows;
        std::size_t columns = 0;
        double bytesRead = 0.0;
        std::size_t cellCount = 0;
        const auto report = [&] {
            if (inputBytes > 0)
                progress.report(bytesRead / static_cast<double>(inputBytes));
            };
        for (std::string line; std::getline(input, line);) {
            const unsigned char first = line.empty() ? '\0' : static_cast<unsigned char>(line.front());
            if (!std::isdigit(first) && first != '-' && first != '+' && first != '.') {
                bytesRead += line.size() + 1.0;
                continue;
            }
            std::vector<float> values;
            std::istringstream cells(line);
            for (std::string cell; std::getline(cells, cell, ',');) {
                try {
                    values.push_back(std::stof(cell));
                }
                catch (const std::exception&) {
                    values.push_back(0.0f);
                }
                bytesRead += cell.size() + 1.0;
                if (++cellCount % 4096 == 0)
                    report();
            }
            columns = std::max(columns, values.size());
            rows.push_back(std::move(values));
        }
        cv::Mat data = cv::Mat::zeros(static_cast<int>(rows.size()), static_cast<int>(columns), CV_32FC1);
        for (int r = 0; r < data.rows; ++r)
            for (int c = 0; c < static_cast<int>(rows[r].size()); ++c)
                data.at<float>(r, c) = rows[r][c];
        return data;
    }

    // The first CSV row as y(x), with x the 1-based column number. Starting at 1 rather than 0 keeps every x > 0, which
    // the logarithmic and power-law models need (ln(0) is undefined); it changes no other model's fit, only how its
    // intercept is quoted.
    std::vector<cv::Point2d> firstRowSamples(const cv::Mat& data) {
        std::vector<cv::Point2d> samples;
        if (data.rows > 0)
            for (int column = 0; column < data.cols; ++column)
                samples.emplace_back(column + 1, data.at<float>(0, column));
        return samples;
    }

    // The histogram as y(x): x = 8-bit display intensity 0..255, y = pixel count.
    std::vector<cv::Point2d> histogramSamples(const std::array<std::size_t, 256>& counts) {
        std::vector<cv::Point2d> bins;
        bins.reserve(counts.size());
        for (std::size_t bin = 0; bin < counts.size(); ++bin)
            bins.emplace_back(static_cast<double>(bin), static_cast<double>(counts[bin]));
        return bins;
    }

    // The peaks among the fitted components on the regression plot (Gaussian, Gaussian on a line, Lorentzian with a
    // positive amplitude), for one intensity class per peak. Only meaningful while the plot shows the histogram, where x is
    // display intensity.
    std::vector<classification::Peak> peaksOf(const std::vector<regression::Result>& components) {
        std::vector<classification::Peak> peaks;
        for (const regression::Result& component : components) {
            if (!component.valid || component.parameters.size() < 3)
                continue;
            const auto& p = component.parameters; // amplitude, centre, width first for all three (see Regression.h)
            if (component.model == regression::Model::Gaussian || component.model == regression::Model::GaussianLinear)
                peaks.push_back({ classification::Peak::Shape::Gaussian, p[0], p[1], p[2] });
            else if (component.model == regression::Model::Lorentzian)
                peaks.push_back({ classification::Peak::Shape::Lorentzian, p[0], p[1], p[2] });
        }
        return peaks;
    }

    void printHelp(std::ostream& out, const ViewManager& views, const ClassificationSession& classes) {
        out << ink::heading << "Window commands:" << ink::plain << "\n";
        out << "H - Toggle the histogram view\n";
        out << "M - Toggle the data/model (regression) plot\n";
        out << "j - Toggle the journal: every report, newest on top. Select text and press Ctrl-C to copy it; with nothing "
            "selected, Ctrl-C copies the whole message\n";
        views.printKeyHelp(out);
        classes.printKeyHelp(out);
        out << "With the histogram open, the data/model plot shows that histogram instead of the first CSV row\n";
        out << "? - This help;  Escape - Quit; while a progress indicator is up: abort that operation instead\n";
        out << "Status text (progress, automatic reports, acknowledgements) appears in each pane's status box (bottom "
            "right). The console copy of everything is "
            << (isVerbose() ? "on" : "off: start with -v for it") << "\n";
    }

    // Explores the matrix in three views, side by side in one window: the data as an image (always open), its histogram
    // (H), and a regression plot (M) of the first CSV row - or, while the histogram is open, of the histogram itself. A
    // classification session labels the image's pixels by intensity or by local features and shows the classes over it.
    // 'mainTitle' names the data, in the window's title and the image pane's. Returns the program's exit code.
    int explore(const cv::Mat& data, const std::string& mainTitle) {
        cv::Mat display; // the data scaled to 8 bits for display; the image view reports raw values from 'data'
        cv::normalize(data, display, 0.0, 255.0, cv::NORM_MINMAX, CV_8UC1);

        // Added in update order: the histogram follows the image, so it comes after it. The order also places the panes:
        // the first on the left, the others on the right.
        Journal journal; // before the window and the views, which use it to their end
        if (isVerbose())
            journal.setEcho(&std::cout);
        MainWindow window(mainTitle + " - DataVisualization");
        ViewManager views(window);
        views.setJournal(&journal);
        auto& image = views.emplace<ImageView>("imageview");
        auto& histogram = views.emplace<HistoView>("histoview");
        auto& regression = views.emplace<RegressionView>("regressionview");
        window.addJournal(journal);

        image.setTitle(mainTitle);
        image.setUserClosable(false); // everything else works on the image
        image.setImage(display);
        image.setSpectrumColorMap(cv::COLORMAP_JET);
        image.associateRawData(&data);
        histogram.setSource(&image);
        regression.setProgressFallback(&image); // F and I also work with the plot closed

        // Classification of the image (class map, legend and caption on the image view; bands in the histogram view).
        ClassificationSession classes(image);
        classes.setHistogramView(&histogram);

        const std::vector<cv::Point2d> rowSamples = firstRowSamples(data);
        regression.setSamples(rowSamples, "first CSV row", false);

        // While the histogram view is open, the regression plot shows that histogram (for whatever the image view shows,
        // so zooming re-plots it) instead of the CSV row. Every switch resets the fits, which belong to the old data.
        // Intensity starts at 0, so logarithmic and power law are unavailable on histograms.
        bool plottingHistogram = false;
        std::uint64_t plottedHistogram = 0; // histogram version last put on the plot
        classes.setPeakSource([&] {
            return plottingHistogram ? peaksOf(regression.getShownComponents()) : std::vector<classification::Peak>{};
            });

        image.open();
        image.showStatus("Press ? for the list of commands\nRight-click a box to hide it; ` brings every box back");
        return window.run([&] {
            const int key = views.tick();

            if (histogram.isOpen()) {
                if (!plottingHistogram || histogram.getHistogramVersion() != plottedHistogram) {
                    plottedHistogram = histogram.getHistogramVersion();
                    plottingHistogram = true;
                    regression.setSamples(histogramSamples(histogram.getHistogram()), "histogram of the image view");
                }
            }
            else if (plottingHistogram) {
                plottingHistogram = false;
                regression.setSamples(rowSamples, "first CSV row");
            }
            classes.poll(); // Otsu and the histogram mixture follow the zoom

            if (key == -1 || classes.handleKey(key))
                return;
            switch (key) {
            case 27:
                window.close();
                break;
            case 'H':
                histogram.toggleOpen();
                break;
            case 'M':
                regression.toggleOpen();
                break;
            case 'j':
                window.toggleJournal();
                break;
            case '?':
                image.report("Commands", [&](std::ostream& out) { printHelp(out, views, classes); }, { true, true });
                break;
            default: {
                const bool printable = key >= 32 && key < 127;
                image.showStatus("Key " + (printable ? std::string(1, static_cast<char>(key)) : std::to_string(key)) +
                    " does nothing here (? for help)");
                break;
            }
            }
            });
    }

} // namespace

// Usage: DataVisualization [-v] <data.csv>   (options and the file in any order)
//   -v  verbose: copy the journal and all status text to the console (see Verbosity in helpers.h). Without it, the
//       console shows only the loading bar of a slow file, and errors.
int main(int argc, char** argv) {
    std::string path;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "-v" || argument == "--verbose")
            setVerbose(true);
        else if (!argument.empty() && argument.front() == '-') {
            std::cerr << "Unknown option " << argument << "\n";
            path.clear();
            break;
        }
        else if (path.empty())
            path = argument;
    }
    if (path.empty()) {
        std::cerr << "Usage: DataVisualization [-v] <data.csv>\n  -v  verbose: copy all reports and status text to the console\n";
        return 1;
    }
    std::ifstream file(path);
    if (!file) {
        std::cerr << "Cannot open " << path << "\n";
        return 1;
    }
    size_t filenameOffset = path.find_last_of("\\/");
    const std::string filename = path.substr(filenameOffset == std::string::npos ? 0 : filenameOffset + 1);
    std::error_code sizeError;
    const std::uintmax_t fileBytes = std::filesystem::file_size(path, sizeError);
    cv::Mat data;
    {
        // On the console, since no view is open yet; everything later shows its progress in a view.
        ConsoleProgress loading("Loading " + filename);
        data = readCsvMatrix(file, sizeError ? 0 : fileBytes, loading.progress());
        if (!data.empty() && isVerbose())
            loading.finish("Loading successful"); // otherwise the bar just goes away
    }
    if (data.empty()) {
        std::cerr << "No numeric rows in " << path << "\n";
        return 1;
    }
    QApplication application(argc, argv); // after loading: on some systems it changes how numbers are parsed
    return explore(data, filename);
}
// DataVisualization.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <array>
#include<cmath>
#include<iomanip>
#include<limits>

#include <chrono>
#include <thread>

#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

#include "helpers.h"
#include "ImageView.h"
#include "HistoView.h"
#include "PlotView.h"

cv::Mat DifferentialImageTransform(cv::Mat img, int g, int k, unsigned char t, bool saturate = true) {
    cv::Rect r[4];
    cv::Point2f wpts[6];
    cv::Mat gimg, tmp[2];
    if (g < 1) g = 1;
    if ((g % 2) == 0) g++;
    if (k < 0) k = 0;
    r[1].x = r[2].y = r[3].x = r[3].y = k;
    r[0].width = r[1].width = r[2].width = r[3].width = img.cols - k;
    r[0].height = r[1].height = r[2].height = r[3].height = img.rows - k;
    wpts[1].x = wpts[2].x = (float)(r[0].width - 1);
    wpts[2].y = (float)(r[0].height - 1);
    wpts[4].x = wpts[5].x = (float)(img.cols - 1);
    wpts[5].y = (float)(img.rows - 1);
    cv::GaussianBlur(img, gimg, cv::Size(g, g), 0);
    if (k > 0) {
        cv::absdiff(gimg(r[0]), gimg(r[1]), tmp[0]);
        cv::absdiff(gimg(r[0]), gimg(r[2]), tmp[1]);
        cv::max(tmp[0], tmp[1], tmp[1]);
        cv::absdiff(gimg(r[0]), gimg(r[3]), tmp[0]);
        cv::max(tmp[0], tmp[1], tmp[1]);
        cv::absdiff(gimg(r[1]), gimg(r[2]), tmp[0]);
        cv::max(tmp[0], tmp[1], tmp[1]);
        cv::warpAffine(tmp[1], tmp[0], cv::getAffineTransform(wpts, &wpts[3]), cv::Size(img.cols, img.rows));
        cv::threshold(tmp[0], tmp[1], t, 255, cv::THRESH_BINARY);
    }
    else cv::threshold(gimg, tmp[1], t, 255, cv::THRESH_BINARY);
    if (saturate) {
        cv::normalize(tmp[1], tmp[0], 0, 255, cv::NORM_MINMAX);
        return tmp[0];
    }
    return tmp[1];
}
cv::Mat manualDIT(cv::Mat img, int& g, int& k, unsigned char& t) {
    if (g < 1) g = 1;
    if ((g % 2) == 0) g++;
    if (k < 0) k = 0;
    int glim = 251;
    int klim = std::min(img.cols, img.rows) - 1;
    int kk{};
    cv::Mat dit;
    bool sat = true;
    bool update = true;
    bool viewdit = true;
    cv::namedWindow("mandit", cv::WINDOW_NORMAL);
    do {
        if (update) {
            update = false;
            if (viewdit) {
                dit = DifferentialImageTransform(img, g, k, t, sat);
                cv::setWindowTitle("mandit", "Manual DIT: [g=" + std::to_string(g) + ", k=" + std::to_string(k) + ", t=" + std::to_string((unsigned int)t) + "]");
                cv::imshow("mandit", dit);
            }
            else {
                cv::setWindowTitle("mandit", "Manual DIT: Original Image");
                cv::imshow("mandit", img);
            }
        }
        kk = cv::waitKey();
        if (viewdit) {
            if (kk == 'G' && g < glim) {
                g += 2;
                update = true;
            }
            else if (kk == 'g' && g > 1) {
                g -= 2;
                update = true;
            }
            else if (kk == 'K' && k < klim) {
                k++;
                update = true;
            }
            else if (kk == 'k' && k > 0) {
                k--;
                update = true;
            }
            else if (kk == 'T' && t != 255) {
                t++;
                update = true;
            }
            else if (kk == 't' && t != 0) {
                t--;
                update = true;
            }
            else if (kk == 's' || kk == 'S') {
                sat = !sat;
                update = true;
            }
        }
        if (kk == ' ') {
            viewdit = !viewdit;
            update = true;
        }
    } while (kk != 27);
    cv::destroyWindow("mandit");
    return dit;
}

cv::Mat makeHisto(cv::Mat img, cv::Size plotsize=cv::Size(1024,800), cv::Scalar bkcolor=cv::Scalar(), cv::Scalar fgcolor=cv::Scalar(0,255,255), int thickness=3, int colormap=-1) {
    if (img.type() != CV_8UC1) return cv::Mat();
    //std::map<unsigned char, size_t> h;
    std::array<size_t, 256> h{};
    double maxht{};
    for (int r = 0; r < img.rows; r++) {
        const unsigned char* row = img.ptr<unsigned char>(r);
        for (int c = 0; c < img.cols; ++c) {
            ++h[row[c]];
        }
    }
    for (auto& i : h) if ((double)i > maxht) maxht = (double)i;
    cv::Mat hst(plotsize, CV_8UC3);
    hst.setTo(bkcolor);
    cv::Size2d per((double)plotsize.width / 256.0, (double)plotsize.height / maxht);
    cv::Point pt_from, pt_to(0, plotsize.height - (int)((double)h[0] * per.height));
    cv::Mat spectrum, specgray;
    if (colormap >= 0 && colormap <= cv::COLORMAP_DEEPGREEN) {
        specgray.create(256, 1, CV_8UC1);
        for (int i = 0; i < 256; i++) specgray.at<unsigned char>(i, 0) = (unsigned char)i;
        cv::applyColorMap(specgray, spectrum, colormap);
    }
    for (int i = 1; i < 256; i++) {
        pt_from = pt_to;
        pt_to = cv::Point((int)((double)i * per.width), plotsize.height - (int)((double)h[i] * per.height));
        if (colormap >= 0 && colormap <= cv::COLORMAP_DEEPGREEN) {
            //cv::LineIterator it(hst, pt_from, pt_to, 8, true);
            //for (int p = 0; p < it.count; ++p, ++it) {
            //    float alpha = p / (float)(it.count - 1);
            //    cv::Vec3b
            //}
            cv::line(hst, pt_from, pt_to, cv::Scalar(spectrum.at<cv::Vec3b>(i, 0)), thickness);
        }
        else cv::line(hst, pt_from, pt_to, fgcolor, thickness);
    }
    return hst;
}

void exploreParamsWindow(cv::Mat img, const std::string& title) {
    cv::namedWindow("wnd", cv::WINDOW_NORMAL);
    cv::setWindowTitle("wnd", title);
    cv::namedWindow("mandit", cv::WINDOW_NORMAL);
    cv::setWindowTitle("mandit", "Differential Image Transform - k: 1, t: 0");
    //cv::Size gsz(1, 1);
    double sharp{0.5};
    cv::Mat out, tmp;
    int kk{};
    bool showproc = true;
    bool update = true;
    bool showcolor = false;
    bool viewhisto = false;
    bool viewdit = false;
    int colormap{};
    int dit_g{ 1 };
    int dit_k{ 1 };
    unsigned char dit_t = 0;
    do {
        if (update) {
            update = false;
            if (showproc) {
                cv::setWindowTitle("wnd", title + " - Blur: " + std::to_string(dit_g) + ", Sharpen: " + std::to_string(std::floor(sharp)));
                if (dit_g > 1) {
                    cv::GaussianBlur(img, tmp, cv::Size(dit_g, dit_g), 0);
                    if (sharp > 0.9)
                        cv::addWeighted(img, sharp, tmp, 1.0 - sharp, 0, out);
                    else tmp.copyTo(out);
                }
                else img.copyTo(out);
            }
            else img.copyTo(out);
            if (viewhisto) {
                cv::setWindowTitle("wnd", title + " Histogram - Blur: " + std::to_string(dit_g) + ", Sharpen: " + std::to_string(std::floor(sharp)));
                if(showcolor)
                    cv::imshow("wnd", makeHisto(out, cv::Size(2048, 1024), cv::Scalar(), cv::Scalar(), 3, colormap));
                else cv::imshow("wnd", makeHisto(out));
            }
            else if (showcolor) {
                cv::Mat out_color, out_spec(out.rows, 41 * out.cols / 40, CV_8UC1);
                out.copyTo(out_spec(cv::Rect(0, 0, out.cols, out.rows)));
                double perc = 255.0 / (double)out.rows;
                for (int r = 0; r < out_spec.rows; r++)
                    cv::line(out_spec, cv::Point(out.cols, r), cv::Point(out_spec.cols - 1, r), cv::Scalar(255-(int)((double)r * perc)));
                cv::applyColorMap(out_spec, out_color, colormap);
                cv::imshow("wnd", out_color);
            }
            else cv::imshow("wnd", out);
        }
        kk = cv::waitKey();
        if (kk == 'B') {
            dit_g += 2;
            update = true;
        }
        else if (kk == 'b' && dit_g > 1) {
            dit_g -= 2;
            update = true;
        }
        else if (kk == 'S') {
            sharp += 1.0;
            update = true;
        }
        else if (kk == 's' && sharp > 0.9) {
            sharp -= 1.0;
            update = true;
        }
        else if (kk == '0') {
            dit_g = 1;
            sharp = 0.5;
            update = true;
        }
        else if (kk == ' ') {
            showproc = !showproc;
            update = true;
        }
        else if (kk == '?') {
            std::cout << "B = Increases Gaussian blur\nb = Decreases\n0 = Reset to no blur\nspace = Toggle Gaussian view\nESC = Exit\n";
        }
        else if (kk == 'd') {
            //cv::destroyWindow("wnd");
            //manualDIT(out, g, k, t);
            //kk = 'd';
            viewdit = !viewdit;
            update = true;
        }
        else if (kk == 'K' && viewdit && dit_k < std::min(out.cols, out.rows)) {
            dit_k++;
            update = true;
        }
        else if (kk == 'k' && viewdit && dit_k > 0) {
            dit_k--;
            update = true;
        }
        else if (kk == 'T' && viewdit && dit_t != 255) {
            dit_t++;
            update = true;
        }
        else if (kk == 't' && viewdit && dit_t != 0) {
            dit_t--;
            update = true;
        }
        else if (kk == 'h') {
            //cv::setWindowTitle("wnd", "Histogram");
            //if (showcolor)
            //    cv::imshow("wnd", makeHisto(out, cv::Size(1024, 800), cv::Scalar(), cv::Scalar(), 3, colormap));
            //else cv::imshow("wnd", makeHisto(out));
            //cv::waitKey();
            viewhisto = !viewhisto;
            update = true;
        }
        else if (kk == 'c') {
            showcolor = !showcolor;
            update = true;
        }
        else if (kk == 'C' && showcolor) {
            if (++colormap > cv::COLORMAP_DEEPGREEN) colormap = 0;
            update = true;
        }
    } while (kk != 27);
    cv::destroyWindow("wnd");
}

struct Fit {
    double A{};
    double N{};
    double C{};
    double sse{};
    double rmse{};
    double r_sq{};

    double eval(double x) const { return A * std::exp(-N / x) + C; }
};
Fit fitForN(const std::vector<double>& x, const std::vector<double>& y, double N) {
    //const size_t n = x.size();
    const std::size_t count = std::min(x.size(), y.size());
    if (count == 0) return {};

    double sumZ{}, sumY{}, sumZZ{}, sumZY{};

    for (size_t i = 0; i < count; ++i) {
        double z = std::exp(-N / x[i]);
        sumZ += z;
        sumY += y[i];
        sumZZ += z * z;
        sumZY += z * y[i];
    }
    const double denominator = count * sumZZ - sumZ * sumZ;
    if (std::abs(denominator) <= std::numeric_limits<double>::epsilon()) return{};

    // Linear regression:
    //
    // y = A*z + C
    //
    // Now compute A & C
    //const double A = (n * sumZY - sumZ * sumY) / (n * sumZZ - sumZ * sumZ);
    const double A = (count * sumZY - sumZ * sumY) / denominator;
    double C = (sumY - A * sumZ) / count;

    // Calculate sum of squared errors.
    //double sse{};
    //double meanActual{};
    double meanActual = sumY / count;
    double sse{}, totalVariation{};
    //double ssTot{};
    //for (size_t i = 0; i < n; ++i) meanActual += y[i];
    //meanActual /= n;
    for (size_t i = 0; i < count; ++i) {
        //double predicted = A * std::exp(-N / x[i]) + C;
        //sse += (y[i] - predicted) * (y[i] - predicted);
        //ssTot += (y[i] - meanActual) * (y[i] - meanActual);
        const double error = y[i] - (A * std::exp(-N / x[i]) + C);
        sse += error * error;
        const double delta = y[i] - meanActual;
        totalVariation += delta * delta;
    }
    double rmse = std::sqrt(sse / count);
    //double r_sq = (ssTot == 0.0 ? std::numeric_limits<double>::quiet_NaN() : (1.0 - (sse / ssTot)));
    double r_sq = totalVariation > 0.0 ? 1.0 - sse / totalVariation : std::numeric_limits<double>::quiet_NaN();
    return { A,N,C,sse,rmse,r_sq };
}
// Minimize the fit error over N in [a, b] by golden-section search.
//
// Each pass discards a fixed fraction (1 - 1/phi) of the bracket and
// reuses one of the two interior evaluations, so this costs exactly
// one call to fitForN per iteration and needs no step size at all.
Fit goldenSectionSearch(const std::vector<double>& x, const std::vector<double>& y, double lower, double upper, double tolerance) {
    // 1/phi = 0.6180339887...
    //const double invPhi = (std::sqrt(5.0) - 1.0) / 2.0;
    constexpr double inversePhi = 0.6180339887498948482;

    double leftInterior = upper - inversePhi * (upper - lower);
    double rightInterior = lower + inversePhi * (upper - lower);
    Fit leftFit = fitForN(x, y, leftInterior);
    Fit rightFit = fitForN(x, y, rightInterior);

    while (upper - lower > tolerance) {
        if (leftFit.sse < rightFit.sse) {
            upper = rightInterior;
            rightInterior = leftInterior;
            rightFit = leftFit;
            leftInterior = upper - inversePhi * (upper - lower);
            leftFit = fitForN(x, y, leftInterior);
        }
        else {
            lower = leftInterior;
            leftInterior = rightInterior;
            leftFit = rightFit;
            rightInterior = lower + inversePhi * (upper - lower);
            rightFit = fitForN(x, y, rightInterior);
        }
    }
    return fitForN(x, y, 0.5 * (lower + upper));
}
void fitExpCurve(std::ifstream& fi) {
    //const std::vector<double> x = { 1,2,3,4,5,6,7,8,9,10,11,12 };
    //std::vector<double> y(12, 0.0);
    //std::vector<double> maxy(12, 0.0);
    //const double minN = 0.01;
    //const double maxN = 10.0;
    //const double tolerance = 1e-9;
    //std::string l;
    //size_t beg{}, sep{};
    //Fit temps[15]{};
    //std::getline(fi, l);
    //for (int b = 0; b < 15; ++b) {
    //    std::getline(fi, l);
    //    sep = l.find(',');
    //    for (int t = 0; t < 12; ++t) {
    //        beg = sep + 1;
    //        sep = l.find(',', beg);
    //        y[t] = std::stod(l.substr(beg, sep - beg));
    //    }
    //    maxy[0] = y[0];
    //    std::getline(fi, l);
    //    sep = 1;
    //    for (int t = 1; t < 12; ++t) {
    //        beg = sep + 1;
    //        sep = l.find(',', beg);
    //        maxy[t] = std::stod(l.substr(beg, sep - beg));
    //    }
    //    Fit current = goldenSectionSearch(x, y, minN, maxN, tolerance);
    //    Fit maximums = goldenSectionSearch(x, maxy, minN, maxN, tolerance);
    //    if (b < 9) std::cout << "Board  #";
    //    else std::cout << "Board #";
    //    std::cout << b + 1 << ": y = " << std::setw(8) << current.A << " * exp(-" << std::setw(8) << current.N << " / x) + " << std::setw(8) << current.C
    //        << "    SSE = " << std::setw(8) << current.sse << " RMSE = " << std::setw(8) << current.rmse << " R^2 = " << std::setw(8) << current.r_sq << "\n";
    //    std::cout << "      max: y = " << std::setw(8) << maximums.A << " * exp(-" << std::setw(8) << maximums.N << " / x) + " << std::setw(8) << maximums.C
    //        << "    SSE = " << std::setw(8) << maximums.sse << " RMSE = " << std::setw(8) << maximums.rmse << " R^2 = " << std::setw(8) << maximums.r_sq << "\n";
    //}
    const std::vector<double> minutes{ 1,2,3,4,5,6,7,8,9,10,11,12 };
    constexpr double minimumN = 0.01;
    constexpr double maximumN = 10.0;
    constexpr double tolerance = 1e-9;
    std::string line;
    std::getline(fi, line); // input heading

    for (int board = 0; board < 15 && std::getline(fi, line); ++board) {
        std::vector<double> current;
        std::size_t start = line.find(',');
        while (start != std::string::npos && current.size() < minutes.size()) {
            const std::size_t end = line.find(',', ++start);
            current.push_back(std::stod(line.substr(start, end - start)));
            start = end;
        }
        if (current.size() != minutes.size() || !std::getline(fi, line))
            break;

        std::vector<double> maximum{current.front()};
        start = 1; // preserve the first reading, matching your input format
        while (start != std::string::npos && maximum.size() < minutes.size()) {
            const std::size_t end = line.find(',', ++start);
            maximum.push_back(std::stod(line.substr(start, end - start)));
            start = end;
        }
        if (maximum.size() != minutes.size())
            break;

        const Fit currentFit = goldenSectionSearch(minutes, current, minimumN, maximumN, tolerance);
        const Fit maximumFit = goldenSectionSearch(minutes, maximum, minimumN, maximumN, tolerance);
        std::cout << "Board " << board + 1 << ": y = " << currentFit.A << " * exp(-" << currentFit.N << " / x) + "
                  << currentFit.C << "    RMSE = " << currentFit.rmse << " R^2 = " << currentFit.r_sq << '\n';
        std::cout << "      max: y = " << maximumFit.A << " * exp(-" << maximumFit.N << " / x) + " << maximumFit.C
                  << "    RMSE = " << maximumFit.rmse << " R^2 = " << maximumFit.r_sq << '\n';

        std::vector<cv::Point2d> observations;
        std::vector<cv::Point2d> maximumObservations;
        observations.reserve(minutes.size());
        maximumObservations.reserve(minutes.size());
        for (std::size_t i = 0; i < minutes.size(); ++i) {
            observations.emplace_back(minutes[i], current[i]);
            maximumObservations.emplace_back(minutes[i], maximum[i]);
        }
        PlotView plot("expfitwindow");
        plot.setTitle("Board " + std::to_string(board + 1) + " temperature fits (any key: next)");
        plot.addPlot(observations, [currentFit](double minute) { return currentFit.eval(minute); },
                     {cv::Scalar(255, 220, 0), cv::Scalar(0, 255, 0), cv::Scalar(0, 0, 220)});
        plot.addPlot(maximumObservations, [maximumFit](double minute) { return maximumFit.eval(minute); },
                     {cv::Scalar(255, 80, 255), cv::Scalar(255, 255, 0), cv::Scalar(0, 0, 140)});
        plot.setShowDataLabels(true);
        if (plot.goModal() == 27)
            break;
    }
}

//Ingest CSV data, assume rectangular matrix of doubles. Ignores rows that don't start with a number.
//Tests reading CSV data and displaying the information in our OpenCV window handler (soon to move to Qt)
void procData(std::ifstream& fi) {

    //First, open the CSV file and gather matrix dimensions
    size_t cols{}, rows{};
    cv::Mat data, out;
    std::string l;
    size_t beg{}, sep{};
    do {
        std::getline(fi, l);
        if (std::isdigit(l[0])) {
            beg = sep = 0;
            rows++;
            size_t currentrowcols{};
            while (sep != std::string::npos) {
                sep = l.find(',', beg);
                if (sep != std::string::npos) beg = sep + 1;
                currentrowcols++;
            }
            if (currentrowcols > cols) cols = currentrowcols;
        }
    } while (fi);

    //Got the dimensions, now read in the actual data
    data.create((int)rows, (int)cols, CV_32FC1);
    fi.clear();
    fi.seekg(0);
    int r{}, c{};
    float val;
    do {
        std::getline(fi, l);
        if (std::isdigit(l[0])) {
            beg = sep = 0;
            while (sep != std::string::npos) {
                sep = l.find(',', beg);
                if (sep == std::string::npos)
                    val = std::stof(l.substr(beg));
                else {
                    val = std::stof(l.substr(beg, sep - beg));
                    beg = sep + 1;
                }
                data.at<float>(r, c) = val;
                c++;
            }
            r++;
            c = 0;
        }
    } while (fi);

    //Got the raw data, need to convert to displayable image
    cv::normalize(data, out, 0.0, 255.0, cv::NORM_MINMAX, CV_8UC1);

    //Operate the OpenCV window handler, which includes multiple zoom levels with undo/redo and colorizing grayscale with an optional spectrum output
    ImageView w;
    w.setTitle("Modeless Example");
    //w.setMouseInputProcessing(true, true);
    w.setMouseInputProcessing(true, false);

    HistoView h;
    //h.setMouseInputProcessing(true,true);
    h.setMouseInputProcessing(true, false);
    h.setTitle("Histogram View");

    // A compact model-vs-observation example for PlotView. The first CSV
    // row is treated as y(x), with x equal to its sample index.
    std::vector<cv::Point2d> plotSamples;
    if (data.rows > 0) {
        for (int column = 0; column < data.cols; ++column)
            plotSamples.emplace_back(column, data.at<float>(0, column));
    }
    double meanX{}, meanY{};
    for (const auto& sample : plotSamples) {
        meanX += sample.x;
        meanY += sample.y;
    }
    if (!plotSamples.empty()) {
        meanX /= plotSamples.size();
        meanY /= plotSamples.size();
    }
    double numerator{}, denominator{};
    for (const auto& sample : plotSamples) {
        numerator += (sample.x - meanX) * (sample.y - meanY);
        denominator += (sample.x - meanX) * (sample.x - meanX);
    }
    const double slope = denominator > 0.0 ? numerator / denominator : 0.0;
    const double intercept = meanY - slope * meanX;
    PlotView p;
    p.setTitle("Data / model plot");
    p.setData(plotSamples);
    p.setModel([slope, intercept](double x) {return slope * x + intercept; });

    //std::cout << "Testing ImageView goModal()..." << std::flush;
    //std::cout << "key pressed on exit: " << w.goModal(out) << "\nNow wait a couple seconds for modeless test...\n";
    //std::this_thread::sleep_for(std::chrono::seconds(2));
    w.startModeless(out);
    w.associateRawData(&data);
    int kk = -1;
    int colormap = 2;
    bool reverse = false;
    bool showHisto = false;
    bool showPlot = false;
    bool histoBack = false;
    cv::Scalar fgc;
    int thickness = 0;
    while (kk != 27) {
        kk = w.updateModeless();
        h.updateModeless(w);
        p.updateModeless(false);
        if (kk != -1) {
            if (kk == 'A') w.setKeepAspect(!w.isKeepAspect());
            else if (kk == 'p') {
                size_t ctr{};
                do {
                    //std::cout << ctr + 1 << ".  ";
                    //ppRect(std::cout, w.getCurrentLeftSelectRect()) << "\n";
                    std::cout << ctr + 1 << ". " << w.getCurrentLeftSelectRect() << "\n";
                    ++ctr;
                } while (w.undoLeft());
                if (ctr > 0) std::cout << w.getCurrentLeftSelectRect() << "\n";
                while (w.redoLeft());
            }
            else if (kk == 26) w.undoLeft();
            else if (kk == 25) w.redoLeft();
            else if (kk == 'C') {
                w.setViewInColor(!w.isViewInColor());
            }
            else if (kk == 'c') {
                colormap = (colormap + 1) % cv::COLORMAP_DEEPGREEN;
                w.setSpectrumColorMap(colormap, reverse);
            }
            else if (kk == 'R') {
                reverse = !reverse;
                w.setSpectrumColorMap(colormap, reverse);
            }
            else if (kk == 'S') {
                w.setShowValueSpectrum(!w.isShowingValueSpectrum());
            }
            else if (kk == 'h' && !showHisto) {
                h.goModal(w);
            }
            else if (kk == 'H') {
                if (showHisto = !showHisto)
                    h.startModeless(w);
                else h.endModeless();
            }
            else if (kk == 'b' && showHisto) {
                histoBack = !histoBack;
                if (histoBack) h.setBackgroundColor(cv::Scalar(64, 64, 64));
                else h.setBackgroundColor();
            }
            else if (kk == 'f' && showHisto) {
                fgc += {0, 30, 30};
                h.setSolidForegroundColor(fgc);
            }
            else if (kk == 't' && showHisto) {
                thickness = (thickness + 2) % 25;
                h.setThickness(thickness+1);
            }
            else if (kk == 'd' && showHisto) {
                h.drawConnectingLines(!h.isConnectedByLines());
            }
            else if (kk == 'M') {
                if (showPlot = !showPlot) p.startModeless();
                else p.endModeless();
            }
            else if (kk == 'G' && showPlot) {
                p.setShowCursorGuides(true);
            }
            else if (kk == 'g' && showPlot) {
                p.setShowCursorGuides(false);
            }
            else if (kk == 'i' && showHisto) {
                h.setColorSelectedRange(!h.isColoringSelectedRange());
            }
            else if (kk == 'x' && showHisto) {
                if (showHisto)
                    h.clearSelections();
                w.clearRightSelection();
            } else if (kk == 'v') {
                w.printRawSelectionStatistics(std::cout);
            }
            else if (kk == '1' && showHisto) {
                h.setSelectionBehavior(HistoView::SelectionBehavior::AutoIntensity);
            }
            else if (kk == '2' && showHisto) {
                h.setSelectionBehavior(HistoView::SelectionBehavior::IntensityHysteresis);
            }
            else if (kk == '3' && showHisto) {
                h.setSelectionBehavior(HistoView::SelectionBehavior::PopulationThreshold);
            }
            else if (kk == '4' && showHisto) {
                h.setSelectionBehavior(HistoView::SelectionBehavior::PopulationHysteresis);
            }
            else if (kk == '5' && showHisto) {
                h.setSelectionBehavior(HistoView::SelectionBehavior::BoxHysteresis);
            }

            else if (kk == ' ') {
                std::cout << "colormap: ";
                if (reverse) std::cout << "Reverse ";
                ppColormap(std::cout, colormap) << "=" << colormap << "\n";
                std::cout << "Selection: " << w.getCurrentLeftSelectRect() << "\n";
            }
            else if (kk == '?') {
                std::cout << "Window Commands:\n";
                std::cout << "A - Toggle keeping aspect ratio of selection\n";
                std::cout << "p - Print the contents of the undo and redo selection rectangle stacks\n";
                std::cout << "Ctrl-Z - Undo zoom\n";
                std::cout << "Ctrl-Y - Redo zoom\n";
                std::cout << "C - Toggles false-color image\n";
                std::cout << "c - Iterates through false-color spectrum mappings\n";
                std::cout << "R - Toggles false-color spectrum reverse mappings\n";
                std::cout << "S - Toggles showing false-color spectrum on side\n";
                std::cout << "M - Toggle data/model plot; G/g - show/hide its cursor guides\n";
                std::cout << "With histogram open: 1 intensity auto (click threshold, drag band); 2 intensity band; 3 population threshold; 4 population band; 5 box band\n";
                std::cout << "i flips selected-range coloring; x clears all selections\n";
                std::cout << "v prints raw statistics for the right selection, or the current viewport\n";
                std::cout << "Escape - Quits\n";
            }
            else w.setTitle("Modeless Example: Key=" + std::to_string(kk));
        }
    }
    w.endModeless();
    h.endModeless();
    p.endModeless();
    std::cout << "\n";
}

int main(int argc, char**argv)
{
    if (argc < 2) {
        std::cout << "Need to specify the data file with path.  -v as second option executes fitExpCurve instead.\n";
        return 1;
    }
	bool execFitExpCurve = argc>2 && argv[2][0]=='-' && argv[2][1]=='v';
    std::ifstream fi(argv[1]);
    if (fi) {
		if(execFitExpCurve) fitExpCurve(fi);
        else                procData(fi);
    }

    return 0;
}

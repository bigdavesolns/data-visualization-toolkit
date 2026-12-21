#include "DifferentialImageTransform.h"

#include <algorithm>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

cv::Mat DifferentialImageTransform(cv::Mat img, int g, int k, unsigned char t, bool saturate) {
    cv::Rect r[4];
    cv::Point2f wpts[6];
    cv::Mat gimg, tmp[2];
    if (g < 1)
        g = 1;
    if ((g % 2) == 0)
        g++;
    if (k < 0)
        k = 0;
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
    else
        cv::threshold(gimg, tmp[1], t, 255, cv::THRESH_BINARY);
    if (saturate) {
        cv::normalize(tmp[1], tmp[0], 0, 255, cv::NORM_MINMAX);
        return tmp[0];
    }
    return tmp[1];
}

cv::Mat manualDIT(cv::Mat img, int& g, int& k, unsigned char& t) {
    if (g < 1)
        g = 1;
    if ((g % 2) == 0)
        g++;
    if (k < 0)
        k = 0;
    const int glim = 251;
    const int klim = std::min(img.cols, img.rows) - 1;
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
                cv::setWindowTitle("mandit", "Manual DIT: [g=" + std::to_string(g) + ", k=" + std::to_string(k) +
                    ", t=" + std::to_string((unsigned int)t) + "]");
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
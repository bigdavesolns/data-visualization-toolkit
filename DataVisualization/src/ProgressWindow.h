#pragma once

#include <string>

#include "FloatingWindow.h"

// The progress indicator: centred text with a percentage, and under it an outlined bar that fills with a solid colour.
//
//                    k-means: 8 classes  42%
//                 [##########              ]
//
// An aborted operation shows as "k-means: 8 classes  42%: ABORTED", the word and the bar in bright red (setAborted).
//
// The indicator for work inside the views; ConsoleProgress is its counterpart on the console (see Progress.h).
//
// Every view has one (ViewBase::progressBox), centred over its content and hidden until an operation needs it; see
// ViewBase::runWithProgress and showProgress. The text follows the TextWindow rules (several lines with '\n', wrapped
// when wide), and its colour, the backing and the border are set the same way. The user cannot hide it: neither a
// right click nor the backtick has any effect on it.
class ProgressWindow : public TextWindow {
public:
    explicit ProgressWindow(Dock dock = Dock::Center);

    void setLabel(const std::string& text); // the text, without the percentage
    const std::string& getLabel() const noexcept {
        return label;
    }
    void setFraction(double fraction); // 0 (empty) .. 1 (full)
    double getFraction() const noexcept {
        return fraction;
    }
    void setAborted(bool aborted); // the red look; the fraction stays where it was
    bool isAborted() const noexcept {
        return aborted;
    }
    void setShowPercentage(bool show); // after the text (on by default)
    void setBarSize(cv::Size size);    // the outline, in pixels; narrower when the view is
    void setBarColor(cv::Scalar bgr);
    void setBarOutlineColor(cv::Scalar bgr);
    void setAbortedColor(cv::Scalar bgr); // the word and the bar

    // --- FloatingWindow -------------------------------------------------------------------------------------------
    bool hasContent() const override;
    cv::Size measure(int maximumWidth) const override;
    void drawContent(cv::Mat& image, const cv::Rect& box) const override;

private:
    void refreshText();

    std::string label;
    double fraction{ 0.0 };
    bool aborted{ false };
    bool showPercentage{ true };
    cv::Size barSize{ 300, 16 };
    cv::Scalar barColor{ 255, 170, 70 }; // blue
    cv::Scalar outlineColor{ 210, 210, 210 };
    cv::Scalar abortedColor{ 40, 40, 255 }; // bright red
};
#pragma once

#include <opencv2/core.hpp>

// Differential Image Transform (DIT): an edge / texture map of an 8-bit image.
//
// The image is Gaussian-blurred with a g x g kernel (g is made odd and at least 1). With an offset k > 0, every pixel
// is compared with its neighbours k pixels to the right, below, and diagonally; the largest absolute difference is
// kept, shifted back to cover the whole frame, and thresholded at t (values above t become 255, the rest 0). With
// k = 0 the blurred image itself is thresholded. 'saturate' stretches the result to the full 0..255 range.
cv::Mat DifferentialImageTransform(cv::Mat img, int g, int k, unsigned char t, bool saturate = true);

// Interactive DIT explorer in its own window ("mandit"), with its own key loop; returns the last transform shown.
// g, k and t are updated in place, so the caller keeps the settings chosen.
//   G / g  blur kernel +2 / -2 (odd, 1..251)      K / k  offset +1 / -1
//   T / t  threshold +1 / -1                       s      toggle saturation
//   space  toggle original / transform              Esc    close
cv::Mat manualDIT(cv::Mat img, int& g, int& k, unsigned char& t);
#pragma once
#include <algorithm>
#include <ostream>
#include <sstream>
#include <string>

#include <opencv2/imgproc.hpp>

inline cv::Rect normrect(const cv::Point& a, const cv::Point& b) {
    return cv::Rect(cv::Point(std::min(a.x, b.x), std::min(a.y, b.y)), cv::Point(std::max(a.x, b.x), std::max(a.y, b.y)));
}
inline cv::Rect normrect(const cv::Rect& r) { return normrect(r.tl(), r.br()); }
inline cv::Rect normrect(const cv::Point& point, const cv::Size& size) { return normrect(point, cv::Rect(point, size).br()); }
inline cv::Rect normrect(const cv::Point& point, int x, int y) { return normrect(point, cv::Point(x, y)); }

inline std::ostream& operator<<(std::ostream& os, const cv::Point& p) { return os << "(" << p.x << "," << p.y << ")"; }
inline std::ostream& operator<<(std::ostream& os, const cv::Size& s) { return os << "[" << s.width << "x" << s.height << "]"; }
inline std::ostream& operator<<(std::ostream& os, const cv::Rect& r) { return os << r.tl() << "-" << r.br() << " " << r.size(); }
template<typename T> inline std::string toString(const T& value) { std::ostringstream stream; stream << value; return stream.str(); }
inline cv::Size toSize(const cv::Mat& image) { return { image.cols, image.rows }; }

inline std::ostream& ppColormap(std::ostream& os, int colormap) {
    switch (colormap) {
    case cv::COLORMAP_AUTUMN:            os << "Autumn"; break;
    case cv::COLORMAP_BONE:              os << "Bone"; break;
    case cv::COLORMAP_JET:               os << "Jet"; break;
    case cv::COLORMAP_WINTER:            os << "Winter"; break;
    case cv::COLORMAP_RAINBOW:           os << "Rainbow"; break;
    case cv::COLORMAP_OCEAN:             os << "Ocean"; break;
    case cv::COLORMAP_SUMMER:            os << "Summer"; break;
    case cv::COLORMAP_SPRING:            os << "Spring"; break;
    case cv::COLORMAP_COOL:              os << "Cool"; break;
    case cv::COLORMAP_HSV:               os << "HSV"; break;
    case cv::COLORMAP_PINK:              os << "Pink"; break;
    case cv::COLORMAP_HOT:               os << "Hot"; break;
    case cv::COLORMAP_PARULA:            os << "Parula"; break;
    case cv::COLORMAP_MAGMA:             os << "Magma"; break;
    case cv::COLORMAP_INFERNO:           os << "Inferno"; break;
    case cv::COLORMAP_PLASMA:            os << "Plasma"; break;
    case cv::COLORMAP_VIRIDIS:           os << "Viridis"; break;
    case cv::COLORMAP_CIVIDIS:           os << "Cividis"; break;
    case cv::COLORMAP_TWILIGHT:          os << "Twilight"; break;
    case cv::COLORMAP_TWILIGHT_SHIFTED:  os << "Twilight Shifted"; break;
    case cv::COLORMAP_TURBO:             os << "Turbo"; break;
    case cv::COLORMAP_DEEPGREEN:         os << "DeepGreen"; break;
    default:                             os << "Unknown (" << colormap << ')'; break;
    }

    return os;
}

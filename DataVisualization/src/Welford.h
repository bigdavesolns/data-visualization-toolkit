#pragma once

#include <vector>
#include <cmath>

/*===========================================================
  Scalar Welford (LayerNorm, BatchNorm, general stats)
===========================================================*/

class WelfordScalar {
public:
    void reset() {
        n_ = 0;
        mean_ = 0;
        M2_ = 0;
        c_M2_ = 0;
    }

    void addSample(double x) {
        ++n_;
        double xa = static_cast<double>(x);

        double delta = xa - mean_;
        mean_ += delta / static_cast<double>(n_);
        double delta2 = xa - mean_;

        // Neumaier compensation on M2
        double incr = delta * delta2;
        double t = M2_ + incr;
        if (std::abs(M2_) >= std::abs(incr))
            c_M2_ += (M2_ - t) + incr;
        else
            c_M2_ += (incr - t) + M2_;
        M2_ = t;
    }

    void merge(const WelfordScalar& other) {
        if (other.n_ == 0) return;
        if (n_ == 0) { *this = other; return; }

        double delta = other.mean_ - mean_;
        std::size_t total = n_ + other.n_;

        M2_ += other.M2_
            + delta * delta
            * static_cast<double>(n_)
            * static_cast<double>(other.n_)
            / static_cast<double>(total);

        c_M2_ += other.c_M2_;

        mean_ =
            (mean_ * static_cast<double>(n_)
                + other.mean_ * static_cast<double>(other.n_))
            / static_cast<double>(total);

        n_ = total;
    }

    std::size_t count() const { return n_; }

    double mean() const { return mean_; }

    double variance_population() const {
        return (n_ > 0) ? (M2_ + c_M2_) / static_cast<double>(n_) : double(0);
    }

    double variance_sample() const {
        return (n_ > 1) ? (M2_ + c_M2_) / static_cast<double>(n_ - 1) : double(0);
    }

    double stddev_population() const {
        return std::sqrt(variance_population());
    }

    double stddev_sample() const {
        return std::sqrt(variance_sample());
    }

private:
    std::size_t n_ = 0;
    double mean_ = 0;
    double M2_ = 0;
    double c_M2_ = 0;
};

#pragma once

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

#include "../utils/constants.h"
#ifdef LIBRPA_USE_FFTW
#include "fftw_spatial_fft.h"
#endif
#include "matrix3.h"
#include "vector3_order.h"

namespace librpa_int
{
// Batched radix-2 FFT for a real Bravais-grid field. Vectorize across
// independent matrix elements, keeping the whole tile in private scratch.
class RealFFTGrid
{
    using Cell = std::array<int, 3>;
    struct Butterfly
    {
        int a, b;
        double re, im;
    };
    struct Mode
    {
        int q, minus_q;
    };
#ifdef LIBRPA_USE_FFTW
    std::unique_ptr<FFTWSpatialFFT> plan;
#endif
    Cell dims;
    std::vector<Butterfly> steps;
    std::vector<Mode> modes;
    std::vector<int> reverse;
    static constexpr int width = 32;

    int index(const Cell &v) const
    {
        int n = 0;
        for (int d = 0; d < 3; ++d) n = n * dims[d] + (v[d] % dims[d] + dims[d]) % dims[d];
        return n;
    }

public:
    RealFFTGrid(Cell shape, const Matrix3 &lat, const std::vector<Vector3_Order<double>> &qs)
        : dims(shape)
    {
        int size = 1;
        for (int n : dims)
        {
            if (n <= 0 || n > 4096 / size) return;
            size *= n;
        }
        if (size != int(qs.size())) return;
        std::vector<bool> seen(size);
        for (const auto &q : qs)
        {
            const auto f = (lat * q).to_array();
            Cell k;
            for (int d = 0; d < 3; ++d)
            {
                const double x = f[d] * dims[d];
                if (!std::isfinite(x) || std::abs(x) > 1.e8 || std::abs(x - std::round(x)) > 1.e-12)
                    return;
                k[d] = int(std::round(x));
            }
            const int i = index(k);
            if (seen[i]) return;
            seen[i] = true;
            modes.push_back({i, index({-k[0], -k[1], -k[2]})});
        }

#ifdef LIBRPA_USE_FFTW
        plan = std::make_unique<FFTWSpatialFFT>(FFTWSpatialFFT::Kind::real_r_to_q, dims, lat, qs);
        if (plan->available()) return;
#endif
        for (int n : dims) if (n & (n - 1)) return;
        reverse.resize(size);
        for (int i = 0; i < size; ++i) reverse[i] = i;
        int stride = 1;
        for (int d = 2; d >= 0; --d)
        {
            for (int i = 0; i < size; ++i)
            {
                int a = i / stride % dims[d], b = 0;
                for (int bit = 1; bit < dims[d]; bit *= 2) b = 2 * b + ((a & bit) != 0);
                reverse[i] += (b - a) * stride;
            }
            for (int h = 1; h < dims[d]; h *= 2)
                for (int i = 0; i < size; ++i)
                {
                    const int j = i / stride % (2 * h);
                    if (j >= h) continue;
                    const double angle = TWO_PI * j / (2 * h);
                    steps.push_back({i, i + h * stride, std::cos(angle), std::sin(angle)});
                }
            stride *= dims[d];
        }
    }

    bool uses_fftw() const
    {
#ifdef LIBRPA_USE_FFTW
        return plan && plan->available();
#else
        return false;
#endif
    }
    std::size_t scratch_bytes() const
    {
#ifdef LIBRPA_USE_FFTW
        return plan ? plan->scratch_bytes() : 0;
#else
        return 0;
#endif
    }
    bool available() const { return uses_fftw() || !reverse.empty(); }

    // Consume an exclusively owned, complete R grid. For a real field the
    // +/-q pair needs two real planes: Re at the smaller index, Im of that
    // same mode at the larger index. Self-inverse modes need only Re.
    bool execute(const std::vector<Vector3_Order<int>> &cells, std::vector<double *> &data,
                 int elements, int threads, double spin, double *scratch) const
    {
        const int n = available() ? modes.size() : 0;
        if (!n || int(cells.size()) != n) return false;
        std::vector<double *> planes(n, nullptr);
        for (int i = 0; i < n; ++i)
        {
            const auto v = cells[i].to_array();
            for (int d = 0; d < 3; ++d)
                if (v[d] < -dims[d] || v[d] > dims[d]) return false;
            const int r = index(v);
            if (planes[r]) return false;
            planes[r] = data[i];
        }
#ifdef LIBRPA_USE_FFTW
        if (uses_fftw())
        {
            std::vector<FFTWSpatialFFT::RealPlanes> dst;
            dst.reserve(n);
            for (auto [i, j] : modes)
                dst.push_back({i <= j ? planes[i] : nullptr, i < j ? planes[j] : nullptr});
            if (!plan->r_to_q_packed(cells, data, dst, elements, spin)) return false;
            data.swap(planes);
            return true;
        }
#endif
        data.swap(planes);
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int e = 0; e < elements; e += width)
        {
            const int len = std::min(width, elements - e);
            auto *re = scratch + omp_get_thread_num() * 2 * width * n;
            auto *im = re + n * width;
            std::fill_n(im, n * width, 0.);
            for (int r = 0; r < n; ++r) std::copy_n(data[r] + e, len, re + reverse[r] * width);
            for (const auto &step : steps)
            {
                const int a = step.a * width, b = step.b * width;
#pragma omp simd
                for (int k = 0; k < len; ++k)
                {
                    const double x = step.re * re[b + k] - step.im * im[b + k];
                    const double y = step.im * re[b + k] + step.re * im[b + k];
                    re[b + k] = re[a + k] - x;
                    im[b + k] = im[a + k] - y;
                    re[a + k] += x;
                    im[a + k] += y;
                }
            }
            for (auto mode : modes)
            {
                const int i = mode.q, j = mode.minus_q;
                if (i > j) continue;
                for (int k = 0; k < len; ++k) data[i][e + k] = spin * re[i * width + k];
                if (i != j)
                    for (int k = 0; k < len; ++k) data[j][e + k] = spin * im[i * width + k];
            }
        }
        return true;
    }

    void unpack(const std::vector<double *> &data, int elements, int start, int count, int stride,
                int threads, std::complex<double> *out) const
    {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int k = 0; k < count; ++k)
        {
            const auto [i, j] = modes[start + k];
            const double *a = data[std::min(i, j)], *b = data[std::max(i, j)];
            const double sign = i == j ? 0. : (i < j ? 1. : -1.);
            for (int e = 0; e < elements; ++e) out[k * stride + e] = {a[e], sign * b[e]};
        }
    }
};
}  // namespace librpa_int

#pragma once

#include <complex>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../mpi/base_blacs.h"

#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
#include <ddla/ddla_vector.h>
#endif

namespace librpa_int::chi0_q_batch
{
// Reuse the dataset's device and stream. Only the host input and output cross
// the device boundary per window. The intermediate stays on the device.
class DeviceProjection
{
    using Z = std::complex<double>;
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
    ddla::DdlaHandle_t handle;
    int n, m, capacity;
    bool expand;
    ddla::vector<Z> storage;
    ddla::vector<Z *> pointers;
    Z *x, *u, *y;

    DeviceProjection(ddla::DdlaHandle_t h, int large, int small, int batch, bool unfold)
        : handle(h), n(large), m(small), capacity(batch), expand(unfold), storage(h), pointers(h)
    {
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(handle));
        const std::size_t in = expand ? m * m : n * n, out = expand ? n * n : m * m;
        const std::size_t rect = m * n;
        storage.resize(capacity * (in + out + 2 * rect));
        x = storage.data();
        u = x + in * capacity;
        Z *tmp = u + rect * capacity;
        y = tmp + rect * capacity;
        std::vector<Z *> addresses(4 * capacity);
        for (int k = 0; k < capacity; ++k)
        {
            addresses[k] = x + k * in;
            addresses[k + capacity] = u + k * rect;
            addresses[k + 2 * capacity] = tmp + k * rect;
            addresses[k + 3 * capacity] = y + k * out;
        }
        pointers.resize(addresses.size());
        copy(pointers.data(), addresses.data(), addresses.size() * sizeof(Z *));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
    }

    void copy(void *dst, const void *src, std::size_t bytes)
    {
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle, dst, src, bytes));
    }

public:
    static std::unique_ptr<DeviceProjection> create(const BlacsCtxtHandler &grid, int n, int m,
                                                    int batch, bool expand)
    {
        auto h = grid.ddla_handle;
        if (!h || ddla::ddlaGetBackend(h) != ddla::DdlaBackend::GPU) return {};
        return std::unique_ptr<DeviceProjection>(new DeviceProjection(h, n, m, batch, expand));
    }

    void run(const Z *const *matrices, const Z *in, Z *out, int count)
    {
        if (!count) return;
        const std::size_t rect = m * n;
        copy(x, in, sizeof(Z) * count * (expand ? m * m : n * n));
        for (int k = 0; k < count; ++k) copy(u + k * rect, matrices[k], sizeof(Z) * rect);
        auto a = pointers.data(), b = a + capacity, t = b + capacity, c = t + capacity;
        // DDLA sees row-major storage as transposed column-major matrices.
        // Reverse the operands in each product, keeping the adjoint on U.
        if (expand)
        {
            // T = Wc U, Y = U^H T
            ddla::gemmBatched<Z>(handle, 'N', 'N', n, m, m, Z(1), b, n, a, m, Z(0), t, n, count);
            ddla::gemmBatched<Z>(handle, 'N', 'C', n, n, m, Z(1), t, n, b, n, Z(0), c, n, count);
        }
        else
        {
            // T = U chi0, Y = T U^H
            ddla::gemmBatched<Z>(handle, 'N', 'N', n, m, n, Z(1), a, n, b, n, Z(0), t, n, count);
            ddla::gemmBatched<Z>(handle, 'C', 'N', m, m, n, Z(1), b, n, t, n, Z(0), c, m, count);
        }
        copy(out, y, sizeof(Z) * count * (expand ? n * n : m * m));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle));
    }
#else
public:
    static std::unique_ptr<DeviceProjection> create(const BlacsCtxtHandler &, int, int, int, bool)
    {
        return {};
    }
    void run(const Z *const *, const Z *, Z *, int) { throw std::logic_error("No GPU backend"); }
#endif
};
}  // namespace librpa_int::chi0_q_batch

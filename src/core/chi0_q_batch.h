#pragma once

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <map>
#include <vector>

#include "../io/global_io.h"
#include "../math/lapack_connector.h"
#include "../math/matrix3.h"
#include "../math/real_fft_grid.h"
#include "../mpi/base_blacs.h"
#include "../utils/constants.h"
#include "atomic_basis.h"
#include "abf_q_gpu.h"
#include "../math/matrix_m.h"
#include <set>
#include "ri.h"

namespace librpa_int::chi0_q_batch
{
using Z = std::complex<double>;
using Q = Vector3_Order<double>;
using RealBlocks = std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>>;
using QBlocks = std::map<Q, atom_mapping<ComplexMatrix>::pair_t_old>;

struct Block
{
    int i, j, owner;
    int input_offset, output_offset;
    std::vector<Vector3_Order<int>> cells;
    std::vector<double *> values;
    bool fft = false;
};

// Each source owns complete (I,J) blocks. Within each MPI message q is
// the slow index, followed by that source's blocks in dispatch order.
struct Layout
{
    std::vector<int> size, base;
    int total = 0;

    explicit Layout(int p) : size(p), base(p) {}
    int add(int rank, int count)
    {
        const int offset = size[rank];
        size[rank] += count;
        total += count;
        return offset;
    }
};

struct Exchange
{
    std::vector<int> send, start, recv, offset;

    Exchange(const Layout &blocks, int rank, const std::vector<int> &first)
        : send(blocks.size.size()), start(send.size()), recv(send.size()), offset(send.size())
    {
        const int local = first[rank + 1] - first[rank];
        for (std::size_t r = 0; r < send.size(); ++r)
        {
            send[r] = (first[r + 1] - first[r]) * blocks.size[rank];
            start[r] = first[r] * blocks.size[rank];
            recv[r] = local * blocks.size[r];
            offset[r] = local * blocks.base[r];
        }
    }
};

constexpr int tile = 384;

// A panel consists of consecutive matrix elements, not a subset of R.
// The two real rows for a q give Re/Im of the positive, unnormalized FT.
inline void fourier(const Block &b, int elements, const Matrix3 &lat, double spin, const Q *q,
                    int count, int stride, int threads, double *phase, double *scratch, Z *out)
{
    const int nr = static_cast<int>(b.cells.size());
    if (!nr)
    {
        for (int k = 0; k < count; ++k) std::fill_n(out + k * stride, elements, Z{});
        return;
    }
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int k = 0; k < count; ++k)
        for (int r = 0; r < nr; ++r)
        {
            const double a = q[k] * (b.cells[r] * lat) * TWO_PI;
            phase[(2 * k) * nr + r] = spin * std::cos(a);
            phase[(2 * k + 1) * nr + r] = spin * std::sin(a);
        }

#pragma omp parallel for num_threads(threads) schedule(static)
    for (int e = 0; e < elements; e += tile)
    {
        const int width = std::min(tile, elements - e);
        double *panel = scratch + std::size_t(omp_get_thread_num()) * (nr + 2 * count) * tile;
        double *ft = panel + nr * tile;
        for (int r = 0; r < nr; ++r) std::copy_n(b.values[r] + e, width, panel + r * width);
        LapackConnector::gemm('N', 'N', 2 * count, width, nr, 1., phase, nr, panel, width, 0., ft,
                              width);
        for (int k = 0; k < count; ++k)
        {
            const double *real = ft + 2 * k * width;
            Z *dst = out + k * stride + e;
            for (int x = 0; x < width; ++x) dst[x] = Z(real[x], real[width + x]);
        }
    }
}

// Redistribute upper atom pairs to independent q owners, project whole
// matrices, then reverse the redistribution. Expansion swaps the two bases.
struct Projection
{
    const AtomicBasis &src, &dst;
    const BlacsCtxtHandler &grid;
    bool expand;
    int rank, p, workers = 0, cap = 0;
    Layout input, output;
    std::vector<Block> blocks;
    std::vector<const Z *> matrices;
    std::unique_ptr<DeviceProjection> gpu;

    Projection(const AtomicBasis &large, const AtomicBasis &small, const BlacsCtxtHandler &g,
               bool unfold)
        : src(unfold ? small : large), dst(unfold ? large : small), grid(g), expand(unfold),
          rank(g.comm_h().myid), p(g.comm_h().nprocs), input(p), output(p)
    {
    }

    template <class Inspect>
    bool prepare(const std::vector<Q> &qs, const std::map<Q, ComplexMatrix> &u, std::size_t limit,
                 bool device, Inspect inspect, std::size_t fft_bytes = 0)
    {
        const std::size_t n = expand ? dst.nb_total : src.nb_total;
        const std::size_t m = expand ? src.nb_total : dst.nb_total;
        constexpr std::size_t max_bytes = std::size_t(1) << 30;
        if (qs.size() < 2 || qs.size() > 65536 || !m || m > n || n > 8192 ||
            src.n_atoms != dst.n_atoms || src.n_atoms > 256 || p > 65536)
            return false;
        const auto budget = limit ? std::min(limit, max_bytes) : max_bytes;
        const int nq = static_cast<int>(qs.size());
        bool valid = std::set<Q>(qs.begin(), qs.end()).size() == qs.size();
        for (int r = 0; r < p; ++r)
        {
            input.base[r] = input.total;
            output.base[r] = output.total;
            const auto [row, col] = grid.get_pcoord(r);
            for (const auto &[i, j] :
                 dispatch_upper_triangular_tasks(src.n_atoms, r, grid.nprows, grid.npcols, row, col))
            {
                valid = valid && src[i] && src[j] && dst[i] && dst[j];
                blocks.push_back({i, j, r, input.add(r, src[i] * src[j]),
                                  output.add(r, dst[i] * dst[j]), {}, {}});
            }
        }
        for (const auto &q : qs)
        {
            const auto it = u.find(q);
            if (it == u.end() || it->second.nr != int(m) || it->second.nc != int(n))
                valid = false;
            else
                matrices.push_back(it->second.c);
        }
        std::size_t nr = 0;
        valid = valid && inspect(nr) && nr <= 65536;
        workers = valid ? std::min(omp_get_max_threads(), (nq + p - 1) / p) : 0;
        while (workers > 0)
        {
            const std::size_t count = std::min(nq, p * workers);
            const auto elements = count * (input.size[rank] + output.size[rank]) +
                workers * (n * n + m * n + m * m + input.total + output.total);
            const auto doubles = expand ? 0 : 2 * count * nr + workers * tile * (nr + 2 * count);
            if (elements * sizeof(Z) + doubles * sizeof(double) + fft_bytes <= budget) break;
            --workers;
        }
        // Even ranks without atom pairs can own q points.
        const auto &comm = grid.comm_h();
        comm.allreduce(MPI_IN_PLACE, &workers, 1, MPI_MIN);
        if (!workers) return false;
        cap = std::min(nq, p * workers);
        if (device)
        {
            try
            {
                gpu = DeviceProjection::create(grid, n, m, workers, expand);
            }
            catch (const std::exception &e)
            {
                global::ofs_myid << "GPU q batch setup failed: " << e.what() << "\n";
            }
            int ready = gpu != nullptr;
            comm.allreduce(MPI_IN_PLACE, &ready, 1, MPI_MIN);
            if (!ready) gpu.reset();
        }
        return true;
    }

    // Only missing off-diagonal atom blocks are reconstructed. Both
    // triangles of each diagonal block are supplied by its owner.
    void gather(const Z *in, Z *x, int k, int count) const
    {
        const int n = src.nb_total;
        for (const auto &b : blocks)
        {
            const int i0 = src.get_global_index(b.i, 0), j0 = src.get_global_index(b.j, 0);
            const int ni = src[b.i], nj = src[b.j];
            const Z *a = in + count * input.base[b.owner] + k * input.size[b.owner] + b.input_offset;
            for (int i = 0; i < ni; ++i) std::copy_n(a + i * nj, nj, x + (i0 + i) * n + j0);
            if (b.i != b.j)
                for (int j = 0; j < nj; ++j)
                    for (int i = 0; i < ni; ++i)
                        x[(j0 + j) * n + i0 + i] = std::conj(a[i * nj + j]);
        }
    }

    void scatter(const Z *y, Z *out, int k, int count) const
    {
        const int n = dst.nb_total;
        for (const auto &b : blocks)
        {
            const int i0 = dst.get_global_index(b.i, 0), j0 = dst.get_global_index(b.j, 0);
            const int ni = dst[b.i], nj = dst[b.j];
            Z *a = out + count * output.base[b.owner] + k * output.size[b.owner] + b.output_offset;
            for (int i = 0; i < ni; ++i) std::copy_n(y + (i0 + i) * n + j0, nj, a + i * nj);
        }
    }

    void host(const Z *u, const Z *x, Z *tmp, Z *y) const
    {
        const int a = src.nb_total, b = dst.nb_total;
        if (expand)
        {
            LapackConnector::gemm('N', 'N', a, b, a, Z(1), x, a, u, b, Z(0), tmp, b);
            LapackConnector::gemm('C', 'N', b, b, a, Z(1), u, b, tmp, b, Z(0), y, b);
        }
        else
        {
            LapackConnector::gemm('N', 'N', b, a, a, Z(1), u, a, x, a, Z(0), tmp, a);
            LapackConnector::gemm('N', 'C', b, b, a, Z(1), tmp, a, u, a, Z(0), y, b);
        }
    }

    template <class Pack, class Store>
    void run(Pack pack, Store store) const
    {
        const auto &comm = grid.comm_h();
        const int nq = matrices.size(), a = src.nb_total, b = dst.nb_total;
        std::vector<Z> send(cap * input.size[rank]), recv(workers * input.total);
        std::vector<Z> back(workers * output.total), result(cap * output.size[rank]);
        std::vector<Z> x(workers * a * a), y(workers * b * b), tmp(gpu ? 0 : workers * a * b);
        std::vector<int> first(p + 1);
        for (int begin = 0; begin < nq; begin += cap)
        {
            const int count = std::min(cap, nq - begin);
            for (int r = 0; r <= p; ++r) first[r] = r * (count / p) + std::min(r, count % p);
            const int local = first[rank + 1] - first[rank];
            const auto u = matrices.data() + begin + first[rank];
            pack(begin, count, send.data());
            const Exchange forward(input, rank, first), reverse(output, rank, first);
            MPI_Alltoallv(send.data(), forward.send.data(), forward.start.data(), MPI_C_DOUBLE_COMPLEX,
                          recv.data(), forward.recv.data(), forward.offset.data(), MPI_C_DOUBLE_COMPLEX,
                          comm.comm);
#pragma omp parallel for num_threads(workers) schedule(static)
            for (int k = 0; k < local; ++k)
            {
                gather(recv.data(), x.data() + k * a * a, k, local);
                if (!gpu)
                {
                    host(u[k], x.data() + k * a * a, tmp.data() + k * a * b, y.data() + k * b * b);
                    scatter(y.data() + k * b * b, back.data(), k, local);
                }
            }
            if (gpu)
            {
                int ok = 1;
                try
                {
                    gpu->run(u, x.data(), y.data(), local);
                }
                catch (const std::exception &e)
                {
                    global::ofs_myid << "GPU q batch failed: " << e.what() << "\n";
                    ok = 0;
                }
                comm.allreduce(MPI_IN_PLACE, &ok, 1, MPI_MIN);
                if (!ok) throw std::runtime_error("GPU q projection failed on at least one rank");
#pragma omp parallel for num_threads(workers) schedule(static)
                for (int k = 0; k < local; ++k)
                    scatter(y.data() + k * b * b, back.data(), k, local);
            }
            MPI_Alltoallv(back.data(), reverse.recv.data(), reverse.offset.data(), MPI_C_DOUBLE_COMPLEX,
                          result.data(), reverse.send.data(), reverse.start.data(),
                          MPI_C_DOUBLE_COMPLEX, comm.comm);
            store(begin, count, result.data());
        }
    }
};

// A false return leaves both input and output untouched for ScaLAPACK.
inline bool transform(RealBlocks &input, const std::vector<Q> &qs,
                      const std::vector<atpair_t> &pairs, const Matrix3 &lat, int spins,
                      const std::map<Q, ComplexMatrix> &u, const AtomicBasis &large,
                      const AtomicBasis &small, const BlacsCtxtHandler &grid, std::size_t limit,
                      QBlocks &output, std::array<int, 3> period = {}, bool device = false)
{
    Projection plan(large, small, grid, false);
    const RealFFTGrid fft(period, lat, qs);
    std::size_t nr = 0;
    auto inspect = [&](std::size_t &max_cells) {
        std::vector<atpair_t> expected;
        for (auto &b : plan.blocks)
            if (b.owner == plan.rank)
            {
                expected.emplace_back(b.i, b.j);
                auto it = input.find(b.i);
                if (it == input.end()) continue;
                for (auto &[key, t] : it->second)
                    if (key.first == b.j)
                    {
                        if (!t.data.unique() || t.data->size() != large[b.i] * large[b.j])
                            return false;
                        b.cells.emplace_back(key.second);
                        b.values.push_back(t.ptr());
                    }
                nr = std::max(nr, b.cells.size());
            }
        max_cells = nr;
        return expected == pairs;
    };
    if (!plan.prepare(qs, u, limit, device, inspect, fft.scratch_bytes())) return false;
    const int workers = plan.workers, cap = plan.cap, rank = plan.rank;
    std::vector<double> phase(2 * cap * nr), scratch(workers * tile * (nr + 2 * cap));
    for (auto &b : plan.blocks)
        if (b.owner == rank)
            b.fft = fft.execute(b.cells, b.values, large[b.i] * large[b.j], workers, 2. / spins,
                                scratch.data());
    auto pack = [&](int begin, int count, Z *send) {
        for (const auto &b : plan.blocks)
            if (b.owner == rank)
            {
                const int stride = plan.input.size[rank], size = large[b.i] * large[b.j];
                if (b.fft)
                    fft.unpack(b.values, size, begin, count, stride, workers, send + b.input_offset);
                else
                    fourier(b, size, lat, 2. / spins, qs.data() + begin, count, stride, workers,
                            phase.data(), scratch.data(), send + b.input_offset);
            }
    };
    auto store = [&](int begin, int count, const Z *result) {
        for (int k = 0; k < count; ++k)
            for (const auto &b : plan.blocks)
                if (b.owner == rank)
                {
                    auto &dst = output[qs[begin + k]][b.i][b.j];
                    dst.create(small[b.i], small[b.j], false);
                    std::copy_n(result + k * plan.output.size[rank] + b.output_offset, dst.size, dst.c);
                }
    };
    plan.run(pack, store);
    global::ofs_myid << "chi0 q batch: workers=" << workers << " capacity=" << cap << " FFT blocks="
                     << std::count_if(plan.blocks.begin(), plan.blocks.end(),
                                      [](const Block &b) { return b.fft; })
                     << " local pairs=" << pairs.size() << " FFTW plan=" << fft.uses_fftw()
                     << " GPU=" << bool(plan.gpu) << "\n";
    return true;
}

using WBlocks = atom_mapping<std::map<Q, Matz>>::pair_t_old;

inline bool unfold(WBlocks &wc, const std::vector<Q> &qs, const std::map<Q, ComplexMatrix> &u,
                   const AtomicBasis &large, const AtomicBasis &small, const BlacsCtxtHandler &grid,
                   std::size_t limit, bool device)
{
    Projection plan(large, small, grid, true);
    auto inspect = [&](std::size_t &) {
        std::size_t remaining = 0;
        for (const auto &[i, row] : wc) remaining += row.size();
        for (const auto &b : plan.blocks)
            if (b.owner == plan.rank)
            {
                const auto it = wc.find(b.i);
                if (it == wc.end() || !it->second.count(b.j)) return false;
                const auto &blocks = it->second.at(b.j);
                if (blocks.size() != qs.size()) return false;
                for (const auto &q : qs)
                {
                    const auto entry = blocks.find(q);
                    if (entry == blocks.end()) return false;
                    const auto &v = entry->second;
                    if (!v.is_row_major() || v.nr() != int(small[b.i]) || v.nc() != int(small[b.j]))
                        return false;
                }
                --remaining;
            }
        return remaining == 0;
    };
    if (!plan.prepare(qs, u, limit, device, inspect)) return false;
    auto pack = [&](int begin, int count, Z *send) {
        for (const auto &b : plan.blocks)
            if (b.owner == plan.rank)
            {
                const auto &blocks = wc.at(b.i).at(b.j);
#pragma omp parallel for num_threads(plan.workers) schedule(static)
                for (int k = 0; k < count; ++k)
                    std::copy_n(blocks.at(qs[begin + k]).ptr(), small[b.i] * small[b.j],
                                send + k * plan.input.size[plan.rank] + b.input_offset);
            }
    };
    auto store = [&](int begin, int count, const Z *result) {
        for (const auto &b : plan.blocks)
            if (b.owner == plan.rank)
            {
                auto &blocks = wc.at(b.i).at(b.j);
#pragma omp parallel for num_threads(plan.workers) schedule(static)
                for (int k = 0; k < count; ++k)
                    blocks.at(qs[begin + k]) = Matz(large[b.i], large[b.j],
                        result + k * plan.output.size[plan.rank] + b.output_offset, MAJOR::ROW);
            }
    };
    plan.run(pack, store);
    global::ofs_myid << "Wc q batch: workers=" << plan.workers << " capacity=" << plan.cap
                     << " GPU=" << bool(plan.gpu) << "\n";
    return true;
}
}  // namespace librpa_int::chi0_q_batch

#pragma once

#include <algorithm>
#include <vector>
#include <omp.h>

#include "../math/matrix_m.h"
#include "../mpi/base_blacs.h"
#include "sparse_symmetry_rotation.h"

namespace librpa_int
{
// A slab is a range of local BLACS columns on every rank. Each rank
// restores just those columns of every q and transforms them in place.
// Exchange the union of source rows x source columns needed by a star.
// The same index lists serve all frequencies. No matrix values are cached.
class WcFFTTiles
{
    struct Axes
    {
        std::vector<int> rows, cols;
    };
    struct Transfer
    {
        std::vector<Axes> indices;
        std::vector<int> counts, displacements;
        int size = 0;

        void add(Axes axes)
        {
            displacements.push_back(size);
            counts.push_back(static_cast<int>(axes.rows.size() * axes.cols.size()));
            size += counts.back();
            indices.push_back(std::move(axes));
        }
    };
    struct Route
    {
        Transfer send, receive;
    };
    struct Image
    {
        std::size_t slot;
        SparseSymmetryRotation rotation;
        bool conjugate;
    };
    struct Star
    {
        Vector3_Order<double> q;
        bool conjugate;
        int direct = -1;
        std::vector<Image> images;
        std::vector<Route> routes;
        const Matz *source = nullptr;
    };
    const ArrayDesc &desc_;
    std::vector<Star> stars_;
    std::vector<Axes> owners_;
    int rank_, width_, batches_;
    std::vector<cplxdb> send_, receive_, adjoint_, rows_;
    std::size_t stride_;

    static std::vector<int> select(const std::vector<int> &owned, const std::vector<char> &mask,
                                   bool local)
    {
        std::vector<int> result;
        result.reserve(owned.size());
        for (std::size_t i = 0; i < owned.size(); ++i)
            if (mask[owned[i]]) result.push_back(local ? static_cast<int>(i) : owned[i]);
        return result;
    }

    // A column of the requested result is a row of its adjoint. Pack
    // the transposed source to keep the sparse row product contiguous.
    void exchange(const Star &star, const Route &route)
    {
        const auto &s = route.send;
        const auto &r = route.receive;
        const int np = desc_.nprocs();
        const int n = desc_.m();
        const auto &src = *star.source;
        #pragma omp parallel for schedule(static) if(s.size >= 65536)
        for (int p = 0; p < np; ++p)
        {
            auto *out = send_.data() + s.displacements[p];
            const auto &axes = s.indices[p];
            for (int j : axes.cols)
                for (int i : axes.rows) *out++ = src(i, j);
        }
        MPI_Alltoallv(send_.data(), s.counts.data(), s.displacements.data(), MPI_DOUBLE_COMPLEX,
                      receive_.data(), r.counts.data(), r.displacements.data(), MPI_DOUBLE_COMPLEX,
                      desc_.comm());
        #pragma omp parallel for schedule(static) if(r.size >= 65536)
        for (int p = 0; p < np; ++p)
        {
            const auto &axes = r.indices[p];
            const auto *in = receive_.data() + r.displacements[p];
            for (int j : axes.cols)
                for (int i : axes.rows)
                {
                    const auto value = *in++;
                    adjoint_[j * n + i] = star.conjugate ? value : std::conj(value);
                }
        }
    }

public:
    // Each peer publishes its actual index order, including empty axes.
    // This does not assume a particular BLACS process numbering.
    WcFFTTiles(const ArrayDesc &desc, std::size_t capacity) : desc_(desc)
    {
        const int n = desc.m(), np = desc.nprocs();
        MPI_Comm_rank(desc.comm(), &rank_);
        std::vector<int> local(2 * n, -1), all(2 * n * np);
        for (int i = 0; i < desc.m_loc(); ++i) local[i] = desc.indx_l2g_r(i);
        for (int j = 0; j < desc.n_loc(); ++j) local[n+j] = desc.indx_l2g_c(j);
        MPI_Allgather(local.data(), 2*n, MPI_INT, all.data(), 2*n, MPI_INT, desc.comm());
        int nr = 1, nc = 1;
        for (int p = 0; p < np; ++p)
        {
            auto first = all.begin() + 2 * n * p;
            owners_.push_back({{first, std::find(first, first+n, -1)},
                               {first+n, std::find(first+n, first+2*n, -1)}});
            nr = std::max(nr, static_cast<int>(owners_.back().rows.size()));
            nc = std::max(nc, static_cast<int>(owners_.back().cols.size()));
        }
        width_ = static_cast<int>(std::min<std::size_t>(capacity / nr, nc));
        if (!width_) throw LIBRPA_RUNTIME_ERROR("Wc FFT column exceeds the tile budget");
        batches_ = (nc + width_ - 1) / width_;
        stride_ = std::max(1, desc.m_loc() * std::min(desc.n_loc(), width_));
    }

    // A small matrix on a very fine grid can fit the numerical tile
    // budget yet require many per-peer routing tables. Bound those
    // separately, using the same global upper bound on every rank.
    bool can_cache(std::size_t representatives) const
    {
        constexpr std::size_t budget = 256u << 20;
        const auto axes = 2 * sizeof(Axes) + 4 * sizeof(int);
        const auto indices = 4 * sizeof(int) * static_cast<std::size_t>(desc_.m());
        const auto per_route = sizeof(Route) + owners_.size() * (axes + indices);
        return representatives <= budget / per_route / batches_;
    }

    int batches() const { return batches_; }
    std::size_t stride() const { return stride_; }

    void begin_star(const Vector3_Order<double> &q, bool conjugate)
    {
        stars_.push_back({q, conjugate, -1, {}, {}, nullptr});
    }
    void representative(int slot) { stars_.back().direct = slot; }
    void image(std::size_t slot, const SparseSymmetryRotation &member,
               const SparseSymmetryRotation &inverse, bool conjugate)
    {
        stars_.back().images.push_back({slot, SparseSymmetryRotation(member, inverse), conjugate});
    }

    void prepare(std::size_t nq)
    {
        const auto &mine = owners_[rank_];
        const int n = desc_.m();
        int max_send = 1, max_receive = 1;
        std::vector<int> covered(nq);
        for (auto &star : stars_)
        {
            if (star.direct >= 0) ++covered.at(star.direct);
            for (const auto &image : star.images) ++covered.at(image.slot);
            if (star.images.empty()) continue;
            star.routes.reserve(batches_);
            for (int b = 0; b < batches_; ++b)
            {
                Route route;
                for (auto *transfer : {&route.send, &route.receive})
                {
                    transfer->indices.reserve(owners_.size());
                    transfer->counts.reserve(owners_.size());
                    transfer->displacements.reserve(owners_.size());
                }
                std::vector<char> my_rows, my_cols;
                for (int p = 0; p < desc_.nprocs(); ++p)
                {
                    const auto &peer = owners_[p];
                    std::vector<char> rows(n), cols(n);
                    const int last = std::min<int>((b+1) * width_, peer.cols.size());
                    for (const auto &image : star.images)
                    {
                        for (int i : peer.rows) image.rotation.mark_inputs(i, rows);
                        for (int j = b * width_; j < last; ++j)
                            image.rotation.mark_inputs(peer.cols[j], cols);
                    }
                    route.send.add({select(mine.rows, rows, true), select(mine.cols, cols, true)});
                    if (p == rank_) { my_rows = std::move(rows); my_cols = std::move(cols); }
                }
                for (const auto &peer : owners_)
                    route.receive.add({select(peer.rows, my_rows, false), select(peer.cols, my_cols, false)});
                max_send = std::max(max_send, route.send.size);
                max_receive = std::max(max_receive, route.receive.size);
                star.routes.push_back(std::move(route));
            }
        }
        if (std::any_of(covered.begin(), covered.end(), [](int count) { return count != 1; }))
            throw LIBRPA_RUNTIME_ERROR("Dense Wc FFT requires one source per q slot");
        send_.resize(max_send);
        receive_.resize(max_receive);
        adjoint_.resize(n * n);
        rows_.resize(n * omp_get_max_threads());
    }

    template<class Find>
    void bind(Find find)
    {
        for (auto &star : stars_) star.source = &find(star.q);
    }

    void restore(int b, cplxdb *tile)
    {
        const int n = desc_.m(), nr = desc_.m_loc();
        const int first = b * width_;
        const int cols = std::max(0, std::min(width_, desc_.n_loc() - first));
        for (const auto &star : stars_)
        {
            if (star.direct >= 0 && cols && nr)
                std::copy_n(star.source->ptr() + first * nr, cols * nr, tile + star.direct * stride_);
            if (star.images.empty()) continue;
            // All owners must exchange even when their own last slab is empty.
            exchange(star, star.routes[b]);
            const int work = static_cast<int>(star.images.size()) * cols;
            #pragma omp parallel for schedule(static) if(work * nr >= 4096)
            for (int k = 0; k < work; ++k)
            {
                const auto &image = star.images[k / cols];
                const int col = k % cols;
                auto *row = rows_.data() + omp_get_thread_num() * n;
                image.rotation.multiply_row(desc_.indx_l2g_c(first + col), adjoint_.data(), n, row);
                auto *out = tile + image.slot * stride_ + col * nr;
                for (int i = 0; i < nr; ++i)
                {
                    const auto v = image.rotation.multiply_adjoint_column(row, desc_.indx_l2g_r(i));
                    out[i] = image.conjugate ? v : std::conj(v);
                }
            }
        }
    }
};
} // namespace librpa_int

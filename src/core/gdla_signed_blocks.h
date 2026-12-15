#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <mpi.h>
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>

namespace librpa_int
{

// The time transform consumes two local blocks for every key. After two
// independent solves screening can remove one sign or change its owner.
template <typename Blocks>
void align_gdla_signed_blocks(MPI_Comm comm, int natoms, bool fixed_sectors,
                              std::array<Blocks, 2> &sigma)
{
    const auto same_key = [](const auto &a, const auto &b) { return a.first == b.first; };
    const auto same_row = [&](const auto &a, const auto &b) {
        return same_key(a, b) && std::equal(a.second.begin(), a.second.end(),
                                           b.second.begin(), b.second.end(), same_key);
    };
    int same = std::equal(sigma[0].begin(), sigma[0].end(),
                          sigma[1].begin(), sigma[1].end(), same_row);
    if (!fixed_sectors)
    {
        MPI_Allreduce(MPI_IN_PLACE, &same, 1, MPI_INT, MPI_MIN, comm);
        if (!same)
        {
            // A deterministic row owner suffices for this sparse fallback.
            int rank, size;
            MPI_Comm_rank(comm, &rank);
            MPI_Comm_size(comm, &size);
            std::set<int> rows, cols;
            for (int i = 0; i < natoms; ++i)
            {
                cols.insert(i);
                if (i % size == rank) rows.insert(i);
            }
            for (auto &blocks : sigma)
                blocks = RI::Communicate_Tensors_Map_Judge::comm_map2_first(comm, blocks, rows, cols);
        }
    }
    if (same) return;
    // RI::Tensor(shape) initializes every entry to zero. With crystal
    // symmetry, all four spin channels keep the same representative owner.
    for (int s = 0; s < 2; ++s)
        for (const auto &[i, row] : sigma[s])
            for (const auto &[jr, block] : row)
                sigma[1 - s][i].try_emplace(jr, block.shape);
}

}  // namespace librpa_int

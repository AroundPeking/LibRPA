#pragma once

#include "../math/spatial_fft.h"
#include "atom.h"

namespace librpa_int
{
// Serial LibRI builders normally stream one dense AO matrix at a time.
// Batch real-space transforms (MeshFFT on full grids, chunked BLAS zgemm on
// rank-local R subsets or nonuniform meshes) when the output matrices fit in 128 MiB.
inline std::vector<Vector3_Order<int>> batch_mean_field_cells(
    const std::map<Vector3_Order<int>, std::vector<atpair_t>> &requests,
    const std::vector<Vector3_Order<double>> &ks, int nao)
{
    constexpr std::size_t max_values = 128 * 1024 * 1024 / sizeof(std::complex<double>);
    if (ks.size() <= 1 || requests.empty() || nao <= 0 ||
        requests.size() > max_values / static_cast<std::size_t>(nao) / static_cast<std::size_t>(nao))
        return {};
    std::vector<Vector3_Order<int>> cells;
    cells.reserve(requests.size());
    for (const auto &request : requests) cells.push_back(request.first);
    return cells;
}
}  // namespace librpa_int

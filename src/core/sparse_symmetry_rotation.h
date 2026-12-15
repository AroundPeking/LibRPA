#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

#include "../math/complexmatrix.h"
#include "../utils/error.h"

namespace librpa_int
{

// A shell rotation includes a possible permutation of atoms. Store only
// structural nonzeros, in the same contraction order as the dense matrix.
class SparseSymmetryRotation
{
    using Scalar = std::complex<double>;
    struct Entry
    {
        int column;
        Scalar value;
    };
    std::vector<std::size_t> offsets_{0};
    std::vector<Entry> entries_;

public:
    explicit SparseSymmetryRotation(const ComplexMatrix &matrix, bool transpose = false)
    {
        if (matrix.nr != matrix.nc)
            throw LIBRPA_INVALID_ARGUMENT("Expected a square symmetry rotation");
        for (int i = 0; i < matrix.nr; ++i)
        {
            for (int j = 0; j < matrix.nc; ++j)
            {
                const auto value = transpose ? matrix(j, i) : matrix(i, j);
                if (value != Scalar{})
                    entries_.push_back({j, value});
            }
            offsets_.push_back(entries_.size());
        }
    }

    int size() const { return static_cast<int>(offsets_.size() - 1); }

    // Form one row of L X R^dagger. The two sparse products need only
    // one row of scratch. X is row-major and may be rectangular.
    template <typename T>
    void multiply_row(int row, const T *x, int ncols, Scalar *scratch) const
    {
        std::fill_n(scratch, ncols, Scalar{});
        for (auto p = offsets_[row]; p < offsets_[row + 1]; ++p)
        {
            const auto &entry = entries_[p];
            const auto *src = x + static_cast<std::size_t>(entry.column) * ncols;
            for (int j = 0; j < ncols; ++j)
                scratch[j] += entry.value * src[j];
        }
    }

    Scalar multiply_adjoint_column(const Scalar *scratch, int column) const
    {
        Scalar result{};
        for (auto p = offsets_[column]; p < offsets_[column + 1]; ++p)
        {
            const auto &entry = entries_[p];
            result += scratch[entry.column] * std::conj(entry.value);
        }
        return result;
    }
};

} // namespace librpa_int

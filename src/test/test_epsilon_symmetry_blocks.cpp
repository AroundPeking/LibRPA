#include <cassert>
#include <cmath>
#include <complex>
#include <map>

#include "../core/epsilon.h"
#include "../core/sparse_symmetry_rotation.h"

namespace
{

using namespace librpa_int;

void assert_close(const std::complex<double> actual, const std::complex<double> expected,
                  const double tolerance = 1e-12)
{
    assert(std::abs(actual - expected) <= tolerance);
}

void test_dense_symmetry_collection_hermitizes_diagonal_atom_blocks()
{
    symmetry_atom_block_matrix_map_t blocks;

    ComplexMatrix block_00(2, 2);
    block_00(0, 0) = {1.0, 0.4};
    block_00(0, 1) = {2.0, 3.0};
    block_00(1, 0) = {4.0, -1.0};
    block_00(1, 1) = {5.0, -0.2};
    blocks[0][0] = block_00;

    ComplexMatrix block_01(2, 1);
    block_01(0, 0) = {6.0, 7.0};
    block_01(1, 0) = {8.0, 9.0};
    blocks[0][1] = block_01;

    ComplexMatrix block_11(1, 1);
    block_11(0, 0) = {10.0, 2.0};
    blocks[1][1] = block_11;

    const std::map<atom_t, size_t> atom_nabf{{0, 2}, {1, 1}};
    const auto dense =
        build_dense_symmetry_hermitian_matrix_from_local_blocks(blocks, atom_nabf, true);

    assert(dense.nr == 3);
    assert(dense.nc == 3);
    assert_close(dense(0, 0), {1.0, 0.0});
    assert_close(dense(0, 1), {3.0, 2.0});
    assert_close(dense(1, 0), {3.0, -2.0});
    assert_close(dense(1, 1), {5.0, 0.0});

    assert_close(dense(0, 2), {6.0, 7.0});
    assert_close(dense(1, 2), {8.0, 9.0});
    assert_close(dense(2, 0), {6.0, -7.0});
    assert_close(dense(2, 1), {8.0, -9.0});
    assert_close(dense(2, 2), {10.0, 0.0});
}

void test_dense_symmetry_collection_preserves_generic_q_diagonal_blocks()
{
    symmetry_atom_block_matrix_map_t blocks;
    ComplexMatrix block(1, 1);
    block(0, 0) = {2.1, -0.7};
    blocks[0][0] = block;

    const std::map<atom_t, size_t> atom_nabf{{0, 1}};
    const auto dense =
        build_dense_symmetry_hermitian_matrix_from_local_blocks(blocks, atom_nabf, false);

    assert_close(dense(0, 0), {2.1, -0.7});
}

void test_sparse_two_sided_rotation()
{
    ComplexMatrix left(2, 2), right(3, 3), x(2, 3);
    left(0, 1) = {0.5, 0.25};
    left(1, 0) = {0.0, -1.0};
    left(1, 1) = {0.75, 0.5};
    right(0, 2) = {1.0, 0.0};
    right(1, 1) = {-0.5, 0.5};
    right(2, 0) = {0.0, 0.75};
    right(2, 1) = {0.25, -0.25};
    for (int i = 0; i < x.size; ++i)
        x.c[i] = {i + 0.5, 0.2 * i};
    for (bool transpose_inputs : {false, true})
    {
        SparseSymmetryRotation l(left, transpose_inputs), r(right, transpose_inputs);
        const auto expected = transpose_inputs
            ? transpose(left, false) * x * conj(right)
            : left * x * transpose(right, true);
        std::complex<double> scratch[3];
        for (int i = 0; i < x.nr; ++i)
        {
            l.multiply_row(i, x.c, x.nc, scratch);
            for (int j = 0; j < x.nc; ++j)
                if (std::abs(r.multiply_adjoint_column(scratch, j) - expected(i, j)) > 1e-12)
                    throw std::runtime_error("Incorrect sparse two-sided symmetry rotation");
        }
    }
}

}  // namespace

int main()
{
    test_sparse_two_sided_rotation();
    test_dense_symmetry_collection_hermitizes_diagonal_atom_blocks();
    test_dense_symmetry_collection_preserves_generic_q_diagonal_blocks();
    return 0;
}

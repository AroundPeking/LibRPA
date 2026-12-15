#include <complex>
#include <iostream>
#include <RI/global/Tensor.h>
#include "../core/gdla_signed_blocks.h"

template <typename T>
bool check(int rank, int size, bool fixed)
{
    using Key = std::pair<int, std::array<int, 3>>;
    using Blocks = std::map<int, std::map<Key, RI::Tensor<T>>>;
    std::array<Blocks, 2> sigma;
    auto add = [&](int s, int r, int x, T value) {
        if (rank != r) return;
        RI::Tensor<T> t({1, 2});
        t(0, 0) = value;
        t(0, 1) = -value;
        sigma[s][0][{1, {x, 0, 0}}] = std::move(t);
    };
    add(0, 0, -1, 3);
    add(1, fixed ? 0 : size - 1, -1, 5);
    add(0, 0, 0, 7);
    add(1, fixed ? 0 : size - 1, 1, 11);
    librpa_int::align_gdla_signed_blocks(MPI_COMM_WORLD, 2, fixed, sigma);
    librpa_int::align_gdla_signed_blocks(MPI_COMM_WORLD, 2, fixed, sigma);
    if (rank) return sigma[0].empty() && sigma[1].empty();
    const int expected[2][3] = {{3, 7, 0}, {5, 0, 11}};
    for (int s = 0; s < 2; ++s)
    {
        if (sigma[s].size() != 1 || sigma[s].at(0).size() != 3) return false;
        for (int x = -1; x <= 1; ++x)
        {
            const auto &t = sigma[s].at(0).at({1, {x, 0, 0}});
            if (t(0, 0) != T(expected[s][x + 1]) || t(0, 1) != -t(0, 0)) return false;
        }
    }
    return true;
}

int main(int argc, char **argv)
{
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int ok = 1;
    for (bool fixed : {false, true})
    {
        ok &= check<double>(rank, size, fixed);
        ok &= check<std::complex<double>>(rank, size, fixed);
    }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!rank) std::cout << "signed blocks ranks=" << size << " ok=" << ok << std::endl;
    MPI_Finalize();
    return !ok;
}

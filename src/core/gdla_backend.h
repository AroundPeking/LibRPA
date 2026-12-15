#pragma once

#include <array>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "pbc.h"

#if __has_include(<gdla/contractions/detail/periodic_chi_stars.hpp>)
#include <gdla/contractions/periodic_chi0.hpp>
#endif

namespace librpa_int
{

#if __has_include(<gdla/contractions/detail/periodic_chi_stars.hpp>)
class AtomicBasis;
struct SymmetryContext;
using GdlaXStars = gdla::contractions::PeriodicPolarizability<double>::XStars;

// The same shell rotations apply to the C-G half-products of chi0 and GW.
// Return an empty plan on every rank if a local rotation cannot be built.
GdlaXStars gdla_x_stars(MPI_Comm comm, const SymmetryContext &ctx,
                        const AtomicBasis &abf, const AtomicBasis &ao,
                        const std::array<int, 3> &period, const std::vector<bool> &allowed = {});
#endif

// Earlier packages expose set_symmetry but reject active sectors.
template <typename Solver, typename = void>
inline constexpr bool gdla_output_sectors = false;

template <typename Solver>
inline constexpr bool gdla_output_sectors<Solver, std::void_t<decltype(Solver::supports_output_sectors)>> =
    Solver::supports_output_sectors;

// The dense Gamma layouts require unrestricted outputs. Select the
// image-resolved solver for crystal sectors even on a one-cell grid.
template <typename Solver, typename Basis>
void gdla_gw_layout(Solver &solver, const Basis &ao, const Basis &aux, bool sectors, bool atom_pairs)
{
    if constexpr (gdla_output_sectors<Solver>)
    {
        if (sectors)
        {
            solver.use_periodic_atom_pairs(ao, aux);
            return;
        }
    }
    if (atom_pairs)
        solver.use_atom_pairs(ao, aux);
    else
        solver.use_dense_blocks(ao, aux);
}

inline bool gdla_gamma_grid(const PeriodicBoundaryData &pbc)
{
    return pbc.period_array == std::array<int, 3>{1, 1, 1}
        && pbc.kfrac_list.size() == 1 && is_gamma_point(pbc.kfrac_list.front());
}

inline bool gdla_periodic_grid(const PeriodicBoundaryData &pbc)
{
    return pbc.get_n_cells_bvk() > 1;
}

inline const char *gdla_contraction_device(bool use_gpu)
{
#if defined(LIBRPA_USE_HIP)
    return use_gpu ? "HIP" : "CPU";
#elif defined(LIBRPA_USE_CUDA)
    return use_gpu ? "CUDA" : "CPU";
#else
    return use_gpu ? "GPU" : "CPU";
#endif
}

using GdlaChi0Dispatch = std::pair<std::string_view, std::string_view>;

template <typename Solver>
auto gdla_chi0_dispatch(const Solver &solver, int)
    -> decltype(solver.chi0_dispatch(), GdlaChi0Dispatch{})
{
    const auto dispatch = solver.chi0_dispatch();
    return {dispatch.layout, dispatch.transport};
}

// Older installed LibGDLA packages can still run the same contraction.
template <typename Solver>
GdlaChi0Dispatch gdla_chi0_dispatch(const Solver &, long)
{
    return {"unavailable", "unavailable"};
}

}  // namespace librpa_int

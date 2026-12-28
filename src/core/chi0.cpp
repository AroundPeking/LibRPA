#include "chi0.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <tuple>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <valarray>

#include "../io/global_io.h"
#include "../io/stl_io_helper.h"
#include "../math/complexmatrix.h"
#include "../math/lapack_connector.h"
#include "../math/matrix.h"
#include "../math/scalapack_connector.h"
#include "../math/symmetry.h"
#ifdef LIBRPA_USE_FFTW
#include "../math/spatial_fft.h"
#endif
#include "../math/utils_matrix_mpi.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../mpi/base_blacs.h"
#include "../mpi/two_level_parallel_context.h"
#include "../utils/base_utility.h"
#include "../utils/constants.h"
#include "../io/global_io.h"
#include "../utils/dev_options.h"
#include "../utils/error.h"
#include "../utils/libri_utils.h"
#include "../utils/profiler.h"
#include "../utils/utils_mem.h"
#include "symmetry_context.h"
#include "sparse_symmetry_rotation.h"
#include "atomic_basis.h"
#include "meanfield_fft.h"
#include "meanfield_mpi.h"
#include "pbc.h"
#include "ri.h"
#include "symmetry_context.h"
#include "tetrahedron_quadrature.h"
#include "utils_atomic_basis_blacs.h"
#ifdef LIBRPA_USE_LIBRI
#include "../utils/libri_contraction_device.h"
#ifdef LIBRPA_USE_LIBGDLA
#include "chi0_q_batch.h"
#endif
#include <RI/physics/RPA.h>
#endif
#include <array>
#include <map>

#ifdef LIBRPA_USE_LIBGDLA
#include <optional>
#include <gdla/contractions.hpp>
#include "gdla_backend.h"
#endif

namespace librpa_int {

using std::map;
using std::pair;
using std::vector;

bool disable_chi0_rspace_symmetry_diagnostic_requested(const char *value)
{
    if (value == nullptr || value[0] == '\0') return false;
    if (std::string(value) == "enabled") return true;
    throw std::invalid_argument(
        "LIBRPA_DISABLE_CHI0_RSPACE_SYMMETRY_DIAG accepts only the explicit value 'enabled'");
}

bool use_gamma_shrink_transform_diagnostic_requested(const char *value)
{
    if (value == nullptr || value[0] == '\0') return false;
    if (std::string(value) == "enabled") return true;
    throw std::invalid_argument(
        "LIBRPA_USE_GAMMA_SHRINK_TRANSFORM_DIAG accepts only the explicit value 'enabled'");
}

static bool direct_bandpair_chi0_diagnostic_requested(const char *value)
{
    if (value == nullptr || value[0] == '\0') return false;
    if (std::string(value) == "enabled") return true;
    throw std::invalid_argument(
        "LIBRPA_DIRECT_CHI0_BANDPAIR_DIAG accepts only the explicit value 'enabled'");
}

static bool direct_bandpair_vertex_export_requested(const char *value)
{
    if (value == nullptr || value[0] == '\0') return false;
    if (std::string(value) == "enabled") return true;
    throw std::invalid_argument(
        "LIBRPA_DIRECT_CHI0_BANDPAIR_VERTEX_EXPORT accepts only the explicit value 'enabled'");
}

static bool direct_bandpair_tetrahedron_diagnostic_requested(const char *value)
{
    if (value == nullptr || value[0] == '\0') return false;
    if (std::string(value) == "enabled") return true;
    throw std::invalid_argument(
        "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_DIAG accepts only the explicit value 'enabled'");
}

static bool direct_bandpair_tetrahedron_reference_requested(const char *value)
{
    if (value == nullptr || value[0] == '\0') return false;
    if (std::string(value) == "enabled") return true;
    throw std::invalid_argument(
        "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE accepts only the explicit value 'enabled'");
}

static std::vector<PeriodicTetrahedronQuadraturePoint> build_direct_tetrahedron_quadrature(
    const PeriodicBoundaryData &pbc)
{
    const auto n_k = pbc.kfrac_list.size();
    const auto expected = static_cast<std::size_t>(pbc.period.x) *
                          static_cast<std::size_t>(pbc.period.y) *
                          static_cast<std::size_t>(pbc.period.z);
    if (n_k == 0 || expected != n_k)
        throw std::invalid_argument(
            "direct band-pair tetrahedron diagnostic requires a complete periodic k grid");

    return build_periodic_tetrahedron_quadrature(pbc.period, pbc.kfrac_list);
}

double chi0_spacetime_spin_scale(const int n_spinor, const int n_spins)
{
    if (n_spinor <= 0 || n_spins <= 0)
        throw std::invalid_argument("chi0 space-time spin dimensions must be positive");
    return n_spinor > 1 ? 1.0 : 2.0 / n_spins;
}

constexpr int SHRINK_SCALAPACK_BLOCK_CAP = 2048;

using Chi0CollectKey = std::pair<int, std::array<int, 3>>;
using Chi0BlockKey = Chi0CollectKey;

template <typename Tdata>
using Chi0CollectMap = std::map<int, std::map<Chi0BlockKey, RI::Tensor<Tdata>>>;

template <typename Tdata>
static Tdata time_to_frequency_factor_as(const TFGrids &tfg, const std::size_t ifreq,
                                         const std::size_t itime)
{
    const auto factor = tfg.get_time_to_frequency_factor(ifreq, itime);
    if constexpr (std::is_same<Tdata, std::complex<double>>::value)
        return factor;
    else
        return factor.real();
}

using Chi0CollectRequest = std::pair<std::set<int>, std::set<int>>;
using Chi0ExactCollectRequest = std::pair<std::set<int>, std::set<Chi0CollectKey>>;

using Chi0QBlockKey = std::pair<int, std::array<double, 3>>;
using Chi0QCollectMap = std::map<int, std::map<Chi0QBlockKey, RI::Tensor<std::complex<double>>>>;
using Chi0QCollectRequest = std::pair<std::set<int>, std::set<int>>;

static void create_chi0_q_blocks(
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q,
    const std::vector<double> &freqs,
    const std::vector<Vector3_Order<double>> &qlist,
    const std::vector<atpair_t> &atpairs,
    const AtomicBasis &atbasis_abf)
{
    global::profiler.start(__FUNCTION__);
    for (const auto freq : freqs)
    {
        for (const auto &q : qlist)
        {
            for (const auto atpair : atpairs)
            {
                const auto Mu = atpair.first;
                const auto Nu = atpair.second;
                auto &chi = chi0_q[freq][q][Mu][Nu];
                if (chi.size == 0)
                    chi.create(atbasis_abf[Mu], atbasis_abf[Nu]);
            }
        }
    }
    global::profiler.stop(__FUNCTION__);
}

static TwoLevelProcessShape resolve_chi0_q_uhap_process_shape(
    const int nprocs, const std::size_t nqpoints, const std::size_t nuhap)
{
    if (nprocs <= 1 || nqpoints == 0 || nuhap == 0)
        return TwoLevelProcessShape(1, std::max(1, nprocs));

    const int max_outer =
        static_cast<int>(std::min(nqpoints, static_cast<std::size_t>(nprocs)));
    for (int nouter = max_outer; nouter != 0; --nouter)
    {
        if (nprocs % nouter != 0)
            continue;
        const int ninner = nprocs / nouter;
        if (static_cast<std::size_t>(ninner) > nuhap)
            continue;
        return TwoLevelProcessShape(nouter, ninner);
    }
    return TwoLevelProcessShape(1, nprocs);
}

template <typename Tdata>
static Chi0CollectMap<Tdata> collect_chi0_map2_first(
    MPI_Comm comm, Chi0CollectMap<Tdata> &chi0s, const Chi0CollectRequest &request)
{
    global::profiler.start("chi0_collect_comm_map2_first", LIBRPA_VERBOSE_DEBUG);
    auto result = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
        comm, chi0s, request.first, request.second);
    global::profiler.stop("chi0_collect_comm_map2_first");
    return result;
}

#ifdef LIBRPA_USE_LIBRI
template <typename Tdata>
static Chi0CollectMap<Tdata> collect_chi0_map2(
    MPI_Comm comm, Chi0CollectMap<Tdata> &chi0s, const Chi0ExactCollectRequest &request)
{
    global::profiler.start("chi0_collect_comm_map2", LIBRPA_VERBOSE_DEBUG);
    auto result = RI::Communicate_Tensors_Map_Judge::comm_map2(
        comm, chi0s, request.first, request.second);
    global::profiler.stop("chi0_collect_comm_map2");
    return result;
}
#endif

static Chi0QCollectRequest make_chi0_q_collect_request(
    const std::vector<Vector3_Order<double>> &qlist, const std::vector<atpair_t> &atpairs)
{
    Chi0QCollectRequest request;
    if (qlist.empty())
        return request;
    for (const auto &atpair : atpairs)
    {
        request.first.insert(as_int(atpair.first));
        request.second.insert(as_int(atpair.second));
    }
    return request;
}

static Chi0QCollectRequest make_padding_chi0_q_collect_request(
    const std::vector<Vector3_Order<double>> &qlist, const AtomicBasis &atbasis_abf)
{
    if (qlist.empty() || atbasis_abf.n_atoms == 0)
        return {};
    return {{0}, {0}};
}

static Chi0QCollectMap pack_chi0_q_for_comm_map2(
    const map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old> &chi0_wq,
    const std::vector<Vector3_Order<double>> &qlist,
    const std::vector<atpair_t> &atpairs,
    const AtomicBasis &atbasis_abf)
{
    Chi0QCollectMap chi0_libri;
    for (const auto &q : qlist)
    {
        const auto it_q = chi0_wq.find(q);
        if (it_q == chi0_wq.end())
            continue;
        const auto qa = q.to_array();
        for (const auto &atpair : atpairs)
        {
            const int I = as_int(atpair.first);
            const int J = as_int(atpair.second);
            const auto it_I = it_q->second.find(atpair.first);
            if (it_I == it_q->second.end())
                continue;
            const auto it_J = it_I->second.find(atpair.second);
            if (it_J == it_I->second.end())
                continue;
            RI::Tensor<std::complex<double>> tensor({atbasis_abf[atpair.first],
                                                     atbasis_abf[atpair.second]});
            const auto &chi0 = it_J->second;
            for (std::size_t ir = 0; ir != atbasis_abf[atpair.first]; ++ir)
            {
                for (std::size_t ic = 0; ic != atbasis_abf[atpair.second]; ++ic)
                    tensor(ir, ic) = chi0(ir, ic);
            }
            chi0_libri[I][{J, qa}] = std::move(tensor);
        }
    }
    return chi0_libri;
}

static Chi0QCollectMap collect_chi0_q_map2_first(
    MPI_Comm comm, Chi0QCollectMap &chi0_q, const Chi0QCollectRequest &request)
{
    return RI::Communicate_Tensors_Map_Judge::comm_map2_first(
        comm, chi0_q, request.first, request.second);
}

static void unpack_chi0_q_from_comm_map2(
    const double freq,
    const Chi0QCollectMap &chi0_libri,
    const std::vector<Vector3_Order<double>> &qlist,
    const std::vector<atpair_t> &atpairs,
    const AtomicBasis &atbasis_abf,
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q)
{
    for (const auto &q : qlist)
    {
        const auto qa = q.to_array();
        for (const auto &atpair : atpairs)
        {
            const int I = as_int(atpair.first);
            const int J = as_int(atpair.second);
            const auto it_I = chi0_libri.find(I);
            if (it_I == chi0_libri.end())
                throw LIBRPA_RUNTIME_ERROR("missing chi0_q atom in q/uhap redistribution");
            const auto it_Jq = it_I->second.find({J, qa});
            if (it_Jq == it_I->second.end())
                throw LIBRPA_RUNTIME_ERROR("missing chi0_q block in q/uhap redistribution");
            auto &chi0 = chi0_q[freq][q][atpair.first][atpair.second];
            if (chi0.size == 0)
                chi0.create(atbasis_abf[atpair.first], atbasis_abf[atpair.second]);
            const auto &tensor = it_Jq->second;
            for (std::size_t ir = 0; ir != atbasis_abf[atpair.first]; ++ir)
            {
                for (std::size_t ic = 0; ic != atbasis_abf[atpair.second]; ++ic)
                    chi0(ir, ic) = tensor(ir, ic);
            }
        }
    }
}

static void redistribute_chi0_q_to_atom_pair_layout(
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q_src,
    const std::vector<Vector3_Order<double>> &qlist_src,
    const std::vector<atpair_t> &atpairs_src,
    const std::vector<Vector3_Order<double>> &qlist_dst,
    const std::vector<atpair_t> &atpairs_dst,
    const AtomicBasis &atbasis_abf,
    MPI_Comm comm,
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q_dst)
{
    auto request = make_chi0_q_collect_request(qlist_dst, atpairs_dst);
    const bool padding_request = request.first.empty() || request.second.empty();
    if (padding_request)
        request = make_padding_chi0_q_collect_request(qlist_dst, atbasis_abf);

    while (!chi0_q_src.empty())
    {
        auto it_freq = chi0_q_src.begin();
        const double freq = it_freq->first;
        auto packed = pack_chi0_q_for_comm_map2(
            it_freq->second, qlist_src, atpairs_src, atbasis_abf);
        const auto collected = collect_chi0_q_map2_first(comm, packed, request);
        if (!padding_request)
            unpack_chi0_q_from_comm_map2(
                freq, collected, qlist_dst, atpairs_dst, atbasis_abf, chi0_q_dst);
        chi0_q_src.erase(it_freq);
    }
}

static std::size_t estimate_chi0_block_bytes(
    const AtomicBasis &atbasis_abf, const int I, const int J, const std::size_t scalar_bytes)
{
    return atbasis_abf.get_pair_matrix_size(I, J) * scalar_bytes;
}

struct Chi0CollectPlan
{
    std::size_t n_atoms = 0;
    std::size_t n_R = 0;
    std::size_t max_bytes = 0;
    std::size_t total_bytes = 0;
    std::vector<std::size_t> pair_offsets;
    std::vector<std::size_t> chunk_offsets;
    std::map<std::array<int, 3>, std::size_t> R_index;

    std::size_t nchunks() const noexcept { return chunk_offsets.size(); }
};

static std::size_t upper_pair_index(const std::size_t n_atoms, const int I_in, const int J_in)
{
    const int I_norm = std::min(I_in, J_in);
    const int J_norm = std::max(I_in, J_in);
    if (I_norm < 0 || J_norm < 0 ||
        static_cast<std::size_t>(I_norm) >= n_atoms ||
        static_cast<std::size_t>(J_norm) >= n_atoms)
        return 0;
    const std::size_t I = static_cast<std::size_t>(I_norm);
    const std::size_t J = static_cast<std::size_t>(J_norm);
    return I * n_atoms - I * (I - 1) / 2 + (J - I);
}

static std::pair<int, int> upper_pair_from_index(const std::size_t n_atoms, const std::size_t pair_index)
{
    std::size_t offset = 0;
    for (std::size_t I = 0; I != n_atoms; ++I)
    {
        const std::size_t count = n_atoms - I;
        if (pair_index < offset + count)
            return {static_cast<int>(I), static_cast<int>(I + pair_index - offset)};
        offset += count;
    }
    return {0, 0};
}

template <typename Tdata>
static Chi0CollectPlan make_chi0_collect_plan_by_bytes(
    const std::size_t n_atoms,
    const std::vector<Vector3_Order<int>> &Rlist_gf,
    const AtomicBasis &atbasis_abf,
    const std::size_t max_bytes)
{
    Chi0CollectPlan plan;
    plan.n_atoms = n_atoms;
    plan.n_R = Rlist_gf.size();
    plan.max_bytes = max_bytes;
    if (max_bytes == 0 || n_atoms == 0 || Rlist_gf.empty())
        return plan;

    for (std::size_t iR = 0; iR != Rlist_gf.size(); ++iR)
        plan.R_index[{Rlist_gf[iR].x, Rlist_gf[iR].y, Rlist_gf[iR].z}] = iR;

    plan.chunk_offsets.push_back(0);
    std::size_t total = 0;
    std::size_t chunk_bytes = 0;
    for (std::size_t I = 0; I != n_atoms; ++I)
    {
        for (std::size_t J = I; J != n_atoms; ++J)
        {
            plan.pair_offsets.push_back(total);
            const auto block_bytes = estimate_chi0_block_bytes(
                atbasis_abf, static_cast<int>(I), static_cast<int>(J), sizeof(Tdata));
            for (std::size_t iR = 0; iR != Rlist_gf.size(); ++iR)
            {
                if (chunk_bytes > 0 && chunk_bytes + block_bytes > max_bytes)
                {
                    plan.chunk_offsets.push_back(total);
                    chunk_bytes = 0;
                }
                total += block_bytes;
                chunk_bytes += block_bytes;
                if (chunk_bytes >= max_bytes)
                {
                    plan.chunk_offsets.push_back(total);
                    chunk_bytes = 0;
                }
            }
        }
    }
    plan.pair_offsets.push_back(total);
    if (!plan.chunk_offsets.empty() && plan.chunk_offsets.back() == total)
        plan.chunk_offsets.pop_back();
    plan.total_bytes = total;
    return plan;
}

static std::size_t chunk_index_for_chi0_key(
    const Chi0CollectPlan &plan,
    const int I,
    const int J,
    const std::array<int, 3> &R)
{
    if (plan.nchunks() == 0)
        return 0;
    const auto it_R = plan.R_index.find(R);
    if (it_R == plan.R_index.end())
        return 0;
    const auto pair_idx = upper_pair_index(plan.n_atoms, I, J);
    if (pair_idx + 1 >= plan.pair_offsets.size())
        return 0;
    const auto pair_offset = plan.pair_offsets[pair_idx];
    const auto pair_bytes = plan.pair_offsets[pair_idx + 1] - pair_offset;
    const auto block_bytes = plan.n_R == 0 ? 0 : pair_bytes / plan.n_R;
    const auto byte_offset = pair_offset + it_R->second * block_bytes;
    auto it = std::upper_bound(plan.chunk_offsets.begin(), plan.chunk_offsets.end(), byte_offset);
    if (it == plan.chunk_offsets.begin())
        return 0;
    const auto idx = static_cast<std::size_t>((it - plan.chunk_offsets.begin()) - 1);
    return std::min(idx, plan.nchunks() - 1);
}

template <typename Tdata>
static std::vector<Chi0CollectRequest> make_local_chi0_request_chunks(
    const Chi0CollectPlan &plan,
    const std::vector<atpair_t> &atpairs_ABF,
    const std::vector<Vector3_Order<int>> &Rlist_gf)
{
    std::vector<Chi0CollectRequest> chunks(plan.nchunks());
    if (plan.nchunks() == 0)
        return chunks;
    for (const auto &atpair : atpairs_ABF)
    {
        const int I = static_cast<int>(atpair.first);
        const int J = static_cast<int>(atpair.second);
        for (const auto &Rvec : Rlist_gf)
        {
            const std::array<int, 3> R{Rvec.x, Rvec.y, Rvec.z};
            const auto ichunk = chunk_index_for_chi0_key(plan, I, J, R);
            chunks[ichunk].first.insert(I);
            chunks[ichunk].second.insert(J);
        }
    }
    return chunks;
}

static Chi0ExactCollectRequest make_chi0_exact_collect_request(
    const std::vector<atpair_t> &atpairs_ABF,
    const std::vector<Vector3_Order<int>> &Rlist_gf)
{
    Chi0ExactCollectRequest request;
    for (const auto &atpair : atpairs_ABF)
    {
        const int I = static_cast<int>(atpair.first);
        const int J = static_cast<int>(atpair.second);
        request.first.insert(I);
        for (const auto &Rvec : Rlist_gf)
        {
            const std::array<int, 3> R{Rvec.x, Rvec.y, Rvec.z};
            request.second.insert({J, R});
        }
    }
    return request;
}

static Chi0ExactCollectRequest make_padding_chi0_exact_collect_request(
    const std::vector<Vector3_Order<int>> &Rlist_gf, const AtomicBasis &atbasis_abf)
{
    if (Rlist_gf.empty() || atbasis_abf.n_atoms == 0)
        return {};
    const std::array<int, 3> R{Rlist_gf.front().x, Rlist_gf.front().y, Rlist_gf.front().z};
    return {{0}, {{0, R}}};
}

// An arbitrary band cutoff can split a little-group multiplet, so real-space
// symmetry restoration is guaranteed exact only in the complete AO space.
bool rspace_symmetry_has_complete_band_space(const MeanField &mf, const int n_bands)
{
    const int n_bands_used = n_bands < 0 ? mf.get_n_bands() : n_bands;
    const int n_basis_states = mf.get_n_aos() * mf.get_n_spinor();
    return n_bands_used == n_basis_states && n_bands_used <= mf.get_n_bands();
}

#ifdef LIBRPA_USE_LIBRI
static std::array<int, 3> canonicalize_chi0_symmetry_R(
    const std::array<int, 3> &R,
    const std::array<int, 3> &period)
{
    const auto centered_mod = [](const int value, const int cell_period) {
        if (cell_period <= 0)
            return value;
        return (value % cell_period + 3 * cell_period / 2) % cell_period
            - cell_period / 2;
    };
    return {centered_mod(R[0], period[0]),
            centered_mod(R[1], period[1]),
            centered_mod(R[2], period[2])};
}

#if defined(LIBRPA_USE_LIBGDLA) && __has_include(<gdla/contractions/detail/periodic_chi_stars.hpp>)
// X(A,K,V) has an auxiliary and an AO index on A and one AO index on K.
// Real orbitals use the same transposed shell rotations for both signs.
static GdlaXStars make_gdla_x_stars(const SymmetryContext &ctx, const AtomicBasis &abf,
                                   const AtomicBasis &ao, const std::array<int, 3> &period,
                                   const std::vector<bool> &allowed)
{
    GdlaXStars stars;
    const auto aux_layouts = abf.build_species_basis_layouts(ctx.atom_to_type);
    const auto ao_layouts = ao.build_species_basis_layouts(ctx.atom_to_type);
    std::map<std::tuple<bool, int, int>, int> axes;
    const auto axis = [&](bool aux, atom_t atom, int op) {
        const int type = ctx.atom_to_type.at(atom);
        auto [it, fresh] = axes.try_emplace(std::make_tuple(aux, type, op));
        if (fresh)
        {
            const auto m = ctx.get_rotation_matrix(aux ? aux_layouts : ao_layouts, type, op);
            it->second = stars.add_axis(m.nr, [&](int i, int j) {
                const auto v = m(j, i);
                // Discard only roundoff from the complex-to-real harmonic transform.
                constexpr double roundoff = 32 * std::numeric_limits<double>::epsilon();
                if (std::abs(v.imag()) > roundoff)
                    throw LIBRPA_RUNTIME_ERROR("Complex rotation in a real C-G product");
                return std::abs(v.real()) < roundoff ? 0.0 : v.real();
            });
        }
        return it->second;
    };
    for (const auto &sector : ctx.rspace_sector_stars)
    {
        const auto &pair = sector.first;
        const auto key = [&](const Vector3_Order<int> &v) {
            const auto r = canonicalize_chi0_symmetry_R({v.x, v.y, v.z}, period);
            return std::array<int, 5>{as_int(pair.first), as_int(pair.second), r[0], r[1], r[2]};
        };
        for (const auto &[r, members] : sector.second)
        {
            const auto source = key(r);
            for (const auto &member : members)
            {
                // A resident batch is scoped to one left site and may only
                // contain a subset of the partner atoms.
                if (member.full_atom_pair != pair || key(member.full_R) == source) continue;
                const auto op = member.isym;
                if (!allowed.empty() && !allowed.at(op)) continue;
                const int u = axis(true, pair.first, op);
                const int j = axis(false, pair.second, op);
                const int p = axis(false, pair.first, op);
                stars.add_image(key(member.full_R), source, u, j, p);
            }
        }
    }
    return stars;
}

GdlaXStars gdla_x_stars(MPI_Comm comm, const SymmetryContext &ctx,
                        const AtomicBasis &abf, const AtomicBasis &ao,
                        const std::array<int, 3> &period, const std::vector<bool> &allowed)
{
    GdlaXStars stars;
    int ready = 1;
    try
    {
        stars = make_gdla_x_stars(ctx, abf, ao, period, allowed);
    }
    catch (const std::exception &e)
    {
        global::ofs_myid << "C-G rotations unavailable: " << e.what() << std::endl;
        ready = 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, comm);
    if (!ready) return {};
    return stars;
}
#endif

static std::map<std::pair<int, int>, std::set<std::array<int, 3>>>
convert_symmetry_irreducible_sector_to_libri_chi0(
    const symmetry_irreducible_sector_t &irreducible_sector,
    const std::array<int, 3> &period)
{
    std::map<std::pair<int, int>, std::set<std::array<int, 3>>> libri_sector;
    for (const auto &pair_Rs : irreducible_sector)
    {
        const std::pair<int, int> atom_pair{
            as_int(pair_Rs.first.first),
            as_int(pair_Rs.first.second)};
        for (const auto &R : pair_Rs.second)
            libri_sector[atom_pair].insert(canonicalize_chi0_symmetry_R(R, period));
    }
    return libri_sector;
}

static Chi0ExactCollectRequest make_chi0_symmetry_collect_request(
    const symmetry_rspace_sector_stars_t &sector_stars,
    const std::vector<atpair_t> &target_atpairs,
    std::vector<atpair_t> &irreducible_atpairs)
{
    const std::set<atpair_t> target_set(target_atpairs.begin(), target_atpairs.end());
    std::set<atpair_t> irreducible_set;
    Chi0ExactCollectRequest request;

    for (const auto &pair_star : sector_stars)
    {
        const auto &ir_pair = pair_star.first;
        for (const auto &R_star : pair_star.second)
        {
            const auto &ir_R = R_star.first;
            const bool needed =
                std::any_of(R_star.second.begin(), R_star.second.end(),
                            [&target_set](const SymmetryRSpaceRestoreMember &member) {
                                return target_set.count(member.full_atom_pair) != 0;
                            });
            if (!needed)
                continue;
            request.first.insert(as_int(ir_pair.first));
            request.second.insert({as_int(ir_pair.second), {ir_R.x, ir_R.y, ir_R.z}});
            irreducible_set.insert(ir_pair);
        }
    }

    irreducible_atpairs.assign(irreducible_set.begin(), irreducible_set.end());
    return request;
}

static bool can_use_chi0_rspace_symmetry(
    const SymmetryContext &symmetry_ctx,
    const AtomicBasis &abf_basis,
    const std::vector<Vector3_Order<int>> &Rlist_gf,
    const bool use_symmetry_context)
{
    if (!use_symmetry_context || !symmetry_ctx.available || Rlist_gf.empty())
        return false;
    if (!abf_basis.has_l_shells() || symmetry_ctx.rspace_operations.empty()
        || symmetry_ctx.irreducible_sector.empty()
        || symmetry_ctx.rspace_sector_stars.empty()
        || symmetry_ctx.rsh_rotations.empty())
    {
        return false;
    }
    if (symmetry_ctx.atom_to_type.size() != static_cast<std::size_t>(abf_basis.n_atoms)
        || symmetry_ctx.input_coord_frac.size() != static_cast<std::size_t>(abf_basis.n_atoms))
    {
        return false;
    }
    if (!symmetry_species_layouts_match_atom_counts(
            abf_basis.build_species_basis_layouts(symmetry_ctx.atom_to_type),
            symmetry_ctx.atom_to_type,
            abf_basis.get_atom_nb_map()))
    {
        return false;
    }
    const auto n_full_blocks =
        static_cast<std::size_t>(abf_basis.n_atoms) *
        static_cast<std::size_t>(abf_basis.n_atoms) *
        Rlist_gf.size();
    return symmetry_ctx.count_irreducible_blocks() < n_full_blocks;
}

using Chi0Rotations = std::map<std::pair<int, int>, SparseSymmetryRotation>;

template <typename Tdata>
static Chi0CollectMap<Tdata> restore_symmetry_abf_rspace_tensor_map_chi0(
    const Chi0CollectMap<Tdata> &tensors_ir,
    const SymmetryContext &symmetry_ctx,
    const symmetry_rspace_sector_stars_t &sector_stars,
    const AtomicBasis &abf_basis,
    const std::array<int, 3> &period,
    const std::vector<atpair_t> &target_atpairs,
    Chi0Rotations &rotations)
{
    Chi0CollectMap<Tdata> tensors_full;
    const std::set<atpair_t> target_set(target_atpairs.begin(), target_atpairs.end());
    if (target_set.empty())
        return tensors_full;

    const auto abf_layouts = abf_basis.build_species_basis_layouts(symmetry_ctx.atom_to_type);
    // L = T_i^T, R = T_j^T, so L X R^dagger = T_i^T X conj(T_j).
    const auto rotation = [&](atom_t atom, int isym) -> const SparseSymmetryRotation & {
        const int type = symmetry_ctx.atom_to_type.at(atom);
        const auto key = std::make_pair(type, isym);
        auto it = rotations.find(key);
        if (it == rotations.end())
            it = rotations.try_emplace(
                key, symmetry_ctx.get_rotation_matrix(abf_layouts, type, isym), true).first;
        return it->second;
    };
    struct Task
    {
        const Tdata *input;
        Tdata *output;
        const SparseSymmetryRotation *left;
        const SparseSymmetryRotation *right;
        bool conjugate;
    };
    std::vector<Task> tasks;
    std::size_t max_cols = 0;
    for (const auto &i_entry : tensors_ir)
    {
        const auto ir_I = static_cast<atom_t>(i_entry.first);
        for (const auto &jr_entry : i_entry.second)
        {
            const auto ir_J = static_cast<atom_t>(jr_entry.first.first);
            const auto ir_R_array =
                canonicalize_chi0_symmetry_R(jr_entry.first.second, period);
            const Vector3_Order<int> ir_R{
                ir_R_array[0], ir_R_array[1], ir_R_array[2]};
            const auto pair_iter = sector_stars.find({ir_I, ir_J});
            if (pair_iter == sector_stars.end() || pair_iter->second.count(ir_R) == 0)
            {
                std::ostringstream oss;
                oss << "Failed to match a symmetry-filtered chi0 block with the"
                    << " irreducible-sector restore map for I=" << ir_I
                    << " J=" << ir_J << " R=(" << ir_R.x << "," << ir_R.y
                    << "," << ir_R.z << ")";
                throw LIBRPA_RUNTIME_ERROR(oss.str());
            }

            const auto &input = jr_entry.second;
            const auto nr = abf_basis.get_atom_nb(ir_I);
            const auto nc = abf_basis.get_atom_nb(ir_J);
            if (input.shape.size() != 2 || input.shape[0] != nr || input.shape[1] != nc)
                throw LIBRPA_RUNTIME_ERROR("Incompatible chi0 tensor dimensions during restore");
            for (const auto &restore_member : pair_iter->second.at(ir_R))
            {
                if (target_set.count(restore_member.full_atom_pair) == 0)
                    continue;
                const auto &left = rotation(ir_I, restore_member.isym);
                const auto &right = rotation(ir_J, restore_member.isym);
                if (as_size(left.size()) != nr || as_size(right.size()) != nc)
                    throw LIBRPA_RUNTIME_ERROR("Incompatible chi0 rotation dimensions");
                auto &target = tensors_full[as_int(restore_member.full_atom_pair.first)][{
                    as_int(restore_member.full_atom_pair.second),
                    {restore_member.full_R.x,
                     restore_member.full_R.y,
                     restore_member.full_R.z}}];
                if (!target.empty())
                {
                    throw LIBRPA_RUNTIME_ERROR(
                        "Duplicate full-sector chi0 block appears during symmetry restore");
                }
                target = RI::Tensor<Tdata>({nr, nc});
                max_cols = std::max(max_cols, nc);
                tasks.push_back({input.ptr(), target.ptr(), &left, &right,
                    symmetry_rspace_restore_member_is_antiunitary(symmetry_ctx, restore_member)});
            }
        }
    }

    // Allocate and validate the maps before the parallel region. Each
    // destination block has one writer and all source tensors stay alive.
    const bool parallel = tasks.size() > 1 && max_cols >= 32;
    std::vector<cplxdb> scratch(max_cols * (parallel ? omp_get_max_threads() : 1));
    #pragma omp parallel for schedule(dynamic) if(parallel)
    for (std::size_t k = 0; k < tasks.size(); ++k)
    {
        const auto &task = tasks[k];
        const auto nc = task.right->size();
        auto *row = scratch.data() + omp_get_thread_num() * max_cols;
        for (int i = 0; i < task.left->size(); ++i)
        {
            task.left->multiply_row(i, task.input, nc, row);
            for (int j = 0; j < nc; ++j)
            {
                const auto value = task.right->multiply_adjoint_column(row, j);
                // The spin trace leaves a conjugation for antiunitary operations.
                if constexpr (std::is_same_v<Tdata, cplxdb>)
                    task.output[static_cast<std::size_t>(i) * nc + j] = task.conjugate ? std::conj(value) : value;
                else
                    task.output[static_cast<std::size_t>(i) * nc + j] = value.real();
            }
        }
    }
    return tensors_full;
}
#endif

template <typename Tdata>
static std::vector<Chi0CollectMap<Tdata>> split_chi0_map_by_collect_plan(
    const Chi0CollectPlan &plan,
    Chi0CollectMap<Tdata> &chi0s)
{
    std::vector<Chi0CollectMap<Tdata>> chunks(plan.nchunks());
    if (plan.nchunks() == 0)
        return chunks;
    for (auto &I_JRs : chi0s)
    {
        const int I = I_JRs.first;
        for (auto &JR_tensor : I_JRs.second)
        {
            const int J = JR_tensor.first.first;
            const auto &R = JR_tensor.first.second;
            const auto ichunk = chunk_index_for_chi0_key(plan, I, J, R);
            chunks[ichunk][I][JR_tensor.first] = std::move(JR_tensor.second);
        }
    }
    chi0s.clear();
    return chunks;
}

static Chi0CollectRequest padding_s0_s1_for_plan_chunk(
    const Chi0CollectPlan &plan, const std::size_t ichunk)
{
    if (plan.nchunks() == 0 || plan.n_R == 0)
        return {{}, {}};
    const auto offset = plan.chunk_offsets[std::min(ichunk, plan.nchunks() - 1)];
    auto it = std::upper_bound(plan.pair_offsets.begin(), plan.pair_offsets.end(), offset);
    if (it == plan.pair_offsets.begin())
        return {{0}, {0}};
    const auto pair_idx = static_cast<std::size_t>((it - plan.pair_offsets.begin()) - 1);
    const auto IJ = upper_pair_from_index(plan.n_atoms, pair_idx);
    return {{IJ.first}, {IJ.second}};
}

template <typename Tdata>
static Chi0CollectMap<Tdata> take_chi0_collect_s0_chunk(
    Chi0CollectMap<Tdata> &chi0s, const std::set<int> &s0_chunk)
{
    Chi0CollectMap<Tdata> selected;
    for (auto it_I = chi0s.begin(); it_I != chi0s.end(); )
    {
        if (s0_chunk.count(it_I->first) == 0)
        {
            ++it_I;
            continue;
        }
        selected[it_I->first] = std::move(it_I->second);
        it_I = chi0s.erase(it_I);
    }
    return selected;
}

template <typename Tdata>
static void accumulate_chi0_collect_map(
    Chi0CollectMap<Tdata> &dst, const Chi0CollectMap<Tdata> &src)
{
    for (const auto &IJRc : src)
    {
        const auto I = IJRc.first;
        for (const auto &JRc : IJRc.second)
        {
            const auto J = JRc.first.first;
            const auto R = JRc.first.second;
            const auto &chi0 = JRc.second;
            if (dst[I][{J, R}].empty())
            {
                dst[I][{J, R}] = RI::Tensor<Tdata>({chi0.shape[0], chi0.shape[1]});
            }
            dst[I][{J, R}] += chi0;
        }
    }
}

static void reduce_chi0_q_partial_to_q_owner(
    const map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q_partial,
    const std::vector<Vector3_Order<double>> &qlist_owner,
    const std::vector<atpair_t> &atpairs,
    const AtomicBasis &atbasis_abf,
    const int q_owner,
    MPI_Comm comm_qpoint,
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q_work)
{
    int my_q_rank = 0;
    MPI_Comm_rank(comm_qpoint, &my_q_rank);
    const bool is_q_owner = my_q_rank == q_owner;
    const std::complex<double> one(1.0, 0.0);

    for (const auto &freq_q : chi0_q_partial)
    {
        const double freq = freq_q.first;
        for (const auto &q : qlist_owner)
        {
            for (const auto &atpair : atpairs)
            {
                const auto Mu = atpair.first;
                const auto Nu = atpair.second;
                const auto &chi0_partial = freq_q.second.at(q).at(Mu).at(Nu);
                if (chi0_partial.size == 0)
                    continue;
                std::vector<std::complex<double>> chi0_reduced;
                if (is_q_owner)
                    chi0_reduced.resize(chi0_partial.size);
                MPI_Reduce(chi0_partial.c,
                           is_q_owner ? chi0_reduced.data() : chi0_partial.c,
                           chi0_partial.size, MPI_DOUBLE_COMPLEX, MPI_SUM,
                           q_owner, comm_qpoint);
                if (!is_q_owner)
                    continue;
                auto &chi0 = chi0_q_work.at(freq).at(q).at(Mu).at(Nu);
                if (chi0.size == 0)
                    chi0.create(atbasis_abf[Mu], atbasis_abf[Nu]);
                LapackConnector::axpy(chi0.size, one, chi0_reduced.data(), 1, chi0.c, 1);
            }
        }
    }
}

Chi0::Chi0(const MeanField &mf_in, const AtomicBasis &atbasis_wfc_in,
           const AtomicBasis &atbasis_abf_in, const PeriodicBoundaryData &pbc_in,
           const SymmetryContext &symmetry_context_in,
           const TFGrids &tfg_in, const KPointBlacsParallelContext &kblacs_ctxt_in,
           const ArrayDesc &desc_wfc_in, bool is_mf_eigvec_k_distributed,
           const bool use_symmetry_context_in)
    : qpoint_view_(build_symmetry_qpoint_view(symmetry_context_in, pbc_in, use_symmetry_context_in)),
      mf(mf_in),
      desc_wfc(desc_wfc_in),
      atbasis_wfc(atbasis_wfc_in),
      atbasis_abf(atbasis_abf_in),
      pbc(pbc_in),
      symmetry_context(symmetry_context_in),
      use_symmetry_context(use_symmetry_context_in),
      tfg(tfg_in),
      comm_h(kblacs_ctxt_in.comm_global_h),
      kblacs_ctxt(kblacs_ctxt_in)
{
    comm_h.check_initialized();
    if (tfg.get_grid_type() == LIBRPA_TFGRID_FD_MATSUBARA)
    {
        const auto &reference = mf.get_fermi_dirac_reference();
        const double beta_kbt = tfg.get_finite_beta_ha_inv() * reference.kbt_ha;
        if (!reference.enabled || !std::isfinite(beta_kbt) || std::abs(beta_kbt - 1.0) > 1e-10)
            throw LIBRPA_RUNTIME_ERROR(
                "finite-beta chi0 requires an FD reference at the grid temperature");
    }
    is_mf_eigvec_k_distributed_ = is_mf_eigvec_k_distributed;
    // Runtime options
    gf_threshold = 1e-9;
    libri_threshold_C = 0.0;
    libri_threshold_G = 0.0;
    libri_collect_s0_chunk = 0;
    libri_collect_max_bytes = 0;
    nbands_G = -1;
}

void check_chi0_collective_error(const MpiCommHandler &comm, const std::string &error)
{
    const int failed = !error.empty();
    int any_failed = 0;
    comm.allreduce(&failed, &any_failed, 1, MPI_MAX);
    if (any_failed)
        throw LIBRPA_RUNTIME_ERROR(
            (error.empty() ? "Chi0: another rank rejected the response operation" : error));
}

void Chi0::set_band_selection(const BandSelection &selection)
{
    const int shape[] = {mf.get_n_spins(), mf.get_n_kpoints(), mf.get_n_bands(),
                         !selection.empty()};
    int minimum[4], maximum[4];
    comm_h.allreduce(shape, minimum, 4, MPI_MIN);
    comm_h.allreduce(shape, maximum, 4, MPI_MAX);
    std::string error;
    BandSelection candidate;
    std::vector<double> flat, reference;
    try
    {
        for (int i = 0; i < 4; ++i)
            if (minimum[i] != maximum[i])
                throw LIBRPA_RUNTIME_ERROR(
                    "Chi0 band selection dimensions or enablement differ between ranks");
        if (!selection.empty())
        {
            if (shape[0] < 1 || shape[1] < 1 || shape[2] < 1 ||
                selection.size() != static_cast<std::size_t>(shape[0]))
                throw LIBRPA_RUNTIME_ERROR(
                    "Chi0 band selection requires the full spin/k/band dimensions");
            for (const auto &spin : selection)
            {
                if (spin.size() != static_cast<std::size_t>(shape[1]))
                    throw LIBRPA_RUNTIME_ERROR("Chi0 band selection has the wrong k-point count");
                for (const auto &bands : spin)
                {
                    if (bands.size() != static_cast<std::size_t>(shape[2]))
                        throw LIBRPA_RUNTIME_ERROR("Chi0 band selection has the wrong band count");
                    for (const auto selected : bands)
                    {
                        if (!std::isfinite(selected) || selected < 0 || selected > 1)
                            throw LIBRPA_RUNTIME_ERROR(
                                "Chi0 endpoint weights must be finite and between zero and one");
                        flat.push_back(selected);
                    }
                }
            }
        }
        candidate = selection;
        reference = flat;
    }
    catch (const std::exception &e)
    {
        error = e.what();
    }
    check_chi0_collective_error(comm_h, error);
    for (std::size_t offset = 0; offset < reference.size();)
    {
        const int count =
            static_cast<int>(std::min<std::size_t>(reference.size() - offset, 1048576));
        MPI_Bcast(reference.data() + offset, count, MPI_DOUBLE, 0, comm_h.comm);
        offset += count;
    }
    check_chi0_collective_error(
        comm_h, reference == flat ? "" : "Chi0 band selections differ between ranks");
    if (!candidate.empty() && use_symmetry_context && qstar_only_symmetry)
    {
        try
        {
            validate_symmetry_band_weights(mf, atbasis_wfc, pbc, symmetry_context, candidate);
        }
        catch (const std::exception &failure)
        {
            error = failure.what();
        }
        check_chi0_collective_error(comm_h, error);
    }
    band_selection_.swap(candidate);
}

Chi0QMap Chi0::take_chi0_q() noexcept
{
    Chi0QMap result;
    result.swap(chi0_q);
    return result;
}

void Chi0::swap_chi0_q(Chi0QMap &other) noexcept { chi0_q.swap(other); }

void Chi0::replace_chi0_q_by_difference(const Chi0QMap &full)
{
    Chi0QMap difference;
    std::string error;
    try
    {
        const auto accumulate = [&](const Chi0QMap &response, double sign)
        {
            for (const auto &[omega, qs] : response)
                for (const auto &[q, atoms] : qs)
                    for (const auto &[i, js] : atoms)
                        for (const auto &[j, block] : js)
                        {
                            const auto &frequencies = tfg.get_freq_nodes();
                            if (!std::isfinite(omega) ||
                                std::find(frequencies.begin(), frequencies.end(), omega) ==
                                    frequencies.end() ||
                                qpoint_view_.weights.count(q) == 0 || i < 0 || j < 0 || i > j ||
                                i >= atbasis_abf.n_atoms || j >= atbasis_abf.n_atoms ||
                                block.nr != static_cast<int>(atbasis_abf[i]) ||
                                block.nc != static_cast<int>(atbasis_abf[j]) ||
                                block.size != block.nr * block.nc || (block.size && !block.c))
                                throw LIBRPA_RUNTIME_ERROR(
                                    "Chi0 response difference has incompatible frequency/q/basis "
                                    "blocks");
                            auto &target = difference[omega][q][i][j];
                            if (!target.c) target.create(block.nr, block.nc);
                            for (int k = 0; k < block.size; ++k)
                            {
                                if (!std::isfinite(block.c[k].real()) ||
                                    !std::isfinite(block.c[k].imag()))
                                    throw LIBRPA_RUNTIME_ERROR(
                                        "Chi0 response difference contains a non-finite matrix");
                                target.c[k] += sign * block.c[k];
                                if (!std::isfinite(target.c[k].real()) ||
                                    !std::isfinite(target.c[k].imag()))
                                    throw LIBRPA_RUNTIME_ERROR(
                                        "Chi0 response difference overflowed");
                            }
                        }
        };
        accumulate(full, 1.0);
        accumulate(chi0_q, -1.0);
    }
    catch (const std::exception &e)
    {
        error = e.what();
    }
    check_chi0_collective_error(comm_h, error);
    chi0_q.swap(difference);
}

void Chi0::build(LibrpaParallelRouting routing, LibrpaMethod method, const Cs_LRI &Cs,
                 const std::vector<atpair_t> &atpairs_ABF, const AtomicBasis &abf_Cs,
                 std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
                 const BlacsCtxtHandler &blacs_ctxt_h, bool use_gpu, bool store_real_gamma)
{
    using librpa_int::global::lib_printf;

    std::string method_error;
    bool use_space_time = tfg.has_time_grids();
    if (method == LIBRPA_METHOD_SPACE_TIME)
    {
        if (!use_space_time)
            method_error = "chi0_method = space_time requires a grid with time nodes";
    }
    else if (method == LIBRPA_METHOD_CONVENTIONAL)
        use_space_time = false;
    else if (method != LIBRPA_METHOD_AUTO && method != LIBRPA_METHOD_UNSET)
        method_error = "Unknown chi0_method";
    check_chi0_collective_error(comm_h, method_error);

    // Selected responses use the same replicated scalar/spinor LIBRI kernel as P0.
    // Other routes must not silently ignore an attached selection.
    if (!band_selection_.empty())
    {
        const bool supported =
            uses_libri_layout(routing) && !is_mf_eigvec_k_distributed_ &&
            (!use_symmetry_context || qstar_only_symmetry) &&
            (mf.get_n_spinor() == 1 || (mf.get_n_spinor() == 2 && mf.get_n_spins() == 1)) &&
            use_space_time;
        check_chi0_collective_error(
            comm_h, supported ? ""
                              : "Chi0 selected bands require scalar/spinor full-grid LIBRI with "
                                "replicated eigenvectors and time grids");
    }

    if (nbands_G > mf.get_n_bands())
        throw LIBRPA_RUNTIME_ERROR("n_bands_chi0 exceeds the number of input bands");
    band_mask.clear();
    if (nbands_G >= 0 || n_bands_exclude > 0)
    {
        band_mask.assign(mf.get_n_bands(), false);
        const auto n_bands_used = nbands_G < 0 ? mf.get_n_bands() : nbands_G;
        std::fill_n(band_mask.begin(), n_bands_used, true);
        std::fill_n(band_mask.begin(), n_bands_exclude, false);
    }

    gf_save = gf_discard = 0;
    // reset chi0_q in case the method was called before
    chi0_q.clear();
    real_gamma_chi0_.clear();
    Rlist_gf.clear();

    // If not using shrinking (sinvS is empty), abf_Cs must be the same as the initial atbasis_abf
    if (sinvS.size() == 0)
    {
        if (abf_Cs != atbasis_abf)
            throw LIBRPA_RUNTIME_ERROR("abf_Cs != atbasis_abf for non-shrinking chi0");
    }

    if (direct_bandpair_tetrahedron_reference_requested(
            std::getenv("LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE")))
    {
        run_direct_bandpair_chi0_tetrahedron_reference(Cs, abf_Cs, sinvS, atpairs_ABF);
        return;
    }

    if (comm_h.is_root())
    {
        tfg.show();
        lib_printf("Chi0 method: %s\n", use_space_time ? "space-time" : "conventional");
    }
    comm_h.barrier();

    const int natom = atbasis_abf.n_atoms;

    // use space-time method
    if (use_space_time)
    {
        Rlist_gf.clear();
        const bool use_tetra_unfolded_grid =
            tfg.get_grid_type() == LIBRPA_TFGRID_FD_MATSUBARA &&
            collective_tetrahedron_full_gw_requested(comm_h);
        const auto tetra_grid = use_tetra_unfolded_grid
                                    ? build_tetrahedron_unfolded_grid(
                                          this->pbc.period, tetrahedron_unfolded_image_factors())
                                    : TetrahedronUnfoldedGrid{this->pbc.period, this->pbc.Rlist};
        const auto &source_Rlist = use_tetra_unfolded_grid ? tetra_grid.Rlist : this->pbc.Rlist;
        Rlist_gf.insert(Rlist_gf.end(), source_Rlist.begin(), source_Rlist.end());
        if (use_tetra_unfolded_grid && comm_h.is_root())
            global::lib_printf(
                "Finite-temperature tetrahedron chi0: expanded real-space period = (%d,%d,%d), "
                "images = %zu\n",
                tetra_grid.period.x, tetra_grid.period.y, tetra_grid.period.z,
                tetra_grid.Rlist.size());

        if (uses_libri_layout(routing))
        {
            const auto atpairs_gf = generate_atom_pair_from_nat(natom, true);
            if (comm_h.is_root())
                global::lib_printf("Total count of GFs IJR: %zu\n",
                                               atpairs_gf.size() * Rlist_gf.size());
            this->IJRs_gf_local = librpa_int::dispatch_vector_prod(
                atpairs_gf, Rlist_gf, comm_h.myid, comm_h.nprocs, true, true);
            printf_comm_coll(comm_h, "| Number of GFs IJR on Proc %4d: %zu\n", comm_h.myid,
                             this->IJRs_gf_local.size());
        }
        else
        {
            for (auto tau : tfg.get_time_nodes())
            {
                for (auto R : Rlist_gf)
                {
                    build_gf_Rt(R, tau);
                    build_gf_Rt(R, -tau);
                }
            }
            if (comm_h.is_root())
            {
                // cout << " Green threshold: " << gf_R_threshold << endl;
                global::lib_printf("Finished construction of R-space Green's function\n");
                global::lib_printf("| Saved Green's function:     %zu\n", gf_save);
                global::lib_printf("| Discarded Green's function: %zu\n\n", gf_discard);
            }
        }
        build_chi0_q_space_time(routing, Cs, atpairs_ABF, abf_Cs, sinvS, blacs_ctxt_h, use_gpu,
                               store_real_gamma);
    }
    else
    {
        check_chi0_collective_error(comm_h,
            !sinvS.empty() || abf_Cs != atbasis_abf
                ? "Conventional chi0 does not support auxiliary shrinking"
                : "");
        // conventional method does not need to build Green's function explicitly
        build_chi0_q_conventional(routing, Cs, atpairs_ABF);
    }

    if (direct_bandpair_chi0_diagnostic_requested(std::getenv("LIBRPA_DIRECT_CHI0_BANDPAIR_DIAG")))
    {
        run_direct_bandpair_chi0_diagnostic(Cs, abf_Cs, sinvS);
    }

    // Free the intermediate Green's functions to lower memory load
    this->free_gf_Rt();
}

void Chi0::build_gf_Rt(Vector3_Order<int> R, double tau)
{
    global::profiler.start("cal_Green_func", "space-time Green's function");

    const auto nkpts = mf.get_n_kpoints();
    const auto nspins = mf.get_n_spins();
    const auto nbands = mf.get_n_bands();
    const auto naos = mf.get_n_aos();
    const int natom = atbasis_abf.n_atoms;

    const auto nsoc = 1; // TODO replace with meanfield member variable
    const bool use_soc = mf.get_n_spinor() > 1;

    assert(tau != 0);

    // temporary Green's function
    matrix gf_Rt_is_global(naos, naos);

    for (int is = 0; is != nspins; is++)
    {
        for (int isoc1 = 0; isoc1 != nsoc; isoc1++)
        {
            for (int isoc2 = 0; isoc2 != nsoc; isoc2++)
            {
                gf_Rt_is_global.zero_out();
                if (is_mf_eigvec_k_distributed_)
                {
                    const auto gf_tau_R = get_gf_cplx_imagtimes_Rs_kpara(is, isoc1, isoc2, this->mf, pbc.kfrac_list, {tau}, {R}, comm_h, band_mask);
                    gf_Rt_is_global += gf_tau_R.at(tau).at(R).real();
                }
                else
                {
                    for (int ik = 0; ik != nkpts; ik++)
                    {
                        double ang = - pbc.klist[ik] * (R * pbc.latvec) * TWO_PI;
                        complex<double> kphase = complex<double>(cos(ang), sin(ang));
                        const auto &ev1 = mf.get_eigenvectors().at(is).at(isoc1).at(ik);
                        const auto &ev2 = mf.get_eigenvectors().at(is).at(isoc2).at(ik);
                        auto scaled_wfc_conj = conj(ev2);
                        for (int ib = 0; ib != nbands; ib++)
                        {
                            const double scale_ib = !band_mask.empty() && !band_mask[ib]
                                ? 0.0
                                : mf.green_spectral_amplitude(
                                      is, ik, ib, tau, 1.0 / static_cast<double>(nkpts));
                            LapackConnector::scal(naos, scale_ib, scaled_wfc_conj.c + naos * ib, 1);
                        }
                        gf_Rt_is_global += (kphase * transpose(ev1, false) * scaled_wfc_conj).real();
                    }
                    if (tau < 0) gf_Rt_is_global *= -1.;
                }
                omp_lock_t gf_lock;
                omp_init_lock(&gf_lock);
#pragma omp parallel for schedule(dynamic)
                for (int I = 0; I != natom; I++)
                {
                    const auto I_num = atbasis_wfc[I];
                    for (int J = 0; J != natom; J++)
                    {
                        const auto J_num = atbasis_wfc[J];
                        matrix tmp_green(I_num, J_num);
                        for (size_t i = 0; i != I_num; i++)
                        {
                            size_t i_glo = atbasis_wfc.get_global_index(I, i);
                            for (size_t j = 0; j != J_num; j++)
                            {
                                size_t j_glo = atbasis_wfc.get_global_index(J, j);
                                tmp_green(i, j) = gf_Rt_is_global(i_glo, j_glo);
                            }
                        }
                        if (tmp_green.absmax() > gf_threshold)
                        {
                            // cout<<" max_green_ele:  "<<tmp_green.absmax()<<endl;
                            omp_set_lock(&gf_lock);
                            gf_is_R_tau[is][isoc1][isoc2][I][J][R][tau] = std::move(tmp_green);
                            omp_unset_lock(&gf_lock);
                            gf_save++;
                        }
                        else
                        {
                            gf_discard++;
                        }
                    }
                }
                omp_destroy_lock(&gf_lock);
#pragma omp barrier
            }
        }
    }
    global::profiler.stop("cal_Green_func");
}


void Chi0::free_gf_Rt()
{
    this->gf_is_R_tau.clear();
}

static bool broadcast_env_not_zero(const MpiCommHandler &comm_h, const char *name)
{
    int enabled = 1;
    if (comm_h.is_root())
    {
        const char *val = std::getenv(name);
        if (val && std::string(val) == "0") enabled = 0;
    }
    MPI_Bcast(&enabled, 1, MPI_INT, 0, comm_h.comm);
    return enabled != 0;
}

static double thermal_kms_beta_tol(const double beta, const double max_abs_e_ha)
{
    const double exact_mirror_ulp =
        4.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, beta);
    const double energy_bound_tol = 1.0e-12 / std::max(1.0, 2.0 * max_abs_e_ha);
    return std::min(1.0e-12 * std::max(1.0, beta), std::max(exact_mirror_ulp, energy_bound_tol));
}

static double thermal_max_abs_band_energy_ha(const MpiCommHandler &comm_h, const MeanField &mf,
                                             const std::vector<bool> &band_mask)
{
    const auto &fd = mf.get_fermi_dirac_reference();
    const double mu_ha = fd.chemical_potential_ha;
    double max_abs_e = 0.0;
    const auto &eskb = mf.get_eigenvals();
    const int ns = mf.get_n_spins();
    const int nk = mf.get_n_kpoints();
    const int nb = mf.get_n_bands();
    for (int ispin = 0; ispin < ns && static_cast<std::size_t>(ispin) < eskb.size(); ++ispin)
    {
        if (eskb[ispin].nr < nk || eskb[ispin].nc < nb || !eskb[ispin].c) continue;
        for (int ik = 0; ik < nk; ++ik)
        {
            for (int ib = 0; ib < nb; ++ib)
            {
                if (!band_mask.empty() && static_cast<std::size_t>(ib) < band_mask.size() &&
                    !band_mask[static_cast<std::size_t>(ib)])
                    continue;
                const double e = eskb[ispin](ik, ib);
                if (std::isfinite(e))
                    max_abs_e = std::max(max_abs_e, std::abs(e - mu_ha));
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &max_abs_e, 1, MPI_DOUBLE, MPI_MAX, comm_h.comm);
    return max_abs_e;
}

// Deterministic, mutually-closest KMS pairing for tau + tau' == beta.
// Distinct mirror pairs (it < jt) are always matched before self-pairing a midpoint
// so near-midpoint symmetric pairs (beta/2 - eps, beta/2 + eps) pair cleanly with
// each other rather than self-pairing. Tolerance scales with the active band energy
// window so a shifted mirror node cannot drop exp(-2*E*delta_tau) accuracy.
static std::size_t build_thermal_kms_pairs(const std::vector<double> &times, const double beta,
                                           const double max_abs_e_ha,
                                           std::vector<int> &kms_mirror,
                                           std::vector<char> &kms_skip)
{
    const std::size_t ntau = times.size();
    kms_mirror.assign(ntau, -1);
    kms_skip.assign(ntau, 0);
    const double beta_tol = thermal_kms_beta_tol(beta, max_abs_e_ha);
    std::vector<int> best_distinct(ntau, -1);
    for (std::size_t it = 0; it < ntau; ++it)
    {
        int best_jt = -1;
        double best_err = beta_tol;
        int match_count = 0;
        for (std::size_t jt = 0; jt < ntau; ++jt)
        {
            if (jt == it) continue;
            const double err = std::abs(times[it] + times[jt] - beta);
            if (err <= beta_tol)
            {
                ++match_count;
                if (best_jt < 0 || err < best_err)
                {
                    best_jt = static_cast<int>(jt);
                    best_err = err;
                }
            }
        }
        // Only accept an unambiguous mirror partner (reject near-coincident duplicate targets).
        if (match_count == 1) best_distinct[it] = best_jt;
    }
    std::size_t n_eval = 0;
    for (std::size_t it = 0; it < ntau; ++it)
    {
        if (kms_skip[it]) continue;
        ++n_eval;
        const int jt = best_distinct[it];
        if (jt > static_cast<int>(it) && !kms_skip[static_cast<std::size_t>(jt)] &&
            best_distinct[static_cast<std::size_t>(jt)] == static_cast<int>(it))
        {
            kms_mirror[it] = jt;
            kms_skip[static_cast<std::size_t>(jt)] = 1;
        }
    }
    return n_eval;
}


void Chi0::build_chi0_q_space_time(const LibrpaParallelRouting routing,
                                   const Cs_LRI &Cs,
                                   const vector<atpair_t> &atpairs_ABF,
                                   const AtomicBasis &abf_shrink,
                                   std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
                                   const BlacsCtxtHandler &blacs_ctxt_h, bool use_gpu,
                                   bool store_real_gamma)
{
    const bool finite_temperature = tfg.get_grid_type() == LIBRPA_TFGRID_FD_MATSUBARA;
    if (finite_temperature && !uses_libri_layout(routing))
        throw LIBRPA_RUNTIME_ERROR(
            "finite-temperature space-time chi0 currently requires LibRI or LibGDLA routing");
    bool use_complex_tensor = mf.get_n_spinor() > 1 || finite_temperature;
    if (finite_temperature)
    {
        const bool tetra_full_gw = collective_tetrahedron_full_gw_requested(comm_h);
        const bool tetra_source_g = collective_tetrahedron_source_g_requested(comm_h);
        if (mf.get_n_spinor() == 1 && uses_libri_layout(routing))
        {
            const bool env_allows_real =
                broadcast_env_not_zero(comm_h, "LIBRPA_THERMAL_REAL_TENSOR") &&
                broadcast_env_not_zero(comm_h, "LIBRPA_THERMAL_KMS_FOLD");
            const auto &fd = mf.get_fermi_dirac_reference();
            if (env_allows_real && fd.enabled && std::isfinite(fd.kbt_ha) && fd.kbt_ha > 0.0 &&
                !this->is_mf_eigvec_k_distributed_ && this->band_selection_.empty() &&
                !tetra_full_gw && !tetra_source_g && tfg.get_n_time_grids() > 0 &&
                tfg.get_n_grids() > 0 && !pbc.Rlist.empty())
            {
                const double beta = 1.0 / fd.kbt_ha;
                const auto &times = tfg.get_time_nodes();
                const std::size_t ntau = times.size();
                const std::size_t nfreq = tfg.get_n_grids();
                const double max_abs_e = thermal_max_abs_band_energy_ha(comm_h, mf, this->band_mask);
                const double beta_tol = thermal_kms_beta_tol(beta, max_abs_e);
                std::vector<int> kms_mirror;
                std::vector<char> kms_skip;
                (void)build_thermal_kms_pairs(times, beta, max_abs_e, kms_mirror, kms_skip);
                bool grid_supports_real_kms = true;
                for (std::size_t it = 0; it < ntau && grid_supports_real_kms; ++it)
                {
                    if (kms_skip[it]) continue;
                    const int partner = kms_mirror[it];
                    if (partner < 0 && std::abs(2.0 * times[it] - beta) > beta_tol)
                    {
                        grid_supports_real_kms = false;
                        break;
                    }
                    for (std::size_t ifreq = 0; ifreq < nfreq; ++ifreq)
                    {
                        const auto f1 = tfg.get_time_to_frequency_factor(ifreq, it);
                        if (partner < 0)
                        {
                            if (std::abs(f1.imag()) > 1.0e-12 * std::max(1.0, std::abs(f1)))
                            {
                                grid_supports_real_kms = false;
                                break;
                            }
                        }
                        else
                        {
                            const auto f2 = tfg.get_time_to_frequency_factor(
                                ifreq, static_cast<std::size_t>(partner));
                            const double scale = std::max(1.0, std::abs(f1) + std::abs(f2));
                            if (std::abs((f1 + f2).imag()) > 1.0e-12 * scale)
                            {
                                grid_supports_real_kms = false;
                                break;
                            }
                        }
                    }
                }
                if (grid_supports_real_kms)
                {
                    std::vector<double> all_taus;
                    all_taus.reserve(2 * ntau);
                    for (const double t : times)
                    {
                        all_taus.push_back(t);
                        all_taus.push_back(-t);
                    }
                    const bool use_gf_symmetry =
                        this->use_symmetry_context && !this->qstar_only_symmetry &&
                        symmetry_allows_gf_reuse(mf, symmetry_context, pbc.kfrac_list);
                    if (thermal_gf_all_times_are_real(comm_h, mf, pbc, symmetry_context,
                                                      use_gf_symmetry, atbasis_wfc, pbc.kfrac_list,
                                                      all_taus, this->band_mask))
                    {
                        use_complex_tensor = false;
                    }
                }
            }
        }
    }
    // int R_tau_size = Rlist_gf.size() * tfg_.size();
    if (uses_libri_layout(routing))
    {
        const bool request_gdla = routing == LIBRPA_ROUTING_LIBGDLA;
        if (comm_h.is_root())
        {
            std::cout << (request_gdla ? "Use LibGDLA for supported chi0 contractions" : "Use LibRI for chi0")
                      << std::endl;
        }
        if (use_complex_tensor)
            build_chi0_q_space_time_LibRI_routing<std::complex<double>>(Cs, atpairs_ABF, abf_shrink,
                                                                        sinvS, blacs_ctxt_h, request_gdla, use_gpu,
                                                                        false);
        else
            build_chi0_q_space_time_LibRI_routing<double>(Cs, atpairs_ABF, abf_shrink, sinvS,
                                                          blacs_ctxt_h, request_gdla, use_gpu,
                                                          finite_temperature ? false : store_real_gamma);
    }
    else if (routing == LIBRPA_ROUTING_RTAU)
    {
        // if (para_mpi.is_master())
        //     cout << "R_tau_routing" << endl;
        build_chi0_q_space_time_R_tau_routing(Cs, atpairs_ABF);
    }
    else
    {
        // if (para_mpi.is_master())
        //     cout << "atom_pair_routing" << endl;
        build_chi0_q_space_time_atom_pair_routing(Cs, atpairs_ABF);
    }
}

#ifdef LIBRPA_USE_LIBRI
template <typename Tdata>
static void build_gf_Rt_libri_serial(
    const MeanField &mf, const std::vector<bool> &band_mask,
    const Chi0::BandSelection &band_selection, const AtomicBasis &atbasis_wfc, int ispin, int isoc1,
    int isoc2, const PeriodicBoundaryData &pbc, const SymmetryContext &symmetry_context,
    const bool use_symmetry_context, const vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<std::pair<atpair_t, Vector3_Order<int>>> IJRs, double tau,
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>> &gf_libri)
{
    global::profiler.start("build_gf_Rt_libri_serial");

    const auto nkpts = mf.get_n_kpoints();
    const auto nbands = mf.get_n_bands();
    const auto naos = mf.get_n_aos();
    const bool use_tetrahedron_transform = tetrahedron_source_g_requested();

    assert(kfrac_list.size() == as_size(nkpts));

    std::map<Vector3_Order<int>, std::vector<atpair_t>> map_R_IJs;
    for (const auto &IJR : IJRs)
    {
        const auto &R = IJR.second;
        map_R_IJs[R].push_back(IJR.first);
    }
    global::ofs_myid << "map_R_IJs " << map_R_IJs << std::endl;

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts =
        atbasis_wfc.has_l_shells()
            ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
            : std::vector<SpeciesBasisLayout>{};
    const bool can_try_symmetry_kstar_restore =
        use_symmetry_context && !wfc_layouts.empty() && !use_tetrahedron_transform;
    const auto full_grid_kstar_representatives =
        can_try_symmetry_kstar_restore
            ? build_symmetry_full_grid_kstar_representative_indices(
                  symmetry_context, kfrac_list)
            : symmetry_kstar_representative_indices_t{};
    bool restore_symmetry_kstars_from_full_grid =
        !full_grid_kstar_representatives.empty();
    const bool restore_symmetry_kstars =
        can_try_symmetry_kstar_restore
        && !restore_symmetry_kstars_from_full_grid
        && can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw);
    std::map<Vector3_Order<int>, ComplexMatrix> gf_cplx_R;
    if (restore_symmetry_kstars || restore_symmetry_kstars_from_full_grid)
    {
        auto member_kfrac_targets = restore_symmetry_kstars_from_full_grid
            ? build_symmetry_full_grid_kstar_member_kfrac_targets(symmetry_context, kfrac_list)
            : build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc);
        const bool use_spinor_restore = mf.get_n_spinor() == 2;
        const auto restore_gf = [&](const std::vector<Vector3_Order<int>> &Rs_sel) {
            if (use_spinor_restore)
            {
                return extract_spinor_gf_block(
                    get_symmetry_restored_gf_cplx_imagtimes_Rs_spinor(
                        symmetry_context, wfc_layouts, mf, ispin, kfrac_list, {tau}, Rs_sel,
                        atom_nw, band_mask, &member_kfrac_targets,
                        restore_symmetry_kstars_from_full_grid ? &full_grid_kstar_representatives : nullptr),
                    isoc1, isoc2);
            }
            validate_kstar_band_cutoff_closure(symmetry_context, mf, band_mask);
            return get_symmetry_restored_gf_cplx_imagtimes_Rs(
                symmetry_context, wfc_layouts, mf, ispin, isoc1, isoc2, kfrac_list, {tau}, Rs_sel,
                atom_nw, band_mask, &member_kfrac_targets,
                restore_symmetry_kstars_from_full_grid ? &full_grid_kstar_representatives : nullptr);
        };
        std::vector<Vector3_Order<int>> Rs_this;
        Rs_this.reserve(map_R_IJs.size());
        for (const auto &R_IJs : map_R_IJs)
        {
            Rs_this.push_back(R_IJs.first);
        }
        // Full-grid wavefunctions can carry a gauge that is not reproduced exactly from k-star
        // metadata. Keep the representative route only when a cheap sample matches direct full-k.
        if (restore_symmetry_kstars_from_full_grid && !Rs_this.empty())
        {
            constexpr double restore_check_tol = 1e-6;
            const std::vector<Vector3_Order<int>> R_check{Rs_this.front()};
            const auto restored_check = restore_gf(R_check).at(tau).at(R_check.front());
            const auto direct_check =
                mf.get_gf_cplx_imagtimes_Rs(
                      ispin, isoc1, isoc2, kfrac_list, {tau}, R_check, band_mask).at(tau).at(R_check.front());
            const auto diff = restored_check - direct_check;
            if (diff.get_max_abs() > restore_check_tol)
            {
                restore_symmetry_kstars_from_full_grid = false;
                member_kfrac_targets.clear();
            }
        }
        if (restore_symmetry_kstars || restore_symmetry_kstars_from_full_grid)
            gf_cplx_R = std::move(restore_gf(Rs_this).at(tau));
    }

    // Fractional band selections and tetrahedron transforms require the per-band/tetra loop below.
    if (gf_cplx_R.empty() && !use_tetrahedron_transform && band_selection.empty() && tau != 0 &&
        (mf.get_n_spinor() == 1 || mf.get_n_spins() * mf.get_n_spinor() == 2))
    {
        const auto cells = batch_mean_field_cells(map_R_IJs, kfrac_list, naos);
        if (!cells.empty())
        {
            auto batch = mf.get_gf_cplx_imagtimes_Rs(
                ispin, isoc1, isoc2, kfrac_list, {tau}, cells, band_mask);
            gf_cplx_R = std::move(batch.at(tau));
        }
    }
    if (!gf_cplx_R.empty())
    {
        for (const auto &R_IJs : map_R_IJs)
        {
            const auto &R = R_IJs.first;
            const auto IJs = R_IJs.second;
            const std::array<int,3> Ra{R.x,R.y,R.z};
            const auto &gf_cplx = gf_cplx_R.at(R);
            omp_lock_t gf_lock;
            omp_init_lock(&gf_lock);
#pragma omp parallel for schedule(dynamic)
            for (const auto &IJ : IJs)
            {
                const auto &I = IJ.first;
                const auto &J = IJ.second;
                const auto nI = atbasis_wfc[I];
                const auto nJ = atbasis_wfc[J];
                auto ptr = std::make_shared<std::valarray<Tdata>>(nI * nJ);
                for (size_t i = 0; i != nI; i++)
                {
                    size_t i_glo = atbasis_wfc.get_global_index(I, i);
                    for (size_t j = 0; j != nJ; j++)
                    {
                        size_t j_glo = atbasis_wfc.get_global_index(J, j);
                        if constexpr (std::is_same<Tdata, std::complex<double>>::value)
                            (*ptr)[i*nJ+j] = gf_cplx(i_glo, j_glo);
                        else
                            (*ptr)[i*nJ+j] = gf_cplx(i_glo, j_glo).real();
                    }
                }
                omp_set_lock(&gf_lock);
                gf_libri[I][{J, Ra}] = RI::Tensor<Tdata>({nI, nJ}, ptr);
                omp_unset_lock(&gf_lock);
            }
            omp_destroy_lock(&gf_lock);
        }

        global::profiler.stop("build_gf_Rt_libri_serial");
        return;
    }

    for (const auto &R_IJs : map_R_IJs)
    {
        ComplexMatrix gf_cplx(naos, naos, true);
        // matrix gf_global(naos, naos, true);

        const auto R = R_IJs.first;
        const auto IJs = R_IJs.second;
        const auto tetra_weights = use_tetrahedron_transform
                                       ? build_tetrahedron_fourier_weights(kfrac_list, R)
                                       : std::vector<std::complex<double>>{};
        const std::array<int, 3> Ra{R.x, R.y, R.z};
        // global::ofs_myid << "Chi0 Handling IJs: " << IJs << " - R " << Ra << std::endl;

        // Compute the full G(R, tau) matrix
#pragma omp parallel for schedule(dynamic)
        for (int ik = 0; ik != nkpts; ik++)
        {
            complex<double> kphase;
            if (use_tetrahedron_transform)
                kphase = tetra_weights.at(ik) * static_cast<double>(nkpts);
            else
            {
                double ang = -(kfrac_list[ik] * R) * TWO_PI;
                kphase = complex<double>(cos(ang), sin(ang));
            }
            const auto &ev1 = mf.get_eigenvectors().at(ispin).at(isoc1).at(ik);
            const auto &ev2 = mf.get_eigenvectors().at(ispin).at(isoc2).at(ik);
            auto scaled_wfc_conj = conj(ev2);
            for (int ib = 0; ib != nbands; ib++)
            {
                double scale_ib = !band_mask.empty() && !band_mask[ib]
                    ? 0.0
                    : mf.green_spectral_amplitude(ispin, ik, ib, tau,
                                                  1.0 / static_cast<double>(nkpts));
                if (!band_selection.empty()) scale_ib *= band_selection[ispin][ik][ib];
                LapackConnector::scal(naos, scale_ib, scaled_wfc_conj.c + naos * ib, 1);
            }
            auto mat = (kphase * transpose(ev1, false) * scaled_wfc_conj);
#pragma omp critical
            {
                gf_cplx += mat;
            }
        }
        if (tau < 0) gf_cplx *= -1.;

        // Divide the full matrix to atom-pair blocks
        omp_lock_t gf_lock;
        omp_init_lock(&gf_lock);
#pragma omp parallel for schedule(dynamic)
        for (const auto &IJ : IJs)
        {
            const auto &I = IJ.first;
            const auto &J = IJ.second;
            const auto nI = atbasis_wfc[I];
            const auto nJ = atbasis_wfc[J];
            // 1D representation for row-major 2D array
            auto ptr = std::make_shared<std::valarray<Tdata>>(nI * nJ);
            for (size_t i = 0; i != nI; i++)
            {
                size_t i_glo = atbasis_wfc.get_global_index(I, i);
                for (size_t j = 0; j != nJ; j++)
                {
                    size_t j_glo = atbasis_wfc.get_global_index(J, j);
                    if constexpr (std::is_same<Tdata, std::complex<double>>::value)
                        (*ptr)[i*nJ+j] = gf_cplx(i_glo, j_glo);
                    else
                        (*ptr)[i*nJ+j] = gf_cplx(i_glo, j_glo).real();
                }
            }
            omp_set_lock(&gf_lock);
            gf_libri[I][{J, Ra}] = RI::Tensor<Tdata>({nI, nJ}, ptr);
            omp_unset_lock(&gf_lock);
        }
#pragma omp barrier
        omp_destroy_lock(&gf_lock);
    }

    global::profiler.stop("build_gf_Rt_libri_serial");
}

template <typename Tdata>
static void build_gf_Rt_libri_kpara(
    const MeanField &mf, const std::vector<bool> &band_mask,
    const MpiCommHandler &comm_h,
    const AtomicBasis &atbasis_wfc,
    int ispin, int ispinor_bra, int ispinor_ket,
    const vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<std::pair<atpair_t, Vector3_Order<int>>> IJRs, 
    double tau,
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>> &gf_libri)
{
    using namespace global;
    profiler.start("build_gf_Rt_libri_kpara");
    std::map<Vector3_Order<int>, std::vector<atpair_t>> map_R_IJs;
    const int n_basis = atbasis_wfc.nb_total;
    for (const auto &[IJ, R]: IJRs)
    {
        map_R_IJs[R].emplace_back(IJ);
    }
    std::vector<Vector3_Order<int>> Rs_this;
    for (const auto &[R, _]: map_R_IJs)
        Rs_this.emplace_back(R);
    ofs_myid << "map_R_IJs " << map_R_IJs << std::endl;
    const int n_Rs_this = as_int(map_R_IJs.size());
    int n_Rs_max = n_Rs_this;
    MPI_Allreduce(MPI_IN_PLACE, &n_Rs_max, 1, MPI_INT, MPI_MAX, comm_h.comm);
    // Compute the full G({R}, tau) matrices
    const auto gf_Rs_cplx = get_gf_cplx_imagtimes_Rs_kpara(ispin, ispinor_bra, ispinor_ket, mf,
                                                           kfrac_list, {tau}, Rs_this, comm_h, band_mask)
                                .at(tau);

    for (auto it = gf_Rs_cplx.cbegin(); it != gf_Rs_cplx.cend(); it++)
    {
        const auto &R = it->first;
        const auto &gf_cplx = it->second;
        const std::array<int,3> Ra{R.x,R.y,R.z};
        matrix gf_global;
        if constexpr (!std::is_same<Tdata, std::complex<double>>::value)
            gf_global = gf_cplx.real();
        const auto IJs = map_R_IJs.at(R);
        // global::ofs_myid << "Chi0 Handling IJs: " << IJs << " - R " << Ra << std::endl;
        // Divide the full matrix to atom-pair blocks
        omp_lock_t gf_lock;
        omp_init_lock(&gf_lock);
#pragma omp parallel for schedule(dynamic)
        for (const auto &IJ: IJs)
        {
            const auto &I = IJ.first;
            const auto &J = IJ.second;
            const auto nI = atbasis_wfc[I];
            const auto nJ = atbasis_wfc[J];
            // 1D representation for row-major 2D array
            auto ptr = std::make_shared<std::valarray<Tdata>>(nI * nJ);
            for (size_t i = 0; i != nI; i++)
            {
                const size_t i_glo = atbasis_wfc.get_global_index(I, i);
                for (size_t j = 0; j != nJ; j++)
                {
                    const size_t j_glo = atbasis_wfc.get_global_index(J, j);
                    const size_t index = j_glo + i_glo * n_basis;
                    if constexpr (std::is_same<Tdata, std::complex<double>>::value)
                        (*ptr)[i*nJ+j] = gf_cplx.c[index];
                    else
                        (*ptr)[i*nJ+j] = gf_global.c[index];
                }
            }
            omp_set_lock(&gf_lock);
            gf_libri[I][{J, Ra}] = RI::Tensor<Tdata>({nI, nJ}, ptr);
            omp_unset_lock(&gf_lock);
        }
#pragma omp barrier
        omp_destroy_lock(&gf_lock);
    }
    profiler.stop("build_gf_Rt_libri_kpara");
}

template <typename Tdata>
static void build_gf_Rt_libri_kblacs_para(
    const MeanField &mf,
    const KPointBlacsParallelContext &kblacs_ctxt,
    const ArrayDesc &desc_wfc, const ArrayDesc &desc_gf,
    const IndexScheduler &sched,
    const AtomicBasis &atbasis_wfc,
    int ispin, int ispinor_bra, int ispinor_ket,
    const PeriodicBoundaryData &pbc,
    const SymmetryContext &symmetry_context,
    const bool use_symmetry_context,
    const vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<Vector3_Order<int>> &Rs,
    double tau,
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>> &gf_libri,
    const std::vector<bool> &band_mask)
{
    global::profiler.start("build_gf_Rt_libri_kblacs_para", LIBRPA_VERBOSE_DEBUG);

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    const bool restore_symmetry_kstars =
        use_symmetry_context
        && can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw);
    if (global::should_output(LIBRPA_VERBOSE_DEBUG))
        global::ofs_myid << "Chi0 kBLACS GF IBZ-input restore: "
                         << (restore_symmetry_kstars ? "on" : "off") << std::endl;
    std::map<double, std::map<Vector3_Order<int>, Matz>> gf_imagtimes_Rs_cplx;
    if (restore_symmetry_kstars && mf.get_n_spinor() == 2)
    {
        gf_imagtimes_Rs_cplx = extract_spinor_gf_block_kblacs(
            get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para_spinor(
                ispin, mf, kfrac_list, {tau}, Rs, kblacs_ctxt, desc_wfc, desc_gf,
                symmetry_context, pbc, atbasis_wfc),
            ispinor_bra, ispinor_ket);
    }
    else if (restore_symmetry_kstars || (use_symmetry_context && mf.get_n_spinor() == 1))
    {
        gf_imagtimes_Rs_cplx = get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para(
            ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, {tau}, Rs, kblacs_ctxt,
            desc_wfc, desc_gf, symmetry_context, pbc, atbasis_wfc, band_mask);
    }
    else
    {
        gf_imagtimes_Rs_cplx = get_gf_cplx_imagtimes_Rs_kblacs_para(
            ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, {tau}, Rs, kblacs_ctxt,
            desc_wfc, desc_gf, band_mask);
    }
    auto &gf_Rs_cplx = gf_imagtimes_Rs_cplx.at(tau);

    for (auto &R_gf_cplx: gf_Rs_cplx)
    {
        const auto &R = R_gf_cplx.first;
        auto &mat_blacs = R_gf_cplx.second;
        auto pair_mat =
            get_ap_map_from_blacs_dist_scheduler(mat_blacs, sched, atbasis_wfc,
                                                 atbasis_wfc, desc_gf);
        for (auto &[pair, mat_ap]: pair_mat)
        {
            const auto &I = as_int(pair.first);
            const auto &J = as_int(pair.second);
            const auto &n_I = atbasis_wfc.get_atom_nb(I);
            const auto &n_J = atbasis_wfc.get_atom_nb(J);
            mat_ap.swap_to_row_major();
            if constexpr (std::is_same<Tdata, std::complex<double>>::value)
                gf_libri[I][{J, {R.x, R.y, R.z}}] =
                    RI::Tensor<Tdata>({n_I, n_J}, mat_ap.sptr());
            else
                gf_libri[I][{J, {R.x, R.y, R.z}}] =
                    RI::Tensor<Tdata>({n_I, n_J}, mat_ap.get_real().sptr());
        }
        mat_blacs.clear();
    }

    global::profiler.stop("build_gf_Rt_libri_kblacs_para");
}

// Perform both R-k Fourier transform and the active time-frequency transform of chi0
// Only for LibRI routing
template <typename Tdata>
static void chi_libri_ft_ct(
    const int &isp,
    const int &nspins,
    const int &it,
    const TFGrids &tfg,
    const AtomicBasis &atbasis_abf,
    const Matrix3 &latvec,
    const std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<Tdata>>> &chi0s_IJR,
    const vector<Vector3_Order<double>> &qlist, const vector<atpair_t> &atpairs_ABF,
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q)
{
    const bool use_soc = std::is_same<Tdata, std::complex<double>>::value;
    const auto tau = tfg.get_time_nodes()[it];
    // a simple vector container for OpenMP parallel
    vector<pair<std::array<int, 4>, std::vector<std::array<int, 3>>>> ifreq_iq_mu_nu_to_Rs;
    map<int, vector<pair<int, std::array<int, 3>>>> Mu_NuRs;
    const int nfreq = as_int(tfg.get_n_grids());
    const int nqpts = as_int(qlist.size());
    for (int ifreq = 0; ifreq < nfreq; ++ifreq)
    {
        for (int iq = 0; iq < nqpts; iq++)
        {
            for (const auto &[Mu, Nu]: atpairs_ABF)
            {
                std::vector<std::array<int, 3>> Rs;
                if (chi0s_IJR.count(Mu) == 0) continue;
                const int Nu_i = as_int(Nu);
                for (const auto &[JR, chi0s]: chi0s_IJR.at(Mu))
                {
                    if (JR.first == Nu_i)
                    {
                        Rs.push_back(JR.second);
                    }
                }
                ifreq_iq_mu_nu_to_Rs.push_back({{ifreq, iq, as_int(Mu), as_int(Nu)}, Rs});
            }
        }
    }

    global::ofs_myid << "is: " << isp << " tau: " << tau << "  qifreq_atpair_all.size()" << ifreq_iq_mu_nu_to_Rs.size() << std::endl;
    // ofs_myid << "qifreq_atpair_all: " << ifreq_iq_mu_nu_to_Rs << endl;
    global::ofs_myid << "available chi0s_IJR: " << chi0s_IJR.size() << std::endl;
    // ofs_myid << "Keys:" << endl;
    // print_keys(ofs_myid, chi0s_IJR);
    // ofs_myid << endl;
#pragma omp parallel for schedule(dynamic)
    for (const auto &index_Rs : ifreq_iq_mu_nu_to_Rs)
    {
        // ofs_myid << index_Rs.first << endl;
        const auto &ifreq = index_Rs.first[0];
        const auto &iq = index_Rs.first[1];
        const auto &q = qlist[iq];
        const auto &Mu = index_Rs.first[2];
        const auto &Nu = index_Rs.first[3];
        const auto &n_mu = atbasis_abf.get_atom_nb(Mu);
        const auto &n_nu = atbasis_abf.get_atom_nb(Nu);
        const double freq = tfg.get_freq_nodes()[ifreq];
        const auto trans = tfg.get_time_to_frequency_factor(ifreq, it);
        // ofs_myid << "Locating chi" << endl;
        const auto &chi = chi0_q[freq][q][static_cast<atom_t>(Mu)][static_cast<atom_t>(Nu)];
        // ofs_myid << n_mu << " " << n_nu << endl;
        ComplexMatrix cm_chi0(n_mu, n_nu);
        for (const auto &R: index_Rs.second)
        {
            const auto &chi_tensor = chi0s_IJR.at(Mu).at({Nu, R});
            Vector3_Order<int> Rint(R[0], R[1], R[2]);
            // profiler.start("chi0_libri_routing_ft_ct_1");
            // NOTE: ``if constexpr`` needs C++-17
            if constexpr (std::is_same<Tdata, std::complex<double>>::value)
            {
                LapackConnector::copy(cm_chi0.size, chi_tensor.ptr(), 1,
                                      reinterpret_cast<std::complex<double> *>(cm_chi0.c), 1);
            }
            else
            {
                LapackConnector::copy(cm_chi0.size, chi_tensor.ptr(), 1,
                                      reinterpret_cast<double *>(cm_chi0.c), 2);
            }
            // profiler.stop("chi0_libri_routing_ft_ct_1");

            const double arg = q * (Rint * latvec) * TWO_PI;
            const complex<double> kphase = complex<double>(cos(arg), sin(arg));
            if (use_soc)
                LapackConnector::axpy(cm_chi0.size, (trans * kphase), cm_chi0.c, 1, chi.c, 1);
            else
                LapackConnector::axpy(cm_chi0.size, 2.0 / nspins * (trans * kphase), cm_chi0.c, 1,
                                      chi.c, 1);
        }
    }
}

// The four LibRI CGGC sectors have already been summed in each input tensor.
// Folding is linear and may therefore be completed before the time-to-frequency
// accumulation. This avoids retaining one unfolded R map for every frequency.
template <typename Tdata>
static Chi0CollectMap<Tdata> fold_tetrahedron_chi0_R(const Chi0CollectMap<Tdata> &unfolded,
                                                     const Vector3_Order<int> &bvk_period)
{
    Chi0CollectMap<Tdata> folded;
    for (const auto &[Mu, blocks] : unfolded)
        for (const auto &[Nu_R, tensor] : blocks)
        {
            const Vector3_Order<int> R{Nu_R.second[0], Nu_R.second[1], Nu_R.second[2]};
            const auto R_folded = fold_tetrahedron_unfolded_translation(R, bvk_period);
            const Chi0BlockKey key{Nu_R.first, {R_folded.x, R_folded.y, R_folded.z}};
            auto &target = folded[Mu][key];
            if (target.empty())
                target = tensor.copy();
            else
                target += tensor;
    }
    return folded;
}

template <typename Tdata>
static void chi_libri_ct_accumulate_R(
    const int &isp,
    const double spin_scale,
    const int &it,
    const TFGrids &tfg,
    const Chi0CollectMap<Tdata> &chi0s_IJR,
    const vector<atpair_t> &atpairs_ABF,
    map<double, Chi0CollectMap<Tdata>> &chi0_freq_R)
{
    const auto tau = tfg.get_time_nodes()[it];
    const auto freqs = tfg.get_freq_nodes();
    // Keep frequency keys even when the band mask leaves no transitions.
    for (const auto freq : freqs) chi0_freq_R.try_emplace(freq);

    struct CTTask
    {
        const RI::Tensor<Tdata> *src;
        std::vector<RI::Tensor<Tdata> *> dst_by_freq;
    };

    std::vector<CTTask> tasks;
    for (const auto &[Mu, Nu] : atpairs_ABF)
    {
        const auto it_Mu = chi0s_IJR.find(Mu);
        if (it_Mu == chi0s_IJR.end()) continue;
        const int Nu_i = as_int(Nu);
        for (const auto &[JR, chi_tensor] : it_Mu->second)
        {
            if (JR.first != Nu_i) continue;
            CTTask task;
            task.src = &chi_tensor;
            task.dst_by_freq.reserve(freqs.size());
            for (const auto freq : freqs)
            {
                auto &dst = chi0_freq_R[freq][as_int(Mu)][JR];
                if (dst.empty())
                    dst = RI::Tensor<Tdata>(chi_tensor.shape);
                task.dst_by_freq.push_back(&dst);
            }
            tasks.push_back(std::move(task));
        }
    }

    global::ofs_myid << "is: " << isp << " tau: " << tau
                     << " ct_R_tasks.size() " << tasks.size() << std::endl;

#pragma omp parallel for schedule(dynamic)
    for (std::size_t itask = 0; itask < tasks.size(); ++itask)
    {
        const auto &task = tasks[itask];
        for (std::size_t ifreq = 0; ifreq != freqs.size(); ++ifreq)
        {
            const Tdata scale = spin_scale * time_to_frequency_factor_as<Tdata>(tfg, ifreq, it);
            *task.dst_by_freq[ifreq]->data += scale * *task.src->data;
        }
    }
}

#ifdef LIBRPA_USE_FFTW
// Only consume pairs with a complete local grid. Keep the direct sum for
// screened-out translations, partial q ownership and unsupported meshes.
template <typename Tdata>
static vector<atpair_t> fft_chi0_complete_pairs(
    const AtomicBasis &basis, const PeriodicBoundaryData &pbc, const Chi0CollectMap<Tdata> &input,
    const vector<Vector3_Order<double>> &qs, const vector<atpair_t> &pairs,
    map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old> &out, double scale)
{
    if (pairs.empty()) return {};
    constexpr auto kind = std::is_same_v<Tdata, double> ? SpatialFFT::Kind::real_r_to_q
                                                       : SpatialFFT::Kind::complex_r_to_q;
    SpatialFFT fft(kind, pbc.period_array, pbc.latvec, qs);
    if (!fft.available()) return pairs;

    vector<atpair_t> direct;
    for (const auto &[i, j] : pairs)
    {
        vector<Vector3_Order<int>> cells;
        vector<const Tdata *> src;
        const auto it = input.find(as_int(i));
        if (it != input.end())
            for (const auto &[jr, tensor] : it->second)
                if (jr.first == as_int(j))
                {
                    cells.emplace_back(jr.second);
                    src.push_back(tensor.ptr());
                }
        if (cells.size() == qs.size())
        {
            vector<complex<double> *> dst;
            for (const auto &q : qs)
            {
                auto &block = out[q][i][j];
                if (!block.size) block.create(basis[i], basis[j]);
                dst.push_back(block.c);
            }
            if (fft.r_to_q(cells, src, dst, basis[i] * basis[j], scale)) continue;
        }
        direct.emplace_back(i, j);
    }
    global::ofs_myid << "FFTW chi0 R->q blocks: " << pairs.size() - direct.size() << '\n';
    return direct;
}
#endif

template <typename Tdata>
static void chi_libri_ft_Rq_from_freq_R(
    const double freq,
    const AtomicBasis &atbasis_abf,
    const PeriodicBoundaryData &pbc,
    const Chi0CollectMap<Tdata> &chi0s_IJR,
    const vector<Vector3_Order<double>> &qlist,
    const vector<atpair_t> &atpairs_ABF,
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q)
{
    const auto &latvec = pbc.latvec;
#ifdef LIBRPA_USE_FFTW
    // The R-space cosine accumulation already applied the spin factor.
    const auto direct = fft_chi0_complete_pairs(atbasis_abf, pbc, chi0s_IJR, qlist,
                                                atpairs_ABF, chi0_q[freq], 1.0);
#else
    const auto &direct = atpairs_ABF;
#endif
    struct FTTerm
    {
        Vector3_Order<int> R;
        const RI::Tensor<Tdata> *tensor;
    };
    struct FTTask
    {
        Vector3_Order<double> q;
        int Mu;
        int Nu;
        std::vector<FTTerm> terms;
        ComplexMatrix *out;
    };

    std::vector<FTTask> tasks;
    for (const auto &q : qlist)
    {
        chi0_q[freq].try_emplace(q);
        for (const auto &[Mu_atom, Nu_atom] : direct)
        {
            const int Mu = as_int(Mu_atom);
            const int Nu = as_int(Nu_atom);
            const auto it_Mu = chi0s_IJR.find(Mu);
            if (it_Mu == chi0s_IJR.end()) continue;

            FTTask task;
            task.q = q;
            task.Mu = Mu;
            task.Nu = Nu;
            for (const auto &[JR, chi_tensor] : it_Mu->second)
            {
                if (JR.first != Nu) continue;
                task.terms.push_back({Vector3_Order<int>{JR.second[0], JR.second[1], JR.second[2]},
                                      &chi_tensor});
            }
            if (task.terms.empty()) continue;

            auto &chi = chi0_q[freq][q][Mu_atom][Nu_atom];
            if (chi.size == 0)
                chi.create(atbasis_abf[Mu_atom], atbasis_abf[Nu_atom]);
            task.out = &chi;
            tasks.push_back(std::move(task));
        }
    }

    global::ofs_myid << "freq: " << freq
                     << " delayed_ft_Rq_tasks.size() " << tasks.size() << std::endl;

#pragma omp parallel for schedule(dynamic)
    for (std::size_t itask = 0; itask < tasks.size(); ++itask)
    {
        const FTTask &task = tasks[itask];
        const auto n_mu = atbasis_abf.get_atom_nb(task.Mu);
        const auto n_nu = atbasis_abf.get_atom_nb(task.Nu);
        ComplexMatrix cm_chi0(n_mu, n_nu);
        for (const auto &term : task.terms)
        {
            if constexpr (std::is_same<Tdata, std::complex<double>>::value)
            {
                LapackConnector::copy(cm_chi0.size, term.tensor->ptr(), 1,
                                      reinterpret_cast<std::complex<double> *>(cm_chi0.c), 1);
            }
            else
            {
                LapackConnector::copy(cm_chi0.size, term.tensor->ptr(), 1,
                                      reinterpret_cast<double *>(cm_chi0.c), 2);
            }

            const complex<double> kphase = is_gamma_point(task.q)
                ? complex<double>(1.0, 0.0)
                : complex<double>(
                      cos(task.q * (term.R * latvec) * TWO_PI),
                      sin(task.q * (term.R * latvec) * TWO_PI));
            LapackConnector::axpy(cm_chi0.size, kphase, cm_chi0.c, 1, task.out->c, 1);
        }
    }
}

template <typename Tdata>
static void chi_libri_ft_Rq(
    const int &isp, const double spin_scale, const int &it, const TFGrids &tfg,
    const AtomicBasis &atbasis_abf,
    const PeriodicBoundaryData &pbc,
    const std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<Tdata>>> &chi0s_IJR,
    const vector<Vector3_Order<double>> &qlist, const vector<atpair_t> &atpairs_ABF,
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q)
{
    const auto tau = tfg.get_time_nodes()[it];
    const auto &latvec = pbc.latvec;
#ifdef LIBRPA_USE_FFTW
    const auto direct = fft_chi0_complete_pairs(atbasis_abf, pbc, chi0s_IJR, qlist, atpairs_ABF,
                                                chi0_q[tau], spin_scale);
#else
    const auto &direct = atpairs_ABF;
#endif
    // a simple vector container for OpenMP parallel
    vector<pair<std::array<int, 3>, std::vector<std::array<int, 3>>>> iq_mu_nu_to_Rs;
    map<int, vector<pair<int, std::array<int, 3>>>> Mu_NuRs;

    const int nqpts = as_int(qlist.size());
    for (int iq = 0; iq < nqpts; iq++)
    {
        for (const auto &atpair : direct)
        {
            const auto &Mu = atpair.first;
            const auto &Nu = atpair.second;
            std::vector<std::array<int, 3>> Rs;
            if (chi0s_IJR.count(Mu) == 0) continue;
            const int Nu_i = as_int(Nu);
            for (const auto &chi0s_JR : chi0s_IJR.at(Mu))
            {
                if (chi0s_JR.first.first == Nu_i)
                {
                    Rs.push_back(chi0s_JR.first.second);
                }
            }
            iq_mu_nu_to_Rs.push_back({{iq, static_cast<int>(Mu), static_cast<int>(Nu)}, Rs});
        }
    }

    global::ofs_myid << "is: " << isp << " tau: " << tau << " q_atpair_all.size()" << iq_mu_nu_to_Rs.size()
         << std::endl;
#pragma omp parallel for schedule(dynamic)
    for (const auto &index_Rs : iq_mu_nu_to_Rs)
    {
        const auto &iq = index_Rs.first[0];
        const auto &q = qlist[iq];
        const auto &Mu = index_Rs.first[1];
        const auto &Nu = index_Rs.first[2];
        const auto &n_mu = atbasis_abf.get_atom_nb(Mu);
        const auto &n_nu = atbasis_abf.get_atom_nb(Nu);
        auto &chi = chi0_q[tau][q][Mu][Nu];
        ComplexMatrix cm_chi0(n_mu, n_nu);
        for (const auto &R : index_Rs.second)
        {
            const auto &chi_tensor = chi0s_IJR.at(Mu).at({Nu, R});
            Vector3_Order<int> Rint(R[0], R[1], R[2]);
            // profiler.start("chi0_libri_routing_ft_ct_1");
            if constexpr (std::is_same<Tdata, std::complex<double>>::value)
            {
                LapackConnector::copy(cm_chi0.size, chi_tensor.ptr(), 1,
                                      reinterpret_cast<std::complex<double> *>(cm_chi0.c), 1);
            }
            else
            {
                LapackConnector::copy(cm_chi0.size, chi_tensor.ptr(), 1,
                                      reinterpret_cast<double *>(cm_chi0.c), 2);
            }
            // profiler.stop("chi0_libri_routing_ft_ct_1");

            const double arg = q * (Rint * latvec) * TWO_PI;
            const complex<double> kphase = complex<double>(cos(arg), sin(arg));
            LapackConnector::axpy(cm_chi0.size, spin_scale * kphase, cm_chi0.c, 1, chi.c, 1);
        }
    }
}

static void chi_libri_ft_tw(
    const int &isp, const int &nspins, const int &it, const TFGrids &tfg,
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_tau_q,
    const vector<Vector3_Order<double>> &qlist, const vector<atpair_t> &atpairs_ABF,
    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &chi0_q)
{
    const auto tau = tfg.get_time_nodes()[it];
    // a simple vector container for OpenMP parallel
    vector<std::array<int, 4>> ifreq_iq_mu_nu;
    map<int, vector<pair<int, std::array<int, 3>>>> Mu_NuRs;
    const int nfreq = as_int(tfg.get_n_grids());
    const int nqpts = as_int(qlist.size());
    for (int ifreq = 0; ifreq < nfreq; ++ifreq)
    {
        for (int iq = 0; iq < nqpts; iq++)
        {
            for (const auto &atpair : atpairs_ABF)
            {
                const auto &Mu = atpair.first;
                const auto &Nu = atpair.second;
                ifreq_iq_mu_nu.push_back({ifreq, iq, static_cast<int>(Mu), static_cast<int>(Nu)});
            }
        }
    }

#pragma omp parallel for schedule(dynamic)
    for (const auto &index : ifreq_iq_mu_nu)
    {
        const auto &ifreq = index[0];
        const auto &iq = index[1];
        const auto &q = qlist[iq];
        const auto &Mu = index[2];
        const auto &Nu = index[3];
        const double freq = tfg.get_freq_nodes()[ifreq];
        const auto trans = tfg.get_time_to_frequency_factor(ifreq, it);
        auto &chi = chi0_q[freq][q][Mu][Nu];
        const auto &cm_chi0 = chi0_tau_q.at(tau).at(q).at(Mu).at(Nu);
        LapackConnector::axpy(cm_chi0.size, trans, cm_chi0.c, 1, chi.c, 1);
    }
}

static void shrink_abfs_chi0(
    map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old> &chi0_q_in,
    map<Vector3_Order<double>, ComplexMatrix> &sinvS, const vector<Vector3_Order<double>> &qlist,
    const AtomicBasis &abf_large, const AtomicBasis &abf_small,
    const BlacsCtxtHandler &blacs_ctxt_h)
{
    // before reset atom_mu: large abfs
    int all_mu = abf_large.nb_total;
    bool debug = false;

    const auto &comm_h = blacs_ctxt_h.comm_h();

    // after reset atom_mu: small abfs
    int all_mu_s = abf_small.nb_total;
    assert (abf_small.n_atoms == abf_large.n_atoms);
    int natom = abf_large.n_atoms;

    const bool use_gamma_transform = use_gamma_shrink_transform_diagnostic_requested(
        std::getenv("LIBRPA_USE_GAMMA_SHRINK_TRANSFORM_DIAG"));
    const auto gamma_q = std::min_element(qlist.begin(), qlist.end(),
                                          [](const auto &lhs, const auto &rhs)
                                          {
                                              return lhs.x * lhs.x + lhs.y * lhs.y + lhs.z * lhs.z <
                                                     rhs.x * rhs.x + rhs.y * rhs.y + rhs.z * rhs.z;
                                          });
    if (use_gamma_transform &&
        (gamma_q == qlist.end() ||
         gamma_q->x * gamma_q->x + gamma_q->y * gamma_q->y + gamma_q->z * gamma_q->z > 1.0e-20))
        throw std::logic_error("Gamma shrink-transform diagnostic requires q=0");
    if (use_gamma_transform && comm_h.is_root())
        global::ofs_myid << "Diagnostic: using the q=0 shrink transform for every finite q."
                         << std::endl;

    const complex<double> CONE{1.0, 0.0};
    ArrayDesc desc_nabf_nabf_ll(blacs_ctxt_h);
    ArrayDesc desc_nabf_nabf_sl(blacs_ctxt_h);
    ArrayDesc desc_nabf_nabf_ss(blacs_ctxt_h);
    desc_nabf_nabf_ll.init_square_blk_capped(all_mu, all_mu, SHRINK_SCALAPACK_BLOCK_CAP, 0, 0);
    desc_nabf_nabf_sl.init_square_blk_capped(all_mu_s, all_mu, SHRINK_SCALAPACK_BLOCK_CAP, 0, 0);
    desc_nabf_nabf_ss.init_square_blk_capped(all_mu_s, all_mu_s, SHRINK_SCALAPACK_BLOCK_CAP, 0, 0);
    const auto set_IJ_nabf_nabf =
        get_necessary_IJ_from_block_2D_sy('U', abf_large, desc_nabf_nabf_ll);
    const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nabf_nabf);
    auto chi0_block = init_local_mat<complex<double>>(desc_nabf_nabf_ll, MAJOR::COL);
    auto chi0ss_block = init_local_mat<complex<double>>(desc_nabf_nabf_ss, MAJOR::COL);
    auto u_block = init_local_mat<complex<double>>(desc_nabf_nabf_sl, MAJOR::COL);
    auto u_chi0 = init_local_mat<complex<double>>(desc_nabf_nabf_sl, MAJOR::COL);
    // for 2D->IJ
    int I, iI;
    map<int, vector<int>> map_lor_v;
    map<int, vector<int>> map_loc_v;
    for (int i_lo = 0; i_lo != desc_nabf_nabf_ss.m_loc(); i_lo++)
    {
        int i_glo = desc_nabf_nabf_ss.indx_l2g_r(i_lo);
        abf_small.get_local_index(i_glo, I, iI);
        map_lor_v[I].push_back(iI);
    }
    for (int i_lo = 0; i_lo != desc_nabf_nabf_ss.n_loc(); i_lo++)
    {
        int i_glo = desc_nabf_nabf_ss.indx_l2g_c(i_lo);
        abf_small.get_local_index(i_glo, I, iI);
        map_loc_v[I].push_back(iI);
    }
    // IJ pair of shrinked chi0 to be returned
    std::pair<std::set<int>, std::set<int>> Iset_Jset_c;
    const auto atpair_local = dispatch_upper_triangular_tasks(
        natom, blacs_ctxt_h.myid, blacs_ctxt_h.nprows, blacs_ctxt_h.npcols,
        blacs_ctxt_h.myprow, blacs_ctxt_h.mypcol);
    for (const auto &ap : atpair_local)
    {
        Iset_Jset_c.first.insert(ap.first);
        Iset_Jset_c.second.insert(ap.second);
    }
    for (std::size_t iq = 0; iq < qlist.size(); iq++)
    {
        const auto &q = qlist[iq];
        std::array<double, 3> qa = {q.x, q.y, q.z};
        const auto &U = sinvS.at(q);
        // profiler.start("shrink_prepare_chi0_2d", "Prepare Chi0 2D block for shrink");
        chi0_block.zero_out();
        chi0ss_block.zero_out();
        u_block.zero_out();
        u_chi0.zero_out();
        {
            std::map<int,
                     std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<complex<double>>>>
                chi0_libri;

            if (chi0_q_in.count(q) > 0)
            {
                const auto &chi0_wq = chi0_q_in.at(q);
                for (const auto &M_Nchi : chi0_wq)
                {
                    const auto &M = M_Nchi.first;
                    const auto n_mu = abf_large.get_atom_nb(M);
                    for (const auto &N_chi : M_Nchi.second)
                    {
                        const auto &N = N_chi.first;
                        const auto n_nu = abf_large.get_atom_nb(N);
                        const auto &chi = N_chi.second;
                        std::valarray<complex<double>> chi_va(chi.c, chi.size);
                        auto pchi = std::make_shared<std::valarray<complex<double>>>();
                        *pchi = chi_va;
                        chi0_libri[M][{N, qa}] = RI::Tensor<complex<double>>({n_mu, n_nu}, pchi);
                    }
                }
            }
            // wait for all mpi to calculate chi0_libri
            // then collect chi0_libri to chi0_block
            comm_h.barrier();
            // profiler.start("shrink_prepare_chi0_2d_comm_map2");
            const auto IJq_chi0 = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                comm_h.comm, chi0_libri, s0_s1.first, s0_s1.second);
            // profiler.stop("shrink_prepare_chi0_2d_comm_map2");
            // profiler.start("shrink_prepare_chi0_2d_collect_block");
            collect_block_from_ALL_IJ_Tensor(chi0_block, desc_nabf_nabf_ll,
                                             abf_large, qa, true, CONE, IJq_chi0,
                                             MAJOR::ROW);
            // profiler.stop("shrink_prepare_chi0_2d_collect_block");
        }
        // profiler.stop("shrink_prepare_chi0_2d");
        for (int ir = 0; ir < U.nr; ir++)
        {
            const int ilo = desc_nabf_nabf_sl.indx_g2l_r(ir);
            if (ilo < 0) continue;
            for (int ic = 0; ic < U.nc; ic++)
            {
                const int jlo = desc_nabf_nabf_sl.indx_g2l_c(ic);
                if (jlo < 0) continue;
                u_block(ilo, jlo) = U(ir, ic);
            }
        }
        // Shape of u_block is N_small x N_large
        ScalapackConnector::pgemm_f('N', 'N', all_mu_s, all_mu, all_mu, 1.0, u_block.ptr(), 1, 1,
                                    desc_nabf_nabf_sl.desc, chi0_block.ptr(), 1, 1,
                                    desc_nabf_nabf_ll.desc, 0.0, u_chi0.ptr(), 1, 1,
                                    desc_nabf_nabf_sl.desc);
        ScalapackConnector::pgemm_f('N', 'C', all_mu_s, all_mu_s, all_mu, 1.0, u_chi0.ptr(), 1, 1,
                                    desc_nabf_nabf_sl.desc, u_block.ptr(), 1, 1,
                                    desc_nabf_nabf_sl.desc, 0.0, chi0ss_block.ptr(), 1, 1,
                                    desc_nabf_nabf_ss.desc);

        // shrinked_chi0 = U * large_chi0 * transpose(U, true);

        map<int, map<int, matrix_m<complex<double>>>> chi0s_MNmap;
        map_block_to_IJ_storage_new(chi0s_MNmap, abf_small, map_lor_v, map_loc_v,
                                    chi0ss_block, desc_nabf_nabf_ss, MAJOR::ROW);

        std::map<int, std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<complex<double>>>>
            shrinked_chi0_libri;
        for (const auto &M_Nc : chi0s_MNmap)
        {
            const auto &M = M_Nc.first;
            const auto n_mu = abf_small[M];
            for (const auto &N_c : M_Nc.second)
            {
                const auto &N = N_c.first;
                const auto n_nu = abf_small[N];
                const auto &c = N_c.second;
                shrinked_chi0_libri[M][{N, qa}] =
                    RI::Tensor<complex<double>>({n_mu, n_nu}, c.sptr());
            }
        }
        const auto IJq_chi = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
            comm_h.comm, shrinked_chi0_libri, Iset_Jset_c.first, Iset_Jset_c.second);
        if (debug)
        {
            for (auto &IJqc : IJq_chi)
            {
                auto &I = IJqc.first;
                for (auto &Jqc : IJqc.second)
                {
                    auto &J = Jqc.first.first;
                    // auto &c = Jqc.second;
                    global::ofs_myid << "chi0ss I " << I << " J " << J << std::endl;
                }
            }
        }
        if (chi0_q_in.count(q) > 0)
        {
            for (auto &Ip : chi0_q_in[q])
            {
                auto I = as_int(Ip.first);
                for (auto &Jm : Ip.second)
                {
                    auto J = as_int(Jm.first);
                    // ofs_myid << "IJ=" << I << J << std::endl;
                    ComplexMatrix cm_chi0(abf_small[I], abf_small[J]);
                    const int nr = as_int(abf_small[I]);
                    const int nc = as_int(abf_small[J]);
                    for (int ir = 0; ir < nr; ir++)
                    {
                        for (int ic = 0; ic < nc; ic++)
                        {
                            cm_chi0(ir, ic) = IJq_chi.at(I).at({J, qa})(ir, ic);
                        }
                    }
                    Jm.second = cm_chi0;
                    Jm.second.nr = abf_small[I];
                    Jm.second.nc = abf_small[J];
                    Jm.second.size = abf_small[I] * abf_small[J];
                }
            }
        }
    }
}
#endif

template <typename Tdata>
void Chi0::build_chi0_q_space_time_LibRI_routing(const Cs_LRI &Cs,
                                                 const std::vector<atpair_t> &atpairs_ABF,
                                                 const AtomicBasis &abf_Cs,
                                                 std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
                                                 const BlacsCtxtHandler &blacs_ctxt_h,
                                                 [[maybe_unused]] bool request_gdla,
                                                 [[maybe_unused]] bool use_gpu, bool store_real_gamma)
{
    using global::profiler;
    using global::lib_printf;
#ifndef LIBRPA_USE_LIBRI
    std::cout << "LibRI routing requested, but the executable is not compiled with LibRI" << std::endl;
    std::cout << "Please recompiler libRPA with -DUSE_LIBRI and configure include path" << std::endl;
    global::mpi_comm_global_h.barrier();
    throw LIBRPA_RUNTIME_ERROR("compilation");
#else
    const bool use_shrink_chi = sinvS.size() > 0;
    const bool finite_temperature = tfg.get_grid_type() == LIBRPA_TFGRID_FD_MATSUBARA;
    const bool use_tetra_unfolded_grid =
        finite_temperature && collective_tetrahedron_full_gw_requested(comm_h);
    const auto tetra_grid = use_tetra_unfolded_grid
                                ? build_tetrahedron_unfolded_grid(
                                      this->pbc.period, tetrahedron_unfolded_image_factors())
                                : TetrahedronUnfoldedGrid{this->pbc.period, this->pbc.Rlist};
    const bool use_delayed_ft_shrink =
        use_shrink_chi && (global::dev_opts.use_delayed_ft_shrink || use_tetra_unfolded_grid);
    const double spin_scale = chi0_spacetime_spin_scale(mf.get_n_spinor(), mf.get_n_spins());
#ifndef LIBRPA_USE_LIBGDLA
    if (request_gdla) throw LIBRPA_RUNTIME_ERROR("LibGDLA chi0 requires LIBRPA_USE_LIBGDLA=ON");
#endif
    global::profiler.start("LibRI_routing", request_gdla ? "Loop over LibGDLA" : "Loop over LibRI");
    const auto &qlist = this->active_qpoints();
    const std::vector<Vector3_Order<double>> qlist_all(qlist.begin(), qlist.end());
    const auto all_atpairs_ABF = generate_atom_pair_from_nat(atbasis_abf.n_atoms, false);
    const auto q_uhap_process_shape =
        resolve_chi0_q_uhap_process_shape(comm_h.nprocs, qlist.size(), all_atpairs_ABF.size());
    const bool chi0_rspace_symmetry_available =
        !use_tetra_unfolded_grid &&
        can_use_chi0_rspace_symmetry(this->symmetry_context, abf_Cs, Rlist_gf,
                                     this->use_symmetry_context);
    const bool chi0_band_space_complete =
        this->n_bands_exclude == 0
        && rspace_symmetry_has_complete_band_space(this->mf, this->nbands_G);
    const bool use_gf_symmetry = this->use_symmetry_context && !qstar_only_symmetry &&
        symmetry_allows_gf_reuse(mf, symmetry_context, pbc.kfrac_list);
    const bool use_chi0_rspace_symmetry =
        chi0_rspace_symmetry_available && chi0_band_space_complete && !qstar_only_symmetry;
    if (qstar_only_symmetry && this->use_symmetry_context && comm_h.is_root())
    {
        global::lib_printf_root(
            "cRPA q-star screening retains full original k-grid Green functions and full "
            "real-space contractions\n");
    }
    else if (chi0_rspace_symmetry_available && !chi0_band_space_complete && comm_h.is_root())
    {
        const int n_bands_used =
            std::max(0, (this->nbands_G < 0 ? this->mf.get_n_bands() : this->nbands_G)
                        - this->n_bands_exclude);
        global::lib_printf(
            "chi0 real-space irreducible-sector contraction disabled: "
            "%d response bands do not span the complete %d-state AO space; "
            "k-star and q-star symmetry remain active\n",
            n_bands_used, this->mf.get_n_aos() * this->mf.get_n_spinor());
    }
    const bool use_q_uhap_split =
        global::dev_opts.use_chi0_q_uhap_split && !use_shrink_chi &&
        !chi0_rspace_symmetry_available &&
        comm_h.nprocs > 1 && q_uhap_process_shape.nprocs_outer > 1;
    TwoLevelParallelContext q_uhap_ctxt;
    std::vector<Vector3_Order<double>> qlist_chi0(qlist.begin(), qlist.end());
    std::vector<Vector3_Order<int>> Rlist_chi0_collect(Rlist_gf.begin(), Rlist_gf.end());
    std::vector<atpair_t> atpairs_chi0(atpairs_ABF.begin(), atpairs_ABF.end());
    if (use_q_uhap_split)
    {
        q_uhap_ctxt.init(q_uhap_process_shape, comm_h.comm, TwoLevelRankLayout::CONTIGUOUS_INNER);
        qlist_chi0 = dispatch_vector(
            qlist_all, q_uhap_ctxt.outer_group_id(), q_uhap_process_shape.nprocs_outer, true);
        Rlist_chi0_collect = dispatch_vector(
            Rlist_gf, q_uhap_ctxt.outer_group_id(), q_uhap_process_shape.nprocs_outer, true);
        atpairs_chi0 = dispatch_vector(
            all_atpairs_ABF, q_uhap_ctxt.inner_rank(), q_uhap_process_shape.nprocs_inner, true);
        global::ofs_myid << "chi0 q/uhap split enabled: "
                         << q_uhap_process_shape.info("qpoint", "uhap")
                         << ", qpoint_group = " << q_uhap_ctxt.outer_group_id()
                         << ", uhap_rank = " << q_uhap_ctxt.inner_rank()
                         << ", local_qpoints = " << qlist_chi0.size()
                         << ", local_Rs = " << Rlist_chi0_collect.size()
                         << ", local_uhap = " << atpairs_chi0.size() << "\n";
        global::ofs_myid << "chi0 q/uhap local atom-pairs:";
        for (const auto &atpair : atpairs_chi0)
            global::ofs_myid << " (" << atpair.first << "," << atpair.second << ")";
        global::ofs_myid << "\n";
        global::ofs_myid << "chi0 q/uhap local q-points:";
        for (const auto &q : qlist_chi0)
            global::ofs_myid << " (" << q.x << "," << q.y << "," << q.z << ")";
        global::ofs_myid << "\n";
        global::ofs_myid << "chi0 q/uhap local R-vectors:";
        for (const auto &R : Rlist_chi0_collect)
            global::ofs_myid << " (" << R.x << "," << R.y << "," << R.z << ")";
        global::ofs_myid << "\n";
    }
    else if (use_chi0_rspace_symmetry && global::dev_opts.use_chi0_q_uhap_split
             && q_uhap_process_shape.nprocs_outer > 1)
    {
        global::ofs_myid << "chi0 q/uhap split disabled for symmetry chi0 path\n";
    }
    else if (use_shrink_chi && q_uhap_process_shape.nprocs_outer > 1)
    {
        global::ofs_myid << "chi0 q/uhap split disabled for shrink chi0 path\n";
    }

    map<int, std::array<double, 3>> atoms_pos;
    const int natoms = as_int(atbasis_wfc.n_atoms);
    for (int i = 0; i != natoms; i++)
    {
        atoms_pos.insert(pair<int, std::array<double, 3>>{i, {0, 0, 0}});
    }

    const bool keep_real_gamma = store_real_gamma && std::is_same_v<Tdata, double> &&
        !use_shrink_chi && pbc.get_n_cells_bvk() == 1 && pbc.kfrac_list.size() == 1 &&
        is_gamma_point(pbc.kfrac_list.front()) && qlist.size() == 1 && is_gamma_point(qlist.front());
    const auto estimate_chi0_q_mem_gb =
        [this, keep_real_gamma](const std::vector<Vector3_Order<double>> &qpoints,
               const std::vector<atpair_t> &atpairs)
    {
        double mem_gb = 0.0;
        for (auto atpair : atpairs)
        {
            auto Mu = atpair.first;
            auto Nu = atpair.second;
            mem_gb += atbasis_abf[Mu] * atbasis_abf[Nu];
        }
        return mem_gb * tfg.get_n_grids() * qpoints.size() *
               (keep_real_gamma ? sizeof(double) : sizeof(std::complex<double>)) * 1e-9;
    };

    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> chi0_q_split;
    auto &chi0_q_work = use_q_uhap_split ? chi0_q_split : chi0_q;
    const auto freq_nodes = tfg.get_freq_nodes();
    const double chi0_q_work_mem_gb = estimate_chi0_q_mem_gb(qlist_chi0, atpairs_chi0);
    global::ofs_myid << "Estimated chi0_q work memory [GB]: "
                     << chi0_q_work_mem_gb << std::endl;
    global::ofs_myid << "chi0 delayed CT/FT enabled: "
                     << (!use_shrink_chi || use_delayed_ft_shrink)
                     << " (nq = " << qlist_all.size()
                     << ", nfreq = " << freq_nodes.size() << ")\n";
    if (use_shrink_chi)
        global::ofs_myid << "chi0 delayed FT shrink enabled: "
                         << use_delayed_ft_shrink << "\n";
    if (use_q_uhap_split)
    {
        global::ofs_myid << "Estimated chi0_q final-layout memory [GB]: "
                         << estimate_chi0_q_mem_gb(
                                qlist_all, atpairs_ABF)
                         << std::endl;
    }

    if (use_shrink_chi && !use_delayed_ft_shrink)
    {
        // Prepare relevant ComplexMatrix objects for the FT work layout.
        create_chi0_q_blocks(chi0_q_work, freq_nodes, qlist_chi0, atpairs_chi0, atbasis_abf);
    }
    const auto &lat_array = this->pbc.latvec_array;

    const std::array<int, 3> period_array =
        use_tetra_unfolded_grid
            ? std::array<int, 3>{tetra_grid.period.x, tetra_grid.period.y, tetra_grid.period.z}
            : this->pbc.period_array;
    const auto atom_nw = atbasis_wfc.get_atom_nb_map<int>();

    RI::RPA<int, int, 3, Tdata> rpa;
    global::profiler.start("chi0_libri_routing_set_parallel");
#ifdef LIBRPA_USE_LIBGDLA
    std::optional<gdla::contractions::Polarizability> gdla_rpa;
    using PeriodicChi0 = gdla::contractions::PeriodicPolarizability<Tdata>;
    std::optional<PeriodicChi0> gdla_periodic_rpa;
    std::optional<GdlaChi0Dispatch> last_gdla_chi0_dispatch;
    if (request_gdla)
    {
        const bool image_resolved = gdla_periodic_grid(pbc) ||
                                    (gdla_gamma_grid(pbc) &&
                                     (!std::is_same_v<Tdata, double> || use_chi0_rspace_symmetry));
        if (image_resolved && natoms > 0 &&
            (!use_chi0_rspace_symmetry || gdla_output_sectors<PeriodicChi0>))
        {
            gdla_periodic_rpa.emplace(atom_nw, abf_Cs.get_atom_nb_map<int>());
            gdla_periodic_rpa->use_gpu(use_gpu);
            // Real chi0_AB(R) = chi0_BA(-R)^T independently of crystal symmetry.
            // Mirroring an off-diagonal spinor block would exchange spin channels.
            constexpr bool transpose = std::is_same_v<Tdata, double>;
            gdla_periodic_rpa->use_transpose_symmetry(transpose);
            gdla_periodic_rpa->set_parallel(comm_h.comm, atoms_pos, lat_array, period_array);
            printf_comm_root(comm_h, "LibGDLA periodic chi0 backend=%s symmetry=%s scalar=%s\n",
                             gdla_contraction_device(use_gpu), transpose ? "transpose" : "off",
                             std::is_same_v<Tdata, double> ? "real" : "spinor");
        }
        else if constexpr (std::is_same_v<Tdata, double>)
        {
            if (!use_chi0_rspace_symmetry && natoms > 0 && gdla_gamma_grid(pbc))
            {
                gdla_rpa.emplace();
                gdla_rpa->use_atom_pairs(atom_nw, abf_Cs.get_atom_nb_map<int>());
                gdla_rpa->use_gpu(use_gpu);
                gdla_rpa->set_parallel(comm_h.comm, atoms_pos, lat_array, period_array);
                gdla_rpa->set_symmetry(false, {});
                printf_comm_root(comm_h, "LibGDLA Gamma chi0 backend=%s\n",
                                 gdla_contraction_device(use_gpu));
            }
        }
        if (!gdla_rpa && !gdla_periodic_rpa)
            throw LIBRPA_RUNTIME_ERROR("Requested LibGDLA chi0 cannot handle this grid or symmetry layout");
    }
    if (!gdla_rpa && !gdla_periodic_rpa)
#endif
    {
        const bool libri_gpu = configure_libri_contraction_device(rpa.lri, atom_nw, use_gpu);
        printf_comm_root(comm_h, "LibRI chi0 backend=%s\n", libri_gpu ? "GPU" : "CPU");
        rpa.set_parallel(comm_h.comm, atoms_pos, lat_array, period_array);
    }
    global::profiler.stop("chi0_libri_routing_set_parallel");
    const auto with_chi0_solver = [&](const auto &operation) -> decltype(auto) {
#ifdef LIBRPA_USE_LIBGDLA
        if constexpr (std::is_same_v<Tdata, double>)
        {
            if (gdla_rpa)
                return operation(*gdla_rpa);
        }
        if (gdla_periodic_rpa)
            return operation(*gdla_periodic_rpa);
#endif
        return operation(rpa);
    };
    Chi0Rotations chi0_rotations;
    const auto libri_chi0_irreducible_sector =
        use_chi0_rspace_symmetry ? convert_symmetry_irreducible_sector_to_libri_chi0(
                                       this->symmetry_context.irreducible_sector, period_array)
                                 : std::map<std::pair<int, int>, std::set<std::array<int, 3>>>{};
    if (use_chi0_rspace_symmetry)
    {
        if (comm_h.is_root())
            global::lib_printf(
                "Reducing chi0 real-space blocks with symmetry irreducible sectors\n");
        with_chi0_solver([&](auto &solver) { solver.set_symmetry(true, libri_chi0_irreducible_sector); });
#if defined(LIBRPA_USE_LIBGDLA) && __has_include(<gdla/contractions/detail/periodic_chi_stars.hpp>)
        if constexpr (std::is_same_v<Tdata, double>)
        {
            if (gdla_periodic_rpa && use_gf_symmetry && mf.get_n_spins() == 1 && mf.get_n_spinor() == 1 &&
                band_mask.empty() && atbasis_wfc.has_l_shells())
            {
                gdla_periodic_rpa->set_x_stars(gdla_x_stars(
                    comm_h.comm, symmetry_context, abf_Cs, atbasis_wfc, period_array));
            }
        }
#endif
    }
    // The solvers produce chi0s on the same full communicator. The q/uhap
    // split narrows the requested atom pairs first; once Cs/Gs are scoped to the
    // two-level groups, this is the communicator boundary to switch.
    const MPI_Comm chi0_collect_comm = comm_h.comm;

    // local Rlist to collect after chi0s on each process
    std::vector<atpair_t> symmetry_irreducible_atpairs;
    const auto symmetry_exact_s0_s1 =
        use_chi0_rspace_symmetry
            ? make_chi0_symmetry_collect_request(
                  this->symmetry_context.rspace_sector_stars,
                  atpairs_chi0,
                  symmetry_irreducible_atpairs)
            : Chi0ExactCollectRequest{};
    const auto s0_s1 = get_s0_s1_for_comm_map2_first<atom_t, int>(atpairs_chi0);
    const auto exact_s0_s1 =
        use_chi0_rspace_symmetry
            ? symmetry_exact_s0_s1
            : make_chi0_exact_collect_request(atpairs_chi0, Rlist_chi0_collect);

    global::profiler.start("chi0_libri_routing_set_cs", "Set Cs");
    // if (Params::debug)
    //     ofs_myid << Cs_libri;
    // cout << "Setting Cs for rpa object" << endl;
    // librpa_int::utils::release_free_mem();
    // if(mpi_comm_global_h.is_root())
    // {
    //     printf("Begin set Cs !!! \n");
    //     librpa_int::utils::display_free_mem();
    //     // printf("chi0_freq_q size: %d,  freq: %f, q:( %f, %f, %f )\n",chi0_wq.size(),freq, q.x,q.y,q.z );
    // }

    // TODO: template Cs_LRI
    if constexpr (std::is_same<Tdata, std::complex<double>>::value)
    {
        std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<Tdata>>> data_libri;
        for (const auto &I_JR_C : Cs.data_libri)
        {
            const auto I = I_JR_C.first;
            for (const auto &JR_C : I_JR_C.second)
            {
                const auto J = JR_C.first.first;
                const auto R = JR_C.first.second;
                const auto &C = JR_C.second;
                auto JR = std::pair<int, std::array<int, 3>>(J, R);
                data_libri[I][JR] = RI::Global_Func::convert<Tdata>(C);
            }
        }
        with_chi0_solver([&](auto &solver) { solver.set_Cs(data_libri, libri_threshold_C); });
    }
    else
        with_chi0_solver([&](auto &solver) { solver.set_Cs(Cs.data_libri, libri_threshold_C); });

    // Cs_libri.clear();
    // librpa_int::utils::release_free_mem();
    //
    // if(mpi_comm_global_h.is_root())
    // {
    //     printf("After set Cs !!! \n");
    //     librpa_int::utils::display_free_mem();
    //     // printf("chi0_freq_q size: %d,  freq: %f, q:( %f, %f, %f )\n",chi0_wq.size(),freq, q.x,q.y,q.z );
    // }
    // cout << "Cs of rpa object set" << endl;
    global::profiler.stop("chi0_libri_routing_set_cs");

    ArrayDesc desc_gf;
    IndexScheduler sched_gf;
    std::vector<Vector3_Order<int>> Rs_gf;
    if (this->is_mf_eigvec_k_distributed_)
    {
        profiler.start("chi0_libri_routing_prepare_gf_index");
        const int n_basis_ao = mf.get_n_aos();
        desc_gf = kblacs_ctxt.create_array_desc(n_basis_ao, n_basis_ao);
        const auto map_atpairs_balanced =
            get_balanced_ap_distribution_for_consec_descriptor(atbasis_wfc, atbasis_wfc, desc_gf);
        sched_gf.init(map_atpairs_balanced, atbasis_wfc, atbasis_wfc, desc_gf, false);
        const auto iRs = dispatcher_balanced(0, Rlist_gf.size(), kblacs_ctxt.kpoints_local().size(),
                                             true, kblacs_ctxt.comm_kpoint_h.comm);
        Rs_gf.reserve(iRs.size());
        for (const auto &iR: iRs)
            Rs_gf.push_back(Rlist_gf[iR]);
        profiler.stop("chi0_libri_routing_prepare_gf_index");
    }

    const int n_soc = mf.get_n_spinor();
    const std::size_t collect_max_bytes = libri_collect_max_bytes > 0
        ? static_cast<std::size_t>(libri_collect_max_bytes)
        : 0;
    const auto byte_collect_plan = collect_max_bytes > 0
        ? make_chi0_collect_plan_by_bytes<Tdata>(
              atbasis_abf.n_atoms, Rlist_gf, atbasis_abf, collect_max_bytes)
        : Chi0CollectPlan{};
    // LibRI's map collectors gather a sparse nested map according to requested
    // atom or exact (atom, R) keys.  A full one-shot collect can briefly
    // duplicate every local chi0s tensor on every rank, so large cases
    // split the global (I,J,R) key space into chunks capped by an estimated
    // tensor byte count.
    const bool use_byte_collect_chunks =
        comm_h.nprocs > 1 && !use_chi0_rspace_symmetry && byte_collect_plan.nchunks() > 0;
    // Each rank only requests the atoms that can contribute to its local atom-pair work after
    // collection.  This keeps communication bounded by the final ownership instead of the full
    // tensor map.
    const auto local_request_chunks = use_byte_collect_chunks
        ? make_local_chi0_request_chunks<Tdata>(byte_collect_plan, atpairs_chi0, Rlist_gf)
        : std::vector<Chi0CollectRequest>{};
    const std::size_t s0_chunk = libri_collect_s0_chunk > 0
        ? static_cast<std::size_t>(libri_collect_s0_chunk)
        : 0;
    const bool use_s0_collect_chunks =
        comm_h.nprocs > 1 && !use_chi0_rspace_symmetry && !use_byte_collect_chunks &&
        s0_chunk > 0 && s0_chunk < atbasis_abf.n_atoms;
    if (use_byte_collect_chunks)
    {
        global::ofs_myid << "chi0_libri_routing_collect_Rs byte_chunks = "
                         << byte_collect_plan.nchunks()
                         << ", max_bytes = " << byte_collect_plan.max_bytes
                         << ", estimated_total_bytes = " << byte_collect_plan.total_bytes << "\n";
    }
    else if (use_s0_collect_chunks)
    {
        global::ofs_myid << "chi0_libri_routing_collect_Rs s0_chunk = "
                         << s0_chunk << ", global_s0_total = "
                         << atbasis_abf.n_atoms << "\n";
    }

    // omp_lock_t lock_chi0_fourier_cosine;
    // omp_init_lock(&lock_chi0_fourier_cosine);
    // int count_gf = 0;
    map<double, Chi0CollectMap<Tdata>> chi0_freq_R;
    // Exact bosonic KMS symmetry: chi0(R, beta - tau) = conj(chi0(R, tau)) for every
    // charge-charge response (and identically chi0(R, tau) when real). Fold exact mirror
    // pairs (tau, beta - tau) to halve chi0 evaluations across all finite-T materials.
    const std::size_t n_tau_total = tfg.get_n_time_grids();
    std::vector<int> kms_mirror(n_tau_total, -1);
    std::vector<char> kms_skip(n_tau_total, 0);
    std::size_t n_tau_eval = n_tau_total;
    if (finite_temperature)
    {
        const bool allow_kms_fold =
            broadcast_env_not_zero(comm_h, "LIBRPA_THERMAL_KMS_FOLD") &&
            this->band_selection_.empty();
        const auto &fd = mf.get_fermi_dirac_reference();
        if (allow_kms_fold && fd.enabled && std::isfinite(fd.kbt_ha) && fd.kbt_ha > 0.0)
        {
            const double beta = 1.0 / fd.kbt_ha;
            const double max_abs_e = thermal_max_abs_band_energy_ha(comm_h, mf, this->band_mask);
            n_tau_eval = build_thermal_kms_pairs(tfg.get_time_nodes(), beta, max_abs_e, kms_mirror,
                                                 kms_skip);
        }
        printf_comm_root(
            comm_h,
            "Thermal chi0: scalar=%s, KMS tau-folding=%s (%zu -> %zu tau steps)\n",
            std::is_same_v<Tdata, double> ? "real" : "complex",
            n_tau_eval < n_tau_total ? "on" : "off", n_tau_total, n_tau_eval);
    }
    for (size_t it = 0; it != n_tau_total; it++)
    {
        if (kms_skip[it]) continue;
        const int it_mirror = kms_mirror[it];
        const double tau = tfg.get_time_nodes()[it];
        // cout << tau << " ";
        for (auto isp = 0; isp < this->mf.get_n_spins(); isp++)
        {
            std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>> chi0s_IJR;
            std::clock_t cpu_clock_start_isp_tau = clock();
            double wtime_start_isp_tau = omp_get_wtime();
            for (auto is1 = 0; is1 < n_soc; is1++)
            {
                for (auto is2 = 0; is2 < n_soc; is2++)
                {
                    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>> gf_po_libri;
                    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>> gf_ne_libri;

                    // On-the-fly build of Green's function at specific spin channel and imaginary
                    // time
                    if (comm_h.is_root() && global::should_output())
                    {
                        if (nbands_G >= 0)
                            std::cout << "Green's Function sums over " << nbands_G
                                      << " states." << std::endl;
                        else
                            std::cout << "Green's Function sums over all states." << std::endl;
                    }
                    if (this->is_mf_eigvec_k_distributed_)
                    {
                        global::profiler.start("chi0_gf_pos_entry_wait", LIBRPA_VERBOSE_DEBUG);
                        comm_h.barrier();
                        global::profiler.stop("chi0_gf_pos_entry_wait");
                        build_gf_Rt_libri_kblacs_para(
                            this->mf, kblacs_ctxt, desc_wfc, desc_gf, sched_gf, this->atbasis_wfc,
                            isp, is1, is2, this->pbc, this->symmetry_context,
                            use_gf_symmetry,
                            this->pbc.kfrac_list, Rs_gf, tau,
                            gf_po_libri, this->band_mask);
                        global::profiler.start("chi0_gf_neg_entry_wait", LIBRPA_VERBOSE_DEBUG);
                        comm_h.barrier();
                        global::profiler.stop("chi0_gf_neg_entry_wait");
                        build_gf_Rt_libri_kblacs_para(
                            this->mf, kblacs_ctxt, desc_wfc, desc_gf, sched_gf, this->atbasis_wfc,
                            isp, is1, is2, this->pbc, this->symmetry_context,
                            use_gf_symmetry,
                            this->pbc.kfrac_list, Rs_gf, -tau,
                            gf_ne_libri, this->band_mask);
                    }
                    else
                    {
                        build_gf_Rt_libri_serial(
                            this->mf, this->band_mask, this->band_selection_, this->atbasis_wfc,
                            isp, is1, is2, this->pbc, this->symmetry_context,
                            use_gf_symmetry,
                            this->pbc.kfrac_list, this->IJRs_gf_local, tau, gf_po_libri);
                        build_gf_Rt_libri_serial(
                            this->mf, this->band_mask, this->band_selection_, this->atbasis_wfc,
                            isp, is1, is2, this->pbc, this->symmetry_context,
                            use_gf_symmetry,
                            this->pbc.kfrac_list, this->IJRs_gf_local, -tau, gf_ne_libri);
                    }
                    // LibRI contracts both Gs in the same AO/translation ordering.
                    // The bubble needs G_{s2,s1}(J,I,-R,-tau), which is the
                    // adjoint of G_{s1,s2}(I,J,R,-tau). Supply its elementwise
                    // conjugate here; swapping spin indices alone is insufficient.
                    if constexpr (std::is_same<Tdata, std::complex<double>>::value)
                        for (auto &[I, blocks] : gf_ne_libri)
                            for (auto &[JR, tensor] : blocks)
                                for (auto &value : *tensor.data) value = std::conj(value);
                    global::profiler.start("chi0_set_Gs");
                    with_chi0_solver([&](auto &solver) {
                        solver.set_Gs_pos(gf_po_libri, libri_threshold_G);
                        solver.set_Gs_neg(gf_ne_libri, libri_threshold_G);
                    });
                    global::profiler.stop("chi0_set_Gs");
                    global::profiler.start("chi0_cal_entry_wait", LIBRPA_VERBOSE_DEBUG);
                    comm_h.barrier();
                    global::profiler.stop("chi0_cal_entry_wait");
                    global::ofs_myid << "rpa.cal_chi0s begin,    tau = " << tau << "\n";
                    global::profiler.start("chi0_libri_routing_cal_chi0s", "Call cal_chi0s");
                    with_chi0_solver([](auto &solver) { solver.cal_chi0s(); });
                    global::profiler.stop("chi0_libri_routing_cal_chi0s");
#ifdef LIBRPA_USE_LIBGDLA
#if __has_include(<gdla/contractions/detail/periodic_chi_stars.hpp>)
                    if (gdla_periodic_rpa && gdla_periodic_rpa->last_dispatch().restored_x)
                        global::ofs_myid << "LibGDLA chi0 X stars restored_local_both_signs="
                                         << gdla_periodic_rpa->last_dispatch().restored_x << "\n";
#endif
                    if (comm_h.is_root() && (gdla_rpa || gdla_periodic_rpa))
                    {
                        const auto dispatch = gdla_rpa ? gdla_chi0_dispatch(*gdla_rpa, 0)
                                                      : gdla_chi0_dispatch(*gdla_periodic_rpa, 0);
                        if (dispatch != last_gdla_chi0_dispatch)
                        {
                            printf_comm_root(comm_h, "LibGDLA %s chi0 dispatch i_tau=%zu layout=%s transport=%s\n",
                                             gdla_rpa ? "Gamma" : "periodic", it + 1,
                                             dispatch.first.data(), dispatch.second.data());
                            last_gdla_chi0_dispatch = dispatch;
                        }
                    }
#endif
                    global::ofs_myid << "rpa.cal_chi0s finished, tau = " << tau << "\n";

                    global::profiler.start("chi0_libri_routing_free_gf");
                    with_chi0_solver([](auto &solver) {
                        solver.free_Gs_neg();
                        solver.free_Gs_pos();
                    });
                    global::profiler.stop("chi0_libri_routing_free_gf");

                    global::profiler.start("chi0_collect_entry_wait", LIBRPA_VERBOSE_DEBUG);
                    comm_h.barrier();
                    global::profiler.stop("chi0_collect_entry_wait");
                    // collect chi0 on selected atpairs and, for q/uhap split, selected R vectors
                    global::profiler.start("chi0_libri_routing_collect_Rs", "Collect R blocks");
                    auto &local_chi0s = with_chi0_solver([](auto &solver) -> auto & { return solver.chi0s; });
                    if (comm_h.nprocs > 1)
                    {
                        if (use_chi0_rspace_symmetry)
                        {
                            auto request = exact_s0_s1;
                            const bool padding_request =
                                request.first.empty() || request.second.empty();
                            if (padding_request)
                                request = make_padding_chi0_exact_collect_request(
                                    Rlist_gf, abf_Cs);
                            global::ofs_myid << "chi0_libri_routing_collect_Rs symmetry exact "
                                             << "request_s0 = " << request.first.size()
                                             << ", request_s1 = " << request.second.size()
                                             << ", padding_request = " << padding_request << "\n";
                            const Chi0CollectMap<Tdata> tmp_chi0 =
                                collect_chi0_map2<Tdata>(
                                    chi0_collect_comm, local_chi0s, request);
                            if (!padding_request)
                                accumulate_chi0_collect_map(chi0s_IJR, tmp_chi0);
                            local_chi0s.clear();
                        }
                        else if (use_q_uhap_split)
                        {
                            auto request = exact_s0_s1;
                            const bool padding_request =
                                request.first.empty() || request.second.empty();
                            if (padding_request)
                                request = make_padding_chi0_exact_collect_request(
                                    Rlist_gf, atbasis_abf);
                            global::ofs_myid << "chi0_libri_routing_collect_Rs q/uhap exact "
                                             << "request_s0 = " << request.first.size()
                                             << ", request_s1 = " << request.second.size()
                                             << ", padding_request = " << padding_request << "\n";
                            const Chi0CollectMap<Tdata> tmp_chi0 =
                                collect_chi0_map2<Tdata>(
                                    chi0_collect_comm, local_chi0s, request);
                            if (!padding_request)
                                accumulate_chi0_collect_map(chi0s_IJR, tmp_chi0);
                            local_chi0s.clear();
                        }
                        else if (use_byte_collect_chunks)
                        {
                            // Move, not copy, the freshly computed local_chi0s blocks into the
                            // byte-budget chunks.  selected_chunks[ichunk] is cleared immediately
                            // after communication, so peak memory is roughly one communication
                            // chunk plus the accumulated locally owned result.
                            auto selected_chunks =
                                split_chi0_map_by_collect_plan<Tdata>(byte_collect_plan, local_chi0s);
                            const auto nchunks = byte_collect_plan.nchunks();
                            for (std::size_t ichunk = 0; ichunk != nchunks; ++ichunk)
                            {
                                auto chunk_s0_s1 = local_request_chunks[ichunk];
                                // Some chunks contain no atom pairs needed by this rank.  LibRI's
                                // collective still has to be entered by every rank with non-empty
                                // request sets, so use a tiny valid request as padding and discard
                                // the returned data on those ranks.
                                const bool padding_request =
                                    chunk_s0_s1.first.empty() || chunk_s0_s1.second.empty();
                                if (padding_request)
                                    chunk_s0_s1 = padding_s0_s1_for_plan_chunk(byte_collect_plan, ichunk);
                                // Defensive fallback for pathological empty plans; it preserves the
                                // old all-at-once request semantics rather than letting the collective
                                // see an empty atom set.
                                if (chunk_s0_s1.first.empty() || chunk_s0_s1.second.empty())
                                    chunk_s0_s1 = s0_s1;

                                const bool log_chunk =
                                    ichunk < 3 || ichunk + 1 == nchunks || (ichunk + 1) % 100 == 0;
                                if (log_chunk)
                                {
                                    global::ofs_myid << "chi0_libri_routing_collect_Rs byte_chunk "
                                                     << (ichunk + 1) << "/" << nchunks
                                                     << " selected_blocks = "
                                                     << get_num_keys(selected_chunks[ichunk])
                                                     << ", request_s0 = " << chunk_s0_s1.first.size()
                                                     << ", request_s1 = " << chunk_s0_s1.second.size()
                                                     << ", padding_request = " << padding_request << "\n";
                                }

                                const Chi0CollectMap<Tdata> tmp_chi0 =
                                    collect_chi0_map2_first<Tdata>(
                                        chi0_collect_comm, selected_chunks[ichunk], chunk_s0_s1);
                                selected_chunks[ichunk].clear();
                                // Padding requests only exist to keep all ranks synchronized in the
                                // collective.  Accumulating them would import blocks this rank does
                                // not own, so only real request chunks contribute to chi0s_IJR.
                                if (!padding_request)
                                    accumulate_chi0_collect_map(chi0s_IJR, tmp_chi0);
                            }
                        }
                        else if (use_s0_collect_chunks)
                        {
                            std::vector<int> s0_all(atbasis_abf.n_atoms);
                            for (std::size_t iat = 0; iat != atbasis_abf.n_atoms; ++iat)
                                s0_all[iat] = static_cast<int>(iat);
                            for (std::size_t begin = 0, ichunk = 0;
                                 begin != s0_all.size(); begin += s0_chunk, ++ichunk)
                            {
                                std::set<int> chunk_s0;
                                const auto end = std::min(begin + s0_chunk, s0_all.size());
                                for (auto i = begin; i != end; ++i)
                                    chunk_s0.insert(s0_all[i]);
                                auto selected = take_chi0_collect_s0_chunk<Tdata>(local_chi0s, chunk_s0);
                                global::ofs_myid << "chi0_libri_routing_collect_Rs s0_chunk "
                                                 << (ichunk + 1) << " selected_blocks = "
                                 << get_num_keys(selected)
                                 << ", request_s0 = " << chunk_s0.size()
                                 << ", request_s1 = " << s0_s1.second.size() << "\n";
                                auto chunk_s0_s1 = std::make_pair(chunk_s0, s0_s1.second);
                                if (chunk_s0_s1.second.empty())
                                    chunk_s0_s1.second.insert(0);
                                const Chi0CollectMap<Tdata> tmp_chi0 =
                                    collect_chi0_map2_first<Tdata>(
                                        chi0_collect_comm, selected, chunk_s0_s1);
                                selected.clear();
                                accumulate_chi0_collect_map(chi0s_IJR, tmp_chi0);
                            }
                            local_chi0s.clear();
                        }
                        else
                        {
                            const Chi0CollectMap<Tdata> tmp_chi0 =
                                collect_chi0_map2_first<Tdata>(chi0_collect_comm, local_chi0s, s0_s1);
                            accumulate_chi0_collect_map(chi0s_IJR, tmp_chi0);
                            local_chi0s.clear();
                        }
                    }
                    else
                    {
                        // Single MPI task, no need to perform communication.
                        accumulate_chi0_collect_map(chi0s_IJR, local_chi0s);
                        local_chi0s.clear();
                    }
                    global::profiler.stop("chi0_libri_routing_collect_Rs");
                }
            }

            std::clock_t cpu_clock_done_chi0s = clock();

            if (use_chi0_rspace_symmetry && use_shrink_chi)
            {
                profiler.start("chi0_libri_routing_symmetry_restore_R",
                               "Restore chi0 full real-space sector");
                chi0s_IJR = restore_symmetry_abf_rspace_tensor_map_chi0<Tdata>(
                    chi0s_IJR, this->symmetry_context,
                    this->symmetry_context.rspace_sector_stars,
                    abf_Cs, period_array, atpairs_chi0, chi0_rotations);
                profiler.stop("chi0_libri_routing_symmetry_restore_R");
            }

            // parse back to chi0
            if (use_shrink_chi && !use_delayed_ft_shrink)
            {
                const auto emit_shrunk_tau_slice = [&](const std::size_t it_target,
                                                       const bool release_input) {
                    const double tau_target = tfg.get_time_nodes()[it_target];
                    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>>
                        chi0_tau_q;
                    bool batched = false;
#ifdef LIBRPA_USE_LIBGDLA
                    if constexpr (std::is_same_v<Tdata, double>)
                    {
                        if ((global::dev_opts.use_chi0_q_batch || global::dev_opts.use_gpu_q_batch) &&
                            gdla_periodic_rpa)
                        {
                            profiler.start("chi0_q_batch", "Batched Fourier transform and ABF shrink");
                            batched = chi0_q_batch::transform(
                                chi0s_IJR, qlist, atpairs_ABF, pbc.latvec, mf.get_n_spins(), sinvS,
                                abf_Cs, atbasis_abf, blacs_ctxt_h, collect_max_bytes,
                                chi0_tau_q[tau_target], period_array,
                                global::dev_opts.use_gpu_q_batch);
                            profiler.stop("chi0_q_batch");
                            if (batched && release_input) chi0s_IJR.clear();
                            else if (!batched)
                                global::ofs_myid << "chi0 q batch unavailable, using ScaLAPACK\n";
                        }
                    }
#endif
                    if (!batched)
                    {
                        for (auto q : qlist)
                        {
                            for (auto atpair : atpairs_ABF)
                            {
                                auto Mu = atpair.first;
                                auto Nu = atpair.second;
                                chi0_tau_q[tau_target][q][Mu][Nu].create(abf_Cs[Mu], abf_Cs[Nu]);
                            }
                        }
                        profiler.start("chi0_libri_routing_ft_Rq");
                        chi_libri_ft_Rq<Tdata>(isp, spin_scale, static_cast<int>(it_target), tfg,
                                               abf_Cs, pbc, chi0s_IJR, qlist, atpairs_ABF,
                                               chi0_tau_q);
                        profiler.stop("chi0_libri_routing_ft_Rq");
                        if (release_input) chi0s_IJR.clear();
                        profiler.start("shrink_chi0_abfs", "Do shrink transformation");
                        shrink_abfs_chi0(chi0_tau_q[tau_target], sinvS, qlist, abf_Cs, atbasis_abf,
                                         blacs_ctxt_h);
                        profiler.stop("shrink_chi0_abfs");
                    }
                    profiler.start("chi0_libri_routing_ft_tw");
                    chi_libri_ft_tw(isp, mf.get_n_spins(), static_cast<int>(it_target), tfg,
                                    chi0_tau_q, qlist, atpairs_ABF, chi0_q);
                    if constexpr (std::is_same_v<Tdata, double>)
                    {
                        if (it_mirror >= 0)
                        {
                            const double tau_mirror = tfg.get_time_nodes()[it_mirror];
                            chi0_tau_q[tau_mirror] = std::move(chi0_tau_q[tau_target]);
                            chi0_tau_q.erase(tau_target);
                            chi_libri_ft_tw(isp, mf.get_n_spins(), it_mirror, tfg, chi0_tau_q,
                                            qlist, atpairs_ABF, chi0_q);
                        }
                    }
                    profiler.stop("chi0_libri_routing_ft_tw");
                    chi0_tau_q.clear();
                };

                if constexpr (std::is_same_v<Tdata, double>)
                {
                    emit_shrunk_tau_slice(it, true);
                }
                else
                {
                    emit_shrunk_tau_slice(it, it_mirror < 0);
                    if (it_mirror >= 0)
                    {
                        for (auto &[I, blocks] : chi0s_IJR)
                            for (auto &[JR, tensor] : blocks)
                                if (tensor.data)
                                    for (auto &val : *tensor.data) val = std::conj(val);
                        emit_shrunk_tau_slice(static_cast<std::size_t>(it_mirror), true);
                    }
                }
            }
            else
            {
                if (use_tetra_unfolded_grid)
                {
                    profiler.start("chi0_libri_routing_fold_R",
                                   "Fold tetrahedron real-space images");
                    chi0s_IJR = fold_tetrahedron_chi0_R<Tdata>(chi0s_IJR, this->pbc.period);
                    profiler.stop("chi0_libri_routing_fold_R");
                }
                profiler.start("chi0_libri_routing_ct_R", "Time-frequency transform in R-space");
                const auto &atpairs_ct = use_chi0_rspace_symmetry && !use_shrink_chi
                                             ? symmetry_irreducible_atpairs
                                             : atpairs_chi0;
                chi_libri_ct_accumulate_R<Tdata>(isp, spin_scale, it, tfg, chi0s_IJR, atpairs_ct,
                                                 chi0_freq_R);
                if (it_mirror >= 0)
                {
                    if constexpr (std::is_same_v<Tdata, std::complex<double>>)
                    {
                        for (auto &[I, blocks] : chi0s_IJR)
                            for (auto &[JR, tensor] : blocks)
                                if (tensor.data)
                                    for (auto &val : *tensor.data) val = std::conj(val);
                    }
                    chi_libri_ct_accumulate_R<Tdata>(isp, spin_scale, it_mirror, tfg, chi0s_IJR,
                                                     atpairs_ct, chi0_freq_R);
                }
                profiler.stop("chi0_libri_routing_ct_R");
                chi0s_IJR.clear();
            }

            std::clock_t cpu_clock_done_trans = clock();
            double wtime_end_isp_tau = omp_get_wtime();
            if (comm_h.myid == 0)
            {
                lib_printf(
                    "chi0s for time point %f, spin %d. CPU time: %f "
                    "(tensor), %f (trans). "
                    "Wall "
                    "time %f\n",
                    tau, isp,
                    cpu_time_from_clocks_diff(cpu_clock_start_isp_tau, cpu_clock_done_chi0s),
                    cpu_time_from_clocks_diff(cpu_clock_done_chi0s, cpu_clock_done_trans),
                    wtime_end_isp_tau - wtime_start_isp_tau);
            }
            // Release freed memory to OS, to resolve memory fragments in LibRI
            profiler.start("chi0_tau_malloc_trim", LIBRPA_VERBOSE_DEBUG);
            release_free_mem();
            profiler.stop("chi0_tau_malloc_trim");
        } // ispin
    } // itau

    if (!use_shrink_chi || use_delayed_ft_shrink)
    {
        profiler.start("chi0_libri_routing_delayed_ft_Rq", "Delayed Fourier transform");
        for (auto it_freq_R = chi0_freq_R.begin(); it_freq_R != chi0_freq_R.end(); )
        {
            const double freq = it_freq_R->first;
            const std::vector<double> freq_one{freq};
            if (use_chi0_rspace_symmetry && !use_shrink_chi)
            {
                profiler.start("chi0_libri_routing_symmetry_restore_R",
                               "Restore chi0 full real-space sector");
                it_freq_R->second = restore_symmetry_abf_rspace_tensor_map_chi0<Tdata>(
                    it_freq_R->second, this->symmetry_context,
                    this->symmetry_context.rspace_sector_stars,
                    abf_Cs, period_array, atpairs_chi0, chi0_rotations);
                profiler.stop("chi0_libri_routing_symmetry_restore_R");
            }
            if constexpr (std::is_same_v<Tdata, double>)
            {
                if (keep_real_gamma)
                {
                    // At Gamma every Fourier weight is one. Adopt the row-major
                    // R-space payload directly and sum any equivalent cells.
                    auto &gamma_blocks = real_gamma_chi0_[freq];
                    for (const auto &[I, rights] : it_freq_R->second)
                        for (const auto &[JR, tensor] : rights)
                        {
                            const auto J = JR.first;
                            auto &blocks = gamma_blocks[I];
                            const auto [pos, inserted] = blocks.try_emplace(
                                J, as_int(atbasis_abf[I]), as_int(atbasis_abf[J]), tensor.data, MAJOR::ROW);
                            if (!inserted) *pos->second.sptr() += *tensor.data;
                        }
                    it_freq_R = chi0_freq_R.erase(it_freq_R);
                    continue;
                }
            }
            if (use_delayed_ft_shrink)
            {
                map<double, map<Vector3_Order<double>,
                                atom_mapping<ComplexMatrix>::pair_t_old>> chi0_q_large;
                create_chi0_q_blocks(
                    chi0_q_large, freq_one, qlist_chi0, atpairs_chi0, abf_Cs);
                chi_libri_ft_Rq_from_freq_R<Tdata>(
                    freq, abf_Cs, pbc, it_freq_R->second, qlist_chi0,
                    atpairs_chi0, chi0_q_large);
                profiler.start("shrink_chi0_abfs", "Do shrink transformation");
                shrink_abfs_chi0(
                    chi0_q_large[freq], sinvS, qlist_chi0, abf_Cs, atbasis_abf, blacs_ctxt_h);
                profiler.stop("shrink_chi0_abfs");
                chi0_q[freq] = std::move(chi0_q_large[freq]);
            }
            else if (use_q_uhap_split)
            {
                create_chi0_q_blocks(
                    chi0_q_work, freq_one, qlist_chi0, atpairs_chi0, atbasis_abf);
                for (int q_owner = 0;
                     q_owner != q_uhap_process_shape.nprocs_outer; ++q_owner)
                {
                    const auto qlist_owner = dispatch_vector(
                        qlist_all, q_owner, q_uhap_process_shape.nprocs_outer, true);
                    map<double, map<Vector3_Order<double>,
                                     atom_mapping<ComplexMatrix>::pair_t_old>> chi0_q_partial;
                    create_chi0_q_blocks(
                        chi0_q_partial, freq_one, qlist_owner, atpairs_chi0, atbasis_abf);
                    chi_libri_ft_Rq_from_freq_R<Tdata>(
                        freq, atbasis_abf, pbc, it_freq_R->second, qlist_owner,
                        atpairs_chi0, chi0_q_partial);
                    reduce_chi0_q_partial_to_q_owner(
                        chi0_q_partial, qlist_owner, atpairs_chi0, atbasis_abf,
                        q_owner, q_uhap_ctxt.comm_outer_h.comm, chi0_q_work);
                }
            }
            else
            {
                chi_libri_ft_Rq_from_freq_R<Tdata>(
                    freq, atbasis_abf, pbc, it_freq_R->second, qlist_chi0,
                    atpairs_chi0, chi0_q_work);
            }
            it_freq_R = chi0_freq_R.erase(it_freq_R);
            release_free_mem();
        }
        profiler.stop("chi0_libri_routing_delayed_ft_Rq");
    }

    if (use_q_uhap_split)
    {
        profiler.start("chi0_q_uhap_redistribute", "Redistribute chi0_q to atom-pair layout");
        redistribute_chi0_q_to_atom_pair_layout(
            chi0_q_split, qlist_chi0, atpairs_chi0,
            qlist_all,
            atpairs_ABF, atbasis_abf, comm_h.comm, chi0_q);
        profiler.stop("chi0_q_uhap_redistribute");
        chi0_q_split.clear();
    }

    // if (use_shrink_chi)
    // {
    //     sinvS.clear();
    // }
    // omp_destroy_lock(&lock_chi0_fourier_cosine);

    if (comm_h.is_root()) lib_printf("\n");
    comm_h.barrier();
    global::profiler.stop("LibRI_routing");
#endif
}

void Chi0::build_chi0_q_space_time_R_tau_routing(const Cs_LRI &Cs,
                                                 const vector<atpair_t> &atpairs_ABF)
{
    using global::lib_printf;
    using global::profiler;

    assert(!Cs.use_libri);
    const auto &LRI_Cs = Cs.data_IJR;

    global::profiler.start("R_tau_routing", "Loop over R-tau");
    // taus and Rs to compute on MPI task
    // tend to calculate more Rs on one process
    vector<pair<int, int>> itauiRs_local = librpa_int::dispatcher(
        0, tfg.get_n_time_grids(), 0, Rlist_gf.size(), comm_h.myid, comm_h.nprocs, true, false);
    map<Vector3_Order<double>, int> qlist2myid;

    const auto &qlist = this->active_qpoints();
    auto loc_qlist = librpa_int::dispatch_vector(qlist , comm_h.myid, comm_h.nprocs, true);
    for(int id=0;id!=comm_h.nprocs;id++)
    {
        auto id_qlist = librpa_int::dispatch_vector(qlist, id, comm_h.nprocs, true);
        for(auto &id_q:id_qlist)
            qlist2myid.insert(std::make_pair(id_q, id));
    }

    const int n_soc = mf.get_n_spinor();

    map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> chi0_q_tmp;
    for (auto freq : tfg.get_freq_nodes())
        for (auto q : qlist)
        {
            for (auto atpair : atpairs_ABF)
            {
                auto Mu = atpair.first;
                auto Nu = atpair.second;
                chi0_q_tmp[freq][q][Mu][Nu].create(atbasis_abf[Mu], atbasis_abf[Nu]);
            }
        }

    omp_lock_t chi0_lock;
    omp_init_lock(&chi0_lock);
    // double t_chi0_begin = omp_get_wtime();
    // double t_chi0_tot = 0;
#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i != itauiRs_local.size(); i++)
    {
        auto itau = itauiRs_local[i].first;
        auto tau = tfg.get_time_nodes()[itau];
        auto iR = itauiRs_local[i].second;
        auto R = Rlist_gf[iR];
        double t_Rtau_begin = omp_get_wtime();
        for (auto atpair : atpairs_ABF)
        {
            atom_t Mu = atpair.first;
            atom_t Nu = atpair.second;
            for (int is = 0; is != mf.get_n_spins(); is++)
            {
                for (int isoc1 = 0; isoc1 != n_soc; isoc1++)
                {
                    for (int isoc2 = 0; isoc2 != n_soc; isoc2++)
                    {
                        // double chi0_ele_begin = omp_get_wtime();
                        matrix chi0_tau;
                        /* if (itau == 0) // debug first itau */
                        chi0_tau = 2.0 / mf.get_n_spins() *
                                   compute_chi0_s_munu_tau_R(LRI_Cs, is, isoc1, isoc2, Mu,
                                                             Nu, tau, R);
                        // print_matrix("", chi0_tau);
                        /* else continue; // debug first itau */
                        // double chi0_ele_t = omp_get_wtime() - chi0_ele_begin;
                        omp_set_lock(&chi0_lock);
                        for (auto q : qlist)
                        {
                            double arg = q * (R * pbc.latvec) * TWO_PI;
                            const complex<double> kphase = complex<double>(cos(arg), sin(arg));
                            const int nfreq = as_int(tfg.size());
                            for (int ifreq = 0; ifreq != nfreq; ifreq++)
                            {
                                double freq = tfg.get_freq_nodes()[ifreq];
                                const auto trans = tfg.get_time_to_frequency_factor(ifreq, itau);
                                const complex<double> weight = trans * kphase;
                                /* cout << weight << endl; */
                                // if(freq==tfg.get_freq_nodes()[10] && tau ==
                                // tfg.get_time_nodes()[10])
                                //     cout <<"freq:  "<<freq<<"   Mu Nu:"<<Mu<<", "<<Nu<<";
                                //     "<<complex<double>(cos(arg), sin(arg)) << " * " << trans <<"
                                //     chi0_tau: "<<chi0_tau(0,0)<<"
                                //     chi0_freq:"<<chi0_q_tmp[freq][q][Mu][Nu](0,0)<<endl;
                                chi0_q_tmp[freq][q][Mu][Nu] += ComplexMatrix(chi0_tau) * weight;
                            }
                        }
                        omp_unset_lock(&chi0_lock);
                    }
                }
            }
        }
        double t_Rtau_end = omp_get_wtime();
        double time_used = t_Rtau_end - t_Rtau_begin;
        // t_chi0_tot += time_used;
        lib_printf("CHI0 p_id: %3d, thread: %3d, R: ( %d,  %d,  %d ), tau: %f , TIME_USED: %f\n",
                   comm_h.myid, omp_get_thread_num(), R.x, R.y, R.z, tau, time_used);
    }

    const int nfreq = as_int(tfg.size());
    omp_destroy_lock(&chi0_lock);
    // Reduce to MPI
#pragma omp barrier
    for (int ifreq = 0; ifreq < nfreq; ifreq++)
    {
        double freq = tfg.get_freq_nodes()[ifreq];
        for (auto q : qlist)
        {
            int id_contain_q = qlist2myid[q];
            for (auto &[Mu, Nu]: atpairs_ABF)
            {
                ComplexMatrix tmp_chi0_recv(atbasis_abf[Mu], atbasis_abf[Nu]);
                tmp_chi0_recv.zero_out();

                comm_h.barrier();
                /* cout << "nr/nc chi0_q_tmp: " << chi0_q_tmp[ifreq][iq][Mu][Nu].nr << ", "<< chi0_q_tmp[ifreq][iq][Mu][Nu].nc << endl; */
                /* cout << "nr/nc chi0_q: " << chi0_q[ifreq][iq][Mu][Nu].nr << ", "<< chi0_q[ifreq][iq][Mu][Nu].nc << endl; */
                librpa_int::reduce_ComplexMatrix(chi0_q_tmp[freq][q][Mu][Nu], tmp_chi0_recv, id_contain_q, comm_h.comm);
                if(id_contain_q == comm_h.myid )
                    chi0_q[freq][q][Mu][Nu]=std::move(tmp_chi0_recv);
                /* if (librpa_int::comm_h_.myid==0 && Mu == 0 && Nu == 0 && ifreq == 0 && q == Vector3_Order<double>{0, 0, 0}) */
                /* if (librpa_int::comm_h_.myid==0 && Mu == 0 && Nu == 0 && ifreq == 0 ) */
                /* if (librpa_int::comm_h_.myid==0 && ifreq == 0 && q == Vector3_Order<double>{0, 0, 0}) */
                /* { */
                /*     cout <<  "freq: " << freq << ", q: " << q << endl; */
                /*     lib_printf("Mu %zu Nu %zu\n", Mu, Nu); */
                /*     print_complex_matrix("chi0_q ap, first freq first q",
                 * chi0_q[freq][q][Mu][Nu]); */
                /* } */
                chi0_q_tmp[freq][q][Mu].erase(Nu);
            }
        }
    }
    global::profiler.stop("R_tau_routing");
}

void Chi0::build_chi0_q_space_time_atom_pair_routing(const Cs_LRI &Cs,
                                                     const vector<atpair_t> &atpairs_ABF)
{
    using global::lib_printf;
    using global::profiler;

    profiler.start("atom_pair_routing", "Loop over atom pairs");
    //auto tot_pair = dispatch_vector(atpairs_ABF, librpa_int::mpi_comm_global_h.myid, para_mpi.get_size(), false);
    printf_comm_coll(comm_h, "Number of atom pairs on Proc %4d: %zu\n", comm_h.myid, atpairs_ABF.size());
    comm_h.barrier();
    omp_lock_t chi0_lock;
    omp_init_lock(&chi0_lock);
    double t_chi0_begin = omp_get_wtime();

    assert(!Cs.use_libri);
    const auto &LRI_Cs = Cs.data_IJR;

    const auto &latvec = this->pbc.latvec;
    const auto &qlist = this->active_qpoints();
    const int nfreq = as_int(tfg.size());
    const int ntime = as_int(tfg.get_n_time_grids());

    const auto n_spinor = mf.get_n_spinor();

#pragma omp parallel
    {
#pragma omp for schedule(dynamic)
        for (size_t atom_pair = 0; atom_pair != atpairs_ABF.size(); atom_pair++)
        {
            auto Mu = atpairs_ABF[atom_pair].first;
            auto Nu = atpairs_ABF[atom_pair].second;
            // const size_t mu_num = atom_mu[Mu];
            // const size_t nu_num = atom_mu[Nu];
            double task_begin = omp_get_wtime();
            map<double, map<Vector3_Order<double>, ComplexMatrix>> tmp_chi0_freq_k;
            for (auto freq : tfg.get_freq_nodes())
                for (auto q : qlist)
                {
                    tmp_chi0_freq_k[freq][q].create(atbasis_abf[Mu], atbasis_abf[Nu]);
                }

            for (int is = 0; is != mf.get_n_spins(); is++)
            {
                for (int isoc1 = 0; isoc1 != n_spinor; isoc1++)
                {
                    for (int isoc2 = 0; isoc2 != n_spinor; isoc2++)
                    {
                        for (auto &R : Rlist_gf)
                        {
                            for (int it = 0; it != ntime; it++)
                            {
                                double tau = tfg.get_time_nodes()[it];
                                ComplexMatrix tmp_chi0_tau(
                                    2.0 / mf.get_n_spins() *
                                    ComplexMatrix(compute_chi0_s_munu_tau_R(
                                        LRI_Cs, is, isoc1, isoc2, Mu, Nu, tau, R)));
                                // print_complex_matrix("", tmp_chi0_tau);
                                for (auto &q : qlist)
                                {
                                    const double arg = (q * (R * latvec)) * TWO_PI;
                                    const complex<double> kphase =
                                        complex<double>(cos(arg), sin(arg));
                                    for (int ifreq = 0; ifreq != nfreq; ifreq++)
                                    {
                                        double freq = tfg.get_freq_nodes()[ifreq];
                                        const auto trans =
                                            tfg.get_time_to_frequency_factor(ifreq, it);
                                        const complex<double> weight = trans * kphase;
                                        /* const complex<double> cos_weight_kpashe = kphase *
                                         * tfg.get_costrans_t2f()[ifreq, it]; */
                                        //  cout<<"  tmp_chi0  nr nc:
                                        //  "<<tmp_chi0_freq_k[ifreq][ik_vec].nr<<"
                                        //  "<<tmp_chi0_freq_k[ifreq][ik_vec].nc<<"    chi0_tau:
                                        //  "<<tmp_chi0_tau.nr<<"  "<<tmp_chi0_tau.nr<<endl;
                                        tmp_chi0_freq_k[freq][q] += tmp_chi0_tau * weight;
                                    }
                                }
                            }
                            // vector<matrix>
                            // chi0_freq_tmp(tmp_cosine_tran(freq_grid.size(),chi0_tau_tmp));
                        }
                    }
                }
            }
            double task_end = omp_get_wtime();
            double time_used = task_end - task_begin;
            /* time_task_tot += time_used; */
            omp_set_lock(&chi0_lock);
            for (auto &freq : tfg.get_freq_nodes())
            {
                for (auto &q : qlist) chi0_q[freq][q][Mu][Nu] = std::move(tmp_chi0_freq_k[freq][q]);
            }
            double add_end = omp_get_wtime();
            double add_time = add_end - task_end;
            lib_printf("CHI0 p_id: %3d, thread: %3d, I: %zu, J: %zu, move time: %f  TIME_USED: %f\n", comm_h.myid, omp_get_thread_num(), Mu, Nu, add_time, time_used);
            omp_unset_lock(&chi0_lock);
        }
    }
    comm_h.barrier();
    double t_chi0_end= omp_get_wtime();
    global::profiler.stop("atom_pair_routing");
    if(comm_h.is_root())
        lib_printf("| total chi0 time: %f\n",t_chi0_end-t_chi0_begin);
}

matrix Chi0::compute_chi0_s_munu_tau_R(const atpair_R_mat_t &Cs_IJR,
                                       int spin_channel, int isoc1, int isoc2,
                                       atom_t Mu, atom_t Nu, double tau, Vector3_Order<int> R)
{
    /* lib_printf("     begin chi0  thread: %d,  I: %zu, J: %zu\n",omp_get_thread_num(), Mu, Nu); */

    assert(tau > 0);
    // Local RI requires
    const atom_t I_index = Mu;
    const atom_t J_index = Nu;

    const size_t i_num = atbasis_wfc[Mu];
    const size_t mu_num = atbasis_abf[Mu];

    const size_t j_num = atbasis_wfc[Nu];
    const size_t nu_num = atbasis_abf[Nu];

    int flag_G_IJRt = 0;
    int flag_G_IJRNt = 0;

    /* lib_printf("     check if already calculated\n"); */
    /* lib_printf("     size of Green_atom: %zu\n", Green_atom.size()); */
    const auto spin_it = gf_is_R_tau.find(spin_channel);
    if (spin_it == gf_is_R_tau.end()) return matrix(mu_num, nu_num);
    const auto soc1_it = spin_it->second.find(isoc1);
    if (soc1_it == spin_it->second.end()) return matrix(mu_num, nu_num);
    const auto soc2_it = soc1_it->second.find(isoc2);
    if (soc2_it == soc1_it->second.end()) return matrix(mu_num, nu_num);
    const auto &gf_R_tau = soc2_it->second;

    global::profiler.start("cal_chi0_element", "chi(tau,R,I,J)");

    if (gf_R_tau.count(I_index) && gf_R_tau.at(I_index).count(J_index))
        if (gf_R_tau.at(I_index).at(J_index).count(R))
        {
            if (gf_R_tau.at(I_index).at(J_index).at(R).count(tau)) flag_G_IJRt = 1;

            if (gf_R_tau.at(I_index).at(J_index).at(R).count(-tau)) flag_G_IJRNt = 1;
        }

    matrix X_R2(i_num, j_num * nu_num);
    matrix X_conj_R2(i_num, j_num * nu_num);

    const auto R_period = this->pbc.period;

    for (const auto &L_pair : Cs_IJR.at(J_index))
    {
        const auto L_index = L_pair.first;
        const size_t l_num = atbasis_wfc[L_index];
        /* librpa_int::global::lib_printf("     begin is loop\n"); */
        if (gf_R_tau.count(I_index) && gf_R_tau.at(I_index).count(L_index))
        {
            for (const auto &R2_index : L_pair.second)
            {
                const auto R2 = R2_index.first;
                const auto &Cs_mat2 = R2_index.second;

                Vector3_Order<int> R_temp_2(Vector3_Order<int>(R2 + R) % R_period);

                if (gf_R_tau.at(I_index).at(L_index).count(R_temp_2))
                {
                    assert(j_num * l_num == as_size((*Cs_mat2).nr));
                    /* librpa_int::global::lib_printf("          thread: %d, X_R2 IJL:   %zu,%zu,%zu  R:(  %d,%d,%d  )  tau:%f\n",omp_get_thread_num(),I_index,J_index,L_index,R.x,R.y,R.z,time_tau); */
                    matrix Cs2_reshape(reshape_Cs(j_num, l_num, nu_num, Cs_mat2));

                    if (gf_R_tau.at(I_index).at(L_index).at(R_temp_2).count(tau))
                    {
                        // cout<<"C";
                        // global::profiler.start("X");
                        X_R2 += gf_R_tau.at(I_index).at(L_index).at(R_temp_2).at(tau) * Cs2_reshape;
                        // global::profiler.stop("X");
                    }

                    if (gf_R_tau.at(I_index).at(L_index).at(R_temp_2).count(-tau))
                    {
                        // cout<<"D";
                        // global::profiler.start("X");
                        X_conj_R2 += gf_R_tau.at(I_index).at(L_index).at(R_temp_2).at(-tau) * Cs2_reshape;
                        // global::profiler.stop("X");
                    }
                }
            }
        }
    }
    matrix X_R2_rs(reshape_mat(i_num, j_num, nu_num, X_R2));
    matrix X_conj_R2_rs(reshape_mat(i_num, j_num, nu_num, X_conj_R2));

    matrix O_sum(mu_num, nu_num);
    for (const auto &K_pair : Cs_IJR.at(I_index))
    {
        const auto K_index = K_pair.first;
        const size_t k_num = atbasis_wfc[K_index];

        for (const auto &R1_index : K_pair.second)
        {
            const auto R1 = R1_index.first;
            const auto &Cs_mat1 = R1_index.second;
            // cout<<"R1:  begin  "<<R1<<endl;
            // matrix X_R2(i_num,j_num*nu_num);
            // matrix X_conj_R2(i_num,j_num*nu_num);
            matrix O(i_num, k_num * nu_num);
            matrix Z(k_num, i_num * nu_num);

            if (flag_G_IJRt || flag_G_IJRNt)
            {
                matrix N_R2(k_num, j_num * nu_num);
                matrix N_conj_R2(k_num, j_num * nu_num);
                for (const auto &L_pair : Cs_IJR.at(J_index))
                {
                    const auto L_index = L_pair.first;
                    const size_t l_num = atbasis_wfc[L_index];
                    if (gf_R_tau.count(K_index) && gf_R_tau.at(K_index).count(L_index))
                    {
                        for (const auto &R2_index : L_pair.second)
                        {
                            const auto R2 = R2_index.first;
                            const auto &Cs_mat2 = R2_index.second;
                            Vector3_Order<int> R_temp_1(Vector3_Order<int>(R + R2 - R1) % R_period);
                            // Vector3_Order<int> R_temp_2(R2+R);
                            if (gf_R_tau.at(K_index).at(L_index).count(R_temp_1))
                            {
                                assert(j_num * l_num == as_size((*Cs_mat2).nr));
                                // librpa_int::utils::lib_printf("          thread: %d, IJKL:
                                // %d,%d,%d,%d  R:(  %d,%d,%d  )
                                // tau:%f\n",omp_get_thread_num(),I_index,J_index,K_index,L_index,R.x,R.y,R.z,time_tau);
                                matrix Cs2_reshape(reshape_Cs(j_num, l_num, nu_num, Cs_mat2));
                                if (flag_G_IJRNt && gf_R_tau.at(K_index).at(L_index).at(R_temp_1).count(tau))
                                {
                                    // cout<<"A";
                                    // profiler.start("N");
                                    N_R2 += gf_R_tau.at(K_index).at(L_index).at(R_temp_1).at(tau) * Cs2_reshape;
                                    // profiler.stop("N");
                                }
                                if (flag_G_IJRt && gf_R_tau.at(K_index).at(L_index).at(R_temp_1).count(-tau))
                                {
                                    // cout<<"B";
                                    // profiler.start("N");
                                    N_conj_R2 += gf_R_tau.at(K_index).at(L_index).at(R_temp_1).at(-tau) * Cs2_reshape;
                                    // profiler.stop("N");
                                }
                            }
                        }
                    }
                }
                if (flag_G_IJRt)
                {
                    // profiler.start("O");
                    matrix N_conj_R2_rs(reshape_mat(k_num, j_num, nu_num, N_conj_R2));
                    O += gf_R_tau.at(I_index).at(J_index).at(R).at(tau) * N_conj_R2_rs;
                    // profiler.stop("O");
                }
                if (flag_G_IJRNt)
                {
                    // profiler.start("O");
                    matrix N_R2_rs(reshape_mat(k_num, j_num, nu_num, N_R2));
                    O += gf_R_tau.at(I_index).at(J_index).at(R).at(-tau) * N_R2_rs;
                    // profiler.stop("O");
                }
            }
            Vector3_Order<int> R_temp_3(Vector3_Order<int>(R - R1) % R_period);
            if (gf_R_tau.count(K_index) && gf_R_tau.at(K_index).count(J_index))
            {
                if (gf_R_tau.at(K_index).at(J_index).count(R_temp_3))
                {
                    if (gf_R_tau.at(K_index).at(J_index).at(R_temp_3).count(-tau))
                    {
                        // profiler.start("Z");
                        Z += gf_R_tau.at(K_index).at(J_index).at(R_temp_3).at(-tau) * X_R2_rs;
                        // profiler.stop("Z");
                    }

                    if (gf_R_tau.at(K_index).at(J_index).at(R_temp_3).count(tau))
                    {
                        // profiler.start("Z");
                        Z += gf_R_tau.at(K_index).at(J_index).at(R_temp_3).at(tau) * X_conj_R2_rs;
                        // profiler.stop("Z");
                    }
                }
            }

            matrix Z_rs(reshape_mat(k_num, i_num, nu_num, Z));

            O += Z_rs;
            matrix OZ(reshape_mat_21(i_num, k_num, nu_num, O));
            matrix Cs1_tran(transpose(*Cs_mat1));
            // profiler.start("O");
            O_sum += Cs1_tran * OZ;
            // profiler.stop("O");
            // cout<<"   K, R1:   "<<K_index<<"   "<<R1;
            // rt_m_max(O_sum);
        }
    }

    /* if ( librpa_int::mpi_comm_global_h.myid==0 && Mu == 1 && Nu == 1 && tau ==
     * tfg.get_time_nodes()[0]) */
    /* { */
    /*     cout << R << " Mu=" << Mu << " Nu=" << Nu << " tau:" << tau << endl; */
    /*     print_matrix("space-time chi0", O_sum); */
    /* } */
    // if (Params::debug)
    // {
    //     cout << R << " Mu=" << Mu << " Nu=" << Nu << " tau=" << tau << " R=" << R << endl;
    //     print_matrix("space-time chi0", O_sum);
    // }
    global::profiler.stop("cal_chi0_element");
    return O_sum;
}



static void accumulate_lri_vertex_matrix(const Cs_LRI &Cs, const AtomicBasis &atbasis_wfc,
                                         const int mu_atom, const int mu_local,
                                         const Vector3_Order<double> &kfrac,
                                         const std::complex<double> coefficient,
                                         ComplexMatrix &c_mu)
{
    const auto it_mu = Cs.data_libri.find(mu_atom);
    if (it_mu == Cs.data_libri.end())
        throw LIBRPA_RUNTIME_ERROR("direct band-pair chi0 diagnostic is missing LRI coefficients");

    for (const auto &[j_cell, coefficients] : it_mu->second)
    {
        const int j_atom = j_cell.first;
        const auto &cell = j_cell.second;
        const double phase_angle = TWO_PI * (kfrac.x * static_cast<double>(cell[0]) +
                                             kfrac.y * static_cast<double>(cell[1]) +
                                             kfrac.z * static_cast<double>(cell[2]));
        const std::complex<double> phase(std::cos(phase_angle), std::sin(phase_angle));
        for (int i_local = 0; i_local != atbasis_wfc.get_atom_nb(mu_atom); ++i_local)
        {
            const int i_ao = atbasis_wfc.get_global_index(mu_atom, i_local);
            for (int j_local = 0; j_local != atbasis_wfc.get_atom_nb(j_atom); ++j_local)
            {
                const int j_ao = atbasis_wfc.get_global_index(j_atom, j_local);
                c_mu(i_ao, j_ao) += coefficient * phase * coefficients(mu_local, i_local, j_local);
            }
        }
    }
}

static ComplexMatrix assemble_lri_vertex_matrix(const Cs_LRI &Cs, const AtomicBasis &atbasis_wfc,
                                                const int mu_atom, const int mu_local,
                                                const Vector3_Order<double> &kfrac)
{
    const int n_aos = static_cast<int>(atbasis_wfc.nb_total);
    ComplexMatrix c_mu(n_aos, n_aos);
    c_mu.zero_out();
    accumulate_lri_vertex_matrix(Cs, atbasis_wfc, mu_atom, mu_local, kfrac, 1.0, c_mu);
    return c_mu;
}

static ComplexMatrix assemble_lri_transformed_vertex_matrix(
    const Cs_LRI &Cs, const AtomicBasis &atbasis_wfc, const AtomicBasis &abf_large,
    const AtomicBasis &abf_small, const ComplexMatrix &transform, const int small_mu_atom,
    const int small_mu_local, const Vector3_Order<double> &kfrac)
{
    if (abf_large.n_atoms == 0 || abf_small.n_atoms == 0)
        throw LIBRPA_RUNTIME_ERROR("direct band-pair chi0 diagnostic found no auxiliary atoms");

    const int small_global = abf_small.get_global_index(small_mu_atom, small_mu_local);
    if (small_global < 0 || small_global >= transform.nr ||
        transform.nc != static_cast<int>(abf_large.nb_total))
        throw LIBRPA_RUNTIME_ERROR(
            "direct band-pair chi0 diagnostic found incompatible shrink-transform dimensions");

    const int n_aos = static_cast<int>(atbasis_wfc.nb_total);
    ComplexMatrix c_mu(n_aos, n_aos);
    c_mu.zero_out();
    for (int large_atom = 0; large_atom != abf_large.n_atoms; ++large_atom)
    {
        for (int large_local = 0; large_local != abf_large.get_atom_nb(large_atom); ++large_local)
        {
            const int large_global = abf_large.get_global_index(large_atom, large_local);
            const auto coefficient = transform(small_global, large_global);
            if (std::abs(coefficient) < 1.0e-15) continue;
            accumulate_lri_vertex_matrix(Cs, atbasis_wfc, large_atom, large_local, kfrac,
                                         coefficient, c_mu);
        }
    }
    return c_mu;
}

static ComplexMatrix adjoint_lri_vertex_matrix(const ComplexMatrix &matrix)
{
    ComplexMatrix result(matrix.nc, matrix.nr);
    for (int i = 0; i != matrix.nr; ++i)
        for (int j = 0; j != matrix.nc; ++j) result(j, i) = std::conj(matrix(i, j));
    return result;
}

static ComplexMatrix add_lri_vertex_matrices(const ComplexMatrix &lhs, const ComplexMatrix &rhs)
{
    if (lhs.nr != rhs.nr || lhs.nc != rhs.nc)
        throw LIBRPA_RUNTIME_ERROR(
            "direct band-pair chi0 diagnostic found incompatible LRI blocks");

    ComplexMatrix result(lhs.nr, lhs.nc);
    for (int i = 0; i != lhs.nr; ++i)
        for (int j = 0; j != lhs.nc; ++j) result(i, j) = lhs(i, j) + rhs(i, j);
    return result;
}

static std::vector<std::complex<double>> contract_lri_band_vertex(const ComplexMatrix &wfc_bra,
                                                                  const ComplexMatrix &c_mu,
                                                                  const ComplexMatrix &wfc_ket,
                                                                  const int n_bands)
{
    if (wfc_bra.nc != c_mu.nr || c_mu.nc != wfc_ket.nc || wfc_bra.nr < n_bands ||
        wfc_ket.nr < n_bands)
        throw LIBRPA_RUNTIME_ERROR(
            "direct band-pair chi0 diagnostic found incompatible LRI dimensions");

    std::vector<std::complex<double>> vertex(
        static_cast<std::size_t>(n_bands) * static_cast<std::size_t>(n_bands), 0.0);
    for (int n = 0; n != n_bands; ++n)
    {
        for (int m = 0; m != n_bands; ++m)
        {
            std::complex<double> value = 0.0;
            for (int i_ao = 0; i_ao != c_mu.nr; ++i_ao)
            {
                const auto bra = std::conj(wfc_bra(n, i_ao));
                if (std::abs(bra) == 0.0) continue;
                for (int j_ao = 0; j_ao != c_mu.nc; ++j_ao)
                    value += bra * c_mu(i_ao, j_ao) * wfc_ket(m, j_ao);
            }
            vertex[static_cast<std::size_t>(n) * static_cast<std::size_t>(n_bands) +
                   static_cast<std::size_t>(m)] = value;
        }
    }
    return vertex;
}

static std::complex<double> finite_temperature_bandpair_factor(const double energy_n,
                                                               const double energy_m,
                                                               const double frequency,
                                                               const FermiDiracReference &reference)
{
    return finite_temperature_tetrahedron_kernel(energy_n, energy_m, frequency, reference);
}

void Chi0::run_direct_bandpair_chi0_diagnostic(
    const Cs_LRI &Cs, const AtomicBasis &abf_Cs,
    const std::map<Vector3_Order<double>, ComplexMatrix> &sinvS)
{
    if (comm_h.nprocs != 1)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_DIAG currently requires one MPI rank");
    if (is_mf_eigvec_k_distributed_)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_DIAG requires replicated eigenvectors");
    if (!Cs.use_libri || Cs.data_libri.empty())
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_DIAG requires LibRI LRI coefficients");
    if (mf.get_n_spins() != 1 || mf.get_n_spinor() != 1)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_DIAG currently supports one spin and one spinor");
    if (mf.get_n_kpoints() != pbc.get_n_cells_bvk() ||
        static_cast<int>(pbc.kfrac_list.size()) != pbc.get_n_cells_bvk())
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_DIAG requires a full, unreduced BvK k mesh");
    if (!mf.get_fermi_dirac_reference().enabled)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_DIAG requires finite-temperature FD occupations");
    if (atbasis_abf.n_atoms == 0 || atbasis_abf.get_atom_nb(0) == 0)
        throw LIBRPA_RUNTIME_ERROR("direct band-pair chi0 diagnostic found no auxiliary functions");
    if (abf_Cs.n_atoms != atbasis_abf.n_atoms)
        throw LIBRPA_RUNTIME_ERROR(
            "direct band-pair chi0 diagnostic found incompatible auxiliary atom counts");

    const bool chi0_was_shrunk = !sinvS.empty();

    const auto qlist = active_qpoints();
    auto q_selected = qlist.end();
    double qnorm2_selected = std::numeric_limits<double>::infinity();
    for (auto qit = qlist.begin(); qit != qlist.end(); ++qit)
    {
        const double qnorm2 = qit->x * qit->x + qit->y * qit->y + qit->z * qit->z;
        if (qnorm2 > 1.0e-20 && qnorm2 < qnorm2_selected)
        {
            q_selected = qit;
            qnorm2_selected = qnorm2;
        }
    }
    if (q_selected == qlist.end())
        throw LIBRPA_RUNTIME_ERROR("direct band-pair chi0 diagnostic found no nonzero q point");
    const auto q = *q_selected;
    const auto qfrac = pbc.latvec * q;
    const ComplexMatrix *q_transform = nullptr;
    const ComplexMatrix *gamma_transform = nullptr;
    if (chi0_was_shrunk)
    {
        const auto q_transform_it = sinvS.find(q);
        if (q_transform_it == sinvS.end())
            throw LIBRPA_RUNTIME_ERROR(
                "direct band-pair chi0 diagnostic is missing the finite-q shrink transform");
        const Vector3_Order<double> gamma_q(0.0, 0.0, 0.0);
        const auto gamma_transform_it = sinvS.find(gamma_q);
        if (gamma_transform_it == sinvS.end())
            throw LIBRPA_RUNTIME_ERROR(
                "direct band-pair chi0 diagnostic is missing the Gamma shrink transform");
        q_transform = &q_transform_it->second;
        gamma_transform = &gamma_transform_it->second;
    }

    const int n_kpoints = mf.get_n_kpoints();
    std::vector<int> kplusq(static_cast<std::size_t>(n_kpoints), -1);
    for (int ik = 0; ik != n_kpoints; ++ik)
    {
        const auto target = pbc.kfrac_list[static_cast<std::size_t>(ik)] + qfrac;
        for (int jk = 0; jk != n_kpoints; ++jk)
        {
            if (same_fractional_kpoint(target, pbc.kfrac_list[static_cast<std::size_t>(jk)],
                                       1.0e-8))
            {
                kplusq[static_cast<std::size_t>(ik)] = jk;
                break;
            }
        }
        if (kplusq[static_cast<std::size_t>(ik)] < 0)
            throw LIBRPA_RUNTIME_ERROR(
                "direct band-pair chi0 diagnostic could not map k + q on the BvK mesh");
    }

    const int n_bands = nbands_G < 0 ? mf.get_n_bands() : std::min(nbands_G, mf.get_n_bands());
    const int mu_atom = 0;
    const int mu_local = 0;
    const bool export_vertex = direct_bandpair_vertex_export_requested(
        std::getenv("LIBRPA_DIRECT_CHI0_BANDPAIR_VERTEX_EXPORT"));
    const bool tetrahedron_diagnostic = direct_bandpair_tetrahedron_diagnostic_requested(
        std::getenv("LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_DIAG"));
    const auto &reference = mf.get_fermi_dirac_reference();
    const double spin_scale = chi0_spacetime_spin_scale(mf.get_n_spinor(), mf.get_n_spins());
    const auto &frequencies = tfg.get_freq_nodes();
    const std::size_t n_frequencies_to_check = std::min<std::size_t>(2, frequencies.size());

    global::ofs_myid << std::setprecision(16) << "Direct band-pair chi0 diagnostic: q=(" << q.x
                     << ", " << q.y << ", " << q.z << "), qfrac=(" << qfrac.x << ", " << qfrac.y
                     << ", " << qfrac.z << "), nk=" << n_kpoints << ", nbands=" << n_bands
                     << ", ABF=(atom 0, local 0), aux_basis="
                     << (chi0_was_shrunk ? "shrink" : "full") << ", source weights=1/Nk"
                     << (tetrahedron_diagnostic ? ", tetrahedron quadrature=enabled\n" : "\n");

    std::vector<std::complex<double>> direct_source(n_frequencies_to_check, 0.0);
    std::vector<std::complex<double>> direct_target(n_frequencies_to_check, 0.0);
    std::vector<std::complex<double>> direct_target_plus_source_dagger(n_frequencies_to_check, 0.0);
    std::vector<std::complex<double>> direct_source_plus_target_dagger(n_frequencies_to_check, 0.0);
    std::vector<std::complex<double>> direct_gamma(n_frequencies_to_check, 0.0);
    std::vector<std::vector<double>> tetra_vertex_matrix_elements;
    if (tetrahedron_diagnostic)
    {
        tetra_vertex_matrix_elements.resize(static_cast<std::size_t>(n_kpoints));
        for (auto &values : tetra_vertex_matrix_elements)
            values.resize(static_cast<std::size_t>(n_bands) * static_cast<std::size_t>(n_bands));
    }
    for (int ik = 0; ik != n_kpoints; ++ik)
    {
        const int ikq = kplusq[static_cast<std::size_t>(ik)];
        const auto *wfc_k = mf.find_wfc(0, 0, ik);
        const auto *wfc_kq = mf.find_wfc(0, 0, ikq);
        if (wfc_k == nullptr || wfc_kq == nullptr)
            throw LIBRPA_RUNTIME_ERROR("direct band-pair chi0 diagnostic is missing eigenvectors");

        const auto c_source =
            q_transform == nullptr
                ? assemble_lri_vertex_matrix(Cs, atbasis_wfc, mu_atom, mu_local,
                                             pbc.kfrac_list[static_cast<std::size_t>(ik)])
                : assemble_lri_transformed_vertex_matrix(
                      Cs, atbasis_wfc, abf_Cs, atbasis_abf, *q_transform, mu_atom, mu_local,
                      pbc.kfrac_list[static_cast<std::size_t>(ik)]);
        const auto c_target =
            q_transform == nullptr
                ? assemble_lri_vertex_matrix(Cs, atbasis_wfc, mu_atom, mu_local,
                                             pbc.kfrac_list[static_cast<std::size_t>(ikq)])
                : assemble_lri_transformed_vertex_matrix(
                      Cs, atbasis_wfc, abf_Cs, atbasis_abf, *q_transform, mu_atom, mu_local,
                      pbc.kfrac_list[static_cast<std::size_t>(ikq)]);
        const auto vertex_source = contract_lri_band_vertex(*wfc_k, c_source, *wfc_kq, n_bands);
        const auto vertex_target = contract_lri_band_vertex(*wfc_k, c_target, *wfc_kq, n_bands);
        const auto vertex_target_plus_source_dagger = contract_lri_band_vertex(
            *wfc_k, add_lri_vertex_matrices(c_target, adjoint_lri_vertex_matrix(c_source)), *wfc_kq,
            n_bands);
        const auto vertex_source_plus_target_dagger = contract_lri_band_vertex(
            *wfc_k, add_lri_vertex_matrices(c_source, adjoint_lri_vertex_matrix(c_target)), *wfc_kq,
            n_bands);
        const auto c_gamma =
            gamma_transform == nullptr
                ? c_source
                : assemble_lri_transformed_vertex_matrix(
                      Cs, atbasis_wfc, abf_Cs, atbasis_abf, *gamma_transform, mu_atom, mu_local,
                      pbc.kfrac_list[static_cast<std::size_t>(ik)]);
        const auto vertex_gamma = contract_lri_band_vertex(
            *wfc_k, add_lri_vertex_matrices(c_gamma, adjoint_lri_vertex_matrix(c_gamma)), *wfc_k,
            n_bands);
        if (export_vertex)
        {
            for (int n = 0; n != n_bands; ++n)
            {
                for (int m = 0; m != n_bands; ++m)
                {
                    const auto value =
                        vertex_target_plus_source_dagger[static_cast<std::size_t>(n) *
                                                             static_cast<std::size_t>(n_bands) +
                                                         static_cast<std::size_t>(m)];
                    global::ofs_myid << "Direct LRI band-pair vertex: ik=" << ik << " n=" << n
                                     << " m=" << m << " value=" << value << "\n";
                }
            }
        }
        for (int n = 0; n != n_bands; ++n)
        {
            const double energy_n = mf.get_eigenvals().at(0)(ik, n);
            for (int m = 0; m != n_bands; ++m)
            {
                const double energy_m = mf.get_eigenvals().at(0)(ikq, m);
                const std::size_t vertex_index =
                    static_cast<std::size_t>(n) * static_cast<std::size_t>(n_bands) +
                    static_cast<std::size_t>(m);
                const double source_matrix_element = std::norm(vertex_source[vertex_index]);
                const double target_matrix_element = std::norm(vertex_target[vertex_index]);
                const double target_plus_source_dagger_matrix_element =
                    std::norm(vertex_target_plus_source_dagger[vertex_index]);
                const double source_plus_target_dagger_matrix_element =
                    std::norm(vertex_source_plus_target_dagger[vertex_index]);
                const double gamma_matrix_element = std::norm(vertex_gamma[vertex_index]);
                if (tetrahedron_diagnostic)
                    // The finite-q density vertex in the LibRI convention is the
                    // symmetrized combination C(k+q) + C^dagger(k), not C(k)
                    // alone.  Store the same vertex that is compared with CGGC
                    // below so the tetrahedron and uniform band-pair controls
                    // have an identical integrand.
                    tetra_vertex_matrix_elements[static_cast<std::size_t>(ik)][vertex_index] =
                        target_plus_source_dagger_matrix_element;
                for (std::size_t ifreq = 0; ifreq != n_frequencies_to_check; ++ifreq)
                {
                    const auto factor = finite_temperature_bandpair_factor(
                        energy_n, energy_m, frequencies[ifreq], reference);
                    direct_source[ifreq] += factor * source_matrix_element;
                    direct_target[ifreq] += factor * target_matrix_element;
                    direct_target_plus_source_dagger[ifreq] +=
                        factor * target_plus_source_dagger_matrix_element;
                    direct_source_plus_target_dagger[ifreq] +=
                        factor * source_plus_target_dagger_matrix_element;

                    const auto gamma_factor = finite_temperature_bandpair_factor(
                        energy_n, mf.get_eigenvals().at(0)(ik, m), frequencies[ifreq], reference);
                    direct_gamma[ifreq] += gamma_factor * gamma_matrix_element;
                }
            }
        }
    }

    for (std::size_t ifreq = 0; ifreq != n_frequencies_to_check; ++ifreq)
    {
        const double frequency = frequencies[ifreq];
        const auto &chi_block = chi0_q.at(frequency).at(q).at(mu_atom).at(mu_atom);
        const std::complex<double> space_time = chi_block(mu_local, mu_local);
        const auto &gamma_block =
            chi0_q.at(frequency).at(Vector3_Order<double>(0.0, 0.0, 0.0)).at(mu_atom).at(mu_atom);
        const std::complex<double> gamma_space_time = gamma_block(mu_local, mu_local);
        direct_source[ifreq] *= spin_scale / static_cast<double>(n_kpoints);
        direct_target[ifreq] *= spin_scale / static_cast<double>(n_kpoints);
        direct_target_plus_source_dagger[ifreq] *= spin_scale / static_cast<double>(n_kpoints);
        direct_source_plus_target_dagger[ifreq] *= spin_scale / static_cast<double>(n_kpoints);
        direct_gamma[ifreq] *= spin_scale / static_cast<double>(n_kpoints);
        if (tetrahedron_diagnostic)
        {
            const auto tetra_points = build_direct_tetrahedron_quadrature(pbc);
            std::complex<double> tetra_density_vertex = 0.0;
            for (const auto &point : tetra_points)
            {
                for (int n = 0; n != n_bands; ++n)
                {
                    double energy_n = 0.0;
                    for (int vertex = 0; vertex != 4; ++vertex)
                        energy_n +=
                            point.barycentric[vertex] *
                            mf.get_eigenvals().at(0)(static_cast<int>(point.vertices[vertex]), n);
                    for (int m = 0; m != n_bands; ++m)
                    {
                        double energy_m = 0.0;
                        double matrix_element = 0.0;
                        const auto pair_index =
                            static_cast<std::size_t>(n) * static_cast<std::size_t>(n_bands) +
                            static_cast<std::size_t>(m);
                        for (int vertex = 0; vertex != 4; ++vertex)
                        {
                            const auto source_vertex = point.vertices[vertex];
                            const auto target_vertex = kplusq[source_vertex];
                            energy_m += point.barycentric[vertex] *
                                        mf.get_eigenvals().at(0)(target_vertex, m);
                            matrix_element +=
                                point.barycentric[vertex] *
                                tetra_vertex_matrix_elements[source_vertex][pair_index];
                        }
                        tetra_density_vertex += point.weight *
                                                finite_temperature_bandpair_factor(
                                                    energy_n, energy_m, frequency, reference) *
                                                matrix_element;
                    }
                }
            }
            tetra_density_vertex *= spin_scale;
            global::ofs_myid << "  iw=" << frequency
                             << " tetra_C(k+q)+Cdag(k)=" << tetra_density_vertex
                             << " absdiff_tetra_uniform="
                             << std::abs(tetra_density_vertex -
                                         direct_target_plus_source_dagger[ifreq])
                             << " absdiff_tetra_CGGC="
                             << std::abs(space_time - tetra_density_vertex) << "\n";
        }
        global::ofs_myid << "  iw=" << frequency << " CGGC=" << space_time
                         << " direct_C(k)=" << direct_source[ifreq]
                         << " absdiff_C(k)=" << std::abs(space_time - direct_source[ifreq])
                         << " direct_C(k+q)=" << direct_target[ifreq]
                         << " absdiff_C(k+q)=" << std::abs(space_time - direct_target[ifreq])
                         << " direct_C(k+q)+Cdag(k)=" << direct_target_plus_source_dagger[ifreq]
                         << " absdiff_target+source_dagger="
                         << std::abs(space_time - direct_target_plus_source_dagger[ifreq])
                         << " direct_C(k)+Cdag(k+q)=" << direct_source_plus_target_dagger[ifreq]
                         << " absdiff_source+target_dagger="
                         << std::abs(space_time - direct_source_plus_target_dagger[ifreq])
                         << " gamma_C+Cdag=" << direct_gamma[ifreq]
                         << " gamma_CGGC=" << gamma_space_time
                         << " absdiff_gamma=" << std::abs(gamma_space_time - direct_gamma[ifreq])
                         << "\n";
    }
}

void Chi0::run_direct_bandpair_chi0_tetrahedron_reference(
    const Cs_LRI &Cs, const AtomicBasis &abf_Cs,
    const std::map<Vector3_Order<double>, ComplexMatrix> &sinvS,
    const std::vector<atpair_t> &atpairs_ABF)
{
    if (comm_h.nprocs != 1)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE currently requires one MPI rank");
    if (is_mf_eigvec_k_distributed_)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE requires replicated eigenvectors");
    if (!Cs.use_libri || Cs.data_libri.empty())
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE requires LibRI LRI coefficients");
    if (mf.get_n_spins() != 1 || mf.get_n_spinor() != 1)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE currently supports one spin and one "
            "spinor");
    if (sinvS.empty() && abf_Cs != atbasis_abf)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE found mismatched unshrunk auxiliary "
            "bases");
    if (!sinvS.empty() && abf_Cs.n_atoms != atbasis_abf.n_atoms)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE found mismatched auxiliary atom counts");
    if (!mf.get_fermi_dirac_reference().enabled)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE requires finite-temperature FD "
            "occupations");
    if (tfg.get_grid_type() != LIBRPA_TFGRID_FD_MATSUBARA)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE requires a finite-temperature Matsubara "
            "grid");

    const std::size_t n_kpoints = static_cast<std::size_t>(mf.get_n_kpoints());
    if (n_kpoints == 0 || n_kpoints != pbc.kfrac_list.size() ||
        n_kpoints != static_cast<std::size_t>(pbc.get_n_cells_bvk()))
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE requires a complete BvK k mesh");
    const auto qlist = active_qpoints();
    if (qlist.size() != n_kpoints)
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE requires the full unreduced q mesh");

    const auto quadrature = build_periodic_tetrahedron_quadrature(pbc.period, pbc.kfrac_list);
    const auto &reference = mf.get_fermi_dirac_reference();
    const auto &frequencies = tfg.get_freq_nodes();
    if (frequencies.empty())
        throw LIBRPA_RUNTIME_ERROR(
            "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE requires Matsubara frequencies");
    const int n_bands = nbands_G < 0 ? mf.get_n_bands() : std::min(nbands_G, mf.get_n_bands());
    const int n_aux = static_cast<int>(atbasis_abf.nb_total);
    const std::size_t n_band_pairs = static_cast<std::size_t>(n_bands) * n_bands;
    const double spin_scale = chi0_spacetime_spin_scale(mf.get_n_spinor(), mf.get_n_spins());

    create_chi0_q_blocks(chi0_q, frequencies, qlist, atpairs_ABF, atbasis_abf);
    global::lib_printf(
        "Finite-temperature band-pair tetrahedron reference enabled: nk=%zu, nq=%zu, "
        "nbands=%d, naux=%d, quadrature points=%zu\n",
        n_kpoints, qlist.size(), n_bands, n_aux, quadrature.size());

    for (const auto &q : qlist)
    {
        const auto qfrac = pbc.latvec * q;
        std::vector<int> kplusq(n_kpoints, -1);
        for (std::size_t ik = 0; ik != n_kpoints; ++ik)
        {
            const auto target = pbc.kfrac_list[ik] + qfrac;
            for (std::size_t jk = 0; jk != n_kpoints; ++jk)
            {
                if (same_fractional_kpoint(target, pbc.kfrac_list[jk], 1.0e-8))
                {
                    kplusq[ik] = static_cast<int>(jk);
                    break;
                }
            }
            if (kplusq[ik] < 0)
                throw LIBRPA_RUNTIME_ERROR(
                    "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE could not map k+q");
        }

        const ComplexMatrix *q_transform = nullptr;
        if (!sinvS.empty())
        {
            const auto transform_it = sinvS.find(q);
            if (transform_it == sinvS.end())
                throw LIBRPA_RUNTIME_ERROR(
                    "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE is missing the q shrink "
                    "transform");
            q_transform = &transform_it->second;
        }

        // Store the symmetrized LRI density vertex at the grid vertices.  The
        // complete rho_mu rho_nu^* matrix element is formed at each vertex
        // and linearly interpolated as the fixed-q Adler-Wiser integrand.
        std::vector<std::vector<std::complex<double>>> vertices(
            n_kpoints,
            std::vector<std::complex<double>>(static_cast<std::size_t>(n_aux) * n_band_pairs));
        for (std::size_t ik = 0; ik != n_kpoints; ++ik)
        {
            const int ikq = kplusq[ik];
            const auto *wfc_k = mf.find_wfc(0, 0, static_cast<int>(ik));
            const auto *wfc_kq = mf.find_wfc(0, 0, ikq);
            if (wfc_k == nullptr || wfc_kq == nullptr)
                throw LIBRPA_RUNTIME_ERROR(
                    "LIBRPA_DIRECT_CHI0_BANDPAIR_TETRA_REFERENCE is missing eigenvectors");

            for (int mu_atom = 0; mu_atom != atbasis_abf.n_atoms; ++mu_atom)
                for (int mu_local = 0; mu_local != atbasis_abf.get_atom_nb(mu_atom); ++mu_local)
                {
                    const int mu_global = atbasis_abf.get_global_index(mu_atom, mu_local);
                    const auto c_source =
                        q_transform == nullptr
                            ? assemble_lri_vertex_matrix(Cs, atbasis_wfc, mu_atom, mu_local,
                                                         pbc.kfrac_list[ik])
                            : assemble_lri_transformed_vertex_matrix(
                                  Cs, atbasis_wfc, abf_Cs, atbasis_abf, *q_transform, mu_atom,
                                  mu_local, pbc.kfrac_list[ik]);
                    const auto c_target =
                        q_transform == nullptr
                            ? assemble_lri_vertex_matrix(
                                  Cs, atbasis_wfc, mu_atom, mu_local,
                                  pbc.kfrac_list[static_cast<std::size_t>(ikq)])
                            : assemble_lri_transformed_vertex_matrix(
                                  Cs, atbasis_wfc, abf_Cs, atbasis_abf, *q_transform, mu_atom,
                                  mu_local, pbc.kfrac_list[static_cast<std::size_t>(ikq)]);
                    const auto vertex = contract_lri_band_vertex(
                        *wfc_k,
                        add_lri_vertex_matrices(c_target, adjoint_lri_vertex_matrix(c_source)),
                        *wfc_kq, n_bands);
                    for (std::size_t pair = 0; pair != n_band_pairs; ++pair)
                        vertices[ik][static_cast<std::size_t>(mu_global) * n_band_pairs + pair] =
                            vertex[pair];
                }
        }

        for (const auto frequency : frequencies)
            for (const auto &point : quadrature)
                for (int n = 0; n != n_bands; ++n)
                {
                    double energy_n = 0.0;
                    for (int vertex = 0; vertex != 4; ++vertex)
                        energy_n +=
                            point.barycentric[vertex] *
                            mf.get_eigenvals().at(0)(static_cast<int>(point.vertices[vertex]), n);
                    for (int m = 0; m != n_bands; ++m)
                    {
                        double energy_m = 0.0;
                        const std::size_t pair = static_cast<std::size_t>(n) * n_bands + m;
                        for (int vertex = 0; vertex != 4; ++vertex)
                        {
                            const auto source = point.vertices[vertex];
                            energy_m += point.barycentric[vertex] *
                                        mf.get_eigenvals().at(0)(kplusq[source], m);
                        }
                        const auto kernel = finite_temperature_tetrahedron_kernel(
                            energy_n, energy_m, frequency, reference);
                        for (const auto &[mu_atom, nu_atom] : atpairs_ABF)
                            for (int mu_local = 0; mu_local != atbasis_abf.get_atom_nb(mu_atom);
                                 ++mu_local)
                                for (int nu_local = 0; nu_local != atbasis_abf.get_atom_nb(nu_atom);
                                     ++nu_local)
                                {
                                    const int mu_global =
                                        atbasis_abf.get_global_index(mu_atom, mu_local);
                                    const int nu_global =
                                        atbasis_abf.get_global_index(nu_atom, nu_local);
                                    std::complex<double> matrix_element = 0.0;
                                    for (int vertex = 0; vertex != 4; ++vertex)
                                    {
                                        const auto source = point.vertices[vertex];
                                        const auto mu_vertex =
                                            vertices[source][static_cast<std::size_t>(mu_global) *
                                                                 n_band_pairs +
                                                             pair];
                                        const auto nu_vertex =
                                            vertices[source][static_cast<std::size_t>(nu_global) *
                                                                 n_band_pairs +
                                                             pair];
                                        matrix_element += point.barycentric[vertex] * mu_vertex *
                                                          std::conj(nu_vertex);
                                    }
                                    auto &block = chi0_q[frequency][q][mu_atom][nu_atom];
                                    block(mu_local, nu_local) +=
                                        spin_scale * point.weight * kernel * matrix_element;
                                }
                    }
                }
    }
}


//! Compute the real-space independent reponse function in space-time method on a particular time
/*!
 * @param[in] gf_occ_ab_t: occupied Green's function at time tau in a particular spin alpha-beta
 * channel
 * @param[in] gf_unocc_ab_t: same as above, but for unoccupied Green's function
 * @param[in] LRI_Cs: LRI coefficients
 * @param[in] Rlist: the integer list of unit cell coordinates
 * @param[in] R_period: the periodicity of super cell
 * @param[in] iRs: indices of R to compute
 * @param[in] mu, nu: indices of atoms with ABF
 *
 * @retval mapping from unit cell index to matrix
 *
 * @warning ZMY: Since Green's function are currently stored in a real matrix,
 *          the complex conjugate in the equations are in fact not taken.
 *          But the result seems okay for the reference test cases.
 *          Definitely should be resolved in the future.
 */
static map<size_t, matrix> compute_chi0_munu_tau_LRI_saveN_noreshape(
    const AtomicBasis &basis_wfc, const AtomicBasis &basis_abf, 
    const MpiCommHandler &comm_h, const map<size_t, atom_mapping<matrix>::pair_t_old> &gf_occ_ab_t,
    const map<size_t, atom_mapping<matrix>::pair_t_old> &gf_unocc_ab_t,
    const atpair_R_mat_t &LRI_Cs, const vector<Vector3_Order<int>> &Rlist,
    const Vector3_Order<int> &R_period, const vector<int> iRs, atom_t Mu, atom_t Nu)
{
    map<size_t, matrix> chi0_tau;

    // Store N and N* so one does not need to recompute for each R of chi
    // the extra memory consumption scales as Cs/nR/natoms,
    // which is a small amount compared to Cs for either small (small natoms, large nR) or large
    // (small nR, large natoms) system N(tau) at R and atom K, at(iR, iK)
    map<pair<Vector3_Order<int>, atom_t>, matrix> N;
    // N*(-tau) at R and atom K, at(iR, iK)
    map<pair<Vector3_Order<int>, atom_t>, matrix> Ncnt;  // c -> conjugate, nt -> negative time

    const atom_t iI = Mu;
    const atom_t iJ = Nu;
    const size_t n_i = basis_wfc[iI];
    const size_t n_mu = basis_abf[Mu];
    const size_t n_j = basis_wfc[iJ];
    const size_t n_nu = basis_abf[Nu];

    // pre-compute N and N*
    // only need to calculate N on R-R1, with R in Green's function and R1 from Cs
    // TODO: may reuse the N code to compute N*, by parsing G(t) and G(-t) in same map as done by
    // Shi Rong
    // TODO: decouple N and N*, reduce memory usage
    std::cout << "Mu: " << Mu << ", Nu: " << Nu << std::endl;
    for (auto iR : iRs)
    {
        /* cout << "iR: " << iR << endl; */
        for (auto const &iK_R1_Cs : LRI_Cs.at(Mu))
        {
            auto iK = iK_R1_Cs.first;
            /* cout << "iK: " << iK << endl; */
            /* cout << "iR: " << iR << ", iK: " << iK << endl; */
            const size_t n_k = basis_wfc[iK];
            for ( auto const & R1_Cs: iK_R1_Cs.second )
            {
                auto const &R1 = R1_Cs.first;
                auto const &RmR1 = Vector3_Order<int>(Rlist[iR] - R1);
                /* cout << "iRmR1: " << iRmR1 << endl; */
                /* cout << "Testing N.count(iRmR1, iK): " << N.count({iRmR1, iK}) << endl; */
                /* cout << "Testing gf_occ_ab_t.count(iR): " << gf_occ_ab_t.count(iR) << endl; */
                // N part, do not recompute and should have the GF counterpart
                if (N.count({RmR1, iK}) == 0 && gf_occ_ab_t.count(iR))
                {
                    N[{RmR1, iK}].create(n_nu, n_j * n_k);
                    matrix &N_iRiK = N[{RmR1, iK}];
                    for (auto const &iL_R2_Cs : LRI_Cs.at(Nu))
                    {
                        auto const & iL = iL_R2_Cs.first;
                        const size_t n_l = basis_wfc[iL];
                        for (auto const & R2_Cs: iL_R2_Cs.second)
                        {
                            auto const &R2 = R2_Cs.first;
                            auto mRpR1mR2 = Vector3_Order<int>(-RmR1 - R2) % R_period;
                            int i_mRpR1mR2 = get_R_index(Rlist, mRpR1mR2);
                            if (gf_unocc_ab_t.count(i_mRpR1mR2))
                            {
                                if (gf_unocc_ab_t.at(i_mRpR1mR2).count(iL) == 0 ||
                                    gf_unocc_ab_t.at(i_mRpR1mR2).at(iL).count(iK) == 0)
                                    continue;
                                const matrix &gf_unocc = gf_unocc_ab_t.at(i_mRpR1mR2).at(iL).at(iK);
                                auto const &Cs_nu_jlR2 = R2_Cs.second;
                                assert(as_size(Cs_nu_jlR2->nr) == n_j * n_l && as_size(Cs_nu_jlR2->nc) == n_nu);
                                matrix tran_Cs_nu_jlR2 = transpose(*Cs_nu_jlR2);
                                assert(as_size(gf_unocc.nr) == n_l && as_size(gf_unocc.nc) == n_k);
                                for (size_t i_nu = 0; i_nu != n_nu; i_nu++)
                                    LapackConnector::gemm('N', 'N', n_j, n_k, n_l, 1.0,
                                                          tran_Cs_nu_jlR2.c + i_nu * n_j * n_l, n_l,
                                                          gf_unocc.c, gf_unocc.nc, 1.0,
                                                          N_iRiK.c + i_nu * n_j * n_k, n_k);
                            }
                        }
                    }
                }
                // N* part
                if (!Ncnt.count({RmR1, iK}) && gf_unocc_ab_t.count(iR))
                {
                    Ncnt[{RmR1, iK}].create(n_nu, n_j * n_k);
                    matrix &Ncnt_iRiK = Ncnt.at({RmR1, iK});
                    for (auto const &iL_R2_Cs : LRI_Cs.at(Nu))
                    {
                        auto const & iL = iL_R2_Cs.first;
                        const size_t n_l = basis_wfc[iL];
                        for (auto const & R2_Cs: iL_R2_Cs.second)
                        {
                            auto const &R2 = R2_Cs.first;
                            auto mRpR1mR2 = Vector3_Order<int>(-RmR1 - R2) % R_period;
                            int i_mRpR1mR2 = get_R_index(Rlist, mRpR1mR2);
                            if (gf_occ_ab_t.count(i_mRpR1mR2))
                            {
                                if (gf_occ_ab_t.at(i_mRpR1mR2).count(iL) == 0 ||
                                    gf_occ_ab_t.at(i_mRpR1mR2).at(iL).count(iK) == 0)
                                    continue;
                                const matrix &gf_occ = gf_occ_ab_t.at(i_mRpR1mR2).at(iL).at(iK);
                                auto const &Cs_nu_jlR2 = R2_Cs.second;
                                assert(as_size(Cs_nu_jlR2->nr) == n_j * n_l && as_size(Cs_nu_jlR2->nc) == n_nu);
                                matrix tran_Cs_nu_jlR2 = transpose(*Cs_nu_jlR2);
                                assert(as_size(gf_occ.nr) == n_l && as_size(gf_occ.nc) == n_k);
                                for (size_t i_nu = 0; i_nu != n_nu; i_nu++)
                                    LapackConnector::gemm('N', 'N', n_j, n_k, n_l, 1.0,
                                                          tran_Cs_nu_jlR2.c + i_nu * n_j * n_l, n_l,
                                                          gf_occ.c, n_k, 1.0,
                                                          Ncnt_iRiK.c + i_nu * n_j * n_k, n_k);
                            }
                        }
                    }
                }
            }
        }
    }
    std::cout << "Size N: " << N.size() << std::endl;
    /* cout << "Precalcualted N, size (iR1 x iK): " << N.size() << endl; */

    for (auto iR : iRs)
    {
        chi0_tau[iR].create(n_mu, n_nu);  // TODO: selectively create by G

        for (auto const &iK_R1_Cs : LRI_Cs.at(Mu))
        {
            auto const iK = iK_R1_Cs.first;
            const size_t n_k = basis_wfc[iK];
            for (auto const &R1_Cs: iK_R1_Cs.second)
            {
                const auto &Cs = R1_Cs.second;
                // a temporary matrix to store the sum of M(t) and M*(-t)
                matrix MpMc(n_nu, n_i * n_k);
                auto RmR1 = Vector3_Order<int>(Rlist[iR] - R1_Cs.first);
                // M(t)=G(t)N(t)
                if (gf_occ_ab_t.count(iR) && N.count({RmR1, iK}))
                {
                    if (gf_occ_ab_t.at(iR).count(iI) != 0 &&
                        gf_occ_ab_t.at(iR).at(iI).count(iJ) != 0)
                    {
                        /* cout << "Computing GN" << endl; */
                        const matrix &gf = gf_occ_ab_t.at(iR).at(iI).at(iJ);
                        const matrix &_N = N.at({RmR1, iK});
                        assert(as_size(_N.nr) == n_nu && as_size(_N.nc) == n_j * n_k);
                        for (size_t i_nu = 0; i_nu != n_nu; i_nu++)
                            LapackConnector::gemm('N', 'N', n_i, n_k, n_j, 1.0,
                                                  gf.c, n_j,
                                                  _N.c+i_nu*n_j*n_k, n_k,
                                                  1.0, MpMc.c+i_nu*n_i*n_k, n_k);
                    }
                }
                // M*(-t)=G*(-t)N*(-t)
                if (gf_unocc_ab_t.count(iR) && N.count({RmR1, iK}))
                {
                    if (gf_unocc_ab_t.at(iR).count(iI) != 0 &&
                        gf_unocc_ab_t.at(iR).at(iI).count(iJ) != 0)
                    {
                        /* cout << "Computing G*N*" << endl; */
                        const matrix &gf = gf_unocc_ab_t.at(iR).at(iI).at(iJ);
                        const matrix &_Ncnt = Ncnt.at({RmR1, iK});
                        assert(as_size(_Ncnt.nr) == n_nu && as_size(_Ncnt.nc) == n_j * n_k);
                        for ( size_t i_nu = 0; i_nu != n_nu; i_nu++ )
                            LapackConnector::gemm('N', 'N', n_i, n_k, n_j, 1.0,
                                                  gf.c, n_j,
                                                  _Ncnt.c+i_nu*n_j*n_k, n_k,
                                                  1.0, MpMc.c+i_nu*n_i*n_k, n_k);
                    }
                }
                LapackConnector::gemm('T', 'T', n_mu, n_nu, n_i * n_k, 1.0, Cs->c, n_mu, MpMc.c,
                                      n_i * n_k, 1.0, chi0_tau[iR].c, n_nu);
            }
        }
    }

    // clean up N to free memory, as they have finished their job
    N.clear();
    Ncnt.clear();

    for (auto iR : iRs)
    {
        matrix X(n_nu, n_j * n_i), Ynt(n_nu, n_i * n_j);
        matrix Xcnt(n_nu, n_j * n_i), Yc(n_nu, n_i * n_j);
        // X
        for (auto const &iL_R2_Cs : LRI_Cs.at(Nu))
        {
            auto const iL = iL_R2_Cs.first;
            auto const n_l = basis_wfc[iL];
            for (auto & R2_Cs: iL_R2_Cs.second)
            {
                auto const R2 = R2_Cs.first;
                auto const &Cs = R2_Cs.second;
                auto mR2mR = Vector3_Order<int>(-Rlist[iR] - R2) % R_period;
                auto i_mR2mR = get_R_index(Rlist, mR2mR);
                if (gf_unocc_ab_t.count(i_mR2mR) && gf_unocc_ab_t.at(i_mR2mR).count(iL) &&
                    gf_unocc_ab_t.at(i_mR2mR).at(iL).count(iI))
                {
                    const auto tran_Cs_nu_jl = transpose(*Cs);
                    auto const &gfu = gf_unocc_ab_t.at(i_mR2mR).at(iL).at(iI);
                    for (size_t i_nu = 0; i_nu < n_nu; i_nu++)
                        LapackConnector::gemm('N', 'N', n_j, n_i, n_l, 1.0,
                                              tran_Cs_nu_jl.c + i_nu * n_j * n_l, n_l, gfu.c, n_i,
                                              1.0, X.c + i_nu * n_j * n_i, n_i);
                }
                if (gf_occ_ab_t.count(i_mR2mR) && gf_occ_ab_t.at(i_mR2mR).count(iL) &&
                    gf_occ_ab_t.at(i_mR2mR).at(iL).count(iI))
                {
                    const auto tran_Cs_nu_jl = transpose(*Cs);
                    // gf shall take conjugate here
                    auto const &gf = gf_occ_ab_t.at(i_mR2mR).at(iL).at(iI);
                    for (size_t i_nu = 0; i_nu < n_nu; i_nu++)
                        LapackConnector::gemm('N', 'N', n_j, n_i, n_l, 1.0,
                                              tran_Cs_nu_jl.c + i_nu * n_j * n_l, n_l, gf.c, n_i,
                                              1.0, Xcnt.c + i_nu * n_j * n_i, n_i);
                }
            }
        }
        // Y
        for (auto const &iK_R1_Cs : LRI_Cs.at(Mu))
        {
            auto const iK = iK_R1_Cs.first;
            auto const n_k = basis_wfc[iK];
            for (auto & R1_Cs: iK_R1_Cs.second)
            {
                auto const R1 = R1_Cs.first;
                auto const Cs = R1_Cs.second;
                auto RmR1 = Vector3_Order<int>(Rlist[iR] - R1) % R_period;
                auto i_RmR1 = get_R_index(Rlist, RmR1);
                if (gf_occ_ab_t.count(i_RmR1) && gf_occ_ab_t.at(i_RmR1).count(iK) &&
                    gf_occ_ab_t.at(i_RmR1).at(iK).count(iJ))
                {
                    const matrix tran_Cs_mu_ik = transpose(*Cs);
                    auto const &gf = gf_occ_ab_t.at(i_RmR1).at(iK).at(iJ);
                    for (std::size_t i_mu = 0; i_mu != n_mu; i_mu++)
                        // transpose so that result stored in ji order
                        LapackConnector::gemm('T', 'T', n_j, n_i, n_k, 1.0, gf.c, n_j,
                                              tran_Cs_mu_ik.c + i_mu * n_i * n_k, n_k, 1.0,
                                              Ynt.c + i_mu * n_j * n_i, n_i);
                }
                if (gf_unocc_ab_t.count(i_RmR1) && gf_unocc_ab_t.at(i_RmR1).count(iK) &&
                    gf_unocc_ab_t.at(i_RmR1).at(iK).count(iJ))
                {
                    const matrix tran_Cs_mu_ik = transpose(*Cs);
                    auto const &gfu = gf_unocc_ab_t.at(i_RmR1).at(iK).at(iJ);
                    for ( size_t i_mu = 0; i_mu < n_mu; i_mu++ )
                        // transpose so that result stored in ji order
                        LapackConnector::gemm('T', 'T', n_j, n_i, n_k, 1.0, gfu.c, n_j,
                                              tran_Cs_mu_ik.c + i_mu * n_i * n_k, n_k, 1.0,
                                              Yc.c + i_mu * n_j * n_i, n_i);
                }
            }
        }
        LapackConnector::gemm('N', 'T', n_mu, n_nu, n_i * n_j, 1.0, Ynt.c, n_i * n_j, X.c,
                              n_i * n_j, 1.0, chi0_tau[iR].c, n_nu);
        LapackConnector::gemm('N', 'T', n_mu, n_nu, n_i * n_j, 1.0, Yc.c, n_i * n_j, Xcnt.c,
                              n_i * n_j, 1.0, chi0_tau[iR].c, n_nu);
    }
    /* if (librpa_int::mpi_comm_global_h.myid==0 && Mu == 0 && Nu == 0) */
    if (comm_h.myid==0 && Mu == 0 && Nu == 1)
    {
        /* for (auto iR_chi0_tau: chi0_tau) */
        /* { */
        /* if (iR_chi0_tau.first!=4) continue; */
        /* cout << Rlist[iR_chi0_tau.first] << " Mu=" << Mu << " Nu=" << Nu; */
        /* print_matrix("chi tauR at first tau and R", iR_chi0_tau.second); */
        /* } */
    }
    /* cout << "Done real-space chi0" << endl; */

    return chi0_tau;
}

void Chi0::promote_real_gamma_chi0(double freq)
{
    auto entry = real_gamma_chi0_.extract(freq);
    if (entry.empty()) return;
    auto &blocks = chi0_q[freq][active_qpoints().front()];
    for (const auto &[I, rights] : entry.mapped())
        for (const auto &[J, real] : rights)
        {
            auto &block = blocks[I][J];
            block.create(real.nr(), real.nc(), false);
            std::copy_n(real.ptr(), real.size(), block.c);
        }
}

void Chi0::free_chi0_q(const double freq, const Vector3_Order<double> q)
{
    if (real_gamma_chi0_.erase(freq)) return;
    auto &chi0_for_free = chi0_q.at(freq).at(q);
    chi0_for_free.clear();
    ap_n_map<ComplexMatrix>().swap(chi0_for_free);
}

void Chi0::set_chi0_q_from_full_matrix(const double freq, const Vector3_Order<double> &q,
                                       const std::vector<atpair_t> &atpairs,
                                       const std::vector<int> &atom_naux,
                                       const ComplexMatrix &full,
                                       const bool additive)
{
    if (atom_naux.size() != static_cast<std::size_t>(atbasis_abf.n_atoms))
        throw LIBRPA_RUNTIME_ERROR(
            "set_chi0_q_from_full_matrix: external atom count does not match the dataset");
    std::vector<int> offsets(atom_naux.size() + 1, 0);
    for (std::size_t iatom = 0; iatom != atom_naux.size(); ++iatom)
    {
        if (atom_naux[iatom] <= 0)
            throw LIBRPA_RUNTIME_ERROR(
                "set_chi0_q_from_full_matrix: non-positive atom_naux entry");
        if (static_cast<std::size_t>(atom_naux[iatom])
            != atbasis_abf.get_atom_nb(static_cast<int>(iatom)))
            throw LIBRPA_RUNTIME_ERROR(
                "set_chi0_q_from_full_matrix: per-atom auxiliary size of the external response "
                "does not match the dataset auxiliary basis");
        offsets[iatom + 1] = offsets[iatom] + atom_naux[iatom];
    }
    if (full.nr != offsets.back() || full.nc != offsets.back())
        throw LIBRPA_RUNTIME_ERROR(
            "set_chi0_q_from_full_matrix: external matrix size does not match atom_naux");
    for (const auto &atpair : atpairs)
    {
        const atom_t I = atpair.first;
        const atom_t J = atpair.second;
        if (I > J)
            throw LIBRPA_RUNTIME_ERROR(
                "set_chi0_q_from_full_matrix: expects upper-triangular atom pairs only");
        auto &chi = chi0_q[freq][q][I][J];
        if (additive)
        {
            if (chi.size == 0)
            {
                chi.create(atom_naux[I], atom_naux[J]);
            }
            else if (chi.nr != atom_naux[I] || chi.nc != atom_naux[J])
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "set_chi0_q_from_full_matrix: existing chi0 block size mismatch in additive mode");
            }
            for (int imu = 0; imu != atom_naux[I]; ++imu)
                for (int inu = 0; inu != atom_naux[J]; ++inu)
                    chi(imu, inu) += full(offsets[I] + imu, offsets[J] + inu);
        }
        else
        {
            chi.create(atom_naux[I], atom_naux[J]);
            for (int imu = 0; imu != atom_naux[I]; ++imu)
                for (int inu = 0; inu != atom_naux[J]; ++inu)
                    chi(imu, inu) = full(offsets[I] + imu, offsets[J] + inu);
        }
    }
}

static bool nearly_same_qpoint(const Vector3_Order<double> &lhs,
                               const Vector3_Order<double> &rhs,
                               const double tol = 1e-5)
{
    const auto same_component = [tol](const double lhs_component,
                                      const double rhs_component) {
        return std::abs((lhs_component - rhs_component) -
                        std::round(lhs_component - rhs_component)) < tol;
    };
    return same_component(lhs.x, rhs.x) && same_component(lhs.y, rhs.y) &&
           same_component(lhs.z, rhs.z);
}

template <typename QMap>
static typename QMap::iterator find_matching_qpoint(QMap &q_map,
                                                    const Vector3_Order<double> &q_target)
{
    const auto exact_iter = q_map.find(q_target);
    if (exact_iter != q_map.end())
    {
        return exact_iter;
    }

    return std::find_if(q_map.begin(), q_map.end(), [&q_target](const auto &entry) {
        return nearly_same_qpoint(entry.first, q_target);
    });
}

template <typename QMap>
static typename QMap::const_iterator find_matching_qpoint(
    const QMap &q_map,
    const Vector3_Order<double> &q_target)
{
    const auto exact_iter = q_map.find(q_target);
    if (exact_iter != q_map.end())
    {
        return exact_iter;
    }

    return std::find_if(q_map.begin(), q_map.end(), [&q_target](const auto &entry) {
        return nearly_same_qpoint(entry.first, q_target);
    });
}

void Chi0::unfold_abfs_Wc(
    map<Vector3_Order<double>, ComplexMatrix> &sinvS,
    map<double,
        atom_mapping<std::map<Vector3_Order<double>, matrix_m<complex<double>>>>::pair_t_old> &Wc,
    const vector<Vector3_Order<double>> &qlist,
    const AtomicBasis &abf_unfold,
    const BlacsCtxtHandler &blacs_ctxt_h)
{
    for (auto &[freq, Wc_q] : Wc)
    {
        (void)freq;
        unfold_abfs_Wc_q(sinvS, Wc_q, qlist, abf_unfold, blacs_ctxt_h);
    }
}

void Chi0::unfold_abfs_Wc_q(
    map<Vector3_Order<double>, ComplexMatrix> &sinvS,
    atom_mapping<std::map<Vector3_Order<double>, matrix_m<complex<double>>>>::pair_t_old &Wc_q,
    const vector<Vector3_Order<double>> &qlist,
    const AtomicBasis &abf_unfold,
    const BlacsCtxtHandler &blacs_ctxt_h)
{
    using global::profiler;
    using global::ofs_myid;

#if defined(LIBRPA_USE_LIBRI) && defined(LIBRPA_USE_LIBGDLA)
    if (global::dev_opts.use_wc_q_batch || global::dev_opts.use_gpu_q_batch)
    {
        const std::size_t limit = libri_collect_max_bytes > 0 ? libri_collect_max_bytes : 0;
        if (chi0_q_batch::unfold(Wc_q, qlist, sinvS, abf_unfold, atbasis_abf, blacs_ctxt_h,
                                 limit, global::dev_opts.use_gpu_q_batch))
            return;
        ofs_myid << "Wc q batch unavailable, using ScaLAPACK\n";
    }
#endif

    const bool debug = false;
    const int all_mu = abf_unfold.nb_total;
    const int all_mu_s = this->atbasis_abf.nb_total;
    const int natom = abf_unfold.n_atoms;
    const auto comm_h = blacs_ctxt_h.comm_h();

    assert(natom == as_int(atbasis_abf.n_atoms));

    const complex<double> CONE{1.0, 0.0};
    ArrayDesc desc_nabf_nabf_ll(blacs_ctxt_h);
    ArrayDesc desc_nabf_nabf_ss(blacs_ctxt_h);
    ArrayDesc desc_nabf_nabf_sl(blacs_ctxt_h);
    desc_nabf_nabf_ll.init_square_blk_capped(all_mu, all_mu, SHRINK_SCALAPACK_BLOCK_CAP, 0, 0);
    desc_nabf_nabf_ss.init_square_blk_capped(all_mu_s, all_mu_s, SHRINK_SCALAPACK_BLOCK_CAP, 0, 0);
    desc_nabf_nabf_sl.init_square_blk_capped(all_mu_s, all_mu, SHRINK_SCALAPACK_BLOCK_CAP, 0, 0);
    const auto set_IJ_nabf_nabf = get_necessary_IJ_from_block_2D_sy(
        'U', this->atbasis_abf, desc_nabf_nabf_ss);
    const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nabf_nabf);
    auto Wc_block = init_local_mat<complex<double>>(desc_nabf_nabf_ss, MAJOR::COL);
    auto Wcll_block = init_local_mat<complex<double>>(desc_nabf_nabf_ll, MAJOR::COL);
    auto u_block = init_local_mat<complex<double>>(desc_nabf_nabf_sl, MAJOR::COL);
    auto Wc_u = init_local_mat<complex<double>>(desc_nabf_nabf_sl, MAJOR::COL);

    int I, iI;
    map<int, vector<int>> map_lor_v;
    map<int, vector<int>> map_loc_v;
    for (int i_lo = 0; i_lo != desc_nabf_nabf_ll.m_loc(); i_lo++)
    {
        int i_glo = desc_nabf_nabf_ll.indx_l2g_r(i_lo);
        abf_unfold.get_local_index(i_glo, I, iI);
        map_lor_v[I].push_back(iI);
    }
    for (int i_lo = 0; i_lo != desc_nabf_nabf_ll.n_loc(); i_lo++)
    {
        int i_glo = desc_nabf_nabf_ll.indx_l2g_c(i_lo);
        abf_unfold.get_local_index(i_glo, I, iI);
        map_loc_v[I].push_back(iI);
    }

    std::pair<std::set<int>, std::set<int>> Iset_Jset_c;
    const auto atpair_local = dispatch_upper_triangular_tasks(
        natom, blacs_ctxt_h.myid, blacs_ctxt_h.nprows, blacs_ctxt_h.npcols,
        blacs_ctxt_h.myprow, blacs_ctxt_h.mypcol);
    for (const auto &ap : atpair_local)
    {
        Iset_Jset_c.first.insert(ap.first);
        Iset_Jset_c.second.insert(ap.second);
    }

    for (std::size_t iq = 0; iq < qlist.size(); iq++)
    {
        const auto &q = qlist[iq];
        std::array<double, 3> qa = {q.x, q.y, q.z};
        const auto sinv_iter = find_matching_qpoint(sinvS, q);
        if (sinv_iter == sinvS.end())
        {
            throw LIBRPA_RUNTIME_ERROR("Cannot unfold Wc: missing shrink sinvS for q point");
        }
        const auto &U = sinv_iter->second;

        profiler.start("unfold_prepare_Wc_2d", "Prepare Wc 2D block for unfold");
        Wc_block.zero_out();
        Wcll_block.zero_out();
        u_block.zero_out();
        Wc_u.zero_out();
        {
            std::map<int, std::map<std::pair<int, std::array<double, 3>>,
                                   RI::Tensor<complex<double>>>>
                wc_libri;
            atom_mapping<ComplexMatrix>::pair_t_old Wc_IJ;
            for (const auto &IJqc : Wc_q)
            {
                const auto &atom_i = IJqc.first;
                for (const auto &Jqc : IJqc.second)
                {
                    const auto &atom_j = Jqc.first;
                    if (!Wc_IJ[atom_i].count(atom_j))
                    {
                        Wc_IJ[atom_i][atom_j].create(atbasis_abf[atom_i], atbasis_abf[atom_j]);
                    }
                    for (const auto &qc : Jqc.second)
                    {
                        if (nearly_same_qpoint(qc.first, q))
                        {
                            const auto &c = qc.second;
                            for (int ir = 0; ir < c.nr(); ir++)
                            {
                                for (int ic = 0; ic < c.nc(); ic++)
                                {
                                    Wc_IJ[atom_i][atom_j](ir, ic) = c(ir, ic);
                                }
                            }
                        }
                    }
                }
            }

            for (const auto &M_Nchi : Wc_IJ)
            {
                const auto &atom_i = M_Nchi.first;
                const auto n_mu = atbasis_abf.get_atom_nb(atom_i);
                for (const auto &N_chi : M_Nchi.second)
                {
                    const auto &atom_j = N_chi.first;
                    const auto n_nu = atbasis_abf.get_atom_nb(atom_j);
                    const auto &chi = N_chi.second;
                    std::valarray<complex<double>> chi_va(chi.c, chi.size);
                    auto pchi = std::make_shared<std::valarray<complex<double>>>();
                    *pchi = chi_va;
                    wc_libri[atom_i][{atom_j, qa}] = RI::Tensor<complex<double>>({n_mu, n_nu}, pchi);
                }
            }
            comm_h.barrier();
            profiler.start("unfold_prepare_Wc_2d_comm_map2");
            const auto IJq_wc = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
                comm_h.comm, wc_libri, s0_s1.first, s0_s1.second);
            profiler.stop("unfold_prepare_Wc_2d_comm_map2");
            profiler.start("unfold_prepare_Wc_2d_collect_block");
            collect_block_from_ALL_IJ_Tensor(Wc_block, desc_nabf_nabf_ss,
                                             atbasis_abf, qa, true, CONE, IJq_wc,
                                             MAJOR::ROW);
            profiler.stop("unfold_prepare_Wc_2d_collect_block");
        }
        profiler.stop("unfold_prepare_Wc_2d");

        for (int ir = 0; ir < U.nr; ir++)
        {
            const int ilo = desc_nabf_nabf_sl.indx_g2l_r(ir);
            if (ilo < 0) continue;
            for (int ic = 0; ic < U.nc; ic++)
            {
                const int jlo = desc_nabf_nabf_sl.indx_g2l_c(ic);
                if (jlo < 0) continue;
                u_block(ilo, jlo) = U(ir, ic);
            }
        }

        ScalapackConnector::pgemm_f('N', 'N', all_mu_s, all_mu, all_mu_s, 1.0,
                                    Wc_block.ptr(), 1, 1, desc_nabf_nabf_ss.desc,
                                    u_block.ptr(), 1, 1, desc_nabf_nabf_sl.desc,
                                    0.0, Wc_u.ptr(), 1, 1, desc_nabf_nabf_sl.desc);
        ScalapackConnector::pgemm_f('C', 'N', all_mu, all_mu, all_mu_s, 1.0,
                                    u_block.ptr(), 1, 1, desc_nabf_nabf_sl.desc,
                                    Wc_u.ptr(), 1, 1, desc_nabf_nabf_sl.desc,
                                    0.0, Wcll_block.ptr(), 1, 1, desc_nabf_nabf_ll.desc);

        map<int, map<int, matrix_m<complex<double>>>> chi0s_MNmap;
        map_block_to_IJ_storage_new(chi0s_MNmap, abf_unfold, map_lor_v, map_loc_v,
                                    Wcll_block, desc_nabf_nabf_ll, MAJOR::ROW);

        std::map<int,
                 std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<complex<double>>>>
            unfold_Wc_libri;
        for (const auto &M_Nc : chi0s_MNmap)
        {
            const auto &atom_i = M_Nc.first;
            const auto n_mu = abf_unfold[atom_i];
            for (const auto &N_c : M_Nc.second)
            {
                const auto &atom_j = N_c.first;
                const auto n_nu = abf_unfold[atom_j];
                const auto &c = N_c.second;
                unfold_Wc_libri[atom_i][{atom_j, qa}] =
                    RI::Tensor<complex<double>>({n_mu, n_nu}, c.sptr());
            }
        }
        const auto IJq_chi = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
            comm_h.comm, unfold_Wc_libri, Iset_Jset_c.first, Iset_Jset_c.second);
        if (debug)
        {
            for (auto &IJqc : IJq_chi)
            {
                auto &atom_i = IJqc.first;
                for (auto &Jqc : IJqc.second)
                {
                    auto &atom_j = Jqc.first.first;
                    ofs_myid << "Wcll I " << atom_i << " J " << atom_j << std::endl;
                }
            }
        }

        for (auto &IJqc : Wc_q)
        {
            const auto atom_i = IJqc.first;
            for (auto &Jqc : IJqc.second)
            {
                const auto atom_j = Jqc.first;
                for (auto &qc : Jqc.second)
                {
                    if (!nearly_same_qpoint(qc.first, q)) continue;
                    const auto I_iter = IJq_chi.find(atom_i);
                    if (I_iter == IJq_chi.end())
                    {
                        throw LIBRPA_RUNTIME_ERROR("Cannot unfold Wc: missing output atom block");
                    }
                    const auto block_iter = I_iter->second.find({atom_j, qa});
                    if (block_iter == I_iter->second.end())
                    {
                        throw LIBRPA_RUNTIME_ERROR("Cannot unfold Wc: missing output atom-pair block");
                    }

                    Matz matz_Wc(abf_unfold[atom_i], abf_unfold[atom_j]);
                    const int nr = as_int(abf_unfold[atom_i]);
                    const int nc = as_int(abf_unfold[atom_j]);
                    for (int ir = 0; ir < nr; ir++)
                    {
                        for (int ic = 0; ic < nc; ic++)
                        {
                            matz_Wc(ir, ic) = block_iter->second(ir, ic);
                        }
                    }
                    qc.second = matz_Wc.copy();
                }
            }
        }
    }
}

// template void Chi0::build_chi0_q_space_time_LibRI_routing<double>(
//     const Cs_LRI &, const Vector3_Order<int> &, const vector<atpair_t> &,
//     const vector<Vector3_Order<double>> &, std::map<Vector3_Order<double>, ComplexMatrix> &);
// template void Chi0::build_chi0_q_space_time_LibRI_routing<std::complex<double>>(
//     const Cs_LRI &, const Vector3_Order<int> &, const vector<atpair_t> &,
//     const vector<Vector3_Order<double>> &, std::map<Vector3_Order<double>, ComplexMatrix> &);
//
// template void chi_libri_ft_ct<double>(
//     const int &, const int &, const int &, const TFGrids &,
//     const AtomicBasis &atbasis_abf, const Matrix3 &latvec,
//     const std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> &,
//     const vector<Vector3_Order<double>> &, const vector<atpair_t> &,
//     map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &);
//
// template void chi_libri_ft_ct<std::complex<double>>(
//     const int &, const int &, const int &, const TFGrids &,
//     const AtomicBasis &atbasis_abf, const Matrix3 &latvec,
//     const std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<std::complex<double>>>> &,
//     const vector<Vector3_Order<double>> &, const vector<atpair_t> &,
//     map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &);
//
// template void chi_libri_ft_Rq<double>(
//     const int &, const int &, const int &, const TFGrids &,
//     const AtomicBasis &atbasis_abf, const Matrix3 &latvec,
//     const std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> &,
//     const vector<Vector3_Order<double>> &, const vector<atpair_t> &,
//     map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &);
//
// template void chi_libri_ft_Rq<std::complex<double>>(
//     const int &, const int &, const int &, const TFGrids &,
//     const AtomicBasis &atbasis_abf, const Matrix3 &latvec,
//     const std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<std::complex<double>>>> &,
//     const vector<Vector3_Order<double>> &, const vector<atpair_t> &,
//     map<double, map<Vector3_Order<double>, atom_mapping<ComplexMatrix>::pair_t_old>> &);

}

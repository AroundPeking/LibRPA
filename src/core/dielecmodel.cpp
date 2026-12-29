#include "../math/spatial_fft.h"
#include "dielecmodel.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <utility>
#include <valarray>

#include "../math/fitting.h"
#include "../math/interpolate.h"
#include "../math/lebedev_laikov.h"
#include "../math/matrix_m.h"
#include "../math/lapack_connector.h"
#include "../math/utils_matrix_mpi.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../math/vec.h"
#include "../mpi/base_blacs.h"
#include "../utils/constants.h"
#include "../utils/error.h"
#include "../utils/libri_utils.h"
#include "../utils/profiler.h"
#include "../utils/utils_mem.h"
#ifdef LIBRPA_USE_DDLA
#include <ddla/ddla_vector.h>
#endif
#include "atomic_basis.h"
#include "meanfield_mpi.h"
#include "pbc.h"
#include "ri.h"
#ifdef LIBRPA_USE_LIBRI
#include <RI/comm/mix/Communicate_Tensors_Map_Judge.h>
#include <RI/global/Tensor.h>
#else
#include "../utils/libri_stub.h"
#endif

namespace librpa_int
{

namespace
{
bool wing_gpu_enabled_by_env()
{
    const char *val = std::getenv("LIBRPA_WING_GPU");
    if (!val || val[0] == '\0') return true;
    if (std::strcmp(val, "0") == 0 || std::strcmp(val, "false") == 0 ||
        std::strcmp(val, "FALSE") == 0 || std::strcmp(val, "off") == 0 ||
        std::strcmp(val, "OFF") == 0 || std::strcmp(val, "no") == 0 ||
        std::strcmp(val, "NO") == 0)
        return false;
    return true;
}

bool wing_fast_path_enabled_by_env(const MpiCommHandler &comm_h)
{
    int enabled = 1;
    if (comm_h.is_root())
    {
        const char *val = std::getenv("LIBRPA_HEADWING_FAST_FULL_BZ");
        if (val && std::strcmp(val, "0") == 0) enabled = 0;
    }
    MPI_Bcast(&enabled, 1, MPI_INT, 0, comm_h.comm);
    return enabled != 0;
}

void allreduce_sum_complex_chunked(std::vector<std::complex<double>> &buf, MPI_Comm comm)
{
    constexpr std::size_t kChunkMax =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    for (std::size_t off = 0; off < buf.size(); off += kChunkMax)
    {
        const int chunk = static_cast<int>(std::min(kChunkMax, buf.size() - off));
        MPI_Allreduce(MPI_IN_PLACE, buf.data() + off, chunk, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm);
    }
}

// Batched GPU contraction for the undistributed head/wing fast paths:
//   T_wa = X_wa * W        (n_states x n_basis)
//   M_wa += W^H * T_wa     (n_basis  x n_basis)
// Uses LibDDLA's batched GEMM on the existing GPU handle; W is uploaded once
// per (k, spin, spinor) and wa slices are chunked to stay within ~512 MiB VRAM.
class WingDeviceContraction
{
    using Z = std::complex<double>;
#if defined(LIBRPA_USE_DDLA) && (defined(LIBRPA_USE_HIP) || defined(LIBRPA_USE_CUDA))
    ddla::DdlaHandle_t handle_;
    int n_states_;
    int n_basis_;
    int capacity_;
    std::size_t n_ss_;
    std::size_t n_sb_;
    std::size_t n_bb_;
    ddla::vector<Z> storage_;
    ddla::vector<Z *> pointers_;
    Z *d_W_;
    Z *d_X_;
    Z *d_T_;
    Z *d_M_;

    WingDeviceContraction(ddla::DdlaHandle_t h, int n_states, int n_basis, int capacity)
        : handle_(h),
          n_states_(n_states),
          n_basis_(n_basis),
          capacity_(capacity),
          n_ss_(static_cast<std::size_t>(n_states) * static_cast<std::size_t>(n_states)),
          n_sb_(static_cast<std::size_t>(n_states) * static_cast<std::size_t>(n_basis)),
          n_bb_(static_cast<std::size_t>(n_basis) * static_cast<std::size_t>(n_basis)),
          storage_(h),
          pointers_(h)
    {
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(handle_));
        const std::size_t total =
            n_sb_ + static_cast<std::size_t>(capacity_) * (n_ss_ + n_sb_ + n_bb_);
        storage_.resize(total);
        d_W_ = storage_.data();
        d_X_ = d_W_ + n_sb_;
        d_T_ = d_X_ + static_cast<std::size_t>(capacity_) * n_ss_;
        d_M_ = d_T_ + static_cast<std::size_t>(capacity_) * n_sb_;

        std::vector<Z *> addresses(static_cast<std::size_t>(4) * static_cast<std::size_t>(capacity_));
        for (int k = 0; k < capacity_; ++k)
        {
            const auto kk = static_cast<std::size_t>(k);
            addresses[kk] = d_W_;
            addresses[kk + static_cast<std::size_t>(capacity_)] = d_X_ + kk * n_ss_;
            addresses[kk + static_cast<std::size_t>(2) * static_cast<std::size_t>(capacity_)] =
                d_T_ + kk * n_sb_;
            addresses[kk + static_cast<std::size_t>(3) * static_cast<std::size_t>(capacity_)] =
                d_M_ + kk * n_bb_;
        }
        pointers_.resize(addresses.size());
        ddla::DDLA_CHECK(
            ddla::ddlaMemcpy(handle_, pointers_.data(), addresses.data(),
                             addresses.size() * sizeof(Z *)));
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle_));
    }

public:
    static std::unique_ptr<WingDeviceContraction> create(const BlacsCtxtHandler &grid,
                                                         int n_states, int n_basis, int n_wa)
    {
        if (!wing_gpu_enabled_by_env()) return {};
        if (n_states <= 0 || n_basis <= 0 || n_wa <= 0) return {};
        auto h = grid.ddla_handle;
        if (!h || ddla::ddlaGetBackend(h) != ddla::DdlaBackend::GPU) return {};
        const std::size_t n_ss =
            static_cast<std::size_t>(n_states) * static_cast<std::size_t>(n_states);
        const std::size_t n_sb =
            static_cast<std::size_t>(n_states) * static_cast<std::size_t>(n_basis);
        const std::size_t n_bb =
            static_cast<std::size_t>(n_basis) * static_cast<std::size_t>(n_basis);
        constexpr std::size_t kMaxBatchBytes = 512ULL * 1024ULL * 1024ULL;
        const std::size_t per_wa_bytes = (n_ss + n_sb + n_bb) * sizeof(Z);
        const int cap = std::max(
            1, std::min(n_wa, static_cast<int>(kMaxBatchBytes / std::max<std::size_t>(per_wa_bytes, 1))));
        return std::unique_ptr<WingDeviceContraction>(
            new WingDeviceContraction(h, n_states, n_basis, cap));
    }

    void run(const Z *W_host, const Z *X_all_host, Z *M_plus_host, int n_wa_total, bool accumulate)
    {
        if (n_wa_total <= 0) return;
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(handle_));
        ddla::DDLA_CHECK(ddla::ddlaMemcpy(handle_, d_W_, W_host, n_sb_ * sizeof(Z)));
        auto **p_W = pointers_.data();
        auto **p_X = p_W + capacity_;
        auto **p_T = p_X + capacity_;
        auto **p_M = p_T + capacity_;
        const Z one{1.0, 0.0};
        const Z zero{0.0, 0.0};
        const Z beta = accumulate ? one : zero;
        for (int wa0 = 0; wa0 < n_wa_total; wa0 += capacity_)
        {
            const int count = std::min(capacity_, n_wa_total - wa0);
            const auto off_x = static_cast<std::size_t>(wa0) * n_ss_;
            const auto off_m = static_cast<std::size_t>(wa0) * n_bb_;
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(
                handle_, d_X_, X_all_host + off_x,
                static_cast<std::size_t>(count) * n_ss_ * sizeof(Z)));
            if (accumulate)
            {
                ddla::DDLA_CHECK(ddla::ddlaMemcpy(
                    handle_, d_M_, M_plus_host + off_m,
                    static_cast<std::size_t>(count) * n_bb_ * sizeof(Z)));
            }
            // Row-major T = X * W  <==>  Col-major T^T = W^T * X^T
            ddla::gemmBatched<Z>(handle_, 'N', 'N', n_basis_, n_states_, n_states_,
                                 one, p_W, n_basis_, p_X, n_states_, zero, p_T, n_basis_, count);
            // Row-major M = beta*M + W^H * T  <==>  Col-major M^T = beta*M^T + T^T * (W^T)^H
            ddla::gemmBatched<Z>(handle_, 'N', 'C', n_basis_, n_basis_, n_states_,
                                 one, p_T, n_basis_, p_W, n_basis_, beta, p_M, n_basis_, count);
            ddla::DDLA_CHECK(ddla::ddlaMemcpy(
                handle_, M_plus_host + off_m, d_M_,
                static_cast<std::size_t>(count) * n_bb_ * sizeof(Z)));
            ddla::DDLA_CHECK(ddla::ddlaSynchronize(handle_));
        }
    }
#else
public:
    static std::unique_ptr<WingDeviceContraction> create(const BlacsCtxtHandler &, int, int, int)
    {
        return {};
    }
    void run(const Z *, const Z *, Z *, int, bool) { throw std::logic_error("No GPU backend"); }
#endif
};
}  // namespace

using RI::Tensor;
using RI::Communicate_Tensors_Map_Judge::comm_map2;
using RI::Communicate_Tensors_Map_Judge::comm_map2_first;

static bool headwing_numerically_degenerate(double first, double second)
{
    // The optical-limit velocity formula is singular within a numerically split
    // degenerate subspace.  This absolute energy threshold is far below thermal
    // broadening and covers eigensolver/file-serialization splittings only.
    const double scale = std::max({1.0, std::abs(first), std::abs(second)});
    constexpr double numerical_splitting_ha = 1.0e-6;
    return std::abs(first - second) <=
           std::max(64.0 * std::numeric_limits<double>::epsilon() * scale,
                    numerical_splitting_ha * scale);
}

// The optical-limit intraband expression is a trace over each degenerate
// subspace. Once a numerical splitting is classified as degenerate, all of
// its states must share one Fermi-Dirac derivative; otherwise the result
// depends on the arbitrary eigenvectors returned inside that subspace.
class HeadwingDegenerateGroups
{
  public:
    HeadwingDegenerateGroups() = default;

    HeadwingDegenerateGroups(const matrix &eigenvalues, const int ik, const int n_states)
        : group_for_band_(as_size(n_states), -1), group_energy_()
    {
        if (ik < 0 || ik >= eigenvalues.nr || eigenvalues.nc != n_states)
            throw std::invalid_argument("head/wing degenerate groups have inconsistent eigenvalues");

        for (int seed = 0; seed != n_states; ++seed)
        {
            if (group_for_band_.at(as_size(seed)) >= 0) continue;
            const int group = static_cast<int>(group_energy_.size());
            std::vector<int> members{seed};
            group_for_band_.at(as_size(seed)) = group;
            for (std::size_t cursor = 0; cursor != members.size(); ++cursor)
            {
                const int member = members.at(cursor);
                for (int candidate = 0; candidate != n_states; ++candidate)
                {
                    if (group_for_band_.at(as_size(candidate)) >= 0 ||
                        !headwing_numerically_degenerate(eigenvalues(ik, member),
                                                          eigenvalues(ik, candidate)))
                        continue;
                    group_for_band_.at(as_size(candidate)) = group;
                    members.push_back(candidate);
                }
            }

            double mean_energy = 0.0;
            for (const int member : members) mean_energy += eigenvalues(ik, member);
            group_energy_.push_back(mean_energy / static_cast<double>(members.size()));
        }
    }

    bool same(const int first, const int second) const
    {
        return group_for_band_.at(as_size(first)) == group_for_band_.at(as_size(second));
    }

    double mean_energy(const int band) const
    {
        return group_energy_.at(as_size(group_for_band_.at(as_size(band))));
    }

  private:
    std::vector<int> group_for_band_;
    std::vector<double> group_energy_;
};

bool metallic_static_2d_body_audit_requested(const char *value)
{
    if (value == nullptr || value[0] == '\0') return false;
    if (std::string(value) == "enabled") return true;
    throw std::invalid_argument(
        "LIBRPA_METAL_2D_STATIC_BODY_AUDIT accepts only the explicit value 'enabled'");
}

std::size_t checked_static_body_audit_vertex_count(const int n_spin, const int n_kpoints,
                                                   const int n_auxiliary, const int n_states)
{
    if (n_spin <= 0 || n_kpoints <= 0 || n_auxiliary <= 0 || n_states <= 0)
        throw std::invalid_argument("static 2D body audit dimensions must be positive");
    const auto checked_multiply = [](const std::size_t lhs, const std::size_t rhs) {
        if (lhs > std::numeric_limits<std::size_t>::max() / rhs)
            throw std::overflow_error("static 2D body audit vertex count overflows size_t");
        return lhs * rhs;
    };
    const auto count = checked_multiply(
        checked_multiply(checked_multiply(static_cast<std::size_t>(n_spin),
                                          static_cast<std::size_t>(n_kpoints)),
                         static_cast<std::size_t>(n_auxiliary)),
        checked_multiply(static_cast<std::size_t>(n_states), static_cast<std::size_t>(n_states)));
    constexpr std::size_t maximum_vertices = 48ULL * 1024ULL * 1024ULL;
    if (count > maximum_vertices)
        throw std::runtime_error(
            "static 2D body audit exceeds its 48M-complex diagnostic vertex limit");
    return count;
}

std::size_t static_body_audit_vertex_index(const int ispin, const int ik, const int mu,
                                           const int iband, const int jband, const int n_kpoints,
                                           const int n_auxiliary, const int n_states)
{
    return (((static_cast<std::size_t>(ispin) * n_kpoints + ik) * n_auxiliary + mu) * n_states +
            iband) *
               n_states +
           jband;
}

std::string strict_2d_omega0_diagnostic_directory(const char *value)
{
    if (value == nullptr || value[0] == '\0') return {};
    std::string directory(value);
    if (directory.back() != '/') directory.push_back('/');
    return directory;
}

Strict2dOmega0OverrideDirectories strict_2d_omega0_override_directories(
    const char *coulomb_basis, const char *auxiliary_basis)
{
    Strict2dOmega0OverrideDirectories directories{
        strict_2d_omega0_diagnostic_directory(coulomb_basis),
        strict_2d_omega0_diagnostic_directory(auxiliary_basis)};
    if (!directories.coulomb_basis.empty() && !directories.auxiliary_basis.empty())
        throw std::invalid_argument(
            "strict 2D Omega0 Coulomb-basis and auxiliary-basis overrides are mutually exclusive");
    return directories;
}

std::vector<std::complex<double>> read_strict_2d_omega0_override_binary(
    const std::string &path, const int expected_dimension)
{
    if (expected_dimension <= 0)
        throw std::invalid_argument("strict 2D Omega0 override dimension must be positive");
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open strict 2D Omega0 override: " + path);
    char magic[8]{};
    std::int32_t rows = 0, cols = 0;
    input.read(magic, sizeof(magic));
    input.read(reinterpret_cast<char *>(&rows), sizeof(rows));
    input.read(reinterpret_cast<char *>(&cols), sizeof(cols));
    const char expected_magic[8] = {'L', 'R', '2', 'D', 'W', 'C', '0', '1'};
    if (!input || std::memcmp(magic, expected_magic, sizeof(magic)) != 0)
        throw std::runtime_error("invalid strict 2D Omega0 override header: " + path);
    if (rows != expected_dimension || cols != expected_dimension)
        throw std::runtime_error("strict 2D Omega0 override dimension mismatch: " + path);
    const std::size_t count = static_cast<std::size_t>(rows) * cols;
    std::vector<double> interleaved(2 * count);
    input.read(reinterpret_cast<char *>(interleaved.data()),
               static_cast<std::streamsize>(interleaved.size() * sizeof(double)));
    if (!input || input.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("invalid strict 2D Omega0 override payload: " + path);
    std::vector<std::complex<double>> matrix(count);
    for (std::size_t i = 0; i != count; ++i)
        matrix[i] = {interleaved[2 * i], interleaved[2 * i + 1]};
    return matrix;
}


enum class DielectricSolve { Cholesky, CholeskyWithLURetry, LU };

template <typename T>
static bool solve_dielectric_system_impl(T* epsilon, T* rhs,
    const ArrayDesc& desc, const ArrayDesc& rhs_desc, DielectricSolve method, T* backup)
{
    const int n = desc.m(), nrhs = rhs_desc.n();
    const std::size_t count = desc.m_loc() == 0 ? 0 : std::size_t(desc.lld()) * desc.n_loc();
    const auto collective_info = [&](int info) {
        int local[2] = {info < 0 ? -info : 0, info > 0 ? info : 0}, status[2]{};
        MPI_Allreduce(local, status, 2, MPI_INT, MPI_MAX, desc.comm());
        return status[0] ? -status[0] : status[1];
    };
    const auto require_success = [&](int info, const char* operation) {
        if (info != 0)
            throw LIBRPA_RUNTIME_ERROR(std::string("Dielectric ") + operation +
                                      " failed with info=" + std::to_string(info));
    };
    int info = 0;
    if (method != DielectricSolve::LU)
    {
        if (method == DielectricSolve::CholeskyWithLURetry && count)
            LaConnector::copy_local(backup, epsilon, count, desc);
        LaConnector::ppotrf('L', n, epsilon, 1, 1, desc, info);
        info = collective_info(info);
        if (info == 0)
        {
            LaConnector::ppotrs('L', n, nrhs, epsilon, 1, 1, desc,
                                rhs, 1, 1, rhs_desc, info);
            require_success(collective_info(info), "Cholesky solve");
            return true;
        }
        if (info < 0 || method != DielectricSolve::CholeskyWithLURetry)
            require_success(info, "Cholesky factorization");
        if (count) LaConnector::copy_local(epsilon, backup, count, desc);
    }

    // Standard LU is for the W solve; RPA correlation keeps its separate bpiv policy.
    std::vector<int> host_pivots;
    int* pivots = nullptr;
#ifdef LIBRPA_USE_DDLA
    std::unique_ptr<ddla::vector<int>> backend_pivots;
    const auto handle = desc.ddla_handle();
    if (handle != nullptr && (desc.use_ddla_linear() ||
        ddla::ddlaGetBackend(handle) == ddla::DdlaBackend::GPU))
    {
        backend_pivots = std::make_unique<ddla::vector<int>>(handle, std::max(1, desc.m_loc()));
        pivots = backend_pivots->data();
    }
    else
#endif
    {
        host_pivots.resize(std::max(1, desc.m_loc() + desc.mb()));
        pivots = host_pivots.data();
    }
    info = 0;
    LaConnector::pgetrf(n, n, epsilon, 1, 1, desc, pivots, info);
    require_success(collective_info(info), "LU factorization");
    LaConnector::pgetrs('N', n, nrhs, epsilon, 1, 1, desc, pivots,
                        rhs, 1, 1, rhs_desc, info);
    require_success(collective_info(info), "LU solve");
    return false;
}

bool solve_dielectric_system(std::complex<double>* epsilon, std::complex<double>* rhs,
    const ArrayDesc& desc, const ArrayDesc& rhs_desc,
    bool allow_lu_fallback, std::complex<double>* backup)
{
    return solve_dielectric_system_impl(epsilon, rhs, desc, rhs_desc,
        allow_lu_fallback ? DielectricSolve::CholeskyWithLURetry : DielectricSolve::Cholesky, backup);
}

void solve_general_dielectric_system(std::complex<double>* epsilon, std::complex<double>* rhs,
                                     const ArrayDesc& desc)
{
    solve_dielectric_system_impl<std::complex<double>>(
        epsilon, rhs, desc, desc, DielectricSolve::LU, nullptr);
}

bool solve_dielectric_system(double* epsilon, double* rhs, const ArrayDesc& desc,
    bool allow_lu_fallback, double* backup)
{
    return solve_dielectric_system_impl(epsilon, rhs, desc, desc,
        allow_lu_fallback ? DielectricSolve::CholeskyWithLURetry : DielectricSolve::Cholesky, backup);
}

std::complex<double> compute_pi_det_blacs_2d(Matz &loc_piT, const ArrayDesc &arrdesc_pi, int *ipiv,
                                             int &info, Matz* solve_rhs = nullptr,
                                             const ArrayDesc* rhs_desc = nullptr);

std::vector<HeadwingFourierTarget> build_headwing_full_bz_fourier_targets(
    const std::vector<Vector3_Order<double>> &kfrac_list)
{
    std::vector<HeadwingFourierTarget> targets;
    targets.reserve(kfrac_list.size());
    for (int ik = 0; ik != static_cast<int>(kfrac_list.size()); ++ik)
        targets.push_back({ik, ik, kfrac_list[ik]});
    return targets;
}

HeadwingSymmetryFourierTargets build_headwing_symmetry_fourier_targets(
    const SymmetryContext &ctx, const PeriodicBoundaryData &pbc,
    const std::vector<Vector3_Order<double>> &kfrac_ibz)
{
    HeadwingSymmetryFourierTargets result;
    result.target_ids_by_ibz_member.resize(kfrac_ibz.size());
    const auto member_targets = build_symmetry_kstar_member_kfrac_targets(ctx, pbc);
    if (!member_targets.empty() && member_targets.size() != kfrac_ibz.size())
        throw LIBRPA_RUNTIME_ERROR(
            "head/wing symmetry Fourier targets have inconsistent IBZ dimensions");

    for (int ik_ibz = 0; ik_ibz != static_cast<int>(kfrac_ibz.size()); ++ik_ibz)
    {
        const auto &star = find_symmetry_kstar_for_ibz_kpoint(ctx, kfrac_ibz[ik_ibz]);
        if (star.members.empty())
            throw LIBRPA_RUNTIME_ERROR("head/wing symmetry Fourier target has an empty k-star");
        if (!member_targets.empty() && member_targets[ik_ibz].size() != star.members.size())
            throw LIBRPA_RUNTIME_ERROR(
                "head/wing symmetry Fourier targets have inconsistent member dimensions");

        auto &target_ids = result.target_ids_by_ibz_member[ik_ibz];
        target_ids.reserve(star.members.size());
        for (std::size_t imember = 0; imember != star.members.size(); ++imember)
        {
            const int target_id = static_cast<int>(result.targets.size());
            const auto &k_bz = member_targets.empty() ? star.members[imember].k_bz
                                                       : member_targets[ik_ibz][imember];
            result.targets.push_back({target_id, ik_ibz, k_bz});
            target_ids.push_back(target_id);
        }
    }
    return result;
}

HeadwingCsIJKMap fourier_headwing_cs_to_ijk(
    const Cs_LRI &Cs_data, const AtomicBasis &atomic_basis_wfc,
    const AtomicBasis &atomic_basis_abf,
    const std::vector<HeadwingFourierTarget> &targets)
{
    struct CsRBlock
    {
        Vector3_Order<int> R;
        const RI::Tensor<double> *tensor;
    };
    struct CsPairBlocks
    {
        int I;
        int J;
        int n_mu;
        int n_I;
        int n_J;
        std::vector<CsRBlock> R_blocks;
    };
    struct FourierCsTask
    {
        std::size_t pair_index;
        std::size_t target_index;
    };

    std::vector<CsPairBlocks> pair_blocks;
    std::map<std::pair<int, int>, std::size_t> pair_index;
    for (const auto &[I, JR_Cs] : Cs_data.data_libri)
    {
        for (const auto &[JR, Cs] : JR_Cs)
        {
            const int J = JR.first;
            const auto &Ra = JR.second;
            const auto key = std::make_pair(I, J);
            auto [it, inserted] = pair_index.emplace(key, pair_blocks.size());
            if (inserted)
            {
                pair_blocks.push_back(
                    {I, J, static_cast<int>(atomic_basis_abf.get_atom_nb(I)),
                     static_cast<int>(atomic_basis_wfc.get_atom_nb(I)),
                     static_cast<int>(atomic_basis_wfc.get_atom_nb(J)), {}});
            }
            pair_blocks[it->second].R_blocks.push_back(
                {Vector3_Order<int>{Ra[0], Ra[1], Ra[2]}, &Cs});
        }
    }

    std::vector<Vector3_Order<double>> ks;
    for (const HeadwingFourierTarget &target : targets) ks.push_back(target.kfrac);
    const std::optional<std::array<int, 3>> period = SpatialFFT::mesh_period(ks);
    std::optional<SpatialFFT> fft;
    HeadwingCsIJKMap Cs_I_Jtarget;
    std::vector<FourierCsTask> fourier_tasks;
    for (std::size_t ipair = 0; ipair != pair_blocks.size(); ++ipair)
    {
        const CsPairBlocks &pair = pair_blocks[ipair];
        if (!period || targets.size() == 1 || pair.R_blocks.size() == 1)
        {
            for (std::size_t itarget = 0; itarget != targets.size(); ++itarget)
                fourier_tasks.push_back({ipair, itarget});
            continue;
        }
        if (!fft) fft.emplace(SpatialFFT::Kind::real_r_to_q, *period, Matrix3::IDENTITY, ks);
        std::vector<Vector3_Order<int>> cells;
        std::vector<const double *> src;
        std::vector<cplxdb *> dst;
        const std::size_t mu = pair.n_mu, ni = pair.n_I, nj = pair.n_J;
        for (const CsRBlock &block : pair.R_blocks)
        {
            cells.push_back(block.R);
            if (!block.tensor->data || block.tensor->data->size() != mu * ni * nj)
                throw LIBRPA_RUNTIME_ERROR("Head/wing Cs size differs from the AO and ABF bases");
            src.push_back(std::begin(*block.tensor->data));
        }
        for (const HeadwingFourierTarget &target : targets)
        {
            std::map<HeadwingIJKKey, RI::Tensor<cplxdb>> &target_blocks = Cs_I_Jtarget[pair.I];
            std::pair<std::map<HeadwingIJKKey, RI::Tensor<cplxdb>>::iterator, bool> inserted_result =
                target_blocks.try_emplace(
                    HeadwingIJKKey{static_cast<HeadwingIJKAtomKey>(pair.J), target.target_id},
                    RI::Tensor<cplxdb>({mu, ni, nj}));
            if (!inserted_result.second)
                throw LIBRPA_RUNTIME_ERROR("Duplicate head/wing Fourier target");
            RI::Tensor<cplxdb> &tensor = inserted_result.first->second;
            dst.push_back(std::begin(*tensor.data));
        }
        global::profiler.start("headwing_fourier_fft");
        fft->r_to_q(cells, src, dst, mu * ni * nj, 1.);
        global::profiler.stop("headwing_fourier_fft");
    }

    std::vector<std::shared_ptr<std::valarray<complex<double>>>> fourier_results(
        fourier_tasks.size());
    const auto n_tasks = static_cast<std::ptrdiff_t>(fourier_tasks.size());
#pragma omp parallel for schedule(dynamic) if (n_tasks > 1)
    for (std::ptrdiff_t itask = 0; itask < n_tasks; ++itask)
    {
        const auto &task = fourier_tasks[static_cast<std::size_t>(itask)];
        const auto &blocks = pair_blocks[task.pair_index];
        const auto &target = targets[task.target_index];
        const std::size_t size = static_cast<std::size_t>(blocks.n_mu) *
                                 static_cast<std::size_t>(blocks.n_I) *
                                 static_cast<std::size_t>(blocks.n_J);
        auto data = std::make_shared<std::valarray<complex<double>>>(complex<double>{0.0, 0.0},
                                                                     size);
        for (const auto &R_block : blocks.R_blocks)
        {
            const auto ang = (target.kfrac * R_block.R) * TWO_PI;
            const complex<double> phase{std::cos(ang), std::sin(ang)};
            const auto &Cs = *R_block.tensor;
            for (int imu = 0; imu != blocks.n_mu; ++imu)
            {
                for (int i = 0; i != blocks.n_I; ++i)
                {
                    for (int j = 0; j != blocks.n_J; ++j)
                    {
                        const std::size_t idx =
                            (static_cast<std::size_t>(imu) * blocks.n_I + i) * blocks.n_J + j;
                        (*data)[idx] += phase * Cs(imu, i, j);
                    }
                }
            }
        }
        fourier_results[static_cast<std::size_t>(itask)] = std::move(data);
    }

    for (std::size_t itask = 0; itask != fourier_tasks.size(); ++itask)
    {
        const auto &task = fourier_tasks[itask];
        const auto &blocks = pair_blocks[task.pair_index];
        const auto &target = targets[task.target_index];
        Cs_I_Jtarget[static_cast<HeadwingIJKAtomKey>(blocks.I)]
                    [{static_cast<HeadwingIJKAtomKey>(blocks.J), target.target_id}] =
            RI::Tensor<complex<double>>(
                {static_cast<std::size_t>(blocks.n_mu),
                 static_cast<std::size_t>(blocks.n_I),
                 static_cast<std::size_t>(blocks.n_J)},
                fourier_results[itask]);
    }
    return Cs_I_Jtarget;
}

namespace
{

void collect_headwing_Cs_mu_from_ijk(
    Matz &C_nao_nao, const ArrayDesc &desc_nao_nao,
    const AtomicBasis &atomic_basis_wfc, const int Mu, const int mu_local,
    const int target_id, const HeadwingCsIJKMap &Cs_I_Jtarget)
{
    Matz tmp_loc(C_nao_nao.nr(), C_nao_nao.nc(), MAJOR::ROW);
    tmp_loc.zero_out();

#pragma omp parallel for schedule(static)
    for (int ilo = 0; ilo != desc_nao_nao.m_loc(); ++ilo)
    {
        int I_loc = -1, J_loc = -1, i_ab = -1, j_ab = -1;
        const int i_gl = desc_nao_nao.indx_l2g_r(ilo);
        atomic_basis_wfc.get_local_index(i_gl, I_loc, i_ab);
        if (I_loc != Mu) continue;
        const auto it_I = Cs_I_Jtarget.find(static_cast<HeadwingIJKAtomKey>(I_loc));
        if (it_I == Cs_I_Jtarget.end()) continue;
        for (int jlo = 0; jlo != desc_nao_nao.n_loc(); ++jlo)
        {
            const int j_gl = desc_nao_nao.indx_l2g_c(jlo);
            atomic_basis_wfc.get_local_index(j_gl, J_loc, j_ab);
            const auto it_Jtarget =
                it_I->second.find({static_cast<HeadwingIJKAtomKey>(J_loc), target_id});
            if (it_Jtarget == it_I->second.end()) continue;
            tmp_loc(ilo, jlo) = it_Jtarget->second(mu_local, i_ab, j_ab);
        }
    }

    if (C_nao_nao.is_col_major()) tmp_loc.swap_to_col_major();
    C_nao_nao = std::move(tmp_loc);
}

} // namespace

HeadwingCsIJKRequests build_headwing_cs_ijk_requests(
    const AtomicBasis &atomic_basis_wfc,
    const std::vector<HeadwingFourierTarget> &targets,
    const std::vector<int> &owner_iks_local, const ArrayDesc &desc_nao_nao)
{
    const auto necessary_IJ = get_necessary_IJ_from_block_2D(
        atomic_basis_wfc, atomic_basis_wfc, desc_nao_nao);
    const std::set<int> owners_local(owner_iks_local.begin(), owner_iks_local.end());
    HeadwingCsIJKRequests requests;
    auto &[request_I, request_Jtarget] = requests;
    for (const auto &IJ : necessary_IJ)
    {
        request_I.insert(static_cast<HeadwingIJKAtomKey>(IJ.first));
        for (const auto &target : targets)
        {
            if (owners_local.count(target.owner_ik) != 0)
                request_Jtarget.insert(
                    {static_cast<HeadwingIJKAtomKey>(IJ.second), target.target_id});
        }
    }
    return requests;
}

HeadwingCsIJKMap redistribute_headwing_cs_ijk(
    const Cs_LRI &Cs_data, const AtomicBasis &atomic_basis_wfc,
    const AtomicBasis &atomic_basis_abf,
    const std::vector<HeadwingFourierTarget> &targets,
    const std::vector<int> &owner_iks_local, const ArrayDesc &desc_nao_nao,
    const MpiCommHandler &comm_h)
{
    const auto requests = build_headwing_cs_ijk_requests(
        atomic_basis_wfc, targets, owner_iks_local, desc_nao_nao);

    global::profiler.start("headwing_Cs_fourier_world");
    auto Cs_I_Jtarget_tensor = fourier_headwing_cs_to_ijk(
        Cs_data, atomic_basis_wfc, atomic_basis_abf, targets);
    global::profiler.stop("headwing_Cs_fourier_world");

    global::profiler.start("headwing_Cs_ijk_redist");
    auto Cs_I_Jtarget = comm_map2(
        comm_h.comm, Cs_I_Jtarget_tensor, requests.first, requests.second);
    Cs_I_Jtarget_tensor.clear();
    global::profiler.stop("headwing_Cs_ijk_redist");
    return Cs_I_Jtarget;
}

const int DoubleHavriliakNegami::d_npar = 8;

const std::function<double(double, const std::vector<double> &)>
    DoubleHavriliakNegami::func_imfreq = [](double u, const std::vector<double> &pars)
{
    return 1.0 + (pars[0] - 1.0) / std::pow(1.0 + std::pow(u * pars[3], pars[1]), pars[2]) +
           (pars[4] - 1.0) / std::pow(1.0 + pow(u * pars[7], pars[5]), pars[6]);
};

const std::function<void(std::vector<double> &, double, const std::vector<double> &)>
    DoubleHavriliakNegami::grad_imfreq =
        [](std::vector<double> &grads, double u, const std::vector<double> &pars)
{
    using std::pow;
    using std::log;
    grads[0] = 1.0 / pow(1.0 + pow(u * pars[3], pars[1]), pars[2]);
    grads[1] = (pars[0] - 1.0) * (-pars[2]) / pow(1.0 + pow(u * pars[3], pars[1]), pars[2] + 1) *
               log(u * pars[3]) * pow(u * pars[3], pars[1]);
    grads[2] = (1.0 - pars[0]) * log(1.0 + pow(u * pars[3], pars[1])) /
               pow(1.0 + pow(u * pars[3], pars[1]), pars[2]);
    grads[3] = (pars[0] - 1.0) * (-pars[2]) / pow(1.0 + pow(u * pars[3], pars[1]), pars[2] + 1) *
               pars[1] / pars[3] * pow(u * pars[3], pars[1]);
    grads[4] = 1.0 / pow(1.0 + pow(u * pars[7], pars[5]), pars[6]);
    grads[5] = (pars[4] - 1.0) * (-pars[6]) / pow(1.0 + pow(u * pars[7], pars[5]), pars[6] + 1) *
               log(u * pars[7]) * pow(u * pars[7], pars[5]);
    grads[6] = (1.0 - pars[4]) * log(1.0 + pow(u * pars[7], pars[5])) /
               pow(1.0 + pow(u * pars[7], pars[5]), pars[6]);
    grads[7] = (pars[4] - 1.0) * (-pars[6]) / pow(1.0 + pow(u * pars[7], pars[5]), pars[6] + 1) *
               pars[5] / pars[7] * pow(u * pars[7], pars[5]);
};

double headwing_transition_weight(const double occupied_weight, const double unoccupied_weight,
                                  const int n_spin, const bool spin_orbit_coupled)
{
    const double occupation_difference = occupied_weight - unoccupied_weight;
    if (spin_orbit_coupled) return occupation_difference;
    return occupation_difference * static_cast<double>(n_spin) / 2.0;
}

double full_bz_occupation_weight(const double stored_weight, const double ibz_kpoint_weight,
                                 const int n_kpoints_bz)
{
    if (!std::isfinite(stored_weight) || !std::isfinite(ibz_kpoint_weight) ||
        ibz_kpoint_weight <= 0.0 || n_kpoints_bz <= 0)
        throw std::invalid_argument("invalid IBZ occupation or k-star normalization");
    // wg already contains the IBZ star weight. Head/wing then sums each star
    // member explicitly, so recover f and apply one full-BZ point weight here.
    return (stored_weight / ibz_kpoint_weight) / static_cast<double>(n_kpoints_bz);
}

double headwing_spin_prefactor(const int n_spin, const bool spin_orbit_coupled)
{
    if (spin_orbit_coupled) return 1.0;
    return 2.0 / static_cast<double>(n_spin);
}

std::array<std::array<std::complex<double>, 3>, 3> compute_wing_cartesian_gram(
    const ComplexMatrix &wing)
{
    if (wing.nc != 3)
        throw std::invalid_argument("wing Cartesian Gram requires exactly three columns");

    std::array<std::array<std::complex<double>, 3>, 3> gram{};
    for (int lambda = 0; lambda != wing.nr; ++lambda)
    {
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            for (int beta = 0; beta != 3; ++beta)
            {
                gram.at(alpha).at(beta) +=
                    std::conj(wing(lambda, alpha)) * wing(lambda, beta);
            }
        }
    }
    return gram;
}

void accumulate_wing_mu_for_pair(const std::vector<double> &omega,
                                 const std::array<std::complex<double>, 3> &velocity_unocc_occ,
                                 const std::complex<double> &c_mn, const double egap,
                                 const double factor1, const double factor2,
                                 std::complex<double> *wing_mu_for_mu,
                                 std::complex<double> *wing_mu_iomega0_for_mu)
{
    if (factor1 <= 1.e-8 && factor2 <= 1.e-8)
    {
        return;
    }

    for (std::size_t iomega = 0; iomega != omega.size(); ++iomega)
    {
        const double omega_ev = omega[iomega];
        const double denom = omega_ev * omega_ev + egap * egap;
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            auto &wing = wing_mu_for_mu[iomega * 3 + as_size(alpha)];
            if (factor1 > 1.e-8)
            {
                wing += factor1 * std::conj(c_mn * velocity_unocc_occ[alpha]) / denom;
            }
            if (factor2 > 1.e-8)
            {
                wing += factor2 * c_mn * velocity_unocc_occ[alpha] / denom;
            }
            if (iomega == 0 && wing_mu_iomega0_for_mu != nullptr)
            {
                auto &wing_iomega0 = wing_mu_iomega0_for_mu[alpha];
                if (factor1 > 1.e-8)
                {
                    wing_iomega0 += factor1 * std::conj(c_mn * velocity_unocc_occ[alpha]) / denom;
                }
                if (factor2 > 1.e-8)
                {
                    wing_iomega0 += factor2 * c_mn * velocity_unocc_occ[alpha] / denom;
                }
            }
        }
    }
}

void accumulate_dynamic_intraband_wing_for_state(
    const std::vector<double> &omega,
    const std::array<std::complex<double>, 3> &diagonal_velocity,
    const std::complex<double> diagonal_auxiliary_vertex,
    const double minus_fermi_dirac_derivative, const double kpoint_weight,
    std::complex<double> *wing_mu_for_mu)
{
    if (!std::isfinite(minus_fermi_dirac_derivative)
        || minus_fermi_dirac_derivative < 0.0)
        throw std::invalid_argument(
            "dynamic intraband wing requires a finite nonnegative -df/de");
    if (!std::isfinite(kpoint_weight) || kpoint_weight < 0.0)
        throw std::invalid_argument(
            "dynamic intraband wing requires a finite nonnegative k-point weight");
    if (wing_mu_for_mu == nullptr)
        throw std::invalid_argument("dynamic intraband wing output pointer is null");

    const std::complex<double> imaginary_unit{0.0, 1.0};
    for (std::size_t iomega = 0; iomega != omega.size(); ++iomega)
    {
        if (!std::isfinite(omega[iomega]) || omega[iomega] < 0.0)
            throw std::invalid_argument(
                "dynamic intraband wing requires finite nonnegative frequencies");
        if (omega[iomega] == 0.0) continue;
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            wing_mu_for_mu[iomega * 3 + as_size(alpha)] +=
                imaginary_unit * kpoint_weight * minus_fermi_dirac_derivative
                * diagonal_auxiliary_vertex * diagonal_velocity[alpha] / omega[iomega];
        }
    }
}

void accumulate_static_intraband_auxiliary_response(
    const std::vector<std::complex<double>> &density_vertices,
    const double minus_fermi_dirac_derivative, const double kpoint_weight,
    ComplexMatrix &static_response)
{
    if (density_vertices.empty())
        throw std::invalid_argument("static intraband response requires density vertices");
    if (static_response.nr != static_cast<int>(density_vertices.size())
        || static_response.nc != static_cast<int>(density_vertices.size()))
        throw std::invalid_argument(
            "static intraband response matrix and density vertices have inconsistent sizes");
    if (!std::isfinite(minus_fermi_dirac_derivative)
        || minus_fermi_dirac_derivative < 0.0)
        throw std::invalid_argument(
            "static intraband response requires a finite nonnegative -df/de");
    if (!std::isfinite(kpoint_weight) || kpoint_weight < 0.0)
        throw std::invalid_argument(
            "static intraband response requires a finite nonnegative k-point weight");

    const double weight = -kpoint_weight * minus_fermi_dirac_derivative;
    for (int row = 0; row != static_response.nr; ++row)
        for (int col = 0; col != static_response.nc; ++col)
            static_response(row, col) +=
                weight * density_vertices[row] * std::conj(density_vertices[col]);
}

static void validate_metallic_static_3d_head_only_radial_inputs(
    const double screening_wavevector_squared, const double qmax)
{
    if (!std::isfinite(screening_wavevector_squared)
        || screening_wavevector_squared < 0.0 || !std::isfinite(qmax) || qmax < 0.0)
        throw std::invalid_argument(
            "metallic static 3D head-only integral requires finite nonnegative inputs");
}

double metallic_static_3d_head_only_rpa_radial_integral(
    const double screening_wavevector_squared, const double qmax)
{
    validate_metallic_static_3d_head_only_radial_inputs(screening_wavevector_squared, qmax);
    if (screening_wavevector_squared == 0.0 || qmax == 0.0) return 0.0;

    const double ratio = screening_wavevector_squared / (qmax * qmax);
    const double log_remainder = ratio < 1.0e-4
                                     ? ratio * ratio
                                           * (-0.5 + ratio * (1.0 / 3.0 + ratio * (-0.25)))
                                     : std::log1p(ratio) - ratio;
    const double sqrt_ratio = std::sqrt(ratio);
    const double inverse_tangent = ratio < 1.0
                                       ? PI / 2.0 - std::atan(sqrt_ratio)
                                       : std::atan(1.0 / sqrt_ratio);
    return std::pow(qmax, 3)
           * (log_remainder - 2.0 * ratio * sqrt_ratio * inverse_tangent) / 3.0;
}

double metallic_static_3d_head_only_wc_radial_integral(
    const double screening_wavevector_squared, const double qmax)
{
    validate_metallic_static_3d_head_only_radial_inputs(screening_wavevector_squared, qmax);
    if (screening_wavevector_squared == 0.0 || qmax == 0.0) return 0.0;

    const double screening_wavevector = std::sqrt(screening_wavevector_squared);
    return -2.0 * TWO_PI * screening_wavevector
           * std::atan(qmax / screening_wavevector);
}

template <typename RadialIntegral>
static double metallic_static_3d_head_only_cell_average(
    const double screening_wavevector_squared, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, const double gamma_cell_volume,
    const RadialIntegral &radial_integral)
{
    if (angular_weights.size() != qmax.size() || angular_weights.empty()
        || !std::isfinite(gamma_cell_volume) || gamma_cell_volume <= 0.0)
        throw std::invalid_argument(
            "metallic static 3D head-only Gamma-cell quadrature is inconsistent");

    double integral = 0.0;
    for (std::size_t idir = 0; idir != qmax.size(); ++idir)
    {
        if (!std::isfinite(angular_weights[idir]) || angular_weights[idir] < 0.0)
            throw std::invalid_argument(
                "metallic static 3D head-only angular weights must be finite and nonnegative");
        integral += angular_weights[idir]
                    * radial_integral(screening_wavevector_squared, qmax[idir]);
    }
    return integral / gamma_cell_volume;
}

double metallic_static_3d_head_only_rpa_cell_average(
    const double screening_wavevector_squared, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, const double gamma_cell_volume)
{
    return metallic_static_3d_head_only_cell_average(
        screening_wavevector_squared, angular_weights, qmax, gamma_cell_volume,
        metallic_static_3d_head_only_rpa_radial_integral);
}

double metallic_static_3d_head_only_wc_cell_average(
    const double screening_wavevector_squared, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, const double gamma_cell_volume)
{
    return metallic_static_3d_head_only_cell_average(
        screening_wavevector_squared, angular_weights, qmax, gamma_cell_volume,
        metallic_static_3d_head_only_wc_radial_integral);
}

double metallic_static_3d_physical_q(const double internal_q)
{
    if (!std::isfinite(internal_q) || internal_q < 0.0)
        throw std::invalid_argument("metallic static 3D internal q must be finite and nonnegative");
    return TWO_PI * internal_q;
}

double metallic_static_3d_physical_gamma_cell_volume(const double internal_volume)
{
    if (!std::isfinite(internal_volume) || internal_volume <= 0.0)
        throw std::invalid_argument(
            "metallic static 3D internal Gamma-cell volume must be finite and positive");
    return std::pow(TWO_PI, 3) * internal_volume;
}

static std::pair<std::vector<double>, std::vector<double>> gauss_legendre_unit_interval(
    const int order)
{
    if (order < 2 || order > 256)
        throw std::invalid_argument("Gauss-Legendre radial order must be between 2 and 256");

    std::vector<double> nodes(as_size(order));
    std::vector<double> weights(as_size(order));
    const int roots = (order + 1) / 2;
    for (int i = 0; i != roots; ++i)
    {
        double z = std::cos(PI * (static_cast<double>(i) + 0.75)
                            / (static_cast<double>(order) + 0.5));
        double derivative = 0.0;
        for (int iteration = 0; iteration != 100; ++iteration)
        {
            double p0 = 1.0;
            double p1 = z;
            for (int degree = 2; degree <= order; ++degree)
            {
                const double p2 = ((2.0 * degree - 1.0) * z * p1
                                   - (degree - 1.0) * p0)
                                  / static_cast<double>(degree);
                p0 = p1;
                p1 = p2;
            }
            derivative = static_cast<double>(order) * (z * p1 - p0) / (z * z - 1.0);
            const double next = z - p1 / derivative;
            if (std::abs(next - z) <= 4.0 * std::numeric_limits<double>::epsilon())
            {
                z = next;
                break;
            }
            z = next;
            if (iteration == 99)
                throw std::runtime_error("Gauss-Legendre radial nodes did not converge");
        }
        double p0 = 1.0;
        double p1 = z;
        for (int degree = 2; degree <= order; ++degree)
        {
            const double p2 = ((2.0 * degree - 1.0) * z * p1 - (degree - 1.0) * p0)
                              / static_cast<double>(degree);
            p0 = p1;
            p1 = p2;
        }
        derivative = static_cast<double>(order) * (z * p1 - p0) / (z * z - 1.0);
        const double full_weight = 2.0 / ((1.0 - z * z) * derivative * derivative);
        nodes[as_size(i)] = (1.0 - z) / 2.0;
        nodes[as_size(order - 1 - i)] = (1.0 + z) / 2.0;
        weights[as_size(i)] = full_weight / 2.0;
        weights[as_size(order - 1 - i)] = full_weight / 2.0;
    }
    return {std::move(nodes), std::move(weights)};
}

static std::complex<double> directional_quadratic_form(
    const matrix_m<std::complex<double>> &tensor, const double nx, const double ny,
    const double nz)
{
    return nx * (nx * tensor(0, 0) + ny * tensor(0, 1) + nz * tensor(0, 2))
           + ny * (nx * tensor(1, 0) + ny * tensor(1, 1) + nz * tensor(1, 2))
           + nz * (nx * tensor(2, 0) + ny * tensor(2, 1) + nz * tensor(2, 2));
}

MetallicStatic3dInverseWeights compute_metallic_static_3d_inverse_weights(
    const matrix_m<std::complex<double>> &regular_schur, const std::complex<double> schur_qminus2,
    const std::array<std::complex<double>, 3> &schur_qminus1, const std::vector<double> &qx,
    const std::vector<double> &qy, const std::vector<double> &qz,
    const std::vector<double> &angular_weights, const std::vector<double> &qmax,
    const double gamma_cell_volume, const int radial_order)
{
    if (regular_schur.nr() != 3 || regular_schur.nc() != 3)
        throw std::invalid_argument("metallic static inverse weights require a 3x3 Schur tensor");
    if (qx.empty() || qx.size() != qy.size() || qx.size() != qz.size() ||
        qx.size() != angular_weights.size() || qx.size() != qmax.size())
        throw std::invalid_argument("metallic static inverse-weight grids are inconsistent");
    if (!std::isfinite(gamma_cell_volume) || gamma_cell_volume <= 0.0 ||
        std::abs(schur_qminus2) <= std::numeric_limits<double>::min())
        throw std::invalid_argument("metallic static inverse-weight coefficients are invalid");

    const auto radial_grid = gauss_legendre_unit_interval(radial_order);
    const auto &radial_nodes = radial_grid.first;
    const auto &radial_weights = radial_grid.second;
    MetallicStatic3dInverseWeights result;
    result.inverse_regular.zero_out();
    for (std::size_t idir = 0; idir != qx.size(); ++idir)
    {
        const double nx = qx[idir], ny = qy[idir], nz = qz[idir];
        const double norm_squared = nx * nx + ny * ny + nz * nz;
        if (!std::isfinite(angular_weights[idir]) || angular_weights[idir] < 0.0 ||
            !std::isfinite(qmax[idir]) || qmax[idir] <= 0.0 ||
            std::abs(norm_squared - 1.0) > 1.0e-10)
            throw std::invalid_argument(
                "metallic static inverse-weight angular grid contains invalid data");

        const auto schur_regular_direction = directional_quadratic_form(regular_schur, nx, ny, nz);
        const auto schur_qminus1_direction =
            nx * schur_qminus1[0] + ny * schur_qminus1[1] + nz * schur_qminus1[2];
        const double upper_q = qmax[idir];
        const double angular_weight = angular_weights[idir];
        result.bare_qminus2 += angular_weight * upper_q / gamma_cell_volume;
        result.volume += angular_weight * upper_q * upper_q * upper_q / (3.0 * gamma_cell_volume);
        for (int irad = 0; irad != radial_order; ++irad)
        {
            const double q = upper_q * radial_nodes[as_size(irad)];
            const auto denominator =
                schur_qminus2 + schur_qminus1_direction * q + schur_regular_direction * q * q;
            if (std::abs(denominator) <= std::numeric_limits<double>::min())
                throw std::runtime_error(
                    "metallic static inverse-weight Schur denominator is singular");
            const double common =
                angular_weight * upper_q * radial_weights[as_size(irad)] / gamma_cell_volume;
            const auto inverse_denominator = common / denominator;
            const double q2 = q * q;
            const double q3 = q2 * q;
            const double q4 = q2 * q2;
            result.inverse_q2 += inverse_denominator * q2;
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                const double direction_alpha = alpha == 0 ? nx : (alpha == 1 ? ny : nz);
                result.inverse_q1[as_size(alpha)] += inverse_denominator * q3 * direction_alpha;
                for (int beta = 0; beta != 3; ++beta)
                {
                    const double direction_beta = beta == 0 ? nx : (beta == 1 ? ny : nz);
                    result.inverse_regular(alpha, beta) +=
                        inverse_denominator * q4 * direction_alpha * direction_beta;
                }
            }
        }
    }
    return result;
}

std::complex<double> compute_metallic_static_3d_rpa_trace_log_average(
    const matrix_m<std::complex<double>> &regular_chi0v_head,
    const matrix_m<std::complex<double>> &regular_schur,
    const std::complex<double> trace_body, const std::complex<double> logdet_body,
    const double screening_wavevector_squared, const std::complex<double> schur_qminus2,
    const std::array<std::complex<double>, 3> &schur_qminus1,
    const std::vector<double> &qx, const std::vector<double> &qy,
    const std::vector<double> &qz, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, const double gamma_cell_volume, const int radial_order)
{
    if (regular_chi0v_head.nr() != 3 || regular_chi0v_head.nc() != 3
        || regular_schur.nr() != 3 || regular_schur.nc() != 3)
        throw std::invalid_argument("metallic static RPA average requires 3x3 head tensors");
    if (qx.empty() || qx.size() != qy.size() || qx.size() != qz.size()
        || qx.size() != angular_weights.size() || qx.size() != qmax.size())
        throw std::invalid_argument("metallic static RPA Gamma-cell grids are inconsistent");
    if (!std::isfinite(screening_wavevector_squared) || screening_wavevector_squared <= 0.0
        || !std::isfinite(gamma_cell_volume) || gamma_cell_volume <= 0.0
        || std::abs(schur_qminus2) <= std::numeric_limits<double>::min())
        throw std::invalid_argument("metallic static RPA screening coefficients are invalid");

    const auto radial_grid = gauss_legendre_unit_interval(radial_order);
    const auto &radial_nodes = radial_grid.first;
    const auto &radial_weights = radial_grid.second;
    std::complex<double> integral = 0.0;
    for (std::size_t idir = 0; idir != qx.size(); ++idir)
    {
        const double norm_squared = qx[idir] * qx[idir] + qy[idir] * qy[idir]
                                    + qz[idir] * qz[idir];
        if (!std::isfinite(angular_weights[idir]) || angular_weights[idir] < 0.0
            || !std::isfinite(qmax[idir]) || qmax[idir] <= 0.0
            || std::abs(norm_squared - 1.0) > 1.0e-10)
            throw std::invalid_argument("metallic static RPA angular grid contains invalid data");

        const double nx = qx[idir], ny = qy[idir], nz = qz[idir];
        const double upper_q = qmax[idir];
        const auto head_direction =
            directional_quadratic_form(regular_chi0v_head, nx, ny, nz);
        const auto schur_regular_direction =
            directional_quadratic_form(regular_schur, nx, ny, nz);
        const auto schur_qminus1_direction = nx * schur_qminus1[0]
                                             + ny * schur_qminus1[1]
                                             + nz * schur_qminus1[2];

        const double upper_q_cubed = upper_q * upper_q * upper_q;
        std::complex<double> radial_integral =
            upper_q_cubed / 3.0
                * (trace_body + head_direction + logdet_body
                   + std::log(schur_qminus2 / (upper_q * upper_q)))
            + 2.0 * upper_q_cubed / 9.0
            - screening_wavevector_squared * upper_q;
        for (int irad = 0; irad != radial_order; ++irad)
        {
            const double q = upper_q * radial_nodes[as_size(irad)];
            const auto regular_remainder =
                1.0 + schur_qminus1_direction * q / schur_qminus2
                + schur_regular_direction * q * q / schur_qminus2;
            radial_integral += upper_q * radial_weights[as_size(irad)] * q * q
                               * std::log(regular_remainder);
        }
        integral += angular_weights[idir] * radial_integral;
    }
    return integral / gamma_cell_volume;
}

MetallicStatic2dInverseWeights compute_metallic_static_2d_inverse_weights(
    const matrix_m<std::complex<double>> &regular_schur, const std::complex<double> schur_qminus1,
    const std::complex<double> schur_q0_constant,
    const std::array<std::complex<double>, 3> &schur_q0, const std::vector<double> &qx,
    const std::vector<double> &qy, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, const double gamma_cell_area, const int radial_order)
{
    if (regular_schur.nr() != 3 || regular_schur.nc() != 3)
        throw std::invalid_argument("metallic static 2D inverse weights require a 3x3 Schur tensor");
    if (qx.empty() || qx.size() != qy.size() || qx.size() != angular_weights.size() ||
        qx.size() != qmax.size())
        throw std::invalid_argument("metallic static 2D inverse-weight grids are inconsistent");
    if (!std::isfinite(gamma_cell_area) || gamma_cell_area <= 0.0 ||
        std::abs(schur_qminus1) <= std::numeric_limits<double>::min())
        throw std::invalid_argument("metallic static 2D inverse-weight coefficients are invalid");

    const auto radial_grid = gauss_legendre_unit_interval(radial_order);
    const auto &radial_nodes = radial_grid.first;
    const auto &radial_weights = radial_grid.second;
    MetallicStatic2dInverseWeights result;
    result.inverse_q3.zero_out();
    for (std::size_t idir = 0; idir != qx.size(); ++idir)
    {
        const double nx = qx[idir], ny = qy[idir];
        const double norm_squared = nx * nx + ny * ny;
        if (!std::isfinite(angular_weights[idir]) || angular_weights[idir] < 0.0 ||
            !std::isfinite(qmax[idir]) || qmax[idir] <= 0.0 ||
            std::abs(norm_squared - 1.0) > 1.0e-10)
            throw std::invalid_argument("metallic static 2D angular grid contains invalid data");

        const auto schur_regular_direction =
            nx * (nx * regular_schur(0, 0) + ny * regular_schur(0, 1)) +
            ny * (nx * regular_schur(1, 0) + ny * regular_schur(1, 1));
        const auto schur_q0_direction = schur_q0_constant + nx * schur_q0[0] + ny * schur_q0[1];
        const double upper_q = qmax[idir];
        const double angular_weight = angular_weights[idir];
        result.bare_qminus1 += angular_weight * upper_q / gamma_cell_area;
        result.volume += angular_weight * upper_q * upper_q / (2.0 * gamma_cell_area);
        for (int irad = 0; irad != radial_order; ++irad)
        {
            const double q = upper_q * radial_nodes[as_size(irad)];
            const auto denominator = schur_qminus1 + schur_q0_direction * q +
                                     schur_regular_direction * q * q;
            if (std::abs(denominator) <= std::numeric_limits<double>::min())
                throw std::runtime_error("metallic static 2D inverse-weight Schur denominator is singular");
            const double common = angular_weight * upper_q * radial_weights[as_size(irad)] /
                                  gamma_cell_area;
            const auto inverse_denominator = common / denominator;
            const double q2 = q * q;
            const double q3 = q2 * q;
            result.inverse_q1 += inverse_denominator * q;
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                const double direction_alpha = alpha == 0 ? nx : (alpha == 1 ? ny : 0.0);
                result.inverse_q2[as_size(alpha)] += inverse_denominator * q2 * direction_alpha;
                for (int beta = 0; beta != 3; ++beta)
                {
                    const double direction_beta = beta == 0 ? nx : (beta == 1 ? ny : 0.0);
                    result.inverse_q3(alpha, beta) +=
                        inverse_denominator * q3 * direction_alpha * direction_beta;
                }
            }
        }
    }
    return result;
}

std::complex<double> compute_metallic_static_2d_rpa_trace_log_average(
    const matrix_m<std::complex<double>> &regular_chi0v_head,
    const matrix_m<std::complex<double>> &regular_schur, const std::complex<double> trace_body,
    const std::complex<double> logdet_body, const double screening_coefficient,
    const std::complex<double> schur_qminus1, const std::complex<double> schur_q0_constant,
    const std::array<std::complex<double>, 3> &schur_q0, const std::vector<double> &qx,
    const std::vector<double> &qy, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, const double gamma_cell_area, const int radial_order)
{
    if (regular_chi0v_head.nr() != 3 || regular_chi0v_head.nc() != 3 ||
        regular_schur.nr() != 3 || regular_schur.nc() != 3)
        throw std::invalid_argument("metallic static 2D RPA average requires 3x3 head tensors");
    if (qx.empty() || qx.size() != qy.size() || qx.size() != angular_weights.size() ||
        qx.size() != qmax.size())
        throw std::invalid_argument("metallic static 2D RPA Gamma-cell grids are inconsistent");
    if (!std::isfinite(screening_coefficient) || screening_coefficient <= 0.0 ||
        !std::isfinite(gamma_cell_area) || gamma_cell_area <= 0.0 ||
        std::abs(schur_qminus1) <= std::numeric_limits<double>::min())
        throw std::invalid_argument("metallic static 2D RPA screening coefficients are invalid");

    const auto radial_grid = gauss_legendre_unit_interval(radial_order);
    const auto &radial_nodes = radial_grid.first;
    const auto &radial_weights = radial_grid.second;
    std::complex<double> integral = 0.0;
    for (std::size_t idir = 0; idir != qx.size(); ++idir)
    {
        const double nx = qx[idir], ny = qy[idir];
        const double norm_squared = nx * nx + ny * ny;
        if (!std::isfinite(angular_weights[idir]) || angular_weights[idir] < 0.0 ||
            !std::isfinite(qmax[idir]) || qmax[idir] <= 0.0 ||
            std::abs(norm_squared - 1.0) > 1.0e-10)
            throw std::invalid_argument("metallic static 2D RPA angular grid contains invalid data");
        const auto head_direction =
            nx * (nx * regular_chi0v_head(0, 0) + ny * regular_chi0v_head(0, 1)) +
            ny * (nx * regular_chi0v_head(1, 0) + ny * regular_chi0v_head(1, 1));
        const auto schur_regular_direction =
            nx * (nx * regular_schur(0, 0) + ny * regular_schur(0, 1)) +
            ny * (nx * regular_schur(1, 0) + ny * regular_schur(1, 1));
        const auto schur_q0_direction = schur_q0_constant + nx * schur_q0[0] + ny * schur_q0[1];
        const double upper_q = qmax[idir];
        const double common_prefactor = angular_weights[idir] * upper_q / gamma_cell_area;
        for (int irad = 0; irad != radial_order; ++irad)
        {
            const double q = upper_q * radial_nodes[as_size(irad)];
            const auto denominator = schur_qminus1 + schur_q0_direction * q +
                                     schur_regular_direction * q * q;
            if (std::abs(denominator) <= std::numeric_limits<double>::min())
                throw std::runtime_error("metallic static 2D RPA Schur denominator is singular");
            const auto remainder = denominator / schur_qminus1;
            const auto integrand = trace_body + logdet_body + head_direction * q +
                                   std::log(schur_qminus1 / q) + std::log(remainder) -
                                   screening_coefficient / q;
            integral += common_prefactor * radial_weights[as_size(irad)] * q * integrand;
        }
    }
    return integral;
}

static void print_wing_mu_k_contribution_gram(
    const char *route, const int ik, const Vector3_Order<double> &kfrac,
    const std::vector<std::complex<double>> &wing_mu_iomega0, const int n_abf,
    const SymmetryKStarMember *member = nullptr)
{
    if (static_cast<int>(wing_mu_iomega0.size()) != n_abf * 3)
        throw std::invalid_argument("Wing_mu k contribution has an invalid size");
    ComplexMatrix wing_mu_k(n_abf, 3);
    for (int mu = 0; mu != n_abf; ++mu)
        for (int alpha = 0; alpha != 3; ++alpha)
            wing_mu_k(mu, alpha) = wing_mu_iomega0[as_size(mu * 3 + alpha)];
    const auto gram = compute_wing_cartesian_gram(wing_mu_k);
    if (member == nullptr)
    {
        global::lib_printf(
            "Wing_mu k Gram (iomega=0): route=%s ik=%d k=(% .12f,% .12f,% .12f)\n",
            route, ik, kfrac.x, kfrac.y, kfrac.z);
    }
    else
    {
        global::lib_printf(
            "Wing_mu k Gram (iomega=0): route=%s ik=%d k=(% .12f,% .12f,% .12f) "
            "spatial_isym=%d time_reversal=%d\n",
            route, ik, kfrac.x, kfrac.y, kfrac.z, member->spatial_isym,
            member->time_reversal ? 1 : 0);
    }
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        global::lib_printf("(%15.8e,%15.8e) (%15.8e,%15.8e) (%15.8e,%15.8e)\n",
                           gram.at(alpha).at(0).real(), gram.at(alpha).at(0).imag(),
                           gram.at(alpha).at(1).real(), gram.at(alpha).at(1).imag(),
                           gram.at(alpha).at(2).real(), gram.at(alpha).at(2).imag());
    }
}

static void print_head_k_contribution(const char *route, const int ik,
                                      const Vector3_Order<double> &kfrac,
                                      const std::array<std::complex<double>, 9> &head_k)
{
    global::lib_printf("Head k matrix (iomega=0): route=%s ik=%d k=(% .12f,% .12f,% .12f)\n",
                       route, ik, kfrac.x, kfrac.y, kfrac.z);
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        global::lib_printf("(%15.8e,%15.8e) (%15.8e,%15.8e) (%15.8e,%15.8e)\n",
                           head_k.at(as_size(alpha * 3)).real(),
                           head_k.at(as_size(alpha * 3)).imag(),
                           head_k.at(as_size(alpha * 3 + 1)).real(),
                           head_k.at(as_size(alpha * 3 + 1)).imag(),
                           head_k.at(as_size(alpha * 3 + 2)).real(),
                           head_k.at(as_size(alpha * 3 + 2)).imag());
    }
}

static bool is_wing_wfc_probe_kpoint(const Vector3_Order<double> &kfrac)
{
    // Probe the Gamma point. A hard-coded 0.625 never occurs on the meshes this
    // diagnostic is used with, so the probe stayed silent on every 2x2x2 and
    // 4x4x4 case even though it was enabled.
    return std::abs(kfrac.x) < 1.0e-10 && std::abs(kfrac.y) < 1.0e-10 &&
           std::abs(kfrac.z) < 1.0e-10;
}

static void print_wing_wfc_probe(const int ik_ibz, const Vector3_Order<double> &k_ibz,
                                 const SymmetryKStarMember &member,
                                 const Vector3_Order<double> &k_bz,
                                 const ComplexMatrix &wfc_bz)
{
    global::lib_printf(
        "Wing WFC probe: ik_ibz=%d k_ibz=(% .12f,% .12f,% .12f) "
        "member_k=(% .12f,% .12f,% .12f) k_bz=(% .12f,% .12f,% .12f) "
        "spatial_isym=%d time_reversal=%d rows=band columns=AO\n",
        ik_ibz, k_ibz.x, k_ibz.y, k_ibz.z, member.k_bz.x, member.k_bz.y, member.k_bz.z,
        k_bz.x, k_bz.y, k_bz.z, member.spatial_isym, member.time_reversal ? 1 : 0);
    for (int iband = 0; iband != wfc_bz.nr; ++iband)
    {
        global::lib_printf("band=%d", iband);
        for (int iao = 0; iao != wfc_bz.nc; ++iao)
            global::lib_printf(" (% .15e,% .15e)", wfc_bz(iband, iao).real(),
                               wfc_bz(iband, iao).imag());
        global::lib_printf("\n");
    }
}

static void print_wing_cmnk_probe(const char *route, const int mu,
                                  const Vector3_Order<double> &kfrac,
                                  const ArrayDesc &desc_nband_nband,
                                  const matrix_m<std::complex<double>> &C_mnk,
                                  const bool debug)
{
    // A BLACS source process holds only its local block, so these numbers depend
    // on the process grid. Keep them out of the default output.
    if (!debug || !is_wing_wfc_probe_kpoint(kfrac) || !desc_nband_nband.is_src()) return;
    // Dump the full matrix once, then one norm line per remaining auxiliary
    // index. Comparing only mu=0 hides whether a difference is in the Cs
    // projection or in the per-mu accumulation.
    if (mu == 0)
    {
        global::lib_printf(
            "Wing C_mnk probe: route=%s mu=%d k=(% .12f,% .12f,% .12f) rows=m columns=n\n",
            route, mu, kfrac.x, kfrac.y, kfrac.z);
        for (int m = 0; m != C_mnk.nr(); ++m)
        {
            global::lib_printf("m=%d", m);
            for (int n = 0; n != C_mnk.nc(); ++n)
                global::lib_printf(" (% .15e,% .15e)", C_mnk(m, n).real(), C_mnk(m, n).imag());
            global::lib_printf("\n");
        }
        return;
    }
    double norm2 = 0.0;
    int nonzero = 0;
    for (int m = 0; m != C_mnk.nr(); ++m)
        for (int n = 0; n != C_mnk.nc(); ++n)
        {
            norm2 += std::norm(C_mnk(m, n));
            if (std::abs(C_mnk(m, n)) > 1.0e-14) ++nonzero;
        }
    global::lib_printf(
        "Wing C_mnk norm: route=%s mu=%d k=(% .12f,% .12f,% .12f) norm=%.15e nonzero=%d\n",
        route, mu, kfrac.x, kfrac.y, kfrac.z, std::sqrt(norm2), nonzero);
}

static void print_wing_cnao_probe(const char *route, const int mu,
                                  const Vector3_Order<double> &kfrac,
                                  const ArrayDesc &desc_nao_nao,
                                  const matrix_m<std::complex<double>> &C_nao_nao,
                                  const bool debug)
{
    if (!debug || mu != 0 || !is_wing_wfc_probe_kpoint(kfrac) || !desc_nao_nao.is_src()) return;
    global::lib_printf(
        "Wing C_nao probe: route=%s mu=%d k=(% .12f,% .12f,% .12f) rows=AO columns=AO\n",
        route, mu, kfrac.x, kfrac.y, kfrac.z);
    for (int row = 0; row != C_nao_nao.nr(); ++row)
    {
        global::lib_printf("ao=%d", row);
        for (int col = 0; col != C_nao_nao.nc(); ++col)
            global::lib_printf(" (% .15e,% .15e)", C_nao_nao(row, col).real(),
                               C_nao_nao(row, col).imag());
        global::lib_printf("\n");
    }
}

std::vector<int> headwing_local_kpoints(const int n_kpoints,
                                        const KPointBlacsParallelContext *kblacs_ctxt)
{
    if (kblacs_ctxt && kblacs_ctxt->is_initialized() && kblacs_ctxt->n_kpoints() == n_kpoints)
    {
        return kblacs_ctxt->kpoints_local();
    }

    std::vector<int> kpoints;
    kpoints.reserve(n_kpoints);
    for (int ik = 0; ik != n_kpoints; ++ik) kpoints.push_back(ik);
    return kpoints;
}

std::vector<int> headwing_local_kpoint_roots(const int n_kpoints,
                                             const KPointBlacsParallelContext *kblacs_ctxt)
{
    if (kblacs_ctxt && kblacs_ctxt->is_initialized() && kblacs_ctxt->n_kpoints() == n_kpoints)
    {
        if (kblacs_ctxt->comm_blacs_h.myid != 0) return {};
        return kblacs_ctxt->kpoints_local();
    }

    std::vector<int> kpoints;
    kpoints.reserve(n_kpoints);
    for (int ik = 0; ik != n_kpoints; ++ik) kpoints.push_back(ik);
    return kpoints;
}

static bool use_matching_kpoint_blacs(const int n_kpoints,
                                      const KPointBlacsParallelContext *kblacs_ctxt)
{
    return kblacs_ctxt && kblacs_ctxt->is_initialized() && kblacs_ctxt->n_kpoints() == n_kpoints;
}

ComplexMatrix rotate_headwing_wfc_to_kstar_member(
    const SymmetryContext &ctx,
    const SymmetryKStarMember &member,
    const std::vector<SpeciesBasisLayout> &wfc_layouts,
    const std::map<atom_t, size_t> &atom_nw,
    const Vector3_Order<double> &k_ibz,
    const ComplexMatrix &wfc_ibz,
    const Vector3_Order<double> *k_bz_target)
{
    const auto rotation = build_symmetry_kspace_rotation_matrix(
        ctx, wfc_layouts, member, atom_nw, k_ibz, member.time_reversal, k_bz_target);
    if (wfc_ibz.nc != rotation.nr || rotation.nr != rotation.nc)
    {
        throw std::runtime_error("headwing WFC rotation dimension mismatch");
    }

    // Time reversal conjugates the spatial phase as well as the coefficients.
    auto wfc_bz = wfc_ibz * rotation;
    if (member.time_reversal) wfc_bz = conj(wfc_bz);
    return wfc_bz;
}

std::array<ComplexMatrix, 2> rotate_headwing_spinor_wfc_to_kstar_member(
    const SymmetryContext &ctx, const SymmetryKStarMember &member,
    const std::vector<SpeciesBasisLayout> &wfc_layouts, const std::map<atom_t, size_t> &atom_nw,
    const Vector3_Order<double> &k_ibz, const std::array<ComplexMatrix, 2> &wfc_ibz,
    const Vector3_Order<double> *k_bz_target)
{
    // Factor the same ket action used by transform_spinor_bilinear. The
    // member records full -> representative, so its resolved spin action
    // already has the inverse direction required here. Keep reciprocal
    // re-gauging outside Theta, as in the four-block Green-function restore.
    const auto op = resolve_symmetry_kstar_member_spin_operation(ctx, member);
    const auto orbital = build_symmetry_kspace_operator_transform_matrix(
        ctx, wfc_layouts, member, atom_nw, k_ibz, false, nullptr);
    const int n_bands = wfc_ibz[0].nr;
    if (n_bands <= 0 || wfc_ibz[0].nc != orbital.nr || orbital.nr != orbital.nc ||
        wfc_ibz[1].nr != n_bands || wfc_ibz[1].nc != orbital.nr)
        throw LIBRPA_RUNTIME_ERROR("head/wing SOC WFC rotation dimension mismatch");

    const auto orbital_transpose = transpose(orbital, false);
    const std::array<ComplexMatrix, 2> spatial{wfc_ibz[0] * orbital_transpose,
                                               wfc_ibz[1] * orbital_transpose};
    const auto &u = op.spin_u;
    std::array<ComplexMatrix, 2> mixed{u[0] * spatial[0] + u[1] * spatial[1],
                                       u[2] * spatial[0] + u[3] * spatial[1]};
    std::array<ComplexMatrix, 2> result;
    if (op.antiunitary)
    {
        result[0] = conj(mixed[1]);
        result[1] = std::complex<double>{-1.0, 0.0} * conj(mixed[0]);
    }
    else
        result = std::move(mixed);

    const auto phases =
        build_symmetry_kstar_member_target_gauge_phases(ctx, member, atom_nw.size(), k_bz_target);
    int offset = 0;
    for (const auto &[atom, n_ao] : atom_nw)
    {
        for (int band = 0; band != n_bands; ++band)
            for (std::size_t ao = 0; ao != n_ao; ++ao)
                for (auto &component : result)
                    component(band, offset + static_cast<int>(ao)) *= phases.at(atom);
        offset += static_cast<int>(n_ao);
    }
    return result;
}

static bool can_use_headwing_single_member_stars(
    const SymmetryContext &ctx, const std::vector<SpeciesBasisLayout> &wfc_layouts,
    const std::vector<Vector3_Order<double>> &kfrac_list,
    const std::map<atom_t, size_t> &atom_nw)
{
    if (!ctx.available || wfc_layouts.empty() || ctx.kstars.size() != kfrac_list.size() ||
        ctx.count_kstar_members() != kfrac_list.size() ||
        !symmetry_species_layouts_match_atom_counts(wfc_layouts, ctx.atom_to_type, atom_nw))
        return false;

    for (const auto &kfrac : kfrac_list)
    {
        const auto &star = find_symmetry_kstar_for_ibz_kpoint(ctx, kfrac);
        if (star.members.size() != 1) return false;
        std::set<atom_t> atoms_covered;
        for (const auto &rotation : star.members.front().atom_rotations)
            atoms_covered.insert(rotation.atom_from);
        for (const auto &[atom, nw] : atom_nw)
        {
            (void)nw;
            if (atoms_covered.count(atom) == 0) return false;
        }
    }
    return true;
}

static void allreduce_head_matrices(std::vector<matrix_m<std::complex<double>>> &head,
                                    const MPI_Comm comm)
{
    for (auto &mat : head)
    {
        if (mat.size() == 0) continue;
        if (mat.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw LIBRPA_RUNTIME_ERROR("head matrix is too large for MPI_Allreduce");
        MPI_Allreduce(MPI_IN_PLACE, mat.ptr(), static_cast<int>(mat.size()), MPI_CXX_DOUBLE_COMPLEX,
                      MPI_SUM, comm);
    }
}

static void allreduce_head_check(
    std::vector<std::array<std::array<std::complex<double>, 3>, 3>> &head_check,
    const MPI_Comm comm)
{
    if (head_check.empty()) return;
    const auto n_elem = head_check.size() * 9;
    if (n_elem > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw LIBRPA_RUNTIME_ERROR("head self-check buffer is too large for MPI_Allreduce");
    MPI_Allreduce(MPI_IN_PLACE, head_check.data(), static_cast<int>(n_elem), MPI_CXX_DOUBLE_COMPLEX,
                  MPI_SUM, comm);
}

std::array<ComplexMatrix, 3> rotate_headwing_velocity_to_kstar_member(
    const SymmetryContext &ctx, const SymmetryKStarMember &member,
    const std::array<ComplexMatrix, 3> &v_band_ibz, const int n_bands,
    const bool use_time_reversal)
{
    for (int alpha = 0; alpha < 3; ++alpha)
    {
        if (v_band_ibz[alpha].nr != n_bands || v_band_ibz[alpha].nc != n_bands)
            throw std::runtime_error(
                "rotate_headwing_velocity: band velocity shape mismatch with eigenvectors");
    }

    std::array<ComplexMatrix, 3> v_band_rot;
    for (int alpha = 0; alpha < 3; ++alpha)
    {
        v_band_rot[alpha] = v_band_ibz[alpha];
        if (use_time_reversal)
        {
            for (int i = 0; i < n_bands; ++i)
                for (int j = 0; j < n_bands; ++j)
                    v_band_rot[alpha](i, j) = std::conj(v_band_ibz[alpha](i, j));
        }
    }

    const int spatial_isym = member.spatial_isym;
    if (spatial_isym < 0 || spatial_isym >= static_cast<int>(ctx.rspace_operations.size()))
        throw std::runtime_error("rotate_headwing_velocity: invalid symmetry index");
    const auto &operation = ctx.rspace_operations.at(spatial_isym);
    const Matrix3 cartesian_rotation =
        (preserves_lattice_metric(operation.rotation, ctx.lattice_vectors, 1e-6)
             ? fractional_rotation_to_cartesian(operation, ctx.lattice_vectors)
             : operation.rotation)
            .Inverse();
    const std::array<std::array<double, 3>, 3> cartesian_rotation_values{{
        {cartesian_rotation.e11, cartesian_rotation.e12, cartesian_rotation.e13},
        {cartesian_rotation.e21, cartesian_rotation.e22, cartesian_rotation.e23},
        {cartesian_rotation.e31, cartesian_rotation.e32, cartesian_rotation.e33},
    }};
    const double trs_sign = use_time_reversal ? -1.0 : 1.0;

    std::array<ComplexMatrix, 3> v_band_bz;
    for (int alpha = 0; alpha < 3; ++alpha) v_band_bz[alpha].create(n_bands, n_bands);
    for (int alpha_out = 0; alpha_out < 3; ++alpha_out)
    {
        for (int alpha_in = 0; alpha_in < 3; ++alpha_in)
        {
            const std::complex<double> coeff =
                trs_sign * cartesian_rotation_values.at(alpha_out).at(alpha_in);
            if (std::abs(coeff) < 1.e-15) continue;
            v_band_bz[alpha_out] += coeff * v_band_rot[alpha_in];
        }
    }
    return v_band_bz;
}

std::array<ComplexMatrix, 3> direct_full_bz_velocity_for_kstar_member(
    const velocity_matrix_t &velocity_full, const std::vector<std::vector<int>> &member_source_ik,
    const int ispin, const int ik_ibz, const std::size_t imember)
{
    if (ispin < 0 || ispin >= static_cast<int>(velocity_full.size()) || ik_ibz < 0 ||
        ik_ibz >= static_cast<int>(member_source_ik.size()) ||
        imember >= member_source_ik[ik_ibz].size())
    {
        throw std::runtime_error("direct_full_bz_velocity: invalid spin or k-star member index");
    }
    const int ik_source = member_source_ik[ik_ibz][imember];
    if (ik_source < 0 || ik_source >= static_cast<int>(velocity_full[ispin].size()) ||
        velocity_full[ispin][ik_source].size() != 3)
    {
        throw std::runtime_error("direct_full_bz_velocity: invalid PyATB full-BZ velocity entry");
    }
    return {velocity_full[ispin][ik_source][0], velocity_full[ispin][ik_source][1],
            velocity_full[ispin][ik_source][2]};
}

const ComplexMatrix &direct_full_bz_wfc_for_kstar_member(
    const MeanField &wfc_full, const std::vector<std::vector<int>> &member_source_ik,
    const int ispin, const int ispinor, const int ik_ibz, const std::size_t imember)
{
    if (ik_ibz < 0 || ik_ibz >= static_cast<int>(member_source_ik.size()) ||
        imember >= member_source_ik[ik_ibz].size())
    {
        throw std::runtime_error("direct_full_bz_wfc: invalid k-star member index");
    }
    const int ik_source = member_source_ik[ik_ibz][imember];
    const auto *wfc = wfc_full.find_wfc(ispin, ispinor, ik_source);
    if (wfc == nullptr || wfc->nr != wfc_full.get_n_states() ||
        wfc->nc != wfc_full.get_n_aos())
    {
        throw std::runtime_error("direct_full_bz_wfc: invalid PyATB full-BZ eigenvector entry");
    }
    return *wfc;
}

ComplexMatrix localize_direct_full_bz_wfc(const ComplexMatrix &wfc_full,
                                          const ArrayDesc &desc_wfc)
{
    if (!desc_wfc.is_initialized() || wfc_full.nr != desc_wfc.n() ||
        wfc_full.nc != desc_wfc.m())
    {
        throw std::runtime_error("direct full-BZ WFC descriptor is inconsistent");
    }

    ComplexMatrix wfc_local(desc_wfc.n_loc(), desc_wfc.m_loc(), false);
    for (int jloc = 0; jloc != desc_wfc.n_loc(); ++jloc)
    {
        const int iband = desc_wfc.indx_l2g_c(jloc);
        for (int iloc = 0; iloc != desc_wfc.m_loc(); ++iloc)
        {
            const int iao = desc_wfc.indx_l2g_r(iloc);
            wfc_local(jloc, iloc) = wfc_full(iband, iao);
        }
    }
    return wfc_local;
}

static std::vector<int> build_headwing_atom_offsets(const std::map<atom_t, size_t>& atom_nw)
{
    std::vector<int> offsets(atom_nw.size() + 1, 0);
    int running = 0;
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        const auto iter = atom_nw.find(static_cast<atom_t>(atom));
        if (iter == atom_nw.end())
            throw std::runtime_error("headwing AO rotation atom_nw is not contiguous");
        offsets[atom] = running;
        running += static_cast<int>(iter->second);
    }
    offsets.back() = running;
    return offsets;
}

static Vector3_Order<int> headwing_equivalent_kpoint_shift(
    const Vector3_Order<double>& k_source, const Vector3_Order<double>& k_target)
{
    const Vector3_Order<double> k_shift{k_target.x - k_source.x,
                                        k_target.y - k_source.y,
                                        k_target.z - k_source.z};
    if (!nearly_integer_vector(k_shift, 1.e-5))
        throw std::runtime_error("headwing AO rotation got non-equivalent full-k targets");
    return round_to_integer_vector(k_shift);
}

static std::complex<double> headwing_reciprocal_gauge_phase(
    const SymmetryContext& ctx,
    const Vector3_Order<int>& k_shift,
    const atom_t atom)
{
    const auto coord_iter = ctx.input_coord_frac.find(atom);
    if (coord_iter == ctx.input_coord_frac.end())
        throw std::runtime_error("headwing AO rotation missing target-gauge coordinate");
    const Vector3_Order<double> tau{coord_iter->second};
    const double phase_arg =
        TWO_PI * (static_cast<double>(k_shift.x) * tau.x
                  + static_cast<double>(k_shift.y) * tau.y
                  + static_cast<double>(k_shift.z) * tau.z);
    return {std::cos(phase_arg), std::sin(phase_arg)};
}

struct HeadwingAoRotationBlocks
{
    std::vector<int> offsets;
    std::vector<ComplexMatrix> blocks;
};

static HeadwingAoRotationBlocks build_symmetry_ao_bloch_rotation_blocks(
    const SymmetryContext& ctx, const SymmetryKStarMember& member,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const std::map<atom_t, size_t>& atom_nw, const Vector3_Order<double>& k_ibz,
    const Vector3_Order<double>* k_bz_target)
{
    HeadwingAoRotationBlocks result;
    result.offsets = build_headwing_atom_offsets(atom_nw);

    std::vector<const SymmetryKAtomRotation*> rotations_by_from(atom_nw.size(), nullptr);
    std::vector<bool> visited_to(atom_nw.size(), false);
    for (const auto& atom_rotation : member.atom_rotations)
    {
        if (atom_rotation.atom_from < 0 || atom_rotation.atom_from >= static_cast<int>(atom_nw.size())
            || atom_rotation.atom_to < 0 || atom_rotation.atom_to >= static_cast<int>(atom_nw.size()))
            throw std::runtime_error("headwing AO rotation atom mapping is out of range");
        rotations_by_from[static_cast<std::size_t>(atom_rotation.atom_from)] = &atom_rotation;
        visited_to[static_cast<std::size_t>(atom_rotation.atom_to)] = true;
    }
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        if (rotations_by_from[atom] == nullptr)
            throw std::runtime_error("headwing AO rotations do not cover every atom");
        if (!visited_to[atom])
            throw std::runtime_error("headwing AO atom mapping is not a full permutation");
    }

    if (member.spatial_isym < 0
        || member.spatial_isym >= static_cast<int>(ctx.rspace_operations.size()))
        throw std::runtime_error("headwing AO rotation uses an invalid symmetry index");

    result.blocks.resize(atom_nw.size());
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        const auto* atom_rotation = rotations_by_from[atom];
        const auto& layout =
            get_symmetry_species_layout(wfc_layouts, atom_rotation->atom_type);
        result.blocks[atom] =
            build_symmetry_rotation_matrix(layout, atom_rotation->bloch_rsh_rotations);
    }

    const bool apply_target_gauge = (k_bz_target != nullptr);
    std::vector<std::complex<double>> atom_target_phases(atom_nw.size(), {1.0, 0.0});
    if (apply_target_gauge)
    {
        const auto k_shift = headwing_equivalent_kpoint_shift(member.k_bz, *k_bz_target);
        for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
            atom_target_phases[atom] =
                headwing_reciprocal_gauge_phase(ctx, k_shift, static_cast<atom_t>(atom));
    }

    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        if (apply_target_gauge) result.blocks[atom] *= atom_target_phases[atom];
    }
    (void)k_ibz;
    return result;
}

static ComplexMatrix build_symmetry_ao_bloch_rotation_matrix_full(
    const SymmetryContext& ctx, const SymmetryKStarMember& member,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const std::map<atom_t, size_t>& atom_nw, const Vector3_Order<double>& k_ibz,
    const Vector3_Order<double>* k_bz_target)
{
    const auto rotation = build_symmetry_ao_bloch_rotation_blocks(
        ctx, member, wfc_layouts, atom_nw, k_ibz, k_bz_target);
    const int nao_total = rotation.offsets.back();
    ComplexMatrix M_full(nao_total, nao_total);
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        const auto off = rotation.offsets[atom];
        const auto n_ao = static_cast<int>(atom_nw.at(static_cast<atom_t>(atom)));
        const auto &block = rotation.blocks[atom];
        for (int row = 0; row < n_ao; ++row)
            for (int col = 0; col < n_ao; ++col)
                M_full(off + row, off + col) = block(row, col);
    }
    return M_full;
}

static void fill_symmetry_ao_bloch_rotation_matrix_local(
    matrix_m<std::complex<double>> &M_local, const ArrayDesc &desc_M,
    const SymmetryContext& ctx, const SymmetryKStarMember& member,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const std::map<atom_t, size_t>& atom_nw, const Vector3_Order<double>& k_ibz,
    const Vector3_Order<double>* k_bz_target)
{
    const auto rotation = build_symmetry_ao_bloch_rotation_blocks(
        ctx, member, wfc_layouts, atom_nw, k_ibz, k_bz_target);
    if (desc_M.m() != rotation.offsets.back() || desc_M.n() != rotation.offsets.back())
        throw std::runtime_error("headwing AO rotation descriptor has inconsistent dimensions");
    M_local.zero_out();
    for (std::size_t atom = 0; atom < atom_nw.size(); ++atom)
    {
        const int off = rotation.offsets[atom];
        const int n_ao = static_cast<int>(atom_nw.at(static_cast<atom_t>(atom)));
        const auto &block = rotation.blocks[atom];
        for (int row = 0; row != n_ao; ++row)
        {
            const int iloc = desc_M.indx_g2l_r(off + row);
            if (iloc < 0) continue;
            for (int col = 0; col != n_ao; ++col)
            {
                const int jloc = desc_M.indx_g2l_c(off + col);
                if (jloc >= 0) M_local(iloc, jloc) = block(row, col);
            }
        }
    }
}

static std::vector<std::vector<ComplexMatrix>> rotate_headwing_wfc_symmetry_kblacs(
    const MeanField &mf, const int source_ik, const ArrayDesc &desc_wfc_src,
    const BlacsCtxtHandler &blacs_h, const SymmetryContext& ctx,
    const SymmetryKStarMember& member,
    const std::vector<SpeciesBasisLayout>& wfc_layouts,
    const std::map<atom_t, size_t>& atom_nw, const Vector3_Order<double>& k_ibz,
    const Vector3_Order<double>* k_bz_target)
{
    const int n_aos = mf.get_n_aos();
    const int n_states = mf.get_n_states();
    if (!desc_wfc_src.is_initialized() || desc_wfc_src.m() != n_aos ||
        desc_wfc_src.n() != n_states || desc_wfc_src.ictxt() != blacs_h.ictxt)
        throw std::runtime_error("symmetric headwing source wave-function descriptor is invalid");

    const int expected_block_ao =
        get_capped_blacs_block_size(n_aos, wfc_gemm_block_size_opt, blacs_h);
    const int expected_block_band =
        get_capped_blacs_block_size(n_states, wfc_gemm_block_size_opt, blacs_h);
    if (desc_wfc_src.mb() != expected_block_ao ||
        desc_wfc_src.nb() != expected_block_band)
        throw std::runtime_error(
            "symmetric headwing wave functions do not use the permanent capped layout");
    const int block_ao = desc_wfc_src.mb();
    ArrayDesc desc_M_opt(blacs_h);
    desc_M_opt.init(n_aos, n_aos, block_ao, block_ao, 0, 0);
    auto M_opt = init_local_mat<std::complex<double>>(desc_M_opt, MAJOR::COL);
    fill_symmetry_ao_bloch_rotation_matrix_local(
        M_opt, desc_M_opt, ctx, member, wfc_layouts, atom_nw, k_ibz, k_bz_target);

    std::vector<std::vector<ComplexMatrix>> result(mf.get_n_spins());
    std::vector<std::complex<double>> dummy(1, {0.0, 0.0});
    const std::size_t source_size =
        static_cast<std::size_t>(desc_wfc_src.m_loc()) * desc_wfc_src.n_loc();
    for (int ispin = 0; ispin != mf.get_n_spins(); ++ispin)
    {
        result[ispin].resize(mf.get_n_spinor());
        for (int ispinor = 0; ispinor != mf.get_n_spinor(); ++ispinor)
        {
            const auto *wfc_ibz = mf.find_wfc(ispin, ispinor, source_ik);
            const int bad_local =
                (source_size > 0 && wfc_ibz == nullptr) ||
                (wfc_ibz != nullptr &&
                 static_cast<std::size_t>(wfc_ibz->size) != source_size);
            int bad = 0;
            MPI_Allreduce(&bad_local, &bad, 1, MPI_INT, MPI_MAX, blacs_h.comm());
            if (bad)
                throw std::runtime_error(
                    "symmetric headwing local wave-function block is inconsistent");

            const auto *wfc_ibz_ptr =
                wfc_ibz == nullptr ? dummy.data() : wfc_ibz->c;
            auto &wfc_bz = result[ispin][ispinor];
            wfc_bz.create(desc_wfc_src.n_loc(), desc_wfc_src.m_loc(), false);
            ScalapackConnector::pgemm_f(
                'C', 'N', n_aos, n_states, n_aos, 1.0, M_opt.ptr(), 1, 1,
                desc_M_opt.desc, wfc_ibz_ptr, 1, 1, desc_wfc_src.desc, 0.0,
                wfc_bz.c == nullptr ? dummy.data() : wfc_bz.c, 1, 1,
                desc_wfc_src.desc);
        }
    }
    return result;
}

void initialize_velocity_matrix(velocity_matrix_t &velocity, const int n_spins,
                                const int n_kpoints, const int n_states)
{
    velocity.clear();
    velocity.resize(n_spins);
    for (int ispin = 0; ispin != n_spins; ++ispin)
    {
        velocity[ispin].resize(n_kpoints);
        for (int ik = 0; ik != n_kpoints; ++ik)
        {
            velocity[ispin][ik].resize(3);
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                velocity[ispin][ik][alpha].create(n_states, n_states);
            }
        }
    }
}

std::vector<int> map_kpoints_by_coordinates(
    const std::vector<Vector3_Order<double>> &target_kpoints,
    const std::vector<Vector3_Order<double>> &source_kpoints, const double tolerance)
{
    const auto periodic_abs_delta = [](const double lhs, const double rhs) {
        const double diff = lhs - rhs;
        return std::abs(diff - std::round(diff));
    };

    std::vector<int> target_to_source;
    target_to_source.reserve(target_kpoints.size());

    std::vector<char> used(source_kpoints.size(), 0);
    for (std::size_t itarget = 0; itarget != target_kpoints.size(); ++itarget)
    {
        int matched_source = -1;
        for (std::size_t isource = 0; isource != source_kpoints.size(); ++isource)
        {
            if (used[isource]) continue;
            const auto &lhs = target_kpoints[itarget];
            const auto &rhs = source_kpoints[isource];
            if (periodic_abs_delta(lhs.x, rhs.x) <= tolerance &&
                periodic_abs_delta(lhs.y, rhs.y) <= tolerance &&
                periodic_abs_delta(lhs.z, rhs.z) <= tolerance)
            {
                matched_source = static_cast<int>(isource);
                break;
            }
        }
        if (matched_source < 0)
        {
            std::ostringstream oss;
            oss << "Failed to map target k-point " << itarget + 1
                << " to the source k-point list";
            throw std::runtime_error(oss.str());
        }
        used[matched_source] = 1;
        target_to_source.emplace_back(matched_source);
    }

    return target_to_source;
}

std::vector<std::vector<int>> map_symmetry_kstar_members_to_source_kpoints(
    const SymmetryContext &ctx, const std::vector<Vector3_Order<double>> &ibz_kpoints,
    const std::vector<Vector3_Order<double>> &source_kpoints, const double tolerance)
{
    std::vector<std::size_t> member_offsets;
    member_offsets.reserve(ibz_kpoints.size() + 1);
    member_offsets.emplace_back(0);
    std::vector<Vector3_Order<double>> member_kpoints;
    for (const auto &k_ibz : ibz_kpoints)
    {
        const auto &star = find_symmetry_kstar_for_ibz_kpoint(ctx, k_ibz);
        if (star.members.empty())
            throw std::runtime_error("symmetry k-star has no members for full-BZ velocity");
        for (const auto &member : star.members) member_kpoints.emplace_back(member.k_bz);
        member_offsets.emplace_back(member_kpoints.size());
    }

    const auto member_source_indices =
        map_kpoints_by_coordinates(member_kpoints, source_kpoints, tolerance);
    std::vector<std::vector<int>> source_indices(ibz_kpoints.size());
    for (std::size_t ik = 0; ik != ibz_kpoints.size(); ++ik)
    {
        const auto begin = member_offsets[ik];
        const auto end = member_offsets[ik + 1];
        source_indices[ik].assign(member_source_indices.begin() + begin,
                                  member_source_indices.begin() + end);
    }
    return source_indices;
}

std::vector<double> interpolate_dielec_func(int option, const std::vector<double> &frequencies_in,
                                            const std::vector<double> &df_in,
                                            const std::vector<double> &frequencies_target)
{
    using librpa_int::DoubleHavriliakNegami;
    std::vector<double> df_target;

    switch (option)
    {
        case 5: /* Direct input data, with an s-subspace head in Wc. */
        case 0: /* No extrapolation, copy the input data to target */
        {
            assert(frequencies_in.size() == frequencies_target.size());
            df_target = df_in;
            break;
        }
        case 1: /* Use spline interpolation */
        {
            df_target = librpa_int::interp_cubic_spline(frequencies_in, df_in, frequencies_target);
            break;
        }
        case 2: /* Use dielectric model for fitting */
        {
            librpa_int::LevMarqFitting levmarq;
            // use double-dispersion Havriliak-Negami model
            // initialize the parameters as 1.0
            std::vector<double> pars(DoubleHavriliakNegami::d_npar, 1);
            pars[0] = pars[4] = df_in[0];
            df_target =
                levmarq.fit_eval(pars, frequencies_in, df_in, DoubleHavriliakNegami::func_imfreq,
                                 DoubleHavriliakNegami::grad_imfreq, frequencies_target);
            break;
        }
        default:
            throw LIBRPA_RUNTIME_ERROR("Unsupported value for option");
    }

    return df_target;
}

double strict_2d_head_prefactor(const double inplane_cell_area)
{
    if (!(inplane_cell_area > 0.0) || !std::isfinite(inplane_cell_area))
        throw std::logic_error("strict 2D head/wing requires a positive finite in-plane area");
    return TWO_PI / inplane_cell_area;
}

double strict_2d_wing_prefactor(const double inplane_cell_area)
{
    return std::sqrt(strict_2d_head_prefactor(inplane_cell_area));
}

double strict_2d_physical_q(const double internal_q) { return TWO_PI * internal_q; }

double strict_2d_physical_gamma_cell_area(const double internal_gamma_cell_area)
{
    return TWO_PI * TWO_PI * internal_gamma_cell_area;
}

namespace
{

std::complex<double> strict_2d_radial_series(const std::complex<double> &a, const double qmax,
                                             const int initial_power)
{
    std::complex<double> term = std::pow(qmax, initial_power) / static_cast<double>(initial_power);
    std::complex<double> sum = term;
    for (int n = 0; n != 12; ++n)
    {
        term *= -a * qmax * static_cast<double>(initial_power + n) /
                static_cast<double>(initial_power + n + 1);
        sum += term;
    }
    return sum;
}

void validate_strict_2d_radial_inputs(const std::complex<double> &a, const double qmax)
{
    if (!(qmax >= 0.0) || !std::isfinite(qmax) || !std::isfinite(a.real()) ||
        !std::isfinite(a.imag()))
        throw std::logic_error("strict 2D radial average requires finite a and non-negative qmax");
}

}  // namespace

std::complex<double> strict_2d_radial_i0(const std::complex<double> &a, const double qmax)
{
    validate_strict_2d_radial_inputs(a, qmax);
    const auto x = a * qmax;
    if (std::abs(x) < 1.0e-3) return strict_2d_radial_series(a, qmax, 2);
    return (x - std::log(1.0 + x)) / (a * a);
}

std::complex<double> strict_2d_radial_i1(const std::complex<double> &a, const double qmax)
{
    validate_strict_2d_radial_inputs(a, qmax);
    const auto x = a * qmax;
    if (std::abs(x) < 1.0e-3) return strict_2d_radial_series(a, qmax, 3);
    return (0.5 * x * x - x + std::log(1.0 + x)) / (a * a * a);
}

std::complex<double> strict_2d_radial_log_integral(const std::complex<double> &a,
                                                   const double qmax)
{
    validate_strict_2d_radial_inputs(a, qmax);
    validate_strict_2d_screening_denominator(a, qmax);
    const auto x = a * qmax;
    if (std::abs(x) < 1.0e-3)
    {
        auto term = a * std::pow(qmax, 3) / 3.0;
        auto sum = term;
        for (int n = 1; n != 13; ++n)
        {
            term *= -x * static_cast<double>(n * (n + 2)) /
                    static_cast<double>((n + 1) * (n + 3));
            sum += term;
        }
        return sum;
    }
    return 0.5 * qmax * qmax * std::log(1.0 + x) -
           0.5 * a * strict_2d_radial_i1(a, qmax);
}

std::complex<double> strict_2d_schur_coefficient(const matrix_m<std::complex<double>> &lind,
                                                 const double qx, const double qy)
{
    if (lind.nr() != 3 || lind.nc() != 3)
        throw std::logic_error("strict 2D Schur coefficient expects a 3x3 matrix");
    const auto directional_lind =
        qx * (qx * lind(0, 0) + qy * lind(0, 1)) + qy * (qx * lind(1, 0) + qy * lind(1, 1));
    return directional_lind - (qx * qx + qy * qy);
}

void validate_strict_2d_screening_denominator(const std::complex<double> &a, const double qmax)
{
    validate_strict_2d_radial_inputs(a, qmax);
    const auto boundary_denominator = 1.0 + a * qmax;
    if (!(boundary_denominator.real() > 0.0))
    {
        std::ostringstream oss;
        oss << "strict 2D screening denominator leaves the physical branch: 1+a*qmax="
            << boundary_denominator;
        throw std::logic_error(oss.str());
    }
}

void validate_strict_2d_gw_coulomb_choices(const bool strict_2d_headwing_active,
                                           const bool use_fullcoul_eps, const bool use_fullcoul_wc)
{
    if (!strict_2d_headwing_active) return;
    if (!use_fullcoul_eps)
        throw std::logic_error(
            "strict 2D head/wing requires full Coulomb for the dielectric basis");
    if (!use_fullcoul_wc)
        throw std::logic_error(
            "strict 2D head/wing requires full Coulomb external legs at finite q");
}

namespace
{

void validate_strict_2d_wc_shapes(const matrix_m<std::complex<double>> &body_inv,
                                  const matrix_m<std::complex<double>> &bw_direction,
                                  const matrix_m<std::complex<double>> &wb_direction,
                                  const matrix_m<std::complex<double>> &regular_body_sqrt)
{
    const int nbody = body_inv.nr();
    if (nbody < 1 || body_inv.nc() != nbody || bw_direction.nr() != nbody ||
        bw_direction.nc() != 1 || wb_direction.nr() != 1 || wb_direction.nc() != nbody ||
        regular_body_sqrt.nr() != nbody || regular_body_sqrt.nc() != nbody)
        throw std::logic_error("strict 2D Wc block dimensions are inconsistent");
}

matrix_m<std::complex<double>> apply_strict_2d_regular_body_legs(
    const matrix_m<std::complex<double>> &regular_body_sqrt,
    const matrix_m<std::complex<double>> &body_response)
{
    return regular_body_sqrt * body_response * regular_body_sqrt;
}

}  // namespace

matrix_m<std::complex<double>> strict_2d_wc_blocks_at_q(
    const matrix_m<std::complex<double>> &body_inv,
    const matrix_m<std::complex<double>> &bw_direction,
    const matrix_m<std::complex<double>> &wb_direction, const std::complex<double> &schur_a,
    const matrix_m<std::complex<double>> &regular_body_sqrt, const double q)
{
    validate_strict_2d_wc_shapes(body_inv, bw_direction, wb_direction, regular_body_sqrt);
    if (!(q > 0.0) || !std::isfinite(q))
        throw std::logic_error("strict 2D finite-q Wc requires a positive finite q");
    validate_strict_2d_screening_denominator(schur_a, q);

    const int nbody = body_inv.nr();
    const auto denominator = 1.0 + schur_a * q;
    matrix_m<std::complex<double>> result(nbody + 1, nbody + 1, MAJOR::COL);
    result(0, 0) = -TWO_PI * schur_a / denominator;

    matrix_m<std::complex<double>> body_response = body_inv.copy();
    for (int i = 0; i != nbody; ++i)
    {
        body_response(i, i) -= 1.0;
        for (int j = 0; j != nbody; ++j)
            body_response(i, j) += q * bw_direction(i, 0) * wb_direction(0, j) / denominator;
    }
    const auto wc_body = apply_strict_2d_regular_body_legs(regular_body_sqrt, body_response);

    const auto wing_prefactor = -std::sqrt(TWO_PI) / denominator;
    for (int i = 0; i != nbody; ++i)
    {
        std::complex<double> body_head = 0.0;
        std::complex<double> head_body = 0.0;
        for (int k = 0; k != nbody; ++k)
        {
            body_head += regular_body_sqrt(i, k) * bw_direction(k, 0);
            head_body += wb_direction(0, k) * regular_body_sqrt(k, i);
        }
        result(i + 1, 0) = wing_prefactor * body_head;
        result(0, i + 1) = wing_prefactor * head_body;
        for (int j = 0; j != nbody; ++j) result(i + 1, j + 1) = wc_body(i, j);
    }
    return result;
}

matrix_m<std::complex<double>> metallic_static_2d_wc_blocks_at_q(
    const matrix_m<std::complex<double>> &body_inv,
    const matrix_m<std::complex<double>> &static_intraband_wing,
    const matrix_m<std::complex<double>> &bw_cart,
    const matrix_m<std::complex<double>> &wb_cart,
    const matrix_m<std::complex<double>> &regular_schur,
    const std::complex<double> kappa1_lambda, const double qhat_x, const double qhat_y,
    const double q_physical)
{
    const int nbody = body_inv.nr();
    if (nbody < 1 || body_inv.nc() != nbody || static_intraband_wing.nr() != nbody ||
        static_intraband_wing.nc() != 1 || bw_cart.nr() != nbody || bw_cart.nc() != 3 ||
        wb_cart.nr() != 3 || wb_cart.nc() != nbody || regular_schur.nr() != 3 ||
        regular_schur.nc() != 3)
        throw std::logic_error("metallic static 2D Wc block dimensions are inconsistent");
    if (!(q_physical > 0.0) || !std::isfinite(q_physical) ||
        std::abs(qhat_x * qhat_x + qhat_y * qhat_y - 1.0) > 1.0e-10)
        throw std::logic_error("metallic static 2D Wc requires a unit in-plane q direction");
    if (!std::isfinite(kappa1_lambda.real()) || !std::isfinite(kappa1_lambda.imag()))
        throw std::logic_error("metallic static 2D Wc requires a finite screening coefficient");

    matrix_m<std::complex<double>> body_inv_static(nbody, 1, MAJOR::COL);
    matrix_m<std::complex<double>> static_adjoint_body_inv(1, nbody, MAJOR::COL);
    for (int i = 0; i != nbody; ++i)
    {
        std::complex<double> left = 0.0;
        for (int j = 0; j != nbody; ++j)
            left += body_inv(i, j) * static_intraband_wing(j, 0);
        body_inv_static(i, 0) = left;

        std::complex<double> right = 0.0;
        for (int j = 0; j != nbody; ++j)
            right += std::conj(static_intraband_wing(j, 0)) * body_inv(j, i);
        static_adjoint_body_inv(0, i) = right;
    }

    std::complex<double> schur_qminus1 = kappa1_lambda;
    for (int i = 0; i != nbody; ++i)
        schur_qminus1 -= std::conj(static_intraband_wing(i, 0)) * body_inv_static(i, 0);

    const std::array<double, 3> qhat{qhat_x, qhat_y, 0.0};
    std::complex<double> schur_q0_direction = 1.0;
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        std::complex<double> left = 0.0;
        std::complex<double> right = 0.0;
        for (int i = 0; i != nbody; ++i)
        {
            left += std::conj(static_intraband_wing(i, 0)) * bw_cart(i, alpha);
            right += wb_cart(alpha, i) * static_intraband_wing(i, 0);
        }
        schur_q0_direction -= qhat[as_size(alpha)] * (left + right);
    }

    std::complex<double> regular_direction = 0.0;
    for (int alpha = 0; alpha != 3; ++alpha)
        for (int beta = 0; beta != 3; ++beta)
            regular_direction += qhat[as_size(alpha)] * regular_schur(alpha, beta) *
                                 qhat[as_size(beta)];
    const auto denominator = schur_qminus1 + schur_q0_direction * q_physical +
                             regular_direction * q_physical * q_physical;
    if (std::abs(denominator) <= std::numeric_limits<double>::min())
        throw std::runtime_error("metallic static 2D Wc Schur denominator is singular");

    std::vector<std::complex<double>> u(as_size(nbody));
    std::vector<std::complex<double>> v(as_size(nbody));
    for (int i = 0; i != nbody; ++i)
    {
        u[as_size(i)] = body_inv_static(i, 0) +
                        q_physical * (bw_cart(i, 0) * qhat_x + bw_cart(i, 1) * qhat_y);
        v[as_size(i)] = static_adjoint_body_inv(0, i) +
                        q_physical * (wb_cart(0, i) * qhat_x + wb_cart(1, i) * qhat_y);
    }

    matrix_m<std::complex<double>> result(nbody + 1, nbody + 1, MAJOR::COL);
    result(0, 0) = TWO_PI * (1.0 / denominator - 1.0 / q_physical);
    const auto wing_prefactor = -std::sqrt(TWO_PI) / denominator;
    for (int i = 0; i != nbody; ++i)
    {
        result(i + 1, 0) = wing_prefactor * u[as_size(i)];
        result(0, i + 1) = wing_prefactor * v[as_size(i)];
        for (int j = 0; j != nbody; ++j)
            result(i + 1, j + 1) = body_inv(i, j) - (i == j ? 1.0 : 0.0) +
                                    u[as_size(i)] * v[as_size(j)] / denominator;
    }
    return result;
}

matrix_m<std::complex<double>> strict_2d_average_wc_coulomb_basis(
    const matrix_m<std::complex<double>> &body_inv, const matrix_m<std::complex<double>> &bw_cart,
    const matrix_m<std::complex<double>> &wb_cart, const matrix_m<std::complex<double>> &lind,
    const matrix_m<std::complex<double>> &regular_body_sqrt, const std::vector<double> &qx,
    const std::vector<double> &qy, const std::vector<double> &weights,
    const std::vector<double> &qmax, const double gamma_area)
{
    const int nbody = body_inv.nr();
    matrix_m<std::complex<double>> bw_direction(nbody, 1, MAJOR::COL);
    matrix_m<std::complex<double>> wb_direction(1, nbody, MAJOR::COL);
    validate_strict_2d_wc_shapes(body_inv, bw_direction, wb_direction, regular_body_sqrt);
    if (bw_cart.nr() != nbody || bw_cart.nc() != 3 || wb_cart.nr() != 3 || wb_cart.nc() != nbody ||
        lind.nr() != 3 || lind.nc() != 3 || qx.size() != qy.size() || qx.size() != weights.size() ||
        qx.size() != qmax.size() || qx.empty())
        throw std::logic_error("strict 2D Wc average dimensions are inconsistent");
    if (!(gamma_area > 0.0) || !std::isfinite(gamma_area))
        throw std::logic_error("strict 2D Wc average requires a positive finite Gamma-cell area");

    matrix_m<std::complex<double>> average(nbody + 1, nbody + 1, MAJOR::COL);
    matrix_m<std::complex<double>> body_average(nbody, nbody, MAJOR::COL);
    for (std::size_t idir = 0; idir != qx.size(); ++idir)
    {
        const auto a = strict_2d_schur_coefficient(lind, qx[idir], qy[idir]);
        validate_strict_2d_screening_denominator(a, qmax[idir]);
        const auto i0 = strict_2d_radial_i0(a, qmax[idir]);
        const auto i1 = strict_2d_radial_i1(a, qmax[idir]);
        const double area_weight = weights[idir] / gamma_area;
        average(0, 0) += area_weight * (-TWO_PI * a * i0);

        for (int i = 0; i != nbody; ++i)
        {
            bw_direction(i, 0) = bw_cart(i, 0) * qx[idir] + bw_cart(i, 1) * qy[idir];
            wb_direction(0, i) = wb_cart(0, i) * qx[idir] + wb_cart(1, i) * qy[idir];
        }
        for (int i = 0; i != nbody; ++i)
        {
            std::complex<double> body_head = 0.0;
            std::complex<double> head_body = 0.0;
            for (int k = 0; k != nbody; ++k)
            {
                body_head += regular_body_sqrt(i, k) * bw_direction(k, 0);
                head_body += wb_direction(0, k) * regular_body_sqrt(k, i);
            }
            average(i + 1, 0) += area_weight * (-std::sqrt(TWO_PI) * body_head * i0);
            average(0, i + 1) += area_weight * (-std::sqrt(TWO_PI) * head_body * i0);
            for (int j = 0; j != nbody; ++j)
            {
                const auto constant = body_inv(i, j) - (i == j ? 1.0 : 0.0);
                body_average(i, j) += area_weight * (constant * qmax[idir] * qmax[idir] / 2.0 +
                                                     bw_direction(i, 0) * wb_direction(0, j) * i1);
            }
        }
    }

    const auto wc_body = apply_strict_2d_regular_body_legs(regular_body_sqrt, body_average);
    for (int i = 0; i != nbody; ++i)
        for (int j = 0; j != nbody; ++j) average(i + 1, j + 1) = wc_body(i, j);
    return average;
}

double strict_2d_inplane_cell_area(const PeriodicBoundaryData &pbc)
{
    const auto &a = pbc.latvec;
    const double cx = a.e12 * a.e23 - a.e13 * a.e22;
    const double cy = a.e13 * a.e21 - a.e11 * a.e23;
    const double cz = a.e11 * a.e22 - a.e12 * a.e21;
    const double area = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (!(area > 0.0) || !std::isfinite(area))
        throw std::logic_error("strict 2D head/wing requires a finite in-plane cell area");
    return area;
}

Strict2dCoulombHeadNormalization strict_2d_coulomb_head_normalization(
    const PeriodicBoundaryData &pbc, const double auxiliary_monopole_norm_squared)
{
    if (!(auxiliary_monopole_norm_squared > 0.0) ||
        !std::isfinite(auxiliary_monopole_norm_squared))
        throw std::logic_error(
            "strict 2D auxiliary-basis monopole norm must be positive and finite");

    const double area = strict_2d_inplane_cell_area(pbc);
    const double coefficient =
        2.0 * TWO_PI * TWO_PI * auxiliary_monopole_norm_squared / area;
    return {area, auxiliary_monopole_norm_squared, coefficient,
            std::sqrt(coefficient / TWO_PI)};
}

matrix_m<std::complex<double>> strict_2d_transform_pw_wc_to_auxiliary_basis(
    const matrix_m<std::complex<double>> &pw_wc, const double pw_to_auxiliary_scale)
{
    if (pw_wc.nr() < 1 || pw_wc.nr() != pw_wc.nc() ||
        !(pw_to_auxiliary_scale > 0.0) || !std::isfinite(pw_to_auxiliary_scale))
        throw std::logic_error("strict 2D PW-to-auxiliary Wc transform is invalid");

    auto auxiliary_wc = pw_wc.copy();
    auxiliary_wc(0, 0) *= pw_to_auxiliary_scale * pw_to_auxiliary_scale;
    for (int i = 1; i != auxiliary_wc.nr(); ++i)
    {
        auxiliary_wc(0, i) *= pw_to_auxiliary_scale;
        auxiliary_wc(i, 0) *= pw_to_auxiliary_scale;
    }
    return auxiliary_wc;
}

void diele_func::configure_strict_2d_coulomb_head(const bool enabled,
                                                  const double auxiliary_monopole_norm_squared)
{
    configure_strict_2d_coulomb_head(enabled);
    if (enabled)
        strict_2d_pw_to_auxiliary_scale_ = strict_2d_coulomb_head_normalization(
            pbc_, auxiliary_monopole_norm_squared).pw_to_auxiliary_scale;
}

void diele_func::configure_strict_2d_coulomb_head(const bool enabled)
{
    use_2d_dielectric = enabled;
    strict_2d_pw_to_auxiliary_scale_ = 0.0;
}

bool diele_func::strict_2d_coulomb_head_configured() const noexcept
{
    return strict_2d_pw_to_auxiliary_scale_ > 0.0 &&
           std::isfinite(strict_2d_pw_to_auxiliary_scale_);
}

double diele_func::get_strict_2d_pw_to_auxiliary_scale() const
{
    if (!strict_2d_coulomb_head_configured())
        throw std::logic_error(
            "strict 2D auxiliary-basis monopole metadata was not configured");
    return strict_2d_pw_to_auxiliary_scale_;
}

double diele_func::get_strict_2d_sheet_to_raw_scale() const
{
    return use_2d_dielectric ? 1.0 : 0.0;
}

double strict_2d_bare_coulomb_gamma_average(const std::vector<double> &weights,
                                            const std::vector<double> &qmax,
                                            const double gamma_area)
{
    if (weights.size() != qmax.size() || weights.empty() || !(gamma_area > 0.0) ||
        !std::isfinite(gamma_area))
        throw std::logic_error("strict 2D bare-Coulomb quadrature dimensions are inconsistent");
    double average = 0.0;
    for (std::size_t idir = 0; idir != qmax.size(); ++idir)
    {
        if (!(qmax[idir] > 0.0) || !std::isfinite(qmax[idir]) || !std::isfinite(weights[idir]))
            throw std::logic_error("strict 2D bare-Coulomb quadrature is invalid");
        average += weights[idir] * TWO_PI * qmax[idir] / gamma_area;
    }
    return average;
}

double diele_func::get_strict_2d_bare_coulomb_gamma_average() const
{
    if (!(vol_gamma > 0.0) || q_gamma.size() != qw_leb.size() || q_gamma.empty())
        throw std::logic_error("strict 2D Gamma-cell quadrature is unavailable");
    std::vector<double> physical_qmax(q_gamma.size());
    for (std::size_t idir = 0; idir != q_gamma.size(); ++idir)
        physical_qmax[idir] = strict_2d_physical_q(q_gamma[idir]);
    const double scale = get_strict_2d_pw_to_auxiliary_scale();
    return scale * scale * strict_2d_bare_coulomb_gamma_average(
                               qw_leb, physical_qmax,
                               strict_2d_physical_gamma_cell_area(vol_gamma));
}

void diele_func::normalize_ibz_star_weighted_occupations()
{
    const auto n_ibz = meanfield_df.get_n_kpoints();
    if (!use_soc || n_ibz == pbc_.get_n_cells_bvk()) return;
    if (!use_symmetry || symmetry_context_ == nullptr || n_ibz <= 0 ||
        symmetry_context_->count_kstar_members() !=
            static_cast<std::size_t>(pbc_.get_n_cells_bvk()))
        throw LIBRPA_RUNTIME_ERROR(
            "IBZ head/wing occupation conversion requires complete magnetic k-stars");
    for (int ik = 0; ik != n_ibz; ++ik)
    {
        const auto &star =
            find_symmetry_kstar_for_ibz_kpoint(*symmetry_context_, kfrac_band.at(ik));
        if (star.members.empty())
            throw LIBRPA_RUNTIME_ERROR("IBZ head/wing occupation conversion found an empty star");
        const double scale = static_cast<double>(pbc_.get_n_cells_bvk()) /
                             (static_cast<double>(n_ibz) * star.members.size());
        for (auto &weights : meanfield_df.get_weight())
            for (int band = 0; band != meanfield_df.get_n_states(); ++band)
            {
                const double occupation = weights(ik, band) * scale * n_ibz;
                if (!std::isfinite(occupation) || occupation < -1e-8 || occupation > 1.0 + 1e-8)
                    throw LIBRPA_RUNTIME_ERROR(
                        "IBZ SOC main occupations must carry geometric k-star weights "
                        "before head/wing normalization");
                weights(ik, band) *= scale;
            }
    }
}

void diele_func::init(double coulomb_eigen_threshold, const librpa_int::atpair_k_cplx_mat_t &Vq)
{
    this->n_abf = atomic_basis_abf_.nb_total;
    this->nk = this->kfrac_band.size();
    if (use_soc && nk < pbc_.get_n_cells_bvk())
    {
        if (!use_symmetry || symmetry_context_ == nullptr || !symmetry_context_->available ||
            symmetry_context_->spin_operations.empty() ||
            symmetry_context_->count_kstar_members() !=
                static_cast<std::size_t>(pbc_.get_n_cells_bvk()) ||
            !atomic_basis_wfc_.has_l_shells())
            throw LIBRPA_RUNTIME_ERROR(
                "IBZ SOC head/wing requires complete magnetic k-stars and AO shell metadata");
        const auto layouts =
            atomic_basis_wfc_.build_species_basis_layouts(symmetry_context_->atom_to_type);
        if (!can_restore_symmetry_kstar_meanfield(*symmetry_context_, layouts, meanfield_df,
                                                  kfrac_band, atom_nw))
            throw LIBRPA_RUNTIME_ERROR("IBZ SOC head/wing cannot restore the supplied eigenframe");
        if (!has_direct_full_bz_headwing_inputs() && use_kpara_eigvec_)
            throw LIBRPA_RUNTIME_ERROR(
                "IBZ-only SOC head/wing requires undistributed AO/band wave-function blocks; "
                "disable use_kpara_scf_eigvec or supply paired full-BZ inputs");
    }
    if (static_cast<int>(velocity_.size()) != n_spin)
        throw LIBRPA_RUNTIME_ERROR(
            "head/wing velocity spin dimension is inconsistent with meanfield");
    for (int ispin = 0; ispin != n_spin; ++ispin)
    {
        if (static_cast<int>(velocity_[ispin].size()) != nk)
            throw LIBRPA_RUNTIME_ERROR(
                "head/wing velocity k-point dimension is inconsistent with k path");
        for (int ik = 0; ik != nk; ++ik)
        {
            if (velocity_[ispin][ik].size() != 3)
                throw LIBRPA_RUNTIME_ERROR(
                    "head/wing velocity must contain three Cartesian components");
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                const auto &vmat = velocity_[ispin][ik][alpha];
                if (vmat.nr != n_states || vmat.nc != n_states)
                    throw LIBRPA_RUNTIME_ERROR(
                        "head/wing velocity matrix size is inconsistent with bands");
            }
        }
    }
    if (has_direct_full_bz_headwing_inputs())
    {
        if (symmetry_context_ == nullptr ||
            static_cast<int>(direct_full_bz_velocity_.size()) != n_spin ||
            direct_full_bz_wfc_.get_n_spins() != n_spin ||
            direct_full_bz_wfc_.get_n_spinor() != meanfield_df.get_n_spinor() ||
            direct_full_bz_wfc_.get_n_states() != n_states ||
            direct_full_bz_wfc_.get_n_aos() != n_basis ||
            static_cast<int>(direct_full_bz_velocity_member_source_ik_.size()) != nk)
        {
            throw LIBRPA_RUNTIME_ERROR(
                "direct full-BZ head/wing inputs are inconsistent with symmetric meanfield");
        }
        for (int ik_ibz = 0; ik_ibz != nk; ++ik_ibz)
        {
            const auto &star = librpa_int::find_symmetry_kstar_for_ibz_kpoint(
                *symmetry_context_, kfrac_band[ik_ibz]);
            if (direct_full_bz_velocity_member_source_ik_[ik_ibz].size() != star.members.size())
            {
                throw LIBRPA_RUNTIME_ERROR(
                    "direct full-BZ velocity k-star mapping has an inconsistent member count");
            }
            for (const int ik_source : direct_full_bz_velocity_member_source_ik_[ik_ibz])
            {
                for (int ispin = 0; ispin != n_spin; ++ispin)
                {
                    if (ik_source < 0 ||
                        ik_source >= static_cast<int>(direct_full_bz_velocity_[ispin].size()) ||
                        direct_full_bz_velocity_[ispin][ik_source].size() != 3)
                    {
                        throw LIBRPA_RUNTIME_ERROR(
                            "direct full-BZ head/wing velocity has an invalid PyATB k point");
                    }
                    for (int alpha = 0; alpha != 3; ++alpha)
                    {
                        const auto &vmat = direct_full_bz_velocity_[ispin][ik_source][alpha];
                        if (vmat.nr != n_states || vmat.nc != n_states)
                        {
                            throw LIBRPA_RUNTIME_ERROR(
                                "direct full-BZ head/wing velocity matrix size is inconsistent "
                                "with bands");
                        }
                    }
                    for (int ispinor = 0; ispinor != meanfield_df.get_n_spinor(); ++ispinor)
                    {
                        const auto *wfc = direct_full_bz_wfc_.find_wfc(ispin, ispinor, ik_source);
                        if (wfc == nullptr || wfc->nr != n_states || wfc->nc != n_basis)
                        {
                            throw LIBRPA_RUNTIME_ERROR(
                                "direct full-BZ head/wing WFC has an invalid PyATB k point");
                        }
                    }
                }
            }
        }
    }
    int n_omega = this->omega.size();

    this->head.clear();
    this->head.resize(n_omega);
    this->static_intraband_screening_wavevector_squared_ = 0.0;
    for (int iomega = 0; iomega != n_omega; iomega++)
    {
        head[iomega].resize(3, 3, MAJOR::COL);
    }
};

void diele_func::init_wing(double coulomb_eigen_threshold, const atpair_k_cplx_mat_t &Vq)
{
    int n_omega = this->omega.size();
    this->n_abf = atomic_basis_abf_.nb_total;
    this->wing_mu.clear();
    this->wing_mu.resize(n_omega);
    this->wing.clear();
    this->static_intraband_chi0v_wing_mu_.clear();
    this->static_intraband_chi0v_wing_.clear();
    this->static_intraband_chi0_mu_body_audit_.clear();
    this->static_intraband_chi0v_body_audit_.clear();
    this->n_nonsingular = n_abf;
    this->Lind.resize(3, 3, MAJOR::COL);
    this->strict_2d_lind_by_freq.clear();
    this->strict_2d_lind_by_freq.resize(n_omega);
    this->strict_2d_metallic_static_ifreq_ = -1;
    this->strict_2d_metallic_static_body_inv_.clear();
    this->strict_2d_metallic_static_bw_.clear();
    this->strict_2d_metallic_static_wb_.clear();
    this->strict_2d_metallic_static_regular_coulomb_basis_.clear();
    for (int iomega = 0; iomega != n_omega; iomega++)
    {
        wing_mu[iomega].resize(n_abf, 3, MAJOR::COL);
    }
    get_Leb_points();
    if (use_2d_dielectric)
    {
        get_g_enclosing_gamma_2d();
        calculate_q_gamma_2d();
    }
    else
    {
        get_g_enclosing_gamma();
        calculate_q_gamma();
    }
    this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, use_2d_dielectric);
    if (!(vol_gamma > 0.0) || !std::isfinite(vol_gamma))
        throw std::logic_error("head/wing Gamma-cell measure is invalid");

    if (comm_h.is_root())
        std::cout << "* Success: initalize and calculate lebdev points and q_gamma." << std::endl;
}

void diele_func::set_excluded_band_pairs(const HeadwingBandSelection &selection)
{
    if (!head.empty() || !wing_mu.empty() || use_kpara_eigvec_ || use_symmetry)
        throw LIBRPA_INVALID_ARGUMENT(
            "constrained optical selection must precede initialization and requires replicated "
            "full BZ");
    if (selection.size() != static_cast<std::size_t>(n_spin))
        throw LIBRPA_INVALID_ARGUMENT("constrained optical spin count differs from meanfield");
    for (const auto &spin : selection)
    {
        if (spin.size() != kfrac_band.size())
            throw LIBRPA_INVALID_ARGUMENT("constrained optical k count differs from meanfield");
        for (const auto &mask : spin)
            if (mask.size() != static_cast<std::size_t>(n_states) ||
                std::any_of(mask.begin(), mask.end(),
                            [](double p) { return !std::isfinite(p) || p < 0 || p > 1; }))
                throw LIBRPA_INVALID_ARGUMENT("invalid constrained optical endpoint mask");
    }
    excluded_band_pairs_ = selection;
}

double diele_func::retained_band_pair_weight(int spin, int k, int n, int m) const
{
    return excluded_band_pairs_.empty()
               ? 1.0
               : 1.0 - excluded_band_pairs_[spin][k][n] * excluded_band_pairs_[spin][k][m];
}
void diele_func::cal_head()
{
    using global::profiler;

    if (!excluded_band_pairs_.empty() && (use_symmetry || use_2d_dielectric))
        throw LIBRPA_INVALID_ARGUMENT(
            "constrained optical head requires full BZ and 3D dielectric");
    profiler.start("cal_head");

    const bool can_try_sym =
        use_symmetry && symmetry_context_ != nullptr && atomic_basis_wfc_.has_l_shells();
    const auto wfc_layouts =
        can_try_sym ? atomic_basis_wfc_.build_species_basis_layouts(symmetry_context_->atom_to_type)
                    : std::vector<SpeciesBasisLayout>{};
    const bool can_sym =
        can_try_sym &&
        (librpa_int::can_restore_symmetry_kstar_meanfield(
             *symmetry_context_, wfc_layouts, meanfield_df, kfrac_band, atom_nw) ||
         can_use_headwing_single_member_stars(
             *symmetry_context_, wfc_layouts, kfrac_band, atom_nw));

    if (debug && use_symmetry && comm_h.is_root())
    {
        std::string reason;
        if (symmetry_context_ == nullptr)
            reason = "symmetry context is not set";
        else if (!atomic_basis_wfc_.has_l_shells())
            reason = "wave-function basis has no l-shell metadata";
        else if (wfc_layouts.empty())
            reason = "wave-function species layouts are empty";
        else if (!symmetry_context_->available)
            reason = "symmetry context is not available";
        else if (symmetry_context_->kstars.empty())
            reason = "k-star table is empty";
        else if (meanfield_df.get_n_kpoints() != static_cast<int>(kfrac_band.size()))
            reason = "meanfield and active k-list sizes differ";
        else if (symmetry_context_->kstars.size() != kfrac_band.size())
            reason = "k-star count does not match active k-list";
        else if (symmetry_context_->count_kstar_members() <= kfrac_band.size())
            reason = "active k-list is already full BZ";
        else
            reason = "all symmetry restore checks passed";
        std::cout << "Head symmetry restore for analytic head: "
                  << (can_sym ? "active" : "fallback") << " (" << reason << ")."
                  << std::endl;
    }

    this->static_intraband_screening_wavevector_squared_ = 0.0;
    if (can_sym)
        cal_head_symmetric();
    else
        cal_head_full_bz();

    // Common post-processing: apply dielectric unit and spin prefactor, add the
    // 1 contribution on the diagonal. Identical for both paths.
    const double dielectric_unit = cal_factor("head");
    this->static_intraband_screening_wavevector_squared_ *=
        dielectric_unit * headwing_spin_prefactor(n_spin, use_soc);
    for (int alpha = 0; alpha != 3; alpha++)
    {
        for (int beta = 0; beta != 3; beta++)
        {
            for (size_t iomega = 0; iomega != this->omega.size(); iomega++)
            {
                this->head.at(iomega)(alpha, beta) *=
                    dielectric_unit * headwing_spin_prefactor(n_spin, use_soc);
                if (alpha == beta)
                {
                    this->head.at(iomega)(alpha, beta) += std::complex<double>(1.0, 0.0);
                }
            }
        }
    }
    if (meanfield_df.get_fermi_dirac_reference().enabled)
    {
        for (size_t iomega = 0; iomega != this->omega.size(); ++iomega)
        {
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                if (this->head.at(iomega)(alpha, alpha).real() <= 0.0)
                {
                    std::ostringstream oss;
                    oss << "Metallic dielectric head on imaginary frequency axis is non-positive "
                           "(iomega=" << iomega << ", omega=" << this->omega[iomega]
                        << ", alpha=" << alpha << ", Re(eps_head)="
                        << this->head.at(iomega)(alpha, alpha).real()
                        << "); verify velocity matrix is Hermitian (real diagonal) rather than "
                           "anti-Hermitian gradient";
                    throw LIBRPA_RUNTIME_ERROR(oss.str());
                }
            }
        }
    }
    global::ofs_myid << "* Success: calculate head term." << std::endl;
    profiler.stop("cal_head");
};

void diele_func::cal_head_full_bz()
{
    // Historical full-BZ summation. The k-grid must already cover the full BZ.
    // wg is indexed as wg(ik, ib) so that k-dependent occupations are honored.
    std::complex<double> tmp;
    const bool use_kblacs = use_matching_kpoint_blacs(nk, kblacs_ctxt_);
    const auto kpoints = headwing_local_kpoint_roots(nk, kblacs_ctxt_);
    const auto &fd_reference = meanfield_df.get_fermi_dirac_reference();
    const double full_bz_kpoint_weight = 1.0 / static_cast<double>(nk);
    std::vector<std::array<std::complex<double>, 9>> head_k_iomega0(as_size(nk));
    for (auto &head_k : head_k_iomega0) head_k.fill({0.0, 0.0});

    for (int ispin = 0; ispin != n_spin; ispin++)
    {
        auto &wg = this->meanfield_df.get_weight()[ispin];
        auto &eigenvalues = this->meanfield_df.get_eigenvals()[ispin];
        const auto &velocity = this->velocity_[ispin];
        for (const int ik : kpoints)
        {
            const auto degenerate_groups =
                fd_reference.enabled
                    ? HeadwingDegenerateGroups(eigenvalues, ik, n_states)
                    : HeadwingDegenerateGroups{};
            if (fd_reference.enabled)
            {
                for (int iband = 0; iband != n_states; ++iband)
                {
                    const double minus_fd_derivative = -fermi_dirac_derivative(
                        degenerate_groups.mean_energy(iband) - fd_reference.chemical_potential_ha,
                        fd_reference.kbt_ha);
                    static_intraband_screening_wavevector_squared_ +=
                        full_bz_kpoint_weight * minus_fd_derivative;
                    // Tr_P(v_alpha v_beta) includes off-diagonal degenerate states.
                    for (int jband = 0; jband != n_states; ++jband)
                    {
                        if (!degenerate_groups.same(iband, jband))
                            continue;
                        for (int alpha = 0; alpha != 3; ++alpha)
                        {
                            const auto velocity_alpha = velocity[ik][alpha](iband, jband);
                            for (int beta = 0; beta != 3; ++beta)
                            {
                                const auto velocity_product =
                                    velocity_alpha * velocity[ik][beta](jband, iband);
                                for (std::size_t iomega = 0; iomega != omega.size(); ++iomega)
                                {
                                    const double bosonic_frequency = omega[iomega];
                                    if (bosonic_frequency <= 0.0) continue;
                                    head.at(iomega)(alpha, beta) +=
                                        full_bz_kpoint_weight * minus_fd_derivative *
                                        velocity_product / (bosonic_frequency * bosonic_frequency);
                                }
                            }
                        }
                    }
                }
            }

            for (int iocc = 0; iocc != n_states; iocc++)
            {
                for (int iunocc = 0; iunocc != n_states; iunocc++)
                {
                    if (iocc < iunocc)
                    {
                        const double retained = retained_band_pair_weight(ispin, ik, iocc, iunocc);
                        if (retained == 0.0) continue;
                        if (fd_reference.enabled && degenerate_groups.same(iocc, iunocc))
                            continue;
                        double egap =
                            (eigenvalues(ik, iocc) - eigenvalues(ik, iunocc));  // * HA2EV;
                        // NOTE: wg is matrix(n_kpoints, n_states); index with (ik, ib) not flat
                        // buffer, otherwise the k-dependence of the occupation is silently
                        // dropped. For an insulator all rows are equal so this is a numerical
                        // no-op, but it is required for correctness on metals / IBZ input.
                        const double factor = headwing_transition_weight(
                            wg(ik, iocc), wg(ik, iunocc), n_spin, use_soc);
                        if (factor > 1.e-8)
                        {
                            for (int alpha = 0; alpha != 3; alpha++)
                            {
                                for (int beta = 0; beta != 3; beta++)
                                {
                                    for (size_t iomega = 0; iomega != this->omega.size(); iomega++)
                                    {
                                        double omega_ev = this->omega[iomega];  // * HA2EV;
                                        tmp = 2.0 * factor * retained *
                                              velocity[ik][alpha](iunocc, iocc) *
                                              velocity[ik][beta](iocc, iunocc) /
                                              (egap * egap + omega_ev * omega_ev) / egap;
                                        this->head.at(iomega)(alpha, beta) -= tmp;
                                        if (iomega == 0)
                                            head_k_iomega0.at(as_size(ik)).at(
                                                as_size(alpha * 3 + beta)) -= tmp;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (use_kblacs)
    {
        allreduce_head_matrices(this->head, comm_h.comm);
        MPI_Allreduce(MPI_IN_PLACE, &static_intraband_screening_wavevector_squared_, 1,
                      MPI_DOUBLE, MPI_SUM, comm_h.comm);
    }
    if (comm_h.is_root())
    {
        for (int ik = 0; ik != nk; ++ik)
            print_head_k_contribution("full_bz", ik, kfrac_band[ik],
                                      head_k_iomega0.at(as_size(ik)));
    }
}

void diele_func::cal_head_symmetric()
{
    // Symmetry-aware head: sum over the full BZ by looping IBZ k-points and, for
    // each, every member of the k-star. Full-BZ PyATB velocity is selected at
    // the member k point when available; otherwise the historical IBZ rotation
    // fallback is used. The eigenvalues are symmetry-invariant, so the IBZ gap
    // is reused directly.
    if (symmetry_context_ == nullptr)
        throw std::runtime_error("cal_head_symmetric: symmetry context is not set");
    const auto& ctx = *symmetry_context_;

    // Build the per-member BZ k-point targets so the rotated quantities land on
    // the same grid keys that the rest of the code expects (mirrors the
    // get_symmetry_restored_gf_cplx_imagtimes_Rs convention).
    const auto member_targets =
        librpa_int::build_symmetry_kstar_member_kfrac_targets(ctx, pbc_);

    // Two storage conventions share this loop. Native ABACUS band_out carries the
    // k-star multiplicity in the IBZ occupation (2*|star|/N_k per point), so every
    // star member may take only 1/|star| of its representative's weight. Uniform
    // inputs (PyATB bundle, FHI-aims) store the plain occupation, so the active-grid
    // rescaling nk/n_kpoints_bz already gives each member the physical BZ weight.
    // The SOC route normalizes its occupations to f/N_IBZ beforehand and keeps the
    // active-grid rescaling in both conventions.
    const std::size_t n_kpoints_bz = ctx.count_kstar_members();
    const double bz_weight_scale =
        static_cast<double>(nk) / static_cast<double>(n_kpoints_bz);
    const double full_bz_kpoint_weight = 1.0 / static_cast<double>(n_kpoints_bz);
    const bool use_kblacs = use_matching_kpoint_blacs(nk, kblacs_ctxt_);
    const auto &fd_reference = meanfield_df.get_fermi_dirac_reference();

    // Debug self-verification accumulator: independently accumulate the head
    // using the same per-BZ-k weight on the rotated velocities, then compare.
    std::vector<std::array<std::array<std::complex<double>, 3>, 3>> head_check(this->omega.size());
    if (debug)
        for (auto &h : head_check)
            for (auto &row : h) row.fill({0.0, 0.0});

    for (int ispin = 0; ispin != n_spin; ispin++)
    {
        auto &wg = this->meanfield_df.get_weight()[ispin];
        auto &eigenvalues = this->meanfield_df.get_eigenvals()[ispin];
        const auto &velocity = this->velocity_[ispin];

        for (int ik_ibz = 0; ik_ibz != nk; ik_ibz++)
        {
            const auto &k_ibz = kfrac_band[ik_ibz];
            const auto &star = librpa_int::find_symmetry_kstar_for_ibz_kpoint(ctx, k_ibz);
            if (star.members.empty()) throw std::runtime_error("cal_head_symmetric: empty k-star");
            if (fd_reference.enabled && !use_soc &&
                pbc_.weight_k.size() != static_cast<std::size_t>(nk))
                throw std::runtime_error("cal_head_symmetric: missing IBZ k-point weights");
            const double ibz_kpoint_weight =
                (fd_reference.enabled && !use_soc)
                    ? pbc_.weight_k[static_cast<std::size_t>(ik_ibz)]
                    : (1.0 / static_cast<double>(nk));

            const auto degenerate_groups =
                fd_reference.enabled
                    ? HeadwingDegenerateGroups(eigenvalues, ik_ibz, n_states)
                    : HeadwingDegenerateGroups{};

            if (use_kblacs)
            {
                if (!kblacs_ctxt_->owns_kpoint(ik_ibz) || kblacs_ctxt_->comm_blacs_h.myid != 0)
                    continue;
            }
            else
            {
                const auto *C_ibz_ptr = meanfield_df.find_wfc(ispin, 0, ik_ibz);
                const int owner_rank = find_mpi_owner_rank(C_ibz_ptr != nullptr, comm_h.comm);
                if (owner_rank < 0)
                    throw std::runtime_error(
                        "cal_head_symmetric: no rank owns the IBZ eigenvectors");
                if (comm_h.myid != owner_rank) continue;
            }

            for (std::size_t imember = 0; imember != star.members.size(); ++imember)
            {
                const auto &member = star.members[imember];
                const auto &k_bz =
                    member_targets.empty() ? member.k_bz : member_targets[ik_ibz][imember];
                std::array<std::complex<double>, 9> head_k_iomega0{};

                (void)k_bz;
                const auto v_band_bz = has_direct_full_bz_headwing_inputs()
                                          ? direct_full_bz_velocity_for_kstar_member(
                                                direct_full_bz_velocity_,
                                                direct_full_bz_velocity_member_source_ik_, ispin,
                                                ik_ibz, imember)
                                          : rotate_headwing_velocity_to_kstar_member(
                                                ctx, member,
                                                {velocity[ik_ibz][0], velocity[ik_ibz][1],
                                                 velocity[ik_ibz][2]},
                                                n_states, member.time_reversal);

                if (fd_reference.enabled)
                {
                    for (int iband = 0; iband != n_states; ++iband)
                    {
                        const double minus_fd_derivative = -fermi_dirac_derivative(
                            degenerate_groups.mean_energy(iband)
                                - fd_reference.chemical_potential_ha,
                            fd_reference.kbt_ha);
                        static_intraband_screening_wavevector_squared_ +=
                            full_bz_kpoint_weight * minus_fd_derivative;
                        for (int jband = 0; jband != n_states; ++jband)
                        {
                            if (!degenerate_groups.same(iband, jband))
                                continue;
                            for (int alpha = 0; alpha != 3; ++alpha)
                            {
                                const auto velocity_alpha = v_band_bz[alpha](iband, jband);
                                for (int beta = 0; beta != 3; ++beta)
                                {
                                    const auto velocity_product =
                                        velocity_alpha * v_band_bz[beta](jband, iband);
                                    for (std::size_t iomega = 0; iomega != omega.size(); ++iomega)
                                    {
                                        const double bosonic_frequency = omega[iomega];
                                        if (bosonic_frequency <= 0.0) continue;
                                        const auto contribution =
                                            full_bz_kpoint_weight * minus_fd_derivative *
                                            velocity_product /
                                            (bosonic_frequency * bosonic_frequency);
                                        head.at(iomega)(alpha, beta) += contribution;
                                        if (debug) head_check[iomega][alpha][beta] += contribution;
                                    }
                                }
                            }
                        }
                    }
                }

                // Sum over band pairs. Eigenvalues are symmetry-invariant, so the
                // IBZ gap Delta_cv applies to every star member unchanged.
                for (int iocc = 0; iocc != n_states; iocc++)
                {
                    for (int iunocc = 0; iunocc != n_states; iunocc++)
                    {
                        if (iocc >= iunocc) continue;
                        if (fd_reference.enabled && degenerate_groups.same(iocc, iunocc))
                            continue;
                        const double factor =
                            fd_reference.enabled
                                ? headwing_transition_weight(
                                      full_bz_occupation_weight(wg(ik_ibz, iocc), ibz_kpoint_weight,
                                                                static_cast<int>(n_kpoints_bz)),
                                      full_bz_occupation_weight(wg(ik_ibz, iunocc),
                                                                ibz_kpoint_weight,
                                                                static_cast<int>(n_kpoints_bz)),
                                      n_spin, use_soc)
                                : ((use_soc || !ibz_occupations_star_weighted)
                                       ? bz_weight_scale
                                       : 1.0 / static_cast<double>(star.members.size())) *
                                      headwing_transition_weight(wg(ik_ibz, iocc),
                                                                 wg(ik_ibz, iunocc), n_spin,
                                                                 use_soc);
                        if (factor <= 1.e-8) continue;

                        const double egap =
                            (eigenvalues(ik_ibz, iocc) - eigenvalues(ik_ibz, iunocc));

                        for (int alpha = 0; alpha != 3; ++alpha)
                        {
                            for (int beta = 0; beta != 3; ++beta)
                            {
                                for (size_t iomega = 0; iomega != this->omega.size(); iomega++)
                                {
                                    const double omega_ev = this->omega[iomega];
                                    const std::complex<double> tmp =
                                        2.0 * factor * v_band_bz[alpha](iunocc, iocc) *
                                        v_band_bz[beta](iocc, iunocc) /
                                        (egap * egap + omega_ev * omega_ev) / egap;
                                    this->head.at(iomega)(alpha, beta) -= tmp;
                                    if (iomega == 0)
                                        head_k_iomega0.at(as_size(alpha * 3 + beta)) -= tmp;
                                    if (debug) head_check[iomega][alpha][beta] -= tmp;
                                }
                            }
                        }
                    }
                }
                if (comm_h.is_root())
                    print_head_k_contribution("sym_restored", ik_ibz, k_bz, head_k_iomega0);
            }
        }
    }

    allreduce_head_matrices(this->head, comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, &static_intraband_screening_wavevector_squared_, 1, MPI_DOUBLE,
                  MPI_SUM, comm_h.comm);
    if (debug) allreduce_head_check(head_check, comm_h.comm);

    // Self-verification: compare the symmetric-path head (this->head) against the
    // independent full-BZ-convention accumulation (head_check). The symmetric path
    // uses wg(ibz) and sums |star| members; the check uses wg(bz)=wg(ibz)/|star|.
    // Both traverse the identical {BZ k, v(k), Delta, wg(k)} set, so they must
    // agree to machine precision (the only difference is the order of summation).
    // NOTE: this->head has NOT yet been scaled by dielectric_unit/spin_prefactor
    // (that happens in the cal_head dispatcher after this function returns), and
    // head_check was accumulated with the same unscaled formula, so the raw sums
    // are directly comparable.
    if (debug && global::mpi_comm_global_h.is_root())
    {
        double max_abs_diff = 0.0;
        double max_abs_val = 0.0;
        for (size_t iw = 0; iw < this->omega.size(); ++iw)
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                {
                    const auto dv = this->head.at(iw)(a, b) - head_check[iw][a][b];
                    max_abs_diff = std::max(max_abs_diff, std::abs(dv));
                    max_abs_val = std::max(max_abs_val, std::abs(this->head.at(iw)(a, b)));
                }
        const double rel_diff = (max_abs_val > 0) ? max_abs_diff / max_abs_val : 0.0;
        std::cout << "[cal_head_symmetric self-check] head_sym vs head_fullbz_convention: "
                  << "max_abs_diff=" << max_abs_diff << ", max_abs_val=" << max_abs_val
                  << ", rel_diff=" << rel_diff << std::endl;
        if (rel_diff > 1e-10 && max_abs_val > 1e-12)
        {
            std::cerr << "WARNING: cal_head_symmetric self-check rel_diff=" << rel_diff
                      << " exceeds 1e-10! Symmetric and full-BZ-convention heads disagree."
                      << std::endl;
        }
        else
        {
            std::cout << "[cal_head_symmetric self-check] PASSED: symmetric head == full-BZ head "
                      << "(rel_diff < 1e-10)." << std::endl;
        }
    }
}

double diele_func::cal_factor(std::string name)
{
    const auto &latvec = pbc_.latvec;
    if (use_2d_dielectric)
    {
        const double inplane_cell_area = strict_2d_inplane_cell_area(pbc_);
        if (name == "head") return strict_2d_head_prefactor(inplane_cell_area);
        if (name == "wing") return strict_2d_wing_prefactor(inplane_cell_area);
        throw std::logic_error("Unsupported value for head/wing factor");
    }

    const double primitive_cell_volume = std::abs(latvec.Det());
    if (name == "head")
    {
        return 2 * TWO_PI / primitive_cell_volume;
    }
    if (name == "wing")
    {
        return std::sqrt(2 * TWO_PI / primitive_cell_volume);
    }
    throw std::logic_error("Unsupported value for head/wing factor");
};

void diele_func::set_0_wing()
{
    int n_lambda = this->n_nonsingular - 1;
    for (int alpha = 0; alpha != 3; alpha++)
    {
        for (std::size_t iomega = 0; iomega != this->omega.size(); iomega++)
        {
            for (int mu = 0; mu != n_abf; mu++)
            {
                this->wing_mu.at(iomega)(mu, alpha) = 0.0;
            }
        }
    }
};

matrix_m<std::complex<double>> diele_func::get_rpa_chi0v_head(const int ifreq) const
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= head.size())
    {
        throw std::runtime_error("RPA chi0*v head requested before dielectric head is available");
    }

    auto chi0v_head = head.at(ifreq).copy();
    chi0v_head *= -1.0;
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        chi0v_head(alpha, alpha) += 1.0;
    }
    return chi0v_head;
}

matrix_m<std::complex<double>> diele_func::get_rpa_chi0v_wing(const int ifreq) const
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= wing.size())
    {
        throw std::runtime_error("RPA chi0*v wing requested before dielectric wing is available");
    }

    auto chi0v_wing = wing.at(ifreq).copy();
    chi0v_wing *= -1.0;
    return chi0v_wing;
}

SternheimerRpaHeadwingInput diele_func::get_sternheimer_rpa_headwing_input(
    const int ifreq, const RpaHeadwingSettings &settings) const
{
    if (settings.rpa_headwing_mode != "qavg" && settings.rpa_headwing_mode != "head_only")
    {
        throw std::logic_error("ST-RPA head/wing mode must be qavg or head_only");
    }

    const auto chi0v_head = get_rpa_chi0v_head(ifreq);
    SternheimerRpaHeadwingInput result;
    result.mode = settings.rpa_headwing_mode;
    result.head = ComplexMatrix(3, 3);
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        for (int beta = 0; beta != 3; ++beta)
        {
            result.head(alpha, beta) = chi0v_head(alpha, beta);
        }
    }

    if (result.mode == "head_only")
    {
        return result;
    }
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= wing_mu.size())
    {
        throw std::runtime_error("ST-RPA qavg requested before analytic wing is available");
    }
    if (qx_leb.size() != qy_leb.size() || qx_leb.size() != qz_leb.size() ||
        qx_leb.size() != qw_leb.size() || qx_leb.size() != q_gamma.size())
    {
        throw std::logic_error("ST-RPA head/wing angular quadrature data are inconsistent");
    }

    // cal_wing stores the dielectric-function convention. Negating here gives
    // the chi0*v convention returned by get_rpa_chi0v_wing after the usual
    // sqrt(V) auxiliary-to-Coulomb transformation.
    result.wing_mu = ComplexMatrix(n_abf, 3);
    for (int mu = 0; mu != n_abf; ++mu)
    {
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            result.wing_mu(mu, alpha) = -wing_mu.at(ifreq)(mu, alpha);
        }
    }

    const double volume = rpa_headwing_gamma_cell_volume(pbc_, settings.use_2d_dielectric);
    result.strict_2d_radial = use_strict_2d_rpa_trace_log_average(settings);
    if (result.strict_2d_radial)
    {
        result.gamma_area = strict_2d_physical_gamma_cell_area(volume);
    }
    result.directions.reserve(qw_leb.size());
    for (std::size_t ileb = 0; ileb != qw_leb.size(); ++ileb)
    {
        if (result.strict_2d_radial)
        {
            result.directions.push_back({{{qx_leb[ileb], qy_leb[ileb], qz_leb[ileb]}},
                                         qw_leb[ileb], strict_2d_physical_q(q_gamma[ileb])});
        }
        else
        {
            const double radial_weight =
                settings.use_2d_dielectric
                    ? std::pow(q_gamma[ileb], 2) / (2.0 * volume)
                    : std::pow(q_gamma[ileb], 3) / (3.0 * volume);
            result.directions.push_back(
                {{{qx_leb[ileb], qy_leb[ileb], qz_leb[ileb]}},
                 qw_leb[ileb] * radial_weight, 0.0});
        }
    }
    return result;
}

void diele_func::cal_wing(const Cs_LRI &Cs_data, double coulomb_eigen_threshold,
                          const atpair_k_cplx_mat_t &Vq)
{
#ifndef LIBRPA_USE_LIBRI
    throw LIBRPA_RUNTIME_ERROR(
        "Analytic optical wing requires LibRI tensor communication; build with "
        "LIBRPA_USE_LIBRI=ON");
#endif
    if (!excluded_band_pairs_.empty() && (use_symmetry || use_2d_dielectric))
        throw LIBRPA_INVALID_ARGUMENT(
            "constrained optical wing requires full BZ and 3D dielectric");
    const bool can_try_sym =
        use_symmetry && symmetry_context_ != nullptr && atomic_basis_wfc_.has_l_shells();
    const auto wfc_layouts =
        can_try_sym ? atomic_basis_wfc_.build_species_basis_layouts(symmetry_context_->atom_to_type)
                    : std::vector<SpeciesBasisLayout>{};
    // Single-member stars already cover the complete BZ. Keep their native
    // k-BLACS WFC blocks on the full-BZ route; only reduced stars need WFC
    // reconstruction, whose source-only input must remain undistributed.
    const bool can_sym =
        can_try_sym && librpa_int::can_restore_symmetry_kstar_meanfield(
                           *symmetry_context_, wfc_layouts, meanfield_df, kfrac_band, atom_nw);
    if (metallic_static_2d_body_audit_requested(
            std::getenv("LIBRPA_METAL_2D_STATIC_BODY_AUDIT")) &&
        can_sym)
    {
        throw std::runtime_error(
            "static 2D body audit currently requires an explicit full-BZ head/wing path");
    }

    if (debug && use_symmetry && comm_h.is_root())
    {
        std::string reason;
        if (symmetry_context_ == nullptr)
            reason = "symmetry context is not set";
        else if (!atomic_basis_wfc_.has_l_shells())
            reason = "wave-function basis has no l-shell metadata";
        else if (wfc_layouts.empty())
            reason = "wave-function species layouts are empty";
        else if (!symmetry_context_->available)
            reason = "symmetry context is not available";
        else if (symmetry_context_->kstars.empty())
            reason = "k-star table is empty";
        else if (meanfield_df.get_n_kpoints() != static_cast<int>(kfrac_band.size()))
            reason = "meanfield and active k-list sizes differ";
        else if (symmetry_context_->kstars.size() != kfrac_band.size())
            reason = "k-star count does not match active k-list";
        else if (symmetry_context_->count_kstar_members() <= kfrac_band.size())
            reason = "active k-list is already full BZ";
        else
            reason = "all symmetry restore checks passed";
        std::cout << "Wing symmetry restore for analytic wing: "
                  << (can_sym ? "active" : "fallback") << " (" << reason << ")."
                  << std::endl;
    }

    if (can_sym)
        cal_wing_symmetric(Cs_data, coulomb_eigen_threshold, Vq);
    else
        cal_wing_full_bz(Cs_data, coulomb_eigen_threshold, Vq);
}

void diele_func::cal_wing_full_bz(const Cs_LRI &Cs_data, double coulomb_eigen_threshold,
                                  const atpair_k_cplx_mat_t &Vq)
{
    using global::profiler;

    profiler.start("cal_wing_mu");
    init_wing(coulomb_eigen_threshold, Vq);
    std::vector<std::complex<double>> local_wing_mu;
    local_wing_mu.resize(this->omega.size() * 3 * n_abf, 0.0);
    std::vector<std::complex<double>> local_static_intraband_wing_mu(as_size(n_abf), 0.0);
    std::vector<std::complex<double>> local_wing_mu_k_iomega0(
        as_size(nk) * as_size(n_abf) * 3, 0.0);
    const bool use_kblacs = use_kpara_eigvec_;
    if (use_kblacs &&
        (!use_matching_kpoint_blacs(nk, kblacs_ctxt_) || desc_wfc_kblacs_ == nullptr ||
         !desc_wfc_kblacs_->is_initialized()))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "k-local head/wing requires an initialized SCF k-BLACS context and "
            "wave-function descriptor");
    }
    const BlacsCtxtHandler &wing_blacs_h = use_kblacs ? kblacs_ctxt_->blacs_h : blacs_h;
    const auto kpoints_local = headwing_local_kpoints(nk, use_kblacs ? kblacs_ctxt_ : nullptr);
    const auto &fd_reference = meanfield_df.get_fermi_dirac_reference();
    const double full_bz_kpoint_weight = 1.0 / static_cast<double>(nk);
    const bool static_body_audit =
        metallic_static_2d_body_audit_requested(std::getenv("LIBRPA_METAL_2D_STATIC_BODY_AUDIT"));
    std::vector<std::complex<double>> static_body_vertices;
    if (static_body_audit)
    {
        if (!fd_reference.enabled)
            throw std::logic_error("static 2D body audit requires finite-temperature occupations");
        static_body_vertices.assign(
            checked_static_body_audit_vertex_count(n_spin, nk, n_abf, n_states), 0.0);
    }

    const bool allow_fast_full_bz =
        !use_kblacs && !debug && !static_body_audit && wing_fast_path_enabled_by_env(comm_h);
    if (allow_fast_full_bz)
    {
        // Fast exact contraction path for undistributed (!use_kblacs) full-BZ wing:
        // Matches cal_wing_symmetric by forming M_plus(k, i, j, w, alpha) once per k-point,
        // Fourier-accumulating onto local Cs_data.data_libri (I, J, R) blocks, and contracting
        // each real Cs(mu, i, j) block with a single BLAS dgemm.
        const int n_spinor = meanfield_df.get_n_spinor();
        const int n_omega = static_cast<int>(this->omega.size());
        const int n_wa = n_omega * 3;
        const int n_wa_total = n_wa + (fd_reference.enabled ? 1 : 0);
        const bool use_soc_wing = n_spinor > 1;
        const auto &eigenvalues = this->meanfield_df.get_eigenvals();
        const auto &wfc_part_range = atomic_basis_wfc_.get_part_range();
        const auto &abf_part_range = atomic_basis_abf_.get_part_range();

        if (fd_reference.enabled)
        {
            for (int iomega = 0; iomega != n_omega; ++iomega)
            {
                if (!std::isfinite(this->omega[iomega]) || this->omega[iomega] < 0.0)
                    throw std::invalid_argument(
                        "dynamic intraband wing requires finite nonnegative frequencies");
            }
        }

        struct LocalCsBlock
        {
            int I;
            int J;
            Vector3_Order<int> R;
            int n_mu;
            int n_I;
            int n_J;
            int off_mu;
            int off_I;
            int off_J;
            const RI::Tensor<double> *tensor;
        };

        std::vector<LocalCsBlock> local_blocks;
        for (const auto &[I, JR_Cs] : Cs_data.data_libri)
        {
            const int n_mu = static_cast<int>(atomic_basis_abf_.get_atom_nb(I));
            const int n_I = static_cast<int>(atomic_basis_wfc_.get_atom_nb(I));
            const int off_mu = static_cast<int>(abf_part_range[I]);
            const int off_I = static_cast<int>(wfc_part_range[I]);
            for (const auto &[JR, Cs] : JR_Cs)
            {
                if (Cs.empty()) continue;
                const int J = JR.first;
                const auto &Ra = JR.second;
                const int n_J = static_cast<int>(atomic_basis_wfc_.get_atom_nb(J));
                const int off_J = static_cast<int>(wfc_part_range[J]);
                local_blocks.push_back(
                    {I, J, Vector3_Order<int>{Ra[0], Ra[1], Ra[2]},
                     n_mu, n_I, n_J, off_mu, off_I, off_J, &Cs});
            }
        }

        std::vector<std::vector<std::complex<double>>> B_blocks(local_blocks.size());
        for (std::size_t ib = 0; ib != local_blocks.size(); ++ib)
        {
            const auto &blk = local_blocks[ib];
            B_blocks[ib].assign(as_size(blk.n_I) * as_size(blk.n_J) * as_size(n_wa_total),
                                std::complex<double>{0.0, 0.0});
        }

        std::vector<std::complex<double>> X_all(as_size(n_wa_total) * as_size(n_states) * as_size(n_states));
        std::vector<std::complex<double>> M_plus(as_size(n_wa_total) * as_size(n_basis) * as_size(n_basis));
        const std::size_t n_ss = as_size(n_states) * as_size(n_states);
        const std::size_t n_bb = as_size(n_basis) * as_size(n_basis);

        auto gpu_wing = WingDeviceContraction::create(wing_blacs_h, n_states, n_basis, n_wa_total);
        int bad_wfc_local = 0;
        for (const int ik : kpoints_local)
            for (int isp = 0; isp != n_spin && !bad_wfc_local; ++isp)
                for (int is1 = 0; is1 != n_spinor && !bad_wfc_local; ++is1)
                {
                    const ComplexMatrix *wfc = meanfield_df.find_wfc(isp, is1, ik);
                    if (wfc == nullptr || wfc->nr != n_states || wfc->nc != n_basis)
                        bad_wfc_local = 1;
                }
        int bad_wfc = 0;
        MPI_Allreduce(&bad_wfc_local, &bad_wfc, 1, MPI_INT, MPI_MAX, comm_h.comm);
        if (bad_wfc)
            throw LIBRPA_RUNTIME_ERROR(
                "full-BZ fast head/wing rotation requires every rank to own every wave function");

        for (const int ik : kpoints_local)
        {
            const auto &k_bz = kfrac_band[ik];
            std::fill(M_plus.begin(), M_plus.end(), std::complex<double>{0.0, 0.0});

            for (int isp = 0; isp != n_spin; ++isp)
            {
                std::fill(X_all.begin(), X_all.end(), std::complex<double>{0.0, 0.0});
                const auto &wg = this->meanfield_df.get_weight()[isp];
                const auto &velocity = this->velocity_[isp][ik];
                const auto degenerate_groups =
                    fd_reference.enabled
                        ? HeadwingDegenerateGroups(eigenvalues[isp], ik, n_states)
                        : HeadwingDegenerateGroups{};

                if (fd_reference.enabled)
                {
                    auto *X_static = X_all.data() + as_size(n_wa) * n_ss;
                    const std::complex<double> imaginary_unit{0.0, 1.0};
                    for (int iband = 0; iband != n_states; ++iband)
                    {
                        const double minus_fd_derivative =
                            -fermi_dirac_derivative(degenerate_groups.mean_energy(iband) -
                                                        fd_reference.chemical_potential_ha,
                                                    fd_reference.kbt_ha);
                        if (!std::isfinite(minus_fd_derivative) || minus_fd_derivative < 0.0)
                            throw std::invalid_argument(
                                "dynamic intraband wing requires a finite nonnegative -df/de");
                        if (minus_fd_derivative == 0.0) continue;
                        for (int jband = 0; jband != n_states; ++jband)
                        {
                            if (!degenerate_groups.same(iband, jband)) continue;
                            if (iband == jband)
                                X_static[as_size(iband) * n_states + jband] -=
                                    full_bz_kpoint_weight * minus_fd_derivative;
                            const std::array<std::complex<double>, 3> block_velocity{
                                velocity[0](jband, iband), velocity[1](jband, iband),
                                velocity[2](jband, iband)};
                            for (int iomega = 0; iomega != n_omega; ++iomega)
                            {
                                const double omega_ev = this->omega[iomega];
                                if (omega_ev == 0.0) continue;
                                const std::complex<double> coeff =
                                    imaginary_unit * full_bz_kpoint_weight *
                                    minus_fd_derivative / omega_ev;
                                for (int alpha = 0; alpha != 3; ++alpha)
                                {
                                    const int wa = iomega * 3 + alpha;
                                    auto *X_wa = X_all.data() + as_size(wa) * n_ss;
                                    X_wa[as_size(iband) * n_states + jband] +=
                                        coeff * block_velocity[alpha];
                                }
                            }
                        }
                    }
                }

                for (int iocc = 0; iocc != n_states; ++iocc)
                {
                    for (int iunocc = iocc + 1; iunocc != n_states; ++iunocc)
                    {
                        const double retained = retained_band_pair_weight(isp, ik, iocc, iunocc);
                        if (retained == 0.0) continue;
                        if (fd_reference.enabled && degenerate_groups.same(iocc, iunocc))
                            continue;
                        double factor1 = 0.0;
                        double factor2 = 0.0;
                        if (fd_reference.enabled)
                        {
                            factor1 = headwing_transition_weight(
                                wg(ik, iocc), wg(ik, iunocc), n_spin, use_soc_wing);
                        }
                        else if (use_soc_wing)
                        {
                            factor1 = wg(ik, iocc) * (1.0 - wg(ik, iunocc) * nk);
                            factor2 = wg(ik, iunocc) * (1.0 - wg(ik, iocc) * nk);
                        }
                        else
                        {
                            factor1 = wg(ik, iocc) / 2 * n_spin *
                                      (1.0 - wg(ik, iunocc) / 2 * n_spin * nk);
                            factor2 = wg(ik, iunocc) / 2 * n_spin *
                                      (1.0 - wg(ik, iocc) / 2 * n_spin * nk);
                        }
                        if (factor1 <= 1.e-8 && factor2 <= 1.e-8) continue;
                        const double scaled_f1 = 2.0 * factor1 * retained;
                        const double scaled_f2 = 2.0 * factor2 * retained;
                        if (scaled_f1 <= 1.e-8 && scaled_f2 <= 1.e-8) continue;

                        const double egap =
                            eigenvalues[isp](ik, iunocc) - eigenvalues[isp](ik, iocc);
                        const double egap2 = egap * egap;
                        const std::array<std::complex<double>, 3> v_uo{
                            velocity[0](iunocc, iocc), velocity[1](iunocc, iocc),
                            velocity[2](iunocc, iocc)};
                        for (int iomega = 0; iomega != n_omega; ++iomega)
                        {
                            const double omega_ev = this->omega[iomega];
                            const double inv_denom = 1.0 / (omega_ev * omega_ev + egap2);
                            for (int alpha = 0; alpha != 3; ++alpha)
                            {
                                const int wa = iomega * 3 + alpha;
                                auto *X_wa = X_all.data() + as_size(wa) * n_ss;
                                if (scaled_f2 > 1.e-8)
                                    X_wa[as_size(iocc) * n_states + iunocc] +=
                                        (scaled_f2 * inv_denom) * v_uo[alpha];
                                if (scaled_f1 > 1.e-8)
                                    X_wa[as_size(iunocc) * n_states + iocc] +=
                                        (scaled_f1 * inv_denom) * std::conj(v_uo[alpha]);
                            }
                        }
                    }
                }

                for (int is1 = 0; is1 != n_spinor; ++is1)
                {
                    const ComplexMatrix *wfc = meanfield_df.find_wfc(isp, is1, ik);
                    const std::complex<double> *W_ptr = wfc->c;
                    if (gpu_wing)
                    {
                        const bool accumulate = !(isp == 0 && is1 == 0);
                        gpu_wing->run(W_ptr, X_all.data(), M_plus.data(), n_wa_total, accumulate);
                    }
                    else
                    {
#pragma omp parallel for schedule(static)
                        for (int wa = 0; wa < n_wa_total; ++wa)
                        {
                            std::vector<std::complex<double>> T(
                                as_size(n_states) * as_size(n_basis), {0.0, 0.0});
                            const auto *X_wa = X_all.data() + as_size(wa) * n_ss;
                            auto *M_wa = M_plus.data() + as_size(wa) * n_bb;
                            LapackConnector::gemm('N', 'N', n_states, n_basis, n_states,
                                                  std::complex<double>{1.0, 0.0},
                                                  X_wa, n_states, W_ptr, n_basis,
                                                  std::complex<double>{0.0, 0.0},
                                                  T.data(), n_basis);
                            LapackConnector::gemm('C', 'N', n_basis, n_basis, n_states,
                                                  std::complex<double>{1.0, 0.0},
                                                  W_ptr, n_basis, T.data(), n_basis,
                                                  std::complex<double>{1.0, 0.0},
                                                  M_wa, n_basis);
                        }
                    }
                }
            }

            const auto n_blk = static_cast<std::ptrdiff_t>(local_blocks.size());
#pragma omp parallel for schedule(static)
            for (std::ptrdiff_t ib = 0; ib < n_blk; ++ib)
            {
                const auto &blk = local_blocks[static_cast<std::size_t>(ib)];
                auto &B = B_blocks[static_cast<std::size_t>(ib)];
                const double ang = (k_bz * blk.R) * TWO_PI;
                const std::complex<double> phase_p{std::cos(ang), std::sin(ang)};
                const std::complex<double> phase_m{phase_p.real(), -phase_p.imag()};
                for (int wa = 0; wa != n_wa_total; ++wa)
                {
                    const auto *M_wa = M_plus.data() + as_size(wa) * n_bb;
                    for (int i_ab = 0; i_ab != blk.n_I; ++i_ab)
                    {
                        const int i_gl = blk.off_I + i_ab;
                        for (int j_ab = 0; j_ab != blk.n_J; ++j_ab)
                        {
                            const int j_gl = blk.off_J + j_ab;
                            const auto mp = M_wa[as_size(i_gl) * n_basis + j_gl];
                            const auto mm = M_wa[as_size(j_gl) * n_basis + i_gl];
                            B[(as_size(i_ab) * blk.n_J + j_ab) * n_wa_total + wa] +=
                                phase_p * mp + phase_m * mm;
                        }
                    }
                }
            }
        }

        for (std::size_t ib = 0; ib != local_blocks.size(); ++ib)
        {
            const auto &blk = local_blocks[ib];
            const int n_ij = blk.n_I * blk.n_J;
            if (blk.n_mu == 0 || n_ij == 0 || n_wa_total == 0) continue;
            const double *C_ptr = blk.tensor->ptr();
            const double *B_ptr = reinterpret_cast<const double *>(B_blocks[ib].data());
            if (!fd_reference.enabled)
            {
                double *W_ptr = reinterpret_cast<double *>(
                    local_wing_mu.data() + as_size(blk.off_mu) * as_size(n_wa));
                LapackConnector::gemm('N', 'N', blk.n_mu, 2 * n_wa, n_ij, 1.0,
                                      C_ptr, n_ij, B_ptr, 2 * n_wa, 1.0, W_ptr, 2 * n_wa);
            }
            else
            {
                std::vector<std::complex<double>> W_blk(
                    as_size(blk.n_mu) * as_size(n_wa_total), std::complex<double>{0.0, 0.0});
                double *W_blk_ptr = reinterpret_cast<double *>(W_blk.data());
                LapackConnector::gemm('N', 'N', blk.n_mu, 2 * n_wa_total, n_ij, 1.0,
                                      C_ptr, n_ij, B_ptr, 2 * n_wa_total, 0.0,
                                      W_blk_ptr, 2 * n_wa_total);
                for (int m = 0; m != blk.n_mu; ++m)
                {
                    const int mu = blk.off_mu + m;
                    const auto *src = W_blk.data() + as_size(m) * as_size(n_wa_total);
                    auto *dst = local_wing_mu.data() + as_size(mu) * as_size(n_wa);
                    for (int wa = 0; wa != n_wa; ++wa) dst[wa] += src[wa];
                    local_static_intraband_wing_mu[as_size(mu)] += src[n_wa];
                }
            }
        }
    }
    else
    {
        ArrayDesc desc_nao_nao(wing_blacs_h);
        desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);
        std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> Cs_IJ;
        HeadwingCsIJKMap Cs_IJ_k;
        if (use_kblacs)
        {
            profiler.start("headwing_transform_Cs2mnk_kblacs_para");
            const auto targets = build_headwing_full_bz_fourier_targets(kfrac_band);
            Cs_IJ_k = redistribute_headwing_cs_ijk(
                Cs_data, atomic_basis_wfc_, atomic_basis_abf_, targets, kpoints_local,
                desc_nao_nao, comm_h);
        }
        else
        {
            const auto set_IJ_nao_nao = get_necessary_IJ_from_block_2D(
                atomic_basis_wfc_, atomic_basis_wfc_, desc_nao_nao);
            const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nao_nao);
            Cs_IJ = comm_map2_first(comm_h.comm, Cs_data.data_libri, s0_s1.first, s0_s1.second);
        }

        // #pragma omp parallel for schedule(dynamic) collapse(2)
        for (int mu = 0; mu < n_abf; ++mu)
        {
            for (const int ik : kpoints_local)
            {
                for (int isp = 0; isp != n_spin; isp++)
                {
                    auto desc_C_mnk =
                        use_kblacs
                            ? transform_Cs2mnk_kblacs(ik, ik, mu, Cs_IJ_k, wing_blacs_h, nullptr,
                                                      isp)
                            : transform_Cs2mnk(ik, mu, Cs_IJ, isp);
                    auto &desc_nband_nband = desc_C_mnk.first;
                    auto &C_mnk = desc_C_mnk.second;
                    print_wing_cmnk_probe("full_bz", mu, kfrac_band[ik], desc_nband_nband, C_mnk,
                                          debug);
                    if (static_body_audit)
                    {
                        for (int iband = 0; iband != n_states; ++iband)
                        {
                            const int loc_m = desc_nband_nband.indx_g2l_r(iband);
                            if (loc_m < 0) continue;
                            for (int jband = 0; jband != n_states; ++jband)
                            {
                                const int loc_n = desc_nband_nband.indx_g2l_c(jband);
                                if (loc_n < 0) continue;
                                static_body_vertices.at(static_body_audit_vertex_index(
                                    isp, ik, mu, iband, jband, nk, n_abf, n_states)) =
                                    C_mnk(loc_m, loc_n);
                            }
                        }
                    }
                    const bool use_soc_wing = meanfield_df.get_n_spinor() > 1;
                    const auto &eigenvalues = this->meanfield_df.get_eigenvals();
                    const auto &wg = this->meanfield_df.get_weight()[isp];
                    const auto &velocity = this->velocity_[isp][ik];
                    const auto degenerate_groups =
                        fd_reference.enabled
                            ? HeadwingDegenerateGroups(eigenvalues[isp], ik, n_states)
                            : HeadwingDegenerateGroups{};
                    auto *wing_mu_for_mu = local_wing_mu.data() + as_size(mu) * this->omega.size() * 3;
                    auto *wing_mu_k_iomega0_for_mu =
                        local_wing_mu_k_iomega0.data() + as_size(ik * n_abf + mu) * 3;

                    if (fd_reference.enabled)
                    {
                        for (int iband = 0; iband != n_states; ++iband)
                        {
                            const int loc_m = desc_nband_nband.indx_g2l_r(iband);
                            if (loc_m < 0) continue;
                            const double minus_fd_derivative = -fermi_dirac_derivative(
                                degenerate_groups.mean_energy(iband)
                                    - fd_reference.chemical_potential_ha,
                                fd_reference.kbt_ha);
                            // Tr_P(C_mu v_alpha), with each distributed C_mn owned once.
                            for (int jband = 0; jband != n_states; ++jband)
                            {
                                const int loc_n = desc_nband_nband.indx_g2l_c(jband);
                                if (loc_n < 0 || !degenerate_groups.same(iband, jband))
                                    continue;
                                if (iband == jband)
                                    local_static_intraband_wing_mu[as_size(mu)] -=
                                        full_bz_kpoint_weight * minus_fd_derivative *
                                        C_mnk(loc_m, loc_n);
                                const std::array<std::complex<double>, 3> block_velocity{
                                    velocity[0](jband, iband), velocity[1](jband, iband),
                                    velocity[2](jband, iband)};
                                accumulate_dynamic_intraband_wing_for_state(
                                    omega, block_velocity, C_mnk(loc_m, loc_n), minus_fd_derivative,
                                    full_bz_kpoint_weight, wing_mu_for_mu);
                            }
                        }
                    }

                    for (int iocc = 0; iocc != n_states; iocc++)
                    {
                        const int loc_m = desc_nband_nband.indx_g2l_r(iocc);
                        if (loc_m < 0) continue;

                        for (int iunocc = iocc + 1; iunocc != n_states; iunocc++)
                        {
                            const double retained = retained_band_pair_weight(isp, ik, iocc, iunocc);
                            if (retained == 0.0) continue;
                            const int loc_n = desc_nband_nband.indx_g2l_c(iunocc);
                            if (loc_n < 0) continue;

                            const double egap =
                                eigenvalues[isp](ik, iunocc) - eigenvalues[isp](ik, iocc);
                            if (fd_reference.enabled && degenerate_groups.same(iocc, iunocc)) continue;
                            double factor1 = 0.0;
                            double factor2 = 0.0;
                            if (fd_reference.enabled)
                            {
                                // Combine time-reversal partners before any degenerate division.
                                factor1 = headwing_transition_weight(
                                    wg(ik, iocc), wg(ik, iunocc), n_spin, use_soc_wing);
                            }
                            else if (use_soc_wing)
                            {
                                factor1 = wg(ik, iocc) * (1.0 - wg(ik, iunocc) * nk);
                                factor2 = wg(ik, iunocc) * (1.0 - wg(ik, iocc) * nk);
                            }
                            else
                            {
                                factor1 = wg(ik, iocc) / 2 * n_spin *
                                          (1.0 - wg(ik, iunocc) / 2 * n_spin * nk);
                                factor2 = wg(ik, iunocc) / 2 * n_spin *
                                          (1.0 - wg(ik, iocc) / 2 * n_spin * nk);
                            }
                            if (factor1 <= 1.e-8 && factor2 <= 1.e-8) continue;
                            factor1 *= retained;
                            factor2 *= retained;

                            const auto c_mn = C_mnk(loc_m, loc_n);
                            const std::array<std::complex<double>, 3> velocity_unocc_occ{
                                velocity[0](iunocc, iocc), velocity[1](iunocc, iocc),
                                velocity[2](iunocc, iocc)};
                            accumulate_wing_mu_for_pair(this->omega, velocity_unocc_occ, c_mn, egap,
                                                        2.0 * factor1, 2.0 * factor2, wing_mu_for_mu,
                                                        wing_mu_k_iomega0_for_mu);
                        }
                    }
                }
                // profiler.stop("compute_wing");
            }
        }

        if (comm_h.is_root())
        {
            for (int ik = 0; ik != nk; ++ik)
            {
                const auto begin = local_wing_mu_k_iomega0.begin() + as_size(ik * n_abf) * 3;
                const auto end = begin + as_size(n_abf) * 3;
                print_wing_mu_k_contribution_gram("full_bz", ik, kfrac_band[ik],
                                                  {begin, end}, n_abf);
            }
        }
    if (use_kblacs)
    {
        Cs_IJ_k.clear();
        profiler.stop("headwing_transform_Cs2mnk_kblacs_para");
    }
    }

    profiler.start("Comm_wing");
    allreduce_sum_complex_chunked(local_wing_mu, comm_h.comm);
    if (fd_reference.enabled)
        MPI_Allreduce(MPI_IN_PLACE, local_static_intraband_wing_mu.data(), n_abf,
                      MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
    if (static_body_audit)
        allreduce_sum_complex_chunked(static_body_vertices, comm_h.comm);
    profiler.stop("Comm_wing");

    if (static_body_audit)
    {
        std::vector<std::complex<double>> body_mu(as_size(n_abf) * as_size(n_abf), 0.0);
        for (int isp = 0; isp != n_spin; ++isp)
        {
            const auto &eigenvalues = meanfield_df.get_eigenvals()[isp];
            for (int ik = 0; ik != nk; ++ik)
            {
                const HeadwingDegenerateGroups groups(eigenvalues, ik, n_states);
                for (int iband = 0; iband != n_states; ++iband)
                {
                    const double minus_fd_derivative = -fermi_dirac_derivative(
                        groups.mean_energy(iband) - fd_reference.chemical_potential_ha,
                        fd_reference.kbt_ha);
                    for (int jband = 0; jband != n_states; ++jband)
                    {
                        if (!groups.same(iband, jband)) continue;
                        const double weight = -full_bz_kpoint_weight * minus_fd_derivative;
                        for (int mu = 0; mu != n_abf; ++mu)
                        {
                            const auto vertex_mu = static_body_vertices.at(
                                static_body_audit_vertex_index(isp, ik, mu, iband, jband, nk,
                                                               n_abf, n_states));
                            for (int nu = 0; nu != n_abf; ++nu)
                            {
                                const auto vertex_nu = static_body_vertices.at(
                                    static_body_audit_vertex_index(isp, ik, nu, iband, jband, nk,
                                                                   n_abf, n_states));
                                body_mu.at(as_size(mu) * n_abf + nu) +=
                                    weight * vertex_mu * std::conj(vertex_nu);
                            }
                        }
                    }
                }
            }
        }
        const double spin_prefactor =
            headwing_spin_prefactor(n_spin, meanfield_df.get_n_spinor() > 1);
        for (auto &value : body_mu) value *= spin_prefactor;
        this->static_intraband_chi0_mu_body_audit_ = std::move(body_mu);
        if (comm_h.is_root())
            global::lib_printf(
                "Metallic static 2D body audit: constructed f' auxiliary response (%d x %d)\\n",
                n_abf, n_abf);
    }
    double dielectric_unit = cal_factor("wing");
    if (fd_reference.enabled)
    {
        this->static_intraband_chi0v_wing_mu_ = std::move(local_static_intraband_wing_mu);
        for (auto &value : this->static_intraband_chi0v_wing_mu_)
            value *= dielectric_unit * headwing_spin_prefactor(n_spin, use_soc);
    }

    for (int alpha = 0; alpha != 3; alpha++)
    {
        for (int mu = 0; mu != n_abf; mu++)
        {
            for (std::size_t iomega = 0; iomega != this->omega.size(); iomega++)
            {
                const std::size_t index =
                    as_size(mu) * this->omega.size() * 3 + iomega * 3 + as_size(alpha);
                this->wing_mu.at(iomega)(mu, alpha) = local_wing_mu[index];
                this->wing_mu.at(iomega)(mu, alpha) *=
                    -dielectric_unit * headwing_spin_prefactor(n_spin, use_soc);
            }
        }
    }
    // transform_mu_to_lambda();
    if (comm_h.is_root()) std::cout << "* Success: calculate wing term." << std::endl;

    // this->wing_mu.clear();
    release_free_mem();
    profiler.stop("cal_wing_mu");
};

void diele_func::cal_wing_symmetric(const Cs_LRI &Cs_data, double coulomb_eigen_threshold,
                                    const atpair_k_cplx_mat_t &Vq)
{
    using global::profiler;
    profiler.start("cal_wing_mu");

    init_wing(coulomb_eigen_threshold, Vq);
    std::vector<std::complex<double>> local_wing_mu;
    local_wing_mu.resize(this->omega.size() * 3 * n_abf, 0.0);
    std::vector<std::complex<double>> local_static_intraband_wing_mu(as_size(n_abf), 0.0);

    const bool use_kblacs = use_kpara_eigvec_;
    if (use_kblacs &&
        (!use_matching_kpoint_blacs(nk, kblacs_ctxt_) || desc_wfc_kblacs_ == nullptr ||
         !desc_wfc_kblacs_->is_initialized()))
    {
        throw LIBRPA_RUNTIME_ERROR(
            "k-local symmetric head/wing requires an initialized SCF k-BLACS context and "
            "wave-function descriptor");
    }
    const BlacsCtxtHandler &wing_blacs_h = use_kblacs ? kblacs_ctxt_->blacs_h : blacs_h;
    const auto kpoints_local = headwing_local_kpoints(nk, use_kblacs ? kblacs_ctxt_ : nullptr);

    if (symmetry_context_ == nullptr)
        throw std::runtime_error("cal_wing_symmetric: symmetry context is not set");
    const auto &ctx = *symmetry_context_;
    const auto member_targets =
        librpa_int::build_symmetry_kstar_member_kfrac_targets(ctx, pbc_);
    const auto fourier_targets = build_headwing_symmetry_fourier_targets(ctx, pbc_, kfrac_band);

    const int n_kpoints_ibz = nk;
    const int n_spinor = meanfield_df.get_n_spinor();
    const int n_kpoints_bz = static_cast<int>(ctx.count_kstar_members());
    const double bz_weight_scale_wing =
        static_cast<double>(n_kpoints_ibz) / static_cast<double>(n_kpoints_bz);
    const bool use_direct_inputs = has_direct_full_bz_headwing_inputs();
    if (!use_direct_inputs && use_kblacs)
        throw LIBRPA_RUNTIME_ERROR(
            "IBZ-only head/wing reconstruction requires undistributed AO/band WFC blocks");

    const auto &fd_reference = meanfield_df.get_fermi_dirac_reference();
    const bool allow_fast_symmetric =
        !use_kblacs && !debug && wing_fast_path_enabled_by_env(comm_h);
    if (allow_fast_symmetric)
    {
        // Fast exact contraction path for undistributed (!use_kblacs) symmetric wing:
        // Avoids O(N_kbz * N_abf) ScaLAPACK pgemr2d/pgemm calls on small matrices by
        // forming M_plus(k_bz, i, j, w, alpha) = sum_s W^H X(k_bz, w, alpha) W once per
        // BZ k-point, Fourier-accumulating onto local Cs_data.data_libri (I, J, R) blocks,
        // and contracting each real Cs(mu, i, j) block with a single BLAS dgemm.
        const auto wfc_layouts = atomic_basis_wfc_.build_species_basis_layouts(ctx.atom_to_type);
        const int n_omega = static_cast<int>(this->omega.size());
        const int n_wa = n_omega * 3;
        const int n_wa_total = n_wa + (fd_reference.enabled ? 1 : 0);
        const bool use_soc_wing = n_spinor > 1;
        const auto &eigenvalues = this->meanfield_df.get_eigenvals();
        const auto &wfc_part_range = atomic_basis_wfc_.get_part_range();
        const auto &abf_part_range = atomic_basis_abf_.get_part_range();
        const double full_bz_kpoint_weight = 1.0 / static_cast<double>(n_kpoints_bz);

        if (fd_reference.enabled)
        {
            for (int iomega = 0; iomega != n_omega; ++iomega)
            {
                if (!std::isfinite(this->omega[iomega]) || this->omega[iomega] < 0.0)
                    throw std::invalid_argument(
                        "dynamic intraband wing requires finite nonnegative frequencies");
            }
        }

        struct LocalCsBlock
        {
            int I;
            int J;
            Vector3_Order<int> R;
            int n_mu;
            int n_I;
            int n_J;
            int off_mu;
            int off_I;
            int off_J;
            const RI::Tensor<double> *tensor;
        };

        std::vector<LocalCsBlock> local_blocks;
        for (const auto &[I, JR_Cs] : Cs_data.data_libri)
        {
            const int n_mu = static_cast<int>(atomic_basis_abf_.get_atom_nb(I));
            const int n_I = static_cast<int>(atomic_basis_wfc_.get_atom_nb(I));
            const int off_mu = static_cast<int>(abf_part_range[I]);
            const int off_I = static_cast<int>(wfc_part_range[I]);
            for (const auto &[JR, Cs] : JR_Cs)
            {
                if (Cs.empty()) continue;
                const int J = JR.first;
                const auto &Ra = JR.second;
                const int n_J = static_cast<int>(atomic_basis_wfc_.get_atom_nb(J));
                const int off_J = static_cast<int>(wfc_part_range[J]);
                local_blocks.push_back(
                    {I, J, Vector3_Order<int>{Ra[0], Ra[1], Ra[2]},
                     n_mu, n_I, n_J, off_mu, off_I, off_J, &Cs});
            }
        }

        std::vector<std::vector<std::complex<double>>> B_blocks(local_blocks.size());
        for (std::size_t ib = 0; ib != local_blocks.size(); ++ib)
        {
            const auto &blk = local_blocks[ib];
            B_blocks[ib].assign(as_size(blk.n_I) * as_size(blk.n_J) * as_size(n_wa_total),
                                std::complex<double>{0.0, 0.0});
        }

        std::vector<std::complex<double>> X_all(as_size(n_wa_total) * as_size(n_states) * as_size(n_states));
        std::vector<std::complex<double>> M_plus(as_size(n_wa_total) * as_size(n_basis) * as_size(n_basis));
        auto gpu_wing = WingDeviceContraction::create(wing_blacs_h, n_states, n_basis, n_wa_total);

        for (const int ik_ibz : kpoints_local)
        {
            const auto &k_ibz = kfrac_band[ik_ibz];
            const auto &star = librpa_int::find_symmetry_kstar_for_ibz_kpoint(ctx, k_ibz);
            if (star.members.empty()) throw std::runtime_error("cal_wing_symmetric: empty k-star");
            if (fd_reference.enabled && !use_soc &&
                pbc_.weight_k.size() != static_cast<std::size_t>(n_kpoints_ibz))
                throw std::runtime_error("cal_wing_symmetric: missing IBZ k-point weights");
            const double ibz_kpoint_weight =
                (fd_reference.enabled && !use_soc)
                    ? pbc_.weight_k[static_cast<std::size_t>(ik_ibz)]
                    : (1.0 / static_cast<double>(n_kpoints_ibz));

            std::vector<std::vector<ComplexMatrix>> source_wfc(n_spin);
            if (!use_direct_inputs)
            {
                for (int ispin = 0; ispin != n_spin; ++ispin)
                {
                    source_wfc[ispin].resize(n_spinor);
                    for (int component = 0; component != n_spinor; ++component)
                    {
                        const auto *local = meanfield_df.find_wfc(ispin, component, ik_ibz);
                        const bool complete =
                            local != nullptr && local->nr == n_states && local->nc == n_basis;
                        const int owner = find_mpi_owner_rank(complete, comm_h.comm);
                        if (owner < 0)
                            throw LIBRPA_RUNTIME_ERROR(
                                "IBZ head/wing is missing a complete source WFC component");
                        auto &source = source_wfc[ispin][component];
                        if (comm_h.myid == owner) source = *local;
                        broadcast_ComplexMatrix(source, owner, comm_h.comm);
                    }
                }
            }

            for (std::size_t imember = 0; imember != star.members.size(); ++imember)
            {
                const auto &member = star.members[imember];
                const auto &k_bz =
                    member_targets.empty() ? member.k_bz : member_targets[ik_ibz][imember];

                std::vector<std::array<ComplexMatrix, 3>> velocity_bz(n_spin);
                for (int ispin = 0; ispin != n_spin; ++ispin)
                {
                    velocity_bz[ispin] =
                        use_direct_inputs
                            ? direct_full_bz_velocity_for_kstar_member(
                                  direct_full_bz_velocity_,
                                  direct_full_bz_velocity_member_source_ik_,
                                  ispin, ik_ibz, imember)
                            : rotate_headwing_velocity_to_kstar_member(
                                  ctx, member,
                                  {velocity_[ispin][ik_ibz][0], velocity_[ispin][ik_ibz][1],
                                   velocity_[ispin][ik_ibz][2]},
                                  n_states, member.time_reversal);
                }

                std::vector<std::vector<ComplexMatrix>> wfc_bz_storage(n_spin);
                std::vector<std::vector<const ComplexMatrix *>> wfc_bz_ptrs(n_spin);
                for (int ispin = 0; ispin != n_spin; ++ispin)
                {
                    wfc_bz_storage[ispin].resize(n_spinor);
                    wfc_bz_ptrs[ispin].resize(n_spinor, nullptr);
                    if (!use_direct_inputs)
                    {
                        std::exception_ptr restore_error;
                        try
                        {
                            if (n_spinor == 2)
                            {
                                const auto restored = rotate_headwing_spinor_wfc_to_kstar_member(
                                    ctx, member, wfc_layouts, atom_nw, k_ibz,
                                    {source_wfc[ispin][0], source_wfc[ispin][1]}, &k_bz);
                                for (int component = 0; component != 2; ++component)
                                    wfc_bz_storage[ispin][component] = restored[component];
                            }
                            else
                            {
                                wfc_bz_storage[ispin][0] = rotate_headwing_wfc_to_kstar_member(
                                    ctx, member, wfc_layouts, atom_nw, k_ibz,
                                    source_wfc[ispin][0], &k_bz);
                            }
                            for (int component = 0; component != n_spinor; ++component)
                                wfc_bz_ptrs[ispin][component] = &wfc_bz_storage[ispin][component];
                        }
                        catch (...)
                        {
                            restore_error = std::current_exception();
                        }
                        const int failed = restore_error ? 1 : 0;
                        int any_failed = 0;
                        comm_h.allreduce(&failed, &any_failed, 1, MPI_MAX);
                        if (any_failed)
                        {
                            if (restore_error) std::rethrow_exception(restore_error);
                            throw LIBRPA_RUNTIME_ERROR(
                                "IBZ head/wing WFC reconstruction failed on another MPI rank");
                        }
                    }
                    else
                    {
                        for (int ispinor = 0; ispinor != n_spinor; ++ispinor)
                        {
                            wfc_bz_ptrs[ispin][ispinor] = &direct_full_bz_wfc_for_kstar_member(
                                direct_full_bz_wfc_, direct_full_bz_velocity_member_source_ik_,
                                ispin, ispinor, ik_ibz, imember);
                        }
                    }
                }

                std::fill(M_plus.begin(), M_plus.end(), std::complex<double>{0.0, 0.0});
                const std::size_t n_ss = as_size(n_states) * as_size(n_states);
                const std::size_t n_bb = as_size(n_basis) * as_size(n_basis);

                for (int isp = 0; isp != n_spin; ++isp)
                {
                    std::fill(X_all.begin(), X_all.end(), std::complex<double>{0.0, 0.0});
                    const auto &wg = this->meanfield_df.get_weight()[isp];
                    const auto &velocity = velocity_bz[isp];
                    const auto degenerate_groups =
                        fd_reference.enabled
                            ? HeadwingDegenerateGroups(eigenvalues[isp], ik_ibz, n_states)
                            : HeadwingDegenerateGroups{};

                    if (fd_reference.enabled)
                    {
                        auto *X_static = X_all.data() + as_size(n_wa) * n_ss;
                        const std::complex<double> imaginary_unit{0.0, 1.0};
                        for (int iband = 0; iband != n_states; ++iband)
                        {
                            const double minus_fd_derivative =
                                -fermi_dirac_derivative(degenerate_groups.mean_energy(iband) -
                                                            fd_reference.chemical_potential_ha,
                                                        fd_reference.kbt_ha);
                            if (!std::isfinite(minus_fd_derivative) || minus_fd_derivative < 0.0)
                                throw std::invalid_argument(
                                    "dynamic intraband wing requires a finite nonnegative -df/de");
                            if (minus_fd_derivative == 0.0) continue;
                            for (int jband = 0; jband != n_states; ++jband)
                            {
                                if (!degenerate_groups.same(iband, jband)) continue;
                                if (iband == jband)
                                    X_static[as_size(iband) * n_states + jband] -=
                                        full_bz_kpoint_weight * minus_fd_derivative;
                                const std::array<std::complex<double>, 3> block_velocity{
                                    velocity[0](jband, iband), velocity[1](jband, iband),
                                    velocity[2](jband, iband)};
                                for (int iomega = 0; iomega != n_omega; ++iomega)
                                {
                                    const double omega_ev = this->omega[iomega];
                                    if (omega_ev == 0.0) continue;
                                    const std::complex<double> coeff =
                                        imaginary_unit * full_bz_kpoint_weight *
                                        minus_fd_derivative / omega_ev;
                                    for (int alpha = 0; alpha != 3; ++alpha)
                                    {
                                        const int wa = iomega * 3 + alpha;
                                        auto *X_wa = X_all.data() + as_size(wa) * n_ss;
                                        X_wa[as_size(iband) * n_states + jband] +=
                                            coeff * block_velocity[alpha];
                                    }
                                }
                            }
                        }
                    }

                    const double wg_member_scale =
                        (use_soc_wing || !ibz_occupations_star_weighted)
                            ? bz_weight_scale_wing
                            : 1.0 / static_cast<double>(star.members.size());
                    for (int iocc = 0; iocc != n_states; ++iocc)
                    {
                        const double wg_occ =
                            fd_reference.enabled
                                ? full_bz_occupation_weight(wg(ik_ibz, iocc),
                                                            ibz_kpoint_weight, n_kpoints_bz)
                                : wg(ik_ibz, iocc) * wg_member_scale;
                        for (int iunocc = iocc + 1; iunocc != n_states; ++iunocc)
                        {
                            if (fd_reference.enabled && degenerate_groups.same(iocc, iunocc))
                                continue;
                            const double wg_unocc =
                                fd_reference.enabled
                                    ? full_bz_occupation_weight(wg(ik_ibz, iunocc),
                                                                ibz_kpoint_weight, n_kpoints_bz)
                                    : wg(ik_ibz, iunocc) * wg_member_scale;
                            double factor1 = 0.0;
                            double factor2 = 0.0;
                            if (fd_reference.enabled)
                            {
                                factor1 = headwing_transition_weight(wg_occ, wg_unocc, n_spin,
                                                                     use_soc_wing);
                            }
                            else if (use_soc_wing)
                            {
                                factor1 = wg_occ * (1.0 - wg_unocc * n_kpoints_bz);
                                factor2 = wg_unocc * (1.0 - wg_occ * n_kpoints_bz);
                            }
                            else
                            {
                                factor1 = wg_occ / 2 * n_spin *
                                          (1.0 - wg_unocc / 2 * n_spin * n_kpoints_bz);
                                factor2 = wg_unocc / 2 * n_spin *
                                          (1.0 - wg_occ / 2 * n_spin * n_kpoints_bz);
                            }
                            if (factor1 <= 1.e-8 && factor2 <= 1.e-8) continue;
                            const double scaled_f1 = 2.0 * factor1;
                            const double scaled_f2 = 2.0 * factor2;

                            const double egap =
                                eigenvalues[isp](ik_ibz, iunocc) - eigenvalues[isp](ik_ibz, iocc);
                            const double egap2 = egap * egap;
                            const std::array<std::complex<double>, 3> v_uo{
                                velocity[0](iunocc, iocc), velocity[1](iunocc, iocc),
                                velocity[2](iunocc, iocc)};
                            for (int iomega = 0; iomega != n_omega; ++iomega)
                            {
                                const double omega_ev = this->omega[iomega];
                                const double inv_denom = 1.0 / (omega_ev * omega_ev + egap2);
                                for (int alpha = 0; alpha != 3; ++alpha)
                                {
                                    const int wa = iomega * 3 + alpha;
                                    auto *X_wa = X_all.data() + as_size(wa) * n_ss;
                                    if (scaled_f2 > 1.e-8)
                                        X_wa[as_size(iocc) * n_states + iunocc] +=
                                            (scaled_f2 * inv_denom) * v_uo[alpha];
                                    if (scaled_f1 > 1.e-8)
                                        X_wa[as_size(iunocc) * n_states + iocc] +=
                                            (scaled_f1 * inv_denom) * std::conj(v_uo[alpha]);
                                }
                            }
                        }
                    }

                    for (int is1 = 0; is1 != n_spinor; ++is1)
                    {
                        const ComplexMatrix *wfc = wfc_bz_ptrs[isp][is1];
                        const std::complex<double> *W_ptr = wfc->c;
                        if (gpu_wing)
                        {
                            const bool accumulate = !(isp == 0 && is1 == 0);
                            gpu_wing->run(W_ptr, X_all.data(), M_plus.data(), n_wa_total, accumulate);
                        }
                        else
                        {
#pragma omp parallel for schedule(static)
                            for (int wa = 0; wa < n_wa_total; ++wa)
                            {
                                std::vector<std::complex<double>> T(
                                    as_size(n_states) * as_size(n_basis), {0.0, 0.0});
                                const auto *X_wa = X_all.data() + as_size(wa) * n_ss;
                                auto *M_wa = M_plus.data() + as_size(wa) * n_bb;
                                LapackConnector::gemm('N', 'N', n_states, n_basis, n_states,
                                                      std::complex<double>{1.0, 0.0},
                                                      X_wa, n_states, W_ptr, n_basis,
                                                      std::complex<double>{0.0, 0.0},
                                                      T.data(), n_basis);
                                LapackConnector::gemm('C', 'N', n_basis, n_basis, n_states,
                                                      std::complex<double>{1.0, 0.0},
                                                      W_ptr, n_basis, T.data(), n_basis,
                                                      std::complex<double>{1.0, 0.0},
                                                      M_wa, n_basis);
                            }
                        }
                    }
                }

                const auto n_blk = static_cast<std::ptrdiff_t>(local_blocks.size());
#pragma omp parallel for schedule(static)
                for (std::ptrdiff_t ib = 0; ib < n_blk; ++ib)
                {
                    const auto &blk = local_blocks[static_cast<std::size_t>(ib)];
                    auto &B = B_blocks[static_cast<std::size_t>(ib)];
                    const double ang = (k_bz * blk.R) * TWO_PI;
                    const std::complex<double> phase_p{std::cos(ang), std::sin(ang)};
                    const std::complex<double> phase_m{phase_p.real(), -phase_p.imag()};
                    for (int wa = 0; wa != n_wa_total; ++wa)
                    {
                        const auto *M_wa = M_plus.data() + as_size(wa) * n_bb;
                        for (int i_ab = 0; i_ab != blk.n_I; ++i_ab)
                        {
                            const int i_gl = blk.off_I + i_ab;
                            for (int j_ab = 0; j_ab != blk.n_J; ++j_ab)
                            {
                                const int j_gl = blk.off_J + j_ab;
                                const auto mp = M_wa[as_size(i_gl) * n_basis + j_gl];
                                const auto mm = M_wa[as_size(j_gl) * n_basis + i_gl];
                                B[(as_size(i_ab) * blk.n_J + j_ab) * n_wa_total + wa] +=
                                    phase_p * mp + phase_m * mm;
                            }
                        }
                    }
                }
            }
        }

        for (std::size_t ib = 0; ib != local_blocks.size(); ++ib)
        {
            const auto &blk = local_blocks[ib];
            const int n_ij = blk.n_I * blk.n_J;
            if (blk.n_mu == 0 || n_ij == 0 || n_wa_total == 0) continue;
            const double *C_ptr = blk.tensor->ptr();
            const double *B_ptr = reinterpret_cast<const double *>(B_blocks[ib].data());
            if (!fd_reference.enabled)
            {
                double *W_ptr = reinterpret_cast<double *>(
                    local_wing_mu.data() + as_size(blk.off_mu) * as_size(n_wa));
                LapackConnector::gemm('N', 'N', blk.n_mu, 2 * n_wa, n_ij, 1.0,
                                      C_ptr, n_ij, B_ptr, 2 * n_wa, 1.0, W_ptr, 2 * n_wa);
            }
            else
            {
                std::vector<std::complex<double>> W_blk(
                    as_size(blk.n_mu) * as_size(n_wa_total), std::complex<double>{0.0, 0.0});
                double *W_blk_ptr = reinterpret_cast<double *>(W_blk.data());
                LapackConnector::gemm('N', 'N', blk.n_mu, 2 * n_wa_total, n_ij, 1.0,
                                      C_ptr, n_ij, B_ptr, 2 * n_wa_total, 0.0,
                                      W_blk_ptr, 2 * n_wa_total);
                for (int m = 0; m != blk.n_mu; ++m)
                {
                    const int mu = blk.off_mu + m;
                    const auto *src = W_blk.data() + as_size(m) * as_size(n_wa_total);
                    auto *dst = local_wing_mu.data() + as_size(mu) * as_size(n_wa);
                    for (int wa = 0; wa != n_wa; ++wa) dst[wa] += src[wa];
                    local_static_intraband_wing_mu[as_size(mu)] += src[n_wa];
                }
            }
        }
    }
    else
    {
    ArrayDesc desc_nao_nao(wing_blacs_h);
    desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);
    std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> Cs_IJ;
    HeadwingCsIJKMap Cs_IJ_k;
    if (use_kblacs)
    {
        profiler.start("headwing_transform_Cs2mnk_kblacs_para");
        profiler.start("headwing_transform_Cs2mnk_sym_kblacs_para");
        Cs_IJ_k = redistribute_headwing_cs_ijk(
            Cs_data, atomic_basis_wfc_, atomic_basis_abf_, fourier_targets.targets,
            kpoints_local, desc_nao_nao, comm_h);
    }
    else
    {
        const auto set_IJ_nao_nao = get_necessary_IJ_from_block_2D(
            atomic_basis_wfc_, atomic_basis_wfc_, desc_nao_nao);
        const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nao_nao);
        Cs_IJ = comm_map2_first(comm_h.comm, Cs_data.data_libri, s0_s1.first, s0_s1.second);
    }

    const double full_bz_kpoint_weight = 1.0 / static_cast<double>(n_kpoints_bz);
    const bool source_rank = wing_blacs_h.myprow == 0 && wing_blacs_h.mypcol == 0;
    const auto wfc_layouts = atomic_basis_wfc_.build_species_basis_layouts(ctx.atom_to_type);

    for (const int ik_ibz : kpoints_local)
    {
        const auto &k_ibz = kfrac_band[ik_ibz];
        const auto &star = librpa_int::find_symmetry_kstar_for_ibz_kpoint(ctx, k_ibz);
        if (star.members.empty()) throw std::runtime_error("cal_wing_symmetric: empty k-star");
        if (fd_reference.enabled && !use_soc &&
            pbc_.weight_k.size() != static_cast<std::size_t>(n_kpoints_ibz))
            throw std::runtime_error("cal_wing_symmetric: missing IBZ k-point weights");
        const double ibz_kpoint_weight =
            (fd_reference.enabled && !use_soc)
                ? pbc_.weight_k[static_cast<std::size_t>(ik_ibz)]
                : (1.0 / static_cast<double>(n_kpoints_ibz));

        // Replicate only the current representative's paired components. The
        // caller may own whole WFC blocks on different MPI ranks; no full-BZ
        // coefficient cache is constructed by this route.
        std::vector<std::vector<ComplexMatrix>> source_wfc(n_spin);
        if (!use_direct_inputs)
            for (int ispin = 0; ispin != n_spin; ++ispin)
            {
                source_wfc[ispin].resize(n_spinor);
                for (int component = 0; component != n_spinor; ++component)
                {
                    const auto *local = meanfield_df.find_wfc(ispin, component, ik_ibz);
                    const bool complete =
                        local != nullptr && local->nr == n_states && local->nc == n_basis;
                    const int owner = find_mpi_owner_rank(complete, comm_h.comm);
                    if (owner < 0)
                        throw LIBRPA_RUNTIME_ERROR(
                            "IBZ head/wing is missing a complete source WFC component");
                    auto &source = source_wfc[ispin][component];
                    if (comm_h.myid == owner) source = *local;
                    broadcast_ComplexMatrix(source, owner, comm_h.comm);
                }
            }

        for (std::size_t imember = 0; imember != star.members.size(); ++imember)
        {
            const auto &member = star.members[imember];
            const auto &k_bz =
                member_targets.empty() ? member.k_bz : member_targets[ik_ibz][imember];
            std::vector<std::complex<double>> member_wing_mu_iomega0(as_size(n_abf) * 3, 0.0);
            const int target_id =
                fourier_targets.target_ids_by_ibz_member.at(ik_ibz).at(imember);

            std::vector<std::array<ComplexMatrix, 3>> velocity_bz(n_spin);
            for (int ispin = 0; ispin != n_spin; ++ispin)
            {
                velocity_bz[ispin] =
                    use_direct_inputs
                        ? direct_full_bz_velocity_for_kstar_member(
                              direct_full_bz_velocity_, direct_full_bz_velocity_member_source_ik_,
                              ispin, ik_ibz, imember)
                        : rotate_headwing_velocity_to_kstar_member(
                              ctx, member,
                              {velocity_[ispin][ik_ibz][0], velocity_[ispin][ik_ibz][1],
                               velocity_[ispin][ik_ibz][2]},
                              n_states, member.time_reversal);
            }

            std::vector<std::vector<ComplexMatrix>> wfc_bz_storage(n_spin);
            std::vector<std::vector<const ComplexMatrix *>> wfc_bz_ptrs(n_spin);
            for (int ispin = 0; ispin != n_spin; ++ispin)
            {
                wfc_bz_storage[ispin].resize(n_spinor);
                wfc_bz_ptrs[ispin].resize(n_spinor, nullptr);
                if (!use_direct_inputs)
                {
                    std::exception_ptr restore_error;
                    try
                    {
                        if (source_rank)
                        {
                            if (n_spinor == 2)
                            {
                                const auto restored = rotate_headwing_spinor_wfc_to_kstar_member(
                                    ctx, member, wfc_layouts, atom_nw, k_ibz,
                                    {source_wfc[ispin][0], source_wfc[ispin][1]}, &k_bz);
                                for (int component = 0; component != 2; ++component)
                                    wfc_bz_storage[ispin][component] = restored[component];
                            }
                            else
                                wfc_bz_storage[ispin][0] = rotate_headwing_wfc_to_kstar_member(
                                    ctx, member, wfc_layouts, atom_nw, k_ibz, source_wfc[ispin][0],
                                    &k_bz);
                            for (int component = 0; component != n_spinor; ++component)
                                wfc_bz_ptrs[ispin][component] = &wfc_bz_storage[ispin][component];
                        }
                    }
                    catch (...)
                    {
                        restore_error = std::current_exception();
                    }
                    // All ranks must reject a failed root reconstruction before
                    // entering the distributed RI charge-vertex transform.
                    const int failed = restore_error ? 1 : 0;
                    int any_failed = 0;
                    comm_h.allreduce(&failed, &any_failed, 1, MPI_MAX);
                    if (any_failed)
                    {
                        if (restore_error) std::rethrow_exception(restore_error);
                        throw LIBRPA_RUNTIME_ERROR(
                            "IBZ head/wing WFC reconstruction failed on another MPI rank");
                    }
                }
                for (int ispinor = 0; ispinor != n_spinor; ++ispinor)
                {
                    if (!use_direct_inputs || (!use_kblacs && !source_rank)) continue;
                    const auto &wfc_full = direct_full_bz_wfc_for_kstar_member(
                        direct_full_bz_wfc_, direct_full_bz_velocity_member_source_ik_,
                        ispin, ispinor, ik_ibz, imember);
                    if (use_kblacs)
                    {
                        wfc_bz_storage[ispin][ispinor] =
                            localize_direct_full_bz_wfc(wfc_full, *desc_wfc_kblacs_);
                        wfc_bz_ptrs[ispin][ispinor] = &wfc_bz_storage[ispin][ispinor];
                    }
                    else
                    {
                        wfc_bz_ptrs[ispin][ispinor] = &wfc_full;
                    }
                }
            }

            for (int mu = 0; mu != n_abf; ++mu)
            {
                auto *wing_mu_for_mu = local_wing_mu.data() + as_size(mu) * this->omega.size() * 3;
                auto *member_wing_mu_iomega0_for_mu =
                    member_wing_mu_iomega0.data() + as_size(mu) * 3;

                for (int isp = 0; isp != n_spin; ++isp)
                {
                    auto desc_C_mnk =
                        use_kblacs
                            ? transform_Cs2mnk_kblacs(ik_ibz, target_id, mu, Cs_IJ_k,
                                                      wing_blacs_h, &wfc_bz_ptrs, isp)
                            : transform_Cs2mnk_kblacs(ik_ibz, mu, Cs_IJ, wing_blacs_h,
                                                      k_bz, &wfc_bz_ptrs, isp);
                    auto &desc_nband_nband = desc_C_mnk.first;
                    auto &C_mnk = desc_C_mnk.second;
                    print_wing_cmnk_probe("sym_restored", mu, k_bz, desc_nband_nband, C_mnk,
                                          debug);
                    const bool use_soc_wing = meanfield_df.get_n_spinor() > 1;
                    const auto &eigenvalues = this->meanfield_df.get_eigenvals();
                    const auto &wg = this->meanfield_df.get_weight()[isp];
                    const auto &velocity = velocity_bz[isp];
                    const auto degenerate_groups =
                        fd_reference.enabled
                            ? HeadwingDegenerateGroups(eigenvalues[isp], ik_ibz, n_states)
                            : HeadwingDegenerateGroups{};

                    if (fd_reference.enabled)
                    {
                        for (int iband = 0; iband != n_states; ++iband)
                        {
                            const int loc_m = desc_nband_nband.indx_g2l_r(iband);
                            if (loc_m < 0) continue;
                            const double minus_fd_derivative =
                                -fermi_dirac_derivative(degenerate_groups.mean_energy(iband) -
                                                            fd_reference.chemical_potential_ha,
                                                        fd_reference.kbt_ha);
                            for (int jband = 0; jband != n_states; ++jband)
                            {
                                const int loc_n = desc_nband_nband.indx_g2l_c(jband);
                                if (loc_n < 0 || !degenerate_groups.same(iband, jband))
                                    continue;
                                if (iband == jband)
                                    local_static_intraband_wing_mu[as_size(mu)] -=
                                        full_bz_kpoint_weight * minus_fd_derivative *
                                        C_mnk(loc_m, loc_n);
                                const std::array<std::complex<double>, 3> block_velocity{
                                    velocity[0](jband, iband), velocity[1](jband, iband),
                                    velocity[2](jband, iband)};
                                accumulate_dynamic_intraband_wing_for_state(
                                    omega, block_velocity, C_mnk(loc_m, loc_n), minus_fd_derivative,
                                    full_bz_kpoint_weight, wing_mu_for_mu);
                            }
                        }
                    }

                    for (int iocc = 0; iocc != n_states; iocc++)
                    {
                        const int loc_m = desc_nband_nband.indx_g2l_r(iocc);
                        if (loc_m < 0) continue;

                        for (int iunocc = iocc + 1; iunocc != n_states; iunocc++)
                        {
                            const int loc_n = desc_nband_nband.indx_g2l_c(iunocc);
                            if (loc_n < 0) continue;

                            const double egap =
                                eigenvalues[isp](ik_ibz, iunocc) - eigenvalues[isp](ik_ibz, iocc);
                            if (fd_reference.enabled && degenerate_groups.same(iocc, iunocc)) continue;
                            const double wg_member_scale =
                                (use_soc_wing || !ibz_occupations_star_weighted)
                                    ? bz_weight_scale_wing
                                    : 1.0 / static_cast<double>(star.members.size());
                            const double wg_occ =
                                fd_reference.enabled
                                    ? full_bz_occupation_weight(wg(ik_ibz, iocc),
                                                                ibz_kpoint_weight, n_kpoints_bz)
                                    : wg(ik_ibz, iocc) * wg_member_scale;
                            const double wg_unocc =
                                fd_reference.enabled
                                    ? full_bz_occupation_weight(wg(ik_ibz, iunocc),
                                                                ibz_kpoint_weight, n_kpoints_bz)
                                    : wg(ik_ibz, iunocc) * wg_member_scale;
                            double factor1 = 0.0;
                            double factor2 = 0.0;
                            if (fd_reference.enabled)
                            {
                                factor1 = headwing_transition_weight(wg_occ, wg_unocc, n_spin,
                                                                     use_soc_wing);
                            }
                            else if (use_soc_wing)
                            {
                                factor1 = wg_occ * (1.0 - wg_unocc * n_kpoints_bz);
                                factor2 = wg_unocc * (1.0 - wg_occ * n_kpoints_bz);
                            }
                            else
                            {
                                factor1 = wg_occ / 2 * n_spin *
                                          (1.0 - wg_unocc / 2 * n_spin * n_kpoints_bz);
                                factor2 = wg_unocc / 2 * n_spin *
                                          (1.0 - wg_occ / 2 * n_spin * n_kpoints_bz);
                            }
                            if (factor1 <= 1.e-8 && factor2 <= 1.e-8) continue;

                            const auto c_mn = C_mnk(loc_m, loc_n);
                            const std::array<std::complex<double>, 3> velocity_unocc_occ{
                                velocity[0](iunocc, iocc), velocity[1](iunocc, iocc),
                                velocity[2](iunocc, iocc)};
                            accumulate_wing_mu_for_pair(this->omega, velocity_unocc_occ, c_mn, egap,
                                                        2.0 * factor1, 2.0 * factor2, wing_mu_for_mu,
                                                        member_wing_mu_iomega0_for_mu);
                        }
                    }
                }
            }
            if (comm_h.is_root())
                print_wing_mu_k_contribution_gram("sym_restored", ik_ibz, k_bz,
                                                  member_wing_mu_iomega0, n_abf, &member);
        }
    }

    if (use_kblacs)
    {
        Cs_IJ_k.clear();
        profiler.stop("headwing_transform_Cs2mnk_sym_kblacs_para");
        profiler.stop("headwing_transform_Cs2mnk_kblacs_para");
    }
    }

    profiler.start("Comm_wing");
    allreduce_sum_complex_chunked(local_wing_mu, comm_h.comm);
    if (fd_reference.enabled)
        MPI_Allreduce(MPI_IN_PLACE, local_static_intraband_wing_mu.data(), n_abf,
                      MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
    profiler.stop("Comm_wing");
    double dielectric_unit = cal_factor("wing");
    if (fd_reference.enabled)
    {
        this->static_intraband_chi0v_wing_mu_ = std::move(local_static_intraband_wing_mu);
        for (auto &value : this->static_intraband_chi0v_wing_mu_)
            value *= dielectric_unit * headwing_spin_prefactor(n_spin, use_soc);
    }

    for (int alpha = 0; alpha != 3; alpha++)
    {
        for (int mu = 0; mu != n_abf; mu++)
        {
            for (std::size_t iomega = 0; iomega != this->omega.size(); iomega++)
            {
                const std::size_t index =
                    as_size(mu) * this->omega.size() * 3 + iomega * 3 + as_size(alpha);
                this->wing_mu.at(iomega)(mu, alpha) = local_wing_mu[index];
                this->wing_mu.at(iomega)(mu, alpha) *=
                    -dielectric_unit * headwing_spin_prefactor(n_spin, use_soc);
            }
        }
    }
    if (comm_h.is_root()) std::cout << "* Success: calculate wing term." << std::endl;
    release_free_mem();
    profiler.stop("cal_wing_mu");
}

std::pair<ArrayDesc, matrix_m<complex<double>>> diele_func::transform_Cs2mnk(
    const int ik, const int mu,
    std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> &Cs_IJ,
    const int spin_filter)
{
    using global::profiler;
    if (spin_filter < -1 || spin_filter >= n_spin)
        throw std::logic_error("transform_Cs2mnk: invalid spin_filter");

    const int n_soc = meanfield_df.get_n_spinor();
    const int Mu = atomic_basis_abf_.get_i_atom(mu);
    const int mu_local = atomic_basis_abf_.get_local_index(mu, Mu);
    const int n_ao_Mu = atomic_basis_wfc_.get_atom_nb(Mu);

    ArrayDesc desc_nband_nao(blacs_h);
    desc_nband_nao.init_1b1p(n_states, n_basis, 0, 0);
    ArrayDesc desc_nband_Mu(blacs_h);
    desc_nband_Mu.init_1b1p(n_states, n_ao_Mu, 0, 0);
    ArrayDesc desc_Mu_nband(blacs_h);
    desc_Mu_nband.init_1b1p(n_ao_Mu, n_states, 0, 0);
    ArrayDesc desc_nao_nao(blacs_h);
    desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);
    ArrayDesc desc_nband_nband(blacs_h);
    desc_nband_nband.init_1b1p(n_states, n_states, 0, 0);

    auto C_nao_nao = init_local_mat<complex<double>>(desc_nao_nao, MAJOR::COL);
    auto C_Mu_nband = init_local_mat<complex<double>>(desc_Mu_nband, MAJOR::COL);
    auto C_nband_nband = init_local_mat<complex<double>>(desc_nband_nband, MAJOR::COL);

    const auto kfrac = kfrac_band[ik];
    const std::function<complex<double>(const int &, const std::pair<int, std::array<int, 3>> &)>
        fourier = [kfrac](const int &I, const std::pair<int, std::array<int, 3>> &J_Ra)
    {
        const auto &Ra = J_Ra.second;
        Vector3<double> R_IJ(Ra[0], Ra[1], Ra[2]);
        const auto ang = (kfrac * R_IJ) * TWO_PI;
        return complex<double>{std::cos(ang), std::sin(ang)};
    };

    C_nao_nao.zero_out();
    C_Mu_nband.zero_out();
    C_nband_nband.zero_out();
    collect_block_from_IJ_storage_tensor_transform_triple(C_nao_nao, desc_nao_nao,
                                                          atomic_basis_wfc_, atomic_basis_wfc_,
                                                          fourier, Cs_IJ, Mu, mu_local);
    print_wing_cnao_probe("full_bz", mu, kfrac, desc_nao_nao, C_nao_nao, debug);
    // if (ik == 1 && mu == 4)
    // {
    //     for (const auto IJRc : Cs_IJ)
    //     {
    //         const auto I = IJRc.first;
    //         for (const auto J_R : IJRc.second)
    //         {
    //             const auto J = J_R.first.first;
    //             const auto R = J_R.first.second;
    //             const auto &tensor = J_R.second;
    //             ofs_myid << "Cs_IJ(" << I << "," << J << "," << R[0] << R[1] << R[2]
    //                      << "):" << tensor(mu_local, 1, 2) << std::endl;
    //         }
    //     }
    //     for (int i = 0; i < n_ao_Mu; i++)
    //     {
    //         const auto i_loc = desc_nao_nao.indx_g2l_r(i);
    //         const auto j_loc = desc_nao_nao.indx_g2l_c(10);
    //         if (i_loc >= 0 && j_loc >= 0)
    //             ofs_myid << "C_nao_nao(" << i << ",10): " << C_nao_nao(i_loc, j_loc) <<
    //             std::endl;
    //     }
    // }
    //  prepare wave function BLACS
    const int spin_begin = spin_filter < 0 ? 0 : spin_filter;
    const int spin_end = spin_filter < 0 ? n_spin : spin_filter + 1;
    for (int ispin = spin_begin; ispin != spin_end; ispin++)
    {
        for (int is1 = 0; is1 != n_soc; is1++)
        {
            for (int is2 = 0; is2 != n_soc; is2++)
            {
                // The RI charge operator is diagonal in spinor space.
                if (is1 != is2) continue;
                const auto *wfc_isp1_k = meanfield_df.find_wfc(ispin, is1, ik);
                const auto *wfc_isp2_k = meanfield_df.find_wfc(ispin, is2, ik);
                const int bad_wfc_local =
                    wfc_isp1_k == nullptr || wfc_isp2_k == nullptr ||
                    wfc_isp1_k->nr != n_states || wfc_isp1_k->nc != n_basis ||
                    wfc_isp2_k->nr != n_states || wfc_isp2_k->nc != n_basis;
                int bad_wfc = 0;
                MPI_Allreduce(&bad_wfc_local, &bad_wfc, 1, MPI_INT, MPI_MAX, comm_h.comm);
                if (bad_wfc)
                    throw LIBRPA_RUNTIME_ERROR(
                        "world-BLACS head/wing rotation requires every rank to own every "
                        "wave function");

                ComplexMatrix wfc_Mu = ComplexMatrix(n_states, n_ao_Mu);
                // #pragma omp parallel for schedule collapse(2)
                for (int n = 0; n < n_states; n++)
                {
                    for (int i = 0; i < n_ao_Mu; i++)
                    {
                        const auto i_Mu = atomic_basis_wfc_.get_global_index(Mu, i);
                        wfc_Mu(n, i) = (*wfc_isp1_k)(n, i_Mu);
                    }
                }
                // blacs_ctxt_global_h.barrier();
                auto wfc1_block = get_local_mat(wfc_Mu.c, MAJOR::ROW, desc_nband_Mu, MAJOR::COL);
                auto wfc2_block =
                    get_local_mat(wfc_isp2_k->c, MAJOR::ROW, desc_nband_nao, MAJOR::COL);
                ScalapackConnector::pgemm_f(
                    'N', 'T', n_ao_Mu, n_states, n_basis, 1.0, C_nao_nao.ptr(),
                    1 + atomic_basis_wfc_.get_part_range()[Mu], 1, desc_nao_nao.desc,
                    wfc2_block.ptr(), 1, 1, desc_nband_nao.desc, 0.0, C_Mu_nband.ptr(), 1, 1,
                    desc_Mu_nband.desc);
                ScalapackConnector::pgemm_f('N', 'N', n_states, n_states, n_ao_Mu, 1.0,
                                            conj(wfc1_block).ptr(), 1, 1, desc_nband_Mu.desc,
                                            C_Mu_nband.ptr(), 1, 1, desc_Mu_nband.desc, 1.0,
                                            C_nband_nband.ptr(), 1, 1, desc_nband_nband.desc);
                ScalapackConnector::pgemm_f('C', 'T', n_states, n_states, n_ao_Mu, 1.0,
                                            C_Mu_nband.ptr(), 1, 1, desc_Mu_nband.desc,
                                            wfc1_block.ptr(), 1, 1, desc_nband_Mu.desc, 1.0,
                                            C_nband_nband.ptr(), 1, 1, desc_nband_nband.desc);
            }
        }
    }
    // profiler.stop("scalapack_multiply");
    return std::make_pair(desc_nband_nband, C_nband_nband);
};

std::pair<ArrayDesc, matrix_m<complex<double>>> diele_func::transform_Cs2mnk_kblacs(
    const int ik, const int mu,
    std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> &Cs_IJ,
    const BlacsCtxtHandler &wing_blacs_h, const Vector3_Order<double> &kfrac,
    const std::vector<std::vector<const ComplexMatrix *>> *wfc_override, const int spin_filter)
{
    if (spin_filter < -1 || spin_filter >= n_spin)
        throw std::logic_error("transform_Cs2mnk_kblacs: invalid spin_filter");

    const int Mu = atomic_basis_abf_.get_i_atom(mu);
    const int mu_local = atomic_basis_abf_.get_local_index(mu, Mu);
    ArrayDesc desc_wfc_src(wing_blacs_h);
    desc_wfc_src.init(n_basis, n_states, n_basis, n_states, 0, 0);
    ArrayDesc desc_nao_nao(wing_blacs_h);
    desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);

    auto C_nao_nao = init_local_mat<complex<double>>(desc_nao_nao, MAJOR::COL);
    const std::function<complex<double>(const int &, const std::pair<int, std::array<int, 3>> &)>
        fourier = [kfrac](const int &I, const std::pair<int, std::array<int, 3>> &J_Ra)
    {
        const auto &Ra = J_Ra.second;
        Vector3<double> R_IJ(Ra[0], Ra[1], Ra[2]);
        const auto ang = (kfrac * R_IJ) * TWO_PI;
        return complex<double>{std::cos(ang), std::sin(ang)};
    };

    C_nao_nao.zero_out();
    collect_block_from_IJ_storage_tensor_transform_triple(C_nao_nao, desc_nao_nao,
                                                          atomic_basis_wfc_, atomic_basis_wfc_,
                                                          fourier, Cs_IJ, Mu, mu_local);
    print_wing_cnao_probe(wfc_override == nullptr ? "full_bz" : "sym_restored", mu, kfrac,
                          desc_nao_nao, C_nao_nao, debug);
    return rotate_Cs_nao2mnk_kblacs(ik, mu, C_nao_nao, desc_nao_nao, wing_blacs_h,
                                    desc_wfc_src, wfc_override, spin_filter);
}

std::pair<ArrayDesc, matrix_m<complex<double>>> diele_func::transform_Cs2mnk_kblacs(
    const int source_ik, const int target_id, const int mu,
    const HeadwingCsIJKMap &Cs_IJ_k, const BlacsCtxtHandler &wing_blacs_h,
    const std::vector<std::vector<const ComplexMatrix *>> *wfc_override,
    const int spin_filter)
{
    if (spin_filter < -1 || spin_filter >= n_spin)
        throw std::logic_error("transform_Cs2mnk_kblacs: invalid spin_filter");
    if (desc_wfc_kblacs_ == nullptr || !desc_wfc_kblacs_->is_initialized())
        throw LIBRPA_RUNTIME_ERROR("missing k-BLACS wave-function descriptor for head/wing");
    if (source_ik < 0 || source_ik >= static_cast<int>(kfrac_band.size()))
        throw LIBRPA_RUNTIME_ERROR("head/wing source k-point index is out of range");
    if (desc_wfc_kblacs_->ictxt() != wing_blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR("head/wing source descriptor uses the wrong BLACS context");

    const int Mu = atomic_basis_abf_.get_i_atom(mu);
    const int mu_local = atomic_basis_abf_.get_local_index(mu, Mu);
    ArrayDesc desc_nao_nao(wing_blacs_h);
    desc_nao_nao.init_1b1p(n_basis, n_basis, 0, 0);
    auto C_nao_nao = init_local_mat<complex<double>>(desc_nao_nao, MAJOR::COL);
    collect_headwing_Cs_mu_from_ijk(C_nao_nao, desc_nao_nao, atomic_basis_wfc_, Mu,
                                    mu_local, target_id, Cs_IJ_k);
    return rotate_Cs_nao2mnk_kblacs(source_ik, mu, C_nao_nao, desc_nao_nao,
                                    wing_blacs_h, *desc_wfc_kblacs_, wfc_override,
                                    spin_filter);
}

std::pair<ArrayDesc, matrix_m<complex<double>>> diele_func::rotate_Cs_nao2mnk_kblacs(
    const int source_ik, const int mu, matrix_m<complex<double>> &C_nao_nao,
    const ArrayDesc &desc_nao_nao, const BlacsCtxtHandler &wing_blacs_h,
    const ArrayDesc &desc_wfc_src,
    const std::vector<std::vector<const ComplexMatrix *>> *wfc_override,
    const int spin_filter)
{
    if (spin_filter < -1 || spin_filter >= n_spin)
        throw std::logic_error("rotate_Cs_nao2mnk_kblacs: invalid spin_filter");
    if (desc_wfc_src.m() != n_basis || desc_wfc_src.n() != n_states ||
        desc_wfc_src.ictxt() != wing_blacs_h.ictxt ||
        desc_nao_nao.ictxt() != wing_blacs_h.ictxt)
        throw LIBRPA_RUNTIME_ERROR("head/wing rotation descriptors are inconsistent");

    const int n_soc = meanfield_df.get_n_spinor();
    const int Mu = atomic_basis_abf_.get_i_atom(mu);
    const int n_ao_Mu = atomic_basis_wfc_.get_atom_nb(Mu);
    const int expected_block_nao =
        get_capped_blacs_block_size(n_basis, wfc_gemm_block_size_opt, wing_blacs_h);
    const int block_Mu =
        get_capped_blacs_block_size(n_ao_Mu, wfc_gemm_block_size_opt, wing_blacs_h);
    const int expected_block_nband =
        get_capped_blacs_block_size(n_states, wfc_gemm_block_size_opt, wing_blacs_h);
    const bool wfc_is_permanent_opt =
        desc_wfc_src.mb() == expected_block_nao &&
        desc_wfc_src.nb() == expected_block_nband;
    const int block_nao =
        wfc_is_permanent_opt ? desc_wfc_src.mb() : expected_block_nao;
    const int block_nband =
        wfc_is_permanent_opt ? desc_wfc_src.nb() : expected_block_nband;

    ArrayDesc desc_Mu_nao_opt(wing_blacs_h);
    desc_Mu_nao_opt.init(n_ao_Mu, n_basis, block_Mu, block_nao, 0, 0);
    ArrayDesc desc_nao_nband_opt(wing_blacs_h);
    desc_nao_nband_opt.init(n_basis, n_states, block_nao, block_nband, 0, 0);
    ArrayDesc desc_Mu_nband_opt(wing_blacs_h);
    desc_Mu_nband_opt.init(n_ao_Mu, n_states, block_Mu, block_nband, 0, 0);
    ArrayDesc desc_nband_nband_opt(wing_blacs_h);
    desc_nband_nband_opt.init(n_states, n_states, block_nband, block_nband, 0, 0);

    auto C_Mu_nao_opt = init_local_mat<complex<double>>(desc_Mu_nao_opt, MAJOR::COL);
    auto C_Mu_nband_opt = init_local_mat<complex<double>>(desc_Mu_nband_opt, MAJOR::COL);
    auto C_nband_nband_opt = init_local_mat<complex<double>>(desc_nband_nband_opt, MAJOR::COL);
    auto wfc_nao_nband_opt = init_local_mat<complex<double>>(desc_nao_nband_opt, MAJOR::COL);
    auto wfc_Mu_nband_opt = init_local_mat<complex<double>>(desc_Mu_nband_opt, MAJOR::COL);
    C_Mu_nband_opt.zero_out();
    C_nband_nband_opt.zero_out();

    ScalapackConnector::pgemr2d_f(
        n_ao_Mu, n_basis, C_nao_nao.ptr(),
        1 + atomic_basis_wfc_.get_part_range()[Mu], 1, desc_nao_nao.desc,
        C_Mu_nao_opt.ptr(), 1, 1, desc_Mu_nao_opt.desc, wing_blacs_h.ictxt);

    const auto get_wfc = [&](const int ispin, const int ispinor) -> const ComplexMatrix *
    {
        if (wfc_override)
        {
            return (*wfc_override).at(ispin).at(ispinor);
        }
        return meanfield_df.find_wfc(ispin, ispinor, source_ik);
    };

    std::vector<complex<double>> dummy_wfc(1, {0.0, 0.0});
    const std::size_t wfc_size_local =
        static_cast<std::size_t>(desc_wfc_src.m_loc()) * desc_wfc_src.n_loc();
    const int spin_begin = spin_filter < 0 ? 0 : spin_filter;
    const int spin_end = spin_filter < 0 ? n_spin : spin_filter + 1;
    for (int ispin = spin_begin; ispin != spin_end; ispin++)
    {
        for (int is1 = 0; is1 != n_soc; is1++)
        {
            for (int is2 = 0; is2 != n_soc; is2++)
            {
                // The RI charge operator is diagonal in spinor space.
                if (is1 != is2) continue;
                const ComplexMatrix *wfc_isp1_k = get_wfc(ispin, is1);
                const ComplexMatrix *wfc_isp2_k = get_wfc(ispin, is2);

                const int bad_source_local =
                    wfc_size_local > 0 &&
                    (wfc_isp1_k == nullptr || wfc_isp2_k == nullptr ||
                     static_cast<std::size_t>(wfc_isp1_k->size) != wfc_size_local ||
                     static_cast<std::size_t>(wfc_isp2_k->size) != wfc_size_local);
                int bad_source = 0;
                MPI_Allreduce(&bad_source_local, &bad_source, 1, MPI_INT, MPI_MAX,
                              wing_blacs_h.comm());
                if (bad_source)
                    throw LIBRPA_RUNTIME_ERROR(
                        "transform_Cs2mnk_kblacs: missing or inconsistent source eigenvector");

                const complex<double> *wfc2_src =
                    wfc_isp2_k == nullptr || wfc_isp2_k->c == nullptr
                        ? dummy_wfc.data()
                        : wfc_isp2_k->c;
                const complex<double> *wfc2_compute = wfc2_src;
                const int *desc_wfc_compute = desc_wfc_src.desc;
                if (!wfc_is_permanent_opt)
                {
                    wfc_nao_nband_opt.zero_out();
                    ScalapackConnector::pgemr2d_f(
                        n_basis, n_states, wfc2_src, 1, 1, desc_wfc_src.desc,
                        wfc_nao_nband_opt.ptr(), 1, 1, desc_nao_nband_opt.desc,
                        wing_blacs_h.ictxt);
                    wfc2_compute = wfc_nao_nband_opt.ptr();
                    desc_wfc_compute = desc_nao_nband_opt.desc;
                }

                C_Mu_nband_opt.zero_out();
                ScalapackConnector::pgemm_f(
                    'N', 'N', n_ao_Mu, n_states, n_basis, 1.0, C_Mu_nao_opt.ptr(), 1, 1,
                    desc_Mu_nao_opt.desc, wfc2_compute, 1, 1,
                    desc_wfc_compute, 0.0, C_Mu_nband_opt.ptr(), 1, 1,
                    desc_Mu_nband_opt.desc);

                const complex<double> *wfc1_src =
                    wfc_isp1_k == nullptr || wfc_isp1_k->c == nullptr
                        ? dummy_wfc.data()
                        : wfc_isp1_k->c;
                wfc_Mu_nband_opt.zero_out();
                ScalapackConnector::pgemr2d_f(n_ao_Mu, n_states, wfc1_src,
                                              1 + atomic_basis_wfc_.get_part_range()[Mu], 1,
                                              desc_wfc_src.desc, wfc_Mu_nband_opt.ptr(), 1, 1,
                                              desc_Mu_nband_opt.desc, wing_blacs_h.ictxt);

                ScalapackConnector::pgemm_f('C', 'N', n_states, n_states, n_ao_Mu, 1.0,
                                            wfc_Mu_nband_opt.ptr(), 1, 1,
                                            desc_Mu_nband_opt.desc, C_Mu_nband_opt.ptr(), 1, 1,
                                            desc_Mu_nband_opt.desc, 1.0,
                                            C_nband_nband_opt.ptr(), 1, 1,
                                            desc_nband_nband_opt.desc);
                ScalapackConnector::pgemm_f('C', 'N', n_states, n_states, n_ao_Mu, 1.0,
                                            C_Mu_nband_opt.ptr(), 1, 1,
                                            desc_Mu_nband_opt.desc, wfc_Mu_nband_opt.ptr(), 1, 1,
                                            desc_Mu_nband_opt.desc, 1.0,
                                            C_nband_nband_opt.ptr(), 1, 1,
                                            desc_nband_nband_opt.desc);
            }
        }
    }

    return std::make_pair(desc_nband_nband_opt, C_nband_nband_opt);
}

std::complex<double> diele_func::compute_wing(const int alpha, const int iomega, const int mu,
                                              const int ik, const int ispin,
                                              const ArrayDesc &desc_nband_nband,
                                              const matrix_m<complex<double>> &C_nband_nband)
{
    const auto &velocity = this->velocity_;
    auto &eigenvalues = this->meanfield_df.get_eigenvals();

    double omega_ev = this->omega[iomega];  // * HA2EV;
    std::complex<double> wing_term = 0.0;

    bool use_soc = meanfield_df.get_n_spinor() > 1;

    auto &wg = this->meanfield_df.get_weight()[ispin];
    for (int iocc = 0; iocc != n_states; iocc++)
    {
        for (int iunocc = 0; iunocc != n_states; iunocc++)
        {
            double egap =
                (eigenvalues[ispin](ik, iunocc) - eigenvalues[ispin](ik, iocc));  // * HA2EV;
            if (iocc < iunocc)
            {
                double factor1;
                double factor2;
                if (use_soc)
                {
                    // NOTE: wg is matrix(n_kpoints, n_states); use wg(ik, ib) so the
                    // k-dependence of the occupation is honored. The factor `* nk` recovers
                    // the occupation count (wg was divided by n_kpoints at read time).
                    factor1 = wg(ik, iocc) * (1.0 - wg(ik, iunocc) * nk);
                    factor2 = wg(ik, iunocc) * (1.0 - wg(ik, iocc) * nk);
                }
                else
                {
                    factor1 = wg(ik, iocc) / 2 * n_spin * (1.0 - wg(ik, iunocc) / 2 * n_spin * nk);
                    factor2 = wg(ik, iunocc) / 2 * n_spin * (1.0 - wg(ik, iocc) / 2 * n_spin * nk);
                }
                if (factor1 > 1.e-8)
                {
                    auto loc_m = desc_nband_nband.indx_g2l_r(iocc);
                    auto loc_n = desc_nband_nband.indx_g2l_c(iunocc);
                    if (loc_m < 0 || loc_n < 0) continue;
                    auto tmp = C_nband_nband(loc_m, loc_n);
                    wing_term += factor1 * conj(tmp * velocity[ispin][ik][alpha](iunocc, iocc)) /
                                 (omega_ev * omega_ev + egap * egap);
                }
                if (factor2 > 1.e-8)
                {
                    auto loc_m = desc_nband_nband.indx_g2l_r(iocc);
                    auto loc_n = desc_nband_nband.indx_g2l_c(iunocc);
                    if (loc_m < 0 || loc_n < 0) continue;
                    auto tmp = C_nband_nband(loc_m, loc_n);
                    // for metal
                    wing_term += factor2 * tmp * velocity[ispin][ik][alpha](iunocc, iocc) /
                                 (omega_ev * omega_ev + egap * egap);
                }

                /*if (Params::debug)
                {
                    if (alpha == 0 && iomega == 0 && mu == 0)
                    {
                        std::complex<double> test =
                conj(Ctri_mn[mu][iocc][iunocc][kfrac_band[ik]] *
                                                         velocity[ispin][ik][alpha](iunocc,
                iocc)) / (omega_ev * omega_ev + egap * egap); if (iocc == 0 && iunocc == 10)
                        {
                            std::cout << "C,p: " << Ctri_mn[mu][iocc][iunocc][kfrac_band[ik]] <<
                ","
                                      << velocity[ispin][ik][alpha](iunocc, iocc) << std::endl;
                        }
                        test_tot += test;
                    }
                }*/
            }
        }
    }

    return wing_term;
};

bool rpa_headwing_matrix_matches_descriptor(
    const matrix_m<std::complex<double>> &matrix, const ArrayDesc &descriptor,
    const ArrayDesc &expected_descriptor)
{
    return matrix.is_col_major() && matrix.nr() == descriptor.m_loc() &&
           matrix.nc() == descriptor.n_loc() &&
           std::equal(descriptor.desc, descriptor.desc + 9, expected_descriptor.desc) &&
           descriptor.l2g_r() == expected_descriptor.l2g_r() &&
           descriptor.l2g_c() == expected_descriptor.l2g_c();
}

void diele_func::wing_mu_to_lambda(matrix_m<std::complex<double>> &sqrtveig_blacs,
                                   const ArrayDesc &desc_nabf_nabf_opt,
                                   const std::size_t n_nonsingular_in, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    // GW and RPA can produce different valid blocks on rectangular process grids.
    // Check the supplied layout in our context, not an inferred RPA-only layout.
    int local_contract_ok = 0;
    if (desc_nabf_nabf_opt.is_initialized() && desc_nabf_nabf_opt.mb() > 0 &&
        desc_nabf_nabf_opt.nb() > 0 && desc_nabf_nabf_opt.irsrc() >= 0 &&
        desc_nabf_nabf_opt.irsrc() < blacs_h.nprows && desc_nabf_nabf_opt.icsrc() >= 0 &&
        desc_nabf_nabf_opt.icsrc() < blacs_h.npcols)
    {
        ArrayDesc desc_expected_opt(blacs_h);
        desc_expected_opt.init(n_abf, n_abf, desc_nabf_nabf_opt.mb(), desc_nabf_nabf_opt.nb(),
                               desc_nabf_nabf_opt.irsrc(), desc_nabf_nabf_opt.icsrc());
        local_contract_ok = rpa_headwing_matrix_matches_descriptor(
                                sqrtveig_blacs, desc_nabf_nabf_opt, desc_expected_opt)
                                ? 1
                                : 0;
    }
    int global_contract_ok = 0;
    MPI_Allreduce(&local_contract_ok, &global_contract_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
    if (global_contract_ok == 0)
        throw std::logic_error("Head/wing Coulomb matrix does not match its ScaLAPACK descriptor");

    using global::profiler;

    profiler.start("cal_wing");
    this->n_nonsingular = n_nonsingular_in;
    if (this->n_nonsingular < 2)
        throw std::logic_error("Head/wing Coulomb subspace has no regular channels");
    int n_lambda = this->n_nonsingular - 1;
    // Keep the contracted n_abf dimension aligned with sqrt(V)'s column
    // distribution.  A unit block is sufficient for the three Cartesian
    // columns and keeps all subsequent thin PGEMMs mutually aligned.
    ArrayDesc desc_wing_mu(blacs_h);
    desc_wing_mu.init(n_abf, 3, desc_nabf_nabf_opt.nb(), 1, 0, 0);
    ArrayDesc desc_body(blacs_h);
    desc_body.init_square_blk(n_nonsingular - 1, n_nonsingular - 1, 0, 0);
    // opt descriptor for wing
    ArrayDesc desc_wing_opt(blacs_h);
    desc_wing_opt.init(n_nonsingular - 1, 3, desc_body.mb(), 1, 0, 0);
    const int n_omegas = this->omega.size();
    this->wing.clear();
    this->wing.resize(n_omegas);

    for (int iomega = 0; iomega != n_omegas; iomega++)
    {
        auto &wing_tmp = this->wing.at(iomega);
        wing_tmp = init_local_mat<complex<double>>(desc_wing_opt, MAJOR::COL);
        // TODO: reconstruct wing_mu
        auto wing_mu_tmp = init_local_mat<complex<double>>(desc_wing_mu, MAJOR::COL);
        for (int alpha = 0; alpha != 3; alpha++)
        {
            auto loc_alpha = desc_wing_mu.indx_g2l_c(alpha);
            if (loc_alpha < 0) continue;
            for (int mu = 0; mu != n_abf; mu++)
            {
                auto loc_mu = desc_wing_mu.indx_g2l_r(mu);
                if (loc_mu < 0) continue;
                wing_mu_tmp(loc_mu, loc_alpha) = this->wing_mu.at(iomega)(mu, alpha);
            }
        }
        // this->wing.at(iomega)(lambda, alpha) +=
        // conj(sqrtveig_blacs(mu, lambda)) * this->wing_mu.at(iomega)(mu, alpha);
        // drop the first column of sqrtveig_blacs, the largest eigenvalue
        ScalapackConnector::pgemm_f('C', 'N', n_lambda, 3, n_abf, 1.0, sqrtveig_blacs.ptr(), 1, 2,
                                    desc_nabf_nabf_opt.desc, wing_mu_tmp.ptr(), 1, 1,
                                    desc_wing_mu.desc, 0.0, wing_tmp.ptr(), 1, 1,
                                    desc_wing_opt.desc);
    }

    this->static_intraband_chi0v_wing_.clear();
    if (!this->static_intraband_chi0v_wing_mu_.empty())
    {
        if (this->static_intraband_chi0v_wing_mu_.size() != as_size(n_abf))
            throw std::logic_error("static intraband auxiliary wing has an invalid size");
        ArrayDesc desc_static_mu(blacs_h);
        desc_static_mu.init(n_abf, 1, desc_nabf_nabf_opt.mb(), 1, 0, 0);
        ArrayDesc desc_static_lambda(blacs_h);
        desc_static_lambda.init(n_lambda, 1, desc_body.mb(), 1, 0, 0);
        auto static_mu = init_local_mat<complex<double>>(desc_static_mu, MAJOR::COL);
        auto static_lambda = init_local_mat<complex<double>>(desc_static_lambda, MAJOR::COL);
        for (int mu = 0; mu != n_abf; ++mu)
        {
            const int loc_mu = desc_static_mu.indx_g2l_r(mu);
            const int loc_col = desc_static_mu.indx_g2l_c(0);
            if (loc_mu >= 0 && loc_col >= 0)
                static_mu(loc_mu, loc_col) = static_intraband_chi0v_wing_mu_[as_size(mu)];
        }
        ScalapackConnector::pgemm_f(
            'C', 'N', n_lambda, 1, n_abf, C_ONE, sqrtveig_blacs.ptr(), 1, 2,
            desc_nabf_nabf_opt.desc, static_mu.ptr(), 1, 1, desc_static_mu.desc, C_ZERO,
            static_lambda.ptr(), 1, 1, desc_static_lambda.desc);

        this->static_intraband_chi0v_wing_.assign(as_size(n_lambda), 0.0);
        const int loc_col = desc_static_lambda.indx_g2l_c(0);
        if (loc_col >= 0)
        {
            for (int iloc = 0; iloc != desc_static_lambda.m_loc(); ++iloc)
            {
                const int lambda = desc_static_lambda.indx_l2g_r(iloc);
                if (lambda >= 0 && lambda < n_lambda)
                    this->static_intraband_chi0v_wing_[as_size(lambda)] =
                        static_lambda(iloc, loc_col);
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, this->static_intraband_chi0v_wing_.data(), n_lambda,
                      MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
    }

    this->static_intraband_chi0v_body_audit_.clear();
    if (!this->static_intraband_chi0_mu_body_audit_.empty())
    {
        if (this->static_intraband_chi0_mu_body_audit_.size() != as_size(n_abf) * n_abf)
            throw std::logic_error("static 2D body audit has an invalid auxiliary dimension");

        auto static_mu_body =
            init_local_mat<complex<double>>(desc_nabf_nabf_opt, MAJOR::COL);
        for (int iloc = 0; iloc != desc_nabf_nabf_opt.m_loc(); ++iloc)
        {
            const int mu = desc_nabf_nabf_opt.indx_l2g_r(iloc);
            if (mu < 0 || mu >= n_abf) continue;
            for (int jloc = 0; jloc != desc_nabf_nabf_opt.n_loc(); ++jloc)
            {
                const int nu = desc_nabf_nabf_opt.indx_l2g_c(jloc);
                if (nu >= 0 && nu < n_abf)
                    static_mu_body(iloc, jloc) =
                        static_intraband_chi0_mu_body_audit_.at(as_size(mu) * n_abf + nu);
            }
        }

        ArrayDesc desc_static_mu_lambda(blacs_h);
        desc_static_mu_lambda.init(n_abf, n_lambda, desc_nabf_nabf_opt.mb(), desc_body.nb(), 0, 0);
        auto static_mu_lambda =
            init_local_mat<complex<double>>(desc_static_mu_lambda, MAJOR::COL);
        auto static_lambda_body =
            init_local_mat<complex<double>>(desc_body, MAJOR::COL);
        ScalapackConnector::pgemm_f(
            'N', 'N', n_abf, n_lambda, n_abf, C_ONE, static_mu_body.ptr(), 1, 1,
            desc_nabf_nabf_opt.desc, sqrtveig_blacs.ptr(), 1, 2, desc_nabf_nabf_opt.desc, C_ZERO,
            static_mu_lambda.ptr(), 1, 1, desc_static_mu_lambda.desc);
        ScalapackConnector::pgemm_f(
            'C', 'N', n_lambda, n_lambda, n_abf, C_ONE, sqrtveig_blacs.ptr(), 1, 2,
            desc_nabf_nabf_opt.desc, static_mu_lambda.ptr(), 1, 1, desc_static_mu_lambda.desc,
            C_ZERO, static_lambda_body.ptr(), 1, 1, desc_body.desc);

        this->static_intraband_chi0v_body_audit_.assign(as_size(n_lambda) * n_lambda, 0.0);
        for (int iloc = 0; iloc != desc_body.m_loc(); ++iloc)
        {
            const int i = desc_body.indx_l2g_r(iloc);
            if (i < 0 || i >= n_lambda) continue;
            for (int jloc = 0; jloc != desc_body.n_loc(); ++jloc)
            {
                const int j = desc_body.indx_l2g_c(jloc);
                if (j >= 0 && j < n_lambda)
                    static_intraband_chi0v_body_audit_.at(as_size(i) * n_lambda + j) =
                        static_lambda_body(iloc, jloc);
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, static_intraband_chi0v_body_audit_.data(),
                      n_lambda * n_lambda, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
    }

    if (!this->wing.empty())
    {
        const auto &wing0 = this->wing.at(0);
        ComplexMatrix wing0_global(n_lambda, 3);
        for (int ilambda = 0; ilambda != wing0.nr(); ++ilambda)
        {
            const int lambda = desc_wing_opt.indx_l2g_r(ilambda);
            if (lambda < 0) continue;
            for (int ialpha = 0; ialpha != wing0.nc(); ++ialpha)
            {
                const int alpha = desc_wing_opt.indx_l2g_c(ialpha);
                if (alpha >= 0 && alpha < 3) wing0_global(lambda, alpha) = wing0(ilambda, ialpha);
            }
        }
        if (wing0_global.size > std::numeric_limits<int>::max())
            throw LIBRPA_RUNTIME_ERROR("wing Cartesian Gram buffer is too large for MPI_Allreduce");
        MPI_Allreduce(MPI_IN_PLACE, wing0_global.c, wing0_global.size, MPI_CXX_DOUBLE_COMPLEX,
                      MPI_SUM, comm_h.comm);
        const auto wing0_gram = compute_wing_cartesian_gram(wing0_global);

        double max_abs_real_local = 0.0;
        double max_abs_imag_local = 0.0;
        double max_abs_value_local = 0.0;
        for (int i = 0; i != wing0.nr(); ++i)
        {
            for (int j = 0; j != wing0.nc(); ++j)
            {
                const auto value = wing0(i, j);
                max_abs_real_local = std::max(max_abs_real_local, std::abs(value.real()));
                max_abs_imag_local = std::max(max_abs_imag_local, std::abs(value.imag()));
                max_abs_value_local = std::max(max_abs_value_local, std::abs(value));
            }
        }
        double max_abs_real = 0.0;
        double max_abs_imag = 0.0;
        double max_abs_value = 0.0;
        MPI_Allreduce(&max_abs_real_local, &max_abs_real, 1, MPI_DOUBLE, MPI_MAX, comm_h.comm);
        MPI_Allreduce(&max_abs_imag_local, &max_abs_imag, 1, MPI_DOUBLE, MPI_MAX, comm_h.comm);
        MPI_Allreduce(&max_abs_value_local, &max_abs_value, 1, MPI_DOUBLE, MPI_MAX, comm_h.comm);
        const double real_over_abs = max_abs_value > 0.0 ? max_abs_real / max_abs_value : 0.0;
        if (comm_h.is_root())
        {
            global::lib_printf(
                "Wing_lambda diagnostics (iomega=0): max_abs_real=%15.8e "
                "max_abs_imag=%15.8e max_abs_value=%15.8e real_over_abs=%15.8e\n",
                max_abs_real, max_abs_imag, max_abs_value, real_over_abs);
            global::lib_printf("Wing_lambda Gram (iomega=0, rows alpha, columns beta):\n");
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                global::lib_printf("(%15.8e,%15.8e) (%15.8e,%15.8e) (%15.8e,%15.8e)\n",
                                   wing0_gram.at(alpha).at(0).real(),
                                   wing0_gram.at(alpha).at(0).imag(),
                                   wing0_gram.at(alpha).at(1).real(),
                                   wing0_gram.at(alpha).at(1).imag(),
                                   wing0_gram.at(alpha).at(2).real(),
                                   wing0_gram.at(alpha).at(2).imag());
            }
        }
        if (debug)
        {
            if (comm_h.is_root())
            {
                std::cout << "First wing_lambda rows at iomega=0 (lambda, x_re, x_im, y_re, "
                             "y_im, z_re, z_im):"
                          << std::endl;
            }
            const int n_sample = std::min(n_lambda, 8);
            for (int ilambda = 0; ilambda != n_sample; ++ilambda)
            {
                std::array<std::complex<double>, 3> row{};
                for (int alpha = 0; alpha != 3; ++alpha)
                {
                    const int loc_lambda = desc_wing_opt.indx_g2l_r(ilambda);
                    const int loc_alpha = desc_wing_opt.indx_g2l_c(alpha);
                    std::complex<double> value = 0.0;
                    if (loc_lambda >= 0 && loc_alpha >= 0)
                        value = wing0(loc_lambda, loc_alpha);
                    MPI_Allreduce(&value, &row[alpha], 1, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                                  comm_h.comm);
                }
                if (comm_h.is_root())
                {
                    global::lib_printf(
                        "%4d %15.8e %15.8e %15.8e %15.8e %15.8e %15.8e\n",
                        ilambda, row[0].real(), row[0].imag(), row[1].real(), row[1].imag(),
                        row[2].real(), row[2].imag());
                }
            }
        }
    }

    // Keep wing_mu intact because 3D GW option_dielect_func==3 calls
    // rewrite_eps_abf_space(..., wing_mu.at(ifreq), ...) for dynamic ifreq >= 1
    // after wing_mu_to_lambda() projects the static intraband wing.
    profiler.stop("cal_wing");
};

// // real double diagonalization
// // Note complex diagonalization conserves symmetry much better
// void diele_func::get_Xv_real(double vq_threshold, const librpa_int::atpair_k_cplx_mat_t &Vq)
// {
//     using namespace librpa_int;
//     using RI::Tensor;
//     using RI::Communicate_Tensors_Map_Judge::comm_map2_first;
//     using librpa_int::global::mpi_comm_global_h;
//
//     this->Coul_vector.clear();
//     this->Coul_value.clear();
//     const double CONE = 1.0;
//     std::array<double, 3> qa = {0.0, 0.0, 0.0};
//     Vector3_Order<double> q = {0.0, 0.0, 0.0};
//     size_t n_singular;
//     vec<double> eigenvalues(n_abf);
//
//     const auto &comm_h = mpi_comm_global_h;
//
//     comm_h.barrier();
//     BlacsCtxtHandler blacs_h(comm_h.comm);
//
//     ArrayDesc desc_nabf_nabf(blacs_h);
//     desc_nabf_nabf.init_square_blk(n_abf, n_abf, 0, 0);
//     const auto set_IJ_nabf_nabf =
//         get_necessary_IJ_from_block_2D_sy('U', atomic_basis_abf_, desc_nabf_nabf);
//     const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nabf_nabf);
//     auto coul_eigen_block = init_local_mat<double>(desc_nabf_nabf, MAJOR::COL);
//     auto coulwc_block = init_local_mat<double>(desc_nabf_nabf, MAJOR::COL);
//     coulwc_block.zero_out();
//     std::map<int, std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<double>>>
//         couleps_libri;
//     const int natom = atomic_basis_abf_.n_atoms;
//     const auto atpair_local = dispatch_upper_triangular_tasks(
//         natom, blacs_h.myid, blacs_h.nprows, blacs_h.npcols,
//         blacs_h.myprow, blacs_h.mypcol);
//     for (const auto &Mu_Nu : atpair_local)
//     {
//         const auto Mu = Mu_Nu.first;
//         const auto Nu = Mu_Nu.second;
//         // ofs_myid << "Mu " << Mu << " Nu " << Nu << endl;
//         if (Vq.count(Mu) == 0 || Vq.at(Mu).count(Nu) == 0 ||
//             Vq.at(Mu).at(Nu).count(q) == 0)
//             continue;
//         auto Vq_cpl = *(Vq.at(Mu).at(Nu).at(q));
//         // if (Vq.count(Mu) == 0 || Vq.at(Mu).count(Nu) == 0 || Vq.at(Mu).at(Nu).count(q) == 0)
//         //     continue;
//         // auto Vq_cpl = *(Vq.at(Mu).at(Nu).at(q));
//         const auto &Vq0 = std::make_shared<matrix>(Vq_cpl.real());
//         // const auto &Vq0 = Vq.at(Mu).at(Nu).at(q);
//         const auto n_mu = atomic_basis_abf_.get_atom_nb(Mu);
//         const auto n_nu = atomic_basis_abf_.get_atom_nb(Nu);
//         std::valarray<double> Vq_va(Vq0->c, Vq0->size);
//         auto pvq = std::make_shared<std::valarray<double>>();
//         *pvq = Vq_va;
//         couleps_libri[Mu][{Nu, qa}] = RI::Tensor<double>({n_mu, n_nu}, pvq);
//     }
//     const auto IJq_coul = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
//         mpi_comm_global_h.comm, couleps_libri, s0_s1.first, s0_s1.second);
//     collect_block_from_ALL_IJ_Tensor(coulwc_block, desc_nabf_nabf, atomic_basis_abf_, qa,
//                                      true, CONE, IJq_coul, MAJOR::ROW);
//     LaConnector::power_hemat_la_real(coulwc_block, desc_nabf_nabf, coul_eigen_block, desc_nabf_nabf,
//                            n_singular, eigenvalues.c, 1.0, vq_threshold);
//     this->n_nonsingular = n_abf - n_singular;
//     for (int iv = 1; iv != n_nonsingular; iv++)
//     {
//         // Here eigen solved by Scalapack is ascending order,
//         // however, what we want is descending order.
//         this->Coul_value.push_back(eigenvalues.c[iv] + 0.0);  // throw away the largest one
//         std::vector<std::complex<double>> newRow;
//
//         for (int jabf = 0; jabf != n_abf; jabf++)
//         {
//             newRow.push_back(coul_eigen_block(jabf, iv));
//         }
//         this->Coul_vector.push_back(newRow);
//     }
//
//     if (mpi_comm_global_h.is_root())
//     {
//         std::cout << "The largest/smallest eigenvalue of Coulomb matrix(non-singular): "
//                   << this->Coul_value.front() << ", " << this->Coul_value.back() << std::endl;
//         std::cout << "The 1st/2nd/3rd/-1th eigenvalue of Coulomb matrix(Full): " <<
//         eigenvalues.c[0]
//                   << ", " << eigenvalues.c[1] << ", " << eigenvalues.c[2] << ", "
//                   << eigenvalues.c[n_abf - 1] << std::endl;
//         std::cout << "Dim of eigenvectors: " << coul_eigen_block.nr() << ", "
//                   << coul_eigen_block.nc() << std::endl;
//     }
//     /*std::cout << "Coulomb vector: lambda=-1" << std::endl;
//     for (int j = 0; j != n_abf; j++)
//     {
//         std::cout << j << "," << coul_eigen_block(j, 0) << std::endl;
//     }
//     std::cout << "Coulomb vector: lambda=0" << std::endl;
//     for (int j = 0; j != n_abf; j++)
//     {
//         std::cout << j << "," << Coul_vector[0][j] << std::endl;
//     }
//     std::cout << "Coulomb vector: lambda=1" << std::endl;
//     for (int j = 0; j != n_abf; j++)
//     {
//         std::cout << j << "," << Coul_vector[1][j] << std::endl;
//     }*/
//     if (mpi_comm_global_h.is_root())
//         std::cout << "* Success: diagonalize Coulomb matrix in the ABFs repre." << std::endl;
// };

void diele_func::get_Xv_cpl(double coulomb_eigen_threshold,
                            const librpa_int::atpair_k_cplx_mat_t &Vq)
{
    using global::profiler;

    profiler.start("get_eigenvector_of_Coulomb_matrix");
    const complex<double> CONE{1.0, 0.0};
    std::array<double, 3> qa = {0.0, 0.0, 0.0};
    Vector3_Order<double> q = {0.0, 0.0, 0.0};
    size_t n_singular;
    librpa_int::vec<double> eigenvalues(n_abf);

    comm_h.barrier();

    ArrayDesc desc_nabf_nabf(blacs_h);
    desc_nabf_nabf.init_square_blk(n_abf, n_abf, 0, 0);
    const auto set_IJ_nabf_nabf =
        get_necessary_IJ_from_block_2D_sy('U', atomic_basis_abf_, desc_nabf_nabf);
    const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nabf_nabf);
    auto coul_eigen_block = init_local_mat<complex<double>>(desc_nabf_nabf, MAJOR::COL);
    auto coulwc_block = init_local_mat<complex<double>>(desc_nabf_nabf, MAJOR::COL);
    coulwc_block.zero_out();
    std::map<int, std::map<std::pair<int, std::array<double, 3>>, RI::Tensor<complex<double>>>>
        couleps_libri;
    const int natom = atomic_basis_abf_.n_atoms;
    const auto atpair_local = dispatch_upper_triangular_tasks(
        natom, blacs_h.myid, blacs_h.nprows, blacs_h.npcols, blacs_h.myprow, blacs_h.mypcol);
    for (const auto &Mu_Nu : atpair_local)
    {
        const auto Mu = Mu_Nu.first;
        const auto Nu = Mu_Nu.second;
        // ofs_myid << "Mu " << Mu << " Nu " << Nu << endl;
        if (Vq.count(Mu) == 0 || Vq.at(Mu).count(Nu) == 0 || Vq.at(Mu).at(Nu).count(q) == 0)
            continue;
        const auto &Vq0 = Vq.at(Mu).at(Nu).at(q);
        const auto n_mu = atomic_basis_abf_.get_atom_nb(Mu);
        const auto n_nu = atomic_basis_abf_.get_atom_nb(Nu);
        std::valarray<complex<double>> Vq_va(Vq0->c, Vq0->size);
        auto pvq = std::make_shared<std::valarray<complex<double>>>();
        *pvq = Vq_va;
        couleps_libri[Mu][{Nu, qa}] = RI::Tensor<complex<double>>({n_mu, n_nu}, pvq);
    }
    const auto IJq_coul = RI::Communicate_Tensors_Map_Judge::comm_map2_first(
        comm_h.comm, couleps_libri, s0_s1.first, s0_s1.second);
    collect_block_from_ALL_IJ_Tensor(coulwc_block, desc_nabf_nabf, atomic_basis_abf_, qa,
                                     true, CONE, IJq_coul, MAJOR::ROW);
    // Gamma Coulomb is real; keep this on the same eigensolver path used by epsilon.
    LaConnector::power_hemat_la_real(coulwc_block, desc_nabf_nabf, coul_eigen_block, desc_nabf_nabf,
                           n_singular, eigenvalues.c, 0.5, coulomb_eigen_threshold);
    this->n_nonsingular = n_abf - n_singular;

    // for (int iv = 1; iv != n_nonsingular; iv++)
    //{
    //  Here eigen solved by Scalapack is ascending order,
    //  however, what we want is descending order.
    //  this->Coul_value.push_back(eigenvalues.c[iv]);  // throw away the largest one
    //    std::vector<std::complex<double>> newRow;

    //    for (int jabf = 0; jabf != n_abf; jabf++)
    //   {
    //     newRow.push_back(coul_eigen_block(jabf, iv));
    //}
    // newRow.clear();
    //}
    if (comm_h.is_root())
    {
        std::cout << "n_singular: " << n_singular << std::endl;
        std::cout << "The largest/smallest eigenvalue of Coulomb matrix(non-singular): "
                  << eigenvalues.c[1] << ", " << eigenvalues.c[n_nonsingular - 1] << std::endl;
        std::cout << "The 1st/2nd/3rd/-1th eigenvalue of Coulomb matrix(Full): " << eigenvalues.c[0]
                  << ", " << eigenvalues.c[1] << ", " << eigenvalues.c[2] << ", "
                  << eigenvalues.c[n_abf - 1] << std::endl;
        // std::cout << "Dim of eigenvectors: " << coul_eigen_block.dataobj.nr() << ", "
        //           << coul_eigen_block.dataobj.nc() << std::endl;

        std::cout << "* Success: diagonalize Coulomb matrix in the ABFs repre.\n";
    }
    profiler.stop("get_eigenvector_of_Coulomb_matrix");
};

std::vector<double> diele_func::get_head_vec()
{
    const int n_omegas = this->omega.size();
    std::vector<double> head_vec(n_omegas, 0.0);
    for (int iomega = 0; iomega != n_omegas; iomega++)
    {
        std::complex<double> df = 0;
        for (int alpha = 0; alpha != 3; alpha++)
        {
            df += this->head.at(iomega)(alpha, alpha);
        }
        head_vec[iomega] = df.real() / 3.0;
    }
    return head_vec;
};

void diele_func::test_head()
{
    using global::lib_printf;

    const int n_omegas = this->omega.size();
    if (comm_h.is_root())
    {
        std::cout << "Freqency node & Head of dielectric function(Re, Im): " << std::endl;
        for (int iomega = 0; iomega != n_omegas; iomega++)
        {
            std::complex<double> df = 0;
            for (int alpha = 0; alpha != 3; alpha++)
            {
                df += this->head.at(iomega)(alpha, alpha);
            }
            lib_printf("%2d %15.8f %15.8f %15.8f\n", iomega, this->omega[iomega], df.real() / 3.0,
                       df.imag() / 3.0);
        }
        std::cout << "The first freqency head tensor: " << std::endl;
        for (int alpha = 0; alpha != 3; alpha++)
        {
            const auto &c0 = this->head.at(0)(alpha, 0);
            const auto &c1 = this->head.at(0)(alpha, 1);
            const auto &c2 = this->head.at(0)(alpha, 2);

            lib_printf("(%8.4f, %8.4f)  (%8.4f, %8.4f)  (%8.4f, %8.4f)\n", c0.real(), c0.imag(),
                       c1.real(), c1.imag(), c2.real(), c2.imag());
        }
        std::complex<double> trace = 0.0;
        for (int alpha = 0; alpha != 3; alpha++)
        {
            trace += this->head.at(0)(alpha, alpha);
        }
        const auto trace_over_3 = trace / 3.0;
        double max_abs_offdiag = 0.0;
        double max_abs_diag_delta = 0.0;
        double max_abs_imag = 0.0;
        for (int alpha = 0; alpha != 3; alpha++)
        {
            for (int beta = 0; beta != 3; beta++)
            {
                const auto value = this->head.at(0)(alpha, beta);
                max_abs_imag = std::max(max_abs_imag, std::abs(value.imag()));
                if (alpha == beta)
                    max_abs_diag_delta = std::max(max_abs_diag_delta, std::abs(value - trace_over_3));
                else
                    max_abs_offdiag = std::max(max_abs_offdiag, std::abs(value));
            }
        }
        lib_printf(
            "Head tensor diagnostics (iomega=0): trace_over_3=(%15.8f,%15.8f) "
            "max_abs_diag_delta=%15.8e max_abs_offdiag=%15.8e max_abs_imag=%15.8e\n",
            trace_over_3.real(), trace_over_3.imag(), max_abs_diag_delta, max_abs_offdiag,
            max_abs_imag);
    }
    // std::exit(0);
};

void diele_func::test_wing()
{
    using global::lib_printf;
    if (comm_h.is_root())
    {
        if (this->wing_mu.empty())
        {
            if (debug) std::cout << "Wing_mu diagnostics unavailable: wing_mu is empty." << std::endl;
            return;
        }
        double max_abs_real = 0.0;
        double max_abs_imag = 0.0;
        double max_abs_value = 0.0;
        for (int mu = 0; mu != n_abf; mu++)
        {
            for (int alpha = 0; alpha != 3; alpha++)
            {
                const auto value = this->wing_mu.at(0)(mu, alpha);
                max_abs_real = std::max(max_abs_real, std::abs(value.real()));
                max_abs_imag = std::max(max_abs_imag, std::abs(value.imag()));
                max_abs_value = std::max(max_abs_value, std::abs(value));
            }
        }
        const double real_over_abs = max_abs_value > 0.0 ? max_abs_real / max_abs_value : 0.0;
        lib_printf(
            "Wing_mu diagnostics (iomega=0): max_abs_real=%15.8e max_abs_imag=%15.8e "
            "max_abs_value=%15.8e real_over_abs=%15.8e\n",
            max_abs_real, max_abs_imag, max_abs_value, real_over_abs);
        ComplexMatrix wing_mu0(n_abf, 3);
        for (int mu = 0; mu != n_abf; ++mu)
            for (int alpha = 0; alpha != 3; ++alpha)
                wing_mu0(mu, alpha) = this->wing_mu.at(0)(mu, alpha);
        const auto wing_mu0_gram = compute_wing_cartesian_gram(wing_mu0);
        lib_printf("Wing_mu Gram (iomega=0, rows alpha, columns beta):\n");
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            lib_printf("(%15.8e,%15.8e) (%15.8e,%15.8e) (%15.8e,%15.8e)\n",
                       wing_mu0_gram.at(alpha).at(0).real(),
                       wing_mu0_gram.at(alpha).at(0).imag(),
                       wing_mu0_gram.at(alpha).at(1).real(),
                       wing_mu0_gram.at(alpha).at(1).imag(),
                       wing_mu0_gram.at(alpha).at(2).real(),
                       wing_mu0_gram.at(alpha).at(2).imag());
        }
        if (debug)
        {
            std::cout << "Index of abfs & wing(iomega=0, z) of dielectric function(Re, Im): "
                      << std::endl;
            for (int mu = 0; mu != n_abf; mu++)
            {
                const auto df = this->wing_mu.at(0)(mu, 2);
                lib_printf("%2d %15.8f %15.8f\n", mu, df.real(), df.imag());
            }
        }
    }
    // if (mpi_comm_global_h.myid == 1)
    // {
    //     std::cout << "id=1 Index of abfs & wing(iomega=0, z) of dielectric function(Re, Im): "
    //               << std::endl;
    //     for (int mu = 0; mu != n_abf; mu++)
    //     {
    //         std::complex<double> df = 0;
    //         // z direction
    //         df = this->wing_mu.at(0)(mu, 2);

    //         lib_printf("%2d %15.8f %15.8f\n", mu, df.real(), df.imag());
    //     }
    // }
    // std::exit(0);
};

void invert_headwing_body_with_identity_solve(
    matrix_m<std::complex<double>> &body, ArrayDesc &layout,
    const BlacsCtxtHandler &grid, const bool use_device)
{
    using Z = std::complex<double>;
    if (!layout.is_initialized() || layout.m() != layout.n() ||
        body.nr() != layout.m_loc() || body.nc() != layout.n_loc() || layout.ictxt() != grid.ictxt)
        throw LIBRPA_RUNTIME_ERROR("Head/wing body inverse requires a matching square descriptor");
    ArrayDesc desc(grid);
    desc.init(layout.m(), layout.n(), layout.mb(), layout.nb(), layout.irsrc(), layout.icsrc());
#ifdef LIBRPA_USE_DDLA
    if (use_device || (layout.use_ddla_linear() && grid.ddla_cpu_handle != nullptr))
    {
        desc.set_linear_algorithm("ddla");
        desc.set_ddla_handle(use_device ? grid.ddla_handle : grid.ddla_cpu_handle);
    }
#endif
    auto factor = body.copy();
    body.zero_out();
    // Prepare the host identity through a host descriptor, before any upload.
    ArrayDesc host_desc(grid);
    host_desc.init(layout.m(), layout.n(), layout.mb(), layout.nb(), layout.irsrc(), layout.icsrc());
    LaConnector::pdam(1., body.ptr(), host_desc);
    const std::size_t count = body.size();
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    if (use_device)
    {
        if (grid.ddla_handle == nullptr)
            throw LIBRPA_RUNTIME_ERROR("Head/wing body inverse requires a caller-owned GPU handle");
        const auto handle = grid.ddla_handle;
        const auto capacity = std::max<std::size_t>(1, count);
        ddla::vector<Z> a(handle, capacity), b(handle, capacity),
            backup(handle, capacity);
        LaConnector::copy_local(a.data(), factor.ptr(), count, desc);
        LaConnector::copy_local(b.data(), body.ptr(), count, desc);
        LaConnector::synchronize(desc);
        solve_dielectric_system(a.data(), b.data(), desc, desc, true, backup.data());
        LaConnector::copy_local(body.ptr(), b.data(), count, desc);
        LaConnector::synchronize(desc);
        return;
    }
#else
    if (use_device) throw LIBRPA_RUNTIME_ERROR("GPU body inverse requires a GPU build");
#endif
    std::vector<Z> backup(std::max<std::size_t>(1, count));
    solve_dielectric_system(factor.ptr(), body.ptr(), desc, desc, true, backup.data());
}

void diele_func::get_Leb_points()
{
    if (use_2d_dielectric)
    {
        const int n = 5000;
        qx_leb.clear();
        qy_leb.clear();
        qz_leb.clear();
        qw_leb.clear();

        qx_leb.resize(n);
        qy_leb.resize(n);
        qz_leb.resize(n);
        qw_leb.resize(n);
        for (int ileb = 0; ileb != n; ileb++)
        {
            double ang = TWO_PI * ileb / n;
            qx_leb[ileb] = std::cos(ang);
            qy_leb[ileb] = std::sin(ang);
            qz_leb[ileb] = 0.0;
            qw_leb[ileb] = TWO_PI / n;
        }
    }
    else
    {
        // TODO: check convergence issue and change 5810 to argument
        auto quad_points = lebedev_laikov::grid(5810);
        qx_leb = std::move(quad_points.x);
        qy_leb = std::move(quad_points.y);
        qz_leb = std::move(quad_points.z);
        qw_leb = std::move(quad_points.weights);
        const int n = qw_leb.size();
        for (int ileb = 0; ileb != n; ileb++)
        {
            qw_leb[ileb] *= 2 * TWO_PI;
        }
    }
};

void diele_func::get_g_enclosing_gamma()
{
    g_enclosing_gamma.clear();
    g_enclosing_gamma.resize(26);
    const auto &kv_nmp = pbc_.period_array;
    const auto &G = pbc_.G;
    int ik = 0;
    for (int a = -1; a != 2; a++)
    {
        for (int b = -1; b != 2; b++)
        {
            for (int c = -1; c != 2; c++)
            {
                if (a == 0 && b == 0 && c == 0) continue;
                g_enclosing_gamma.at(ik) = {
                    G.e11 * a / kv_nmp[0] + G.e12 * b / kv_nmp[1] + G.e13 * c / kv_nmp[2],
                    G.e21 * a / kv_nmp[0] + G.e22 * b / kv_nmp[1] + G.e23 * c / kv_nmp[2],
                    G.e31 * a / kv_nmp[0] + G.e32 * b / kv_nmp[1] + G.e33 * c / kv_nmp[2]};

                ik++;
            }
        }
    }
};

ArrayDesc diele_func::get_body_inv(matrix_m<std::complex<double>> &chi0_block,
                                   ArrayDesc &desc_nabf_nabf_opt, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    using global::profiler;

    comm_h.barrier();
    ArrayDesc desc_body(blacs_h);
    desc_body.init_square_blk(n_nonsingular - 1, n_nonsingular - 1, 0, 0);
    this->body_inv = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    profiler.start("get_inverse_body_of_chi0");
    comm_h.barrier();

    ScalapackConnector::pgemr2d_f(n_nonsingular - 1, n_nonsingular - 1, chi0_block.ptr(), 2, 2,
                                  desc_nabf_nabf_opt.desc, this->body_inv.ptr(), 1, 1,
                                  desc_body.desc, blacs_h.ictxt);
    // This is the Gamma strict-2D body. Keep its original matrix for an LU
    // retry, and solve against identity without changing the radial treatment.
    invert_headwing_body_with_identity_solve(this->body_inv, desc_body, blacs_h, false);

    if (debug)
    {
        const int ilo = desc_body.indx_g2l_r(0);
        const int jlo = desc_body.indx_g2l_c(0);
        if (ilo >= 0 && jlo >= 0) std::cout << "inv_body(0,0)=" << body_inv(ilo, jlo) << std::endl;
    }

    profiler.stop("get_inverse_body_of_chi0");
    return desc_body;
}

void diele_func::construct_L(const int ifreq, ArrayDesc &desc_body, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    using global::profiler;

    const int n_lambda = as_int(n_nonsingular) - 1;
    profiler.start("cal_L");
    this->Lind.resize(3, 3, MAJOR::COL);
    this->bw.resize(n_lambda, 3, MAJOR::COL);
    this->wb.resize(3, n_lambda, MAJOR::COL);

    ArrayDesc desc_wing_opt(blacs_h);
    desc_wing_opt.init(n_lambda, 3, desc_body.mb(), 1, 0, 0);
    ArrayDesc desc_lam_3(blacs_h);
    desc_lam_3.init_square_blk(n_lambda, 3, 0, 0);
    ArrayDesc desc_3_lam(blacs_h);
    desc_3_lam.init_square_blk(3, n_lambda, 0, 0);
    ArrayDesc desc_3_3(blacs_h);
    desc_3_3.init_square_blk(3, 3, 0, 0);

    auto lam_3 = init_local_mat<complex<double>>(desc_lam_3, MAJOR::COL);
    auto _3_lam = init_local_mat<complex<double>>(desc_3_lam, MAJOR::COL);
    auto Lind_loc = init_local_mat<complex<double>>(desc_3_3, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', n_lambda, 3, n_lambda, 1.0,
                                body_inv.ptr(), 1, 1, desc_body.desc, wing.at(ifreq).ptr(), 1, 1,
                                desc_wing_opt.desc, 0.0, lam_3.ptr(), 1, 1, desc_lam_3.desc);
    ScalapackConnector::pgemm_f('C', 'N', 3, 3, n_lambda, 1.0,
                                wing.at(ifreq).ptr(), 1, 1, desc_wing_opt.desc, lam_3.ptr(), 1, 1,
                                desc_lam_3.desc, 0.0, Lind_loc.ptr(), 1, 1, desc_3_3.desc);
    ScalapackConnector::pgemm_f('C', 'N', 3, n_lambda, n_lambda, 1.0,
                                wing.at(ifreq).ptr(), 1, 1, desc_wing_opt.desc,
                                body_inv.ptr(), 1, 1, desc_body.desc, 0.0, _3_lam.ptr(), 1, 1,
                                desc_3_lam.desc);

    for (int i = 0; i != 3; ++i)
    {
        const int loc_i = desc_3_3.indx_g2l_r(i);
        for (int ilambda = 0; ilambda != n_lambda; ++ilambda)
        {
            const int loc_ilambda = desc_lam_3.indx_g2l_r(ilambda);
            const int loc_ibw = desc_lam_3.indx_g2l_c(i);
            if (loc_ibw >= 0 && loc_ilambda >= 0) bw(ilambda, i) = lam_3(loc_ilambda, loc_ibw);

            const int loc_3_lam = desc_3_lam.indx_g2l_c(ilambda);
            const int loc_iwb = desc_3_lam.indx_g2l_r(i);
            if (loc_iwb >= 0 && loc_3_lam >= 0) wb(i, ilambda) = _3_lam(loc_iwb, loc_3_lam);

            MPI_Allreduce(MPI_IN_PLACE, &bw(ilambda, i), 1, MPI_DOUBLE_COMPLEX, MPI_SUM,
                          comm_h.comm);
            MPI_Allreduce(MPI_IN_PLACE, &wb(i, ilambda), 1, MPI_DOUBLE_COMPLEX, MPI_SUM,
                          comm_h.comm);
        }

        for (int j = 0; j != 3; ++j)
        {
            const int loc_j = desc_3_3.indx_g2l_c(j);
            if (loc_j >= 0 && loc_i >= 0) Lind(i, j) = head.at(ifreq)(i, j) - Lind_loc(loc_i, loc_j);
            MPI_Allreduce(MPI_IN_PLACE, &Lind(i, j), 1, MPI_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
        }
    }
    profiler.stop("cal_L");
}

void diele_func::construct_rpa_trace_log_schur(const int ifreq, ArrayDesc &desc_body,
                                               const int wing_row_offset)
{
    using global::profiler;

    profiler.start("cal_rpa_chi0v_schur");
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= head.size() ||
        static_cast<std::size_t>(ifreq) >= wing.size())
    {
        std::ostringstream oss;
        oss << "RPA chi0*v head/wing data unavailable for ifreq=" << ifreq
            << " (head_size=" << head.size() << ", wing_size=" << wing.size() << ")";
        throw std::runtime_error(oss.str());
    }

    const auto chi0v_head = get_rpa_chi0v_head(ifreq);
    const auto chi0v_wing = get_rpa_chi0v_wing(ifreq);
    const int n_body = desc_body.m();

    this->Lind.resize(3, 3, MAJOR::COL);
    this->bw.resize(n_body, 3, MAJOR::COL);
    this->wb.resize(3, n_body, MAJOR::COL);

    const auto desc_wing_opt =
        make_rpa_chi0v_wing_desc(desc_body, wing_row_offset, chi0v_wing.nr(), chi0v_wing.nc());

    ArrayDesc desc_lam_3(blacs_h);
    desc_lam_3.init_square_blk(n_body, 3, 0, 0);

    ArrayDesc desc_3_lam(blacs_h);
    desc_3_lam.init_square_blk(3, n_body, 0, 0);

    ArrayDesc desc_3_3(blacs_h);
    desc_3_3.init_square_blk(3, 3, 0, 0);

    auto lam_3 = init_local_mat<complex<double>>(desc_lam_3, MAJOR::COL);
    auto _3_lam = init_local_mat<complex<double>>(desc_3_lam, MAJOR::COL);
    auto schur_correction = init_local_mat<complex<double>>(desc_3_3, MAJOR::COL);

    ScalapackConnector::pgemm_f('N', 'N', n_body, 3, n_body, 1.0, body_inv.ptr(), 1, 1,
                                desc_body.desc, chi0v_wing.ptr(), 1 + wing_row_offset, 1,
                                desc_wing_opt.desc, 0.0, lam_3.ptr(), 1, 1, desc_lam_3.desc);
    ScalapackConnector::pgemm_f('C', 'N', 3, 3, n_body, 1.0, chi0v_wing.ptr(), 1 + wing_row_offset,
                                1, desc_wing_opt.desc, lam_3.ptr(), 1, 1, desc_lam_3.desc, 0.0,
                                schur_correction.ptr(), 1, 1, desc_3_3.desc);
    ScalapackConnector::pgemm_f('C', 'N', 3, n_body, n_body, 1.0, chi0v_wing.ptr(),
                                1 + wing_row_offset, 1, desc_wing_opt.desc, body_inv.ptr(), 1, 1,
                                desc_body.desc, 0.0, _3_lam.ptr(), 1, 1, desc_3_lam.desc);

    for (int i = 0; i != 3; ++i)
    {
        const int loc_i = desc_3_3.indx_g2l_r(i);
        for (int ilambda = 0; ilambda < n_body; ++ilambda)
        {
            int loc_ilambda = desc_lam_3.indx_g2l_r(ilambda);
            const int loc_ibw = desc_lam_3.indx_g2l_c(i);
            if (loc_ibw >= 0 && loc_ilambda >= 0)
                this->bw(ilambda, i) = lam_3(loc_ilambda, loc_ibw);

            loc_ilambda = desc_3_lam.indx_g2l_c(ilambda);
            const int loc_iwb = desc_3_lam.indx_g2l_r(i);
            if (loc_iwb >= 0 && loc_ilambda >= 0)
                this->wb(i, ilambda) = _3_lam(loc_iwb, loc_ilambda);

            MPI_Allreduce(MPI_IN_PLACE, &bw(ilambda, i), 1, MPI_DOUBLE_COMPLEX, MPI_SUM,
                          comm_h.comm);
            MPI_Allreduce(MPI_IN_PLACE, &wb(i, ilambda), 1, MPI_DOUBLE_COMPLEX, MPI_SUM,
                          comm_h.comm);
        }

        for (int j = 0; j != 3; ++j)
        {
            const int loc_j = desc_3_3.indx_g2l_c(j);
            std::complex<double> correction = 0.0;
            if (loc_i >= 0 && loc_j >= 0)
            {
                correction = schur_correction(loc_i, loc_j);
            }
            MPI_Allreduce(MPI_IN_PLACE, &correction, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

            this->Lind(i, j) = -chi0v_head(i, j) - correction;
            if (i == j) this->Lind(i, j) += 1.0;
        }
    }

    profiler.stop("cal_rpa_chi0v_schur");
}

void diele_func::get_g_enclosing_gamma_2d()
{
    g_enclosing_gamma.clear();
    g_enclosing_gamma.resize(8);
    int ik = 0;
    const auto G = pbc_.G;
    for (int a = -1; a <= 1; a++)
    {
        for (int b = -1; b <= 1; b++)
        {
            if (a == 0 && b == 0) continue;
            g_enclosing_gamma.at(ik) = {G.e11 * a / pbc_.period.x + G.e12 * b / pbc_.period.y,
                                        G.e21 * a / pbc_.period.x + G.e22 * b / pbc_.period.y, 0.0};
            ik++;
        }
    }
};

void diele_func::calculate_q_gamma()
{
    q_gamma.clear();
    q_gamma.resize(qw_leb.size());
    const int n = qw_leb.size();
#pragma omp parallel for schedule(dynamic)
    for (int ileb = 0; ileb != n; ileb++)
    {
        double qmax = 1.0e10;
        Vector3_Order<double> q_quta = {qx_leb[ileb], qy_leb[ileb], qz_leb[ileb]};
        for (int ik = 0; ik != 26; ik++)
        {
            double denominator = q_quta * g_enclosing_gamma[ik];
            if (denominator > 1.0e-10)
            {
                double numerator = 0.5 * g_enclosing_gamma[ik] * g_enclosing_gamma[ik];
                double temp = numerator / denominator;
                qmax = std::min(qmax, temp);
            }
        }

        q_gamma[ileb] = qmax;
    }
};

void diele_func::calculate_q_gamma_2d()
{
    q_gamma.clear();
    q_gamma.resize(qw_leb.size());
    const int n = qw_leb.size();
#pragma omp parallel for schedule(dynamic)
    for (int ileb = 0; ileb != n; ileb++)
    {
        double qmax = 1.0e10;
        Vector3_Order<double> q_quta = {qx_leb[ileb], qy_leb[ileb], qz_leb[ileb]};
        if (use_2d_dielectric)
        {
            for (int ik = 0; ik != 8; ik++)
            {
                double denominator =
                    q_quta.x * g_enclosing_gamma[ik].x + q_quta.y * g_enclosing_gamma[ik].y;
                if (denominator > 1.0e-10)
                {
                    double numerator = 0.5 * g_enclosing_gamma[ik] * g_enclosing_gamma[ik];
                    double temp = numerator / denominator;
                    qmax = std::min(qmax, temp);
                }
            }
        }
        q_gamma[ileb] = qmax;
    }
};

void diele_func::cal_strict_2d_wc(const int ifreq, ArrayDesc &desc_nabf_nabf_opt,
                                  ArrayDesc &desc_body,
                                  const matrix_m<std::complex<double>> &regular_coulomb_basis, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    using global::mpi_comm_global_h;
    using global::profiler;

    if (!use_2d_dielectric)
        throw std::logic_error("direct strict 2D Wc average requires use_2d_dielectric");
    const double pw_to_auxiliary_scale = get_strict_2d_pw_to_auxiliary_scale();

    profiler.start("cal_strict_2d_wc");
    const int nbody = as_int(n_nonsingular) - 1;
    if (nbody < 1 || desc_body.m() != nbody || desc_body.n() != nbody)
        throw std::logic_error("strict 2D Wc requires a non-empty regular Coulomb body");
    if (regular_coulomb_basis.nr() != desc_nabf_nabf_opt.m_loc() ||
        regular_coulomb_basis.nc() != desc_nabf_nabf_opt.n_loc())
        throw std::logic_error(
            "strict 2D regular full-Ewald basis block has an invalid local shape");

    this->chi0 = init_local_mat<complex<double>>(desc_nabf_nabf_opt, MAJOR::COL);
    this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, true);
    const double gamma_area = strict_2d_physical_gamma_cell_area(vol_gamma);
    const int nleb = as_int(qw_leb.size());
    construct_L(ifreq, desc_body, &blacs_h);

    std::vector<std::complex<double>> i0_weights(nleb);
    std::vector<std::complex<double>> i1_weights(nleb);
    std::vector<double> physical_qmax(nleb);
    double numeric_area = 0.0;
    std::complex<double> wc_head = 0.0;
    for (int ileb = 0; ileb != nleb; ++ileb)
    {
        physical_qmax[ileb] = strict_2d_physical_q(q_gamma[ileb]);
        const auto a = strict_2d_schur_coefficient(Lind, qx_leb[ileb], qy_leb[ileb]);
        validate_strict_2d_screening_denominator(a, physical_qmax[ileb]);
        i0_weights[ileb] = qw_leb[ileb] * strict_2d_radial_i0(a, physical_qmax[ileb]) / gamma_area;
        i1_weights[ileb] = qw_leb[ileb] * strict_2d_radial_i1(a, physical_qmax[ileb]) / gamma_area;
        numeric_area +=
            qw_leb[ileb] * physical_qmax[ileb] * physical_qmax[ileb] / (2.0 * gamma_area);
        wc_head += -TWO_PI * a * i0_weights[ileb];
    }

    if (ifreq == 0 && mpi_comm_global_h.is_root())
    {
        std::cout << "Using strict 2D analytic average of the complete Wc matrix." << std::endl;
        std::cout << "Number of angular grids for complete Wc average: " << nleb << std::endl;
        std::cout << "Angular quadrature accuracy for physical Gamma-cell area: " << numeric_area
                  << " (should be close to 1)" << std::endl;
        std::cout << "Strict 2D PW-to-auxiliary Coulomb scale: "
                  << pw_to_auxiliary_scale << std::endl;
    }

    auto body_average = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
#pragma omp parallel for schedule(dynamic, 4) collapse(2)
    for (int ilo = 0; ilo != desc_body.m_loc(); ++ilo)
    {
        for (int jlo = 0; jlo != desc_body.n_loc(); ++jlo)
        {
            const int i = desc_body.indx_l2g_r(ilo);
            const int j = desc_body.indx_l2g_c(jlo);
            std::complex<double> value = numeric_area * (body_inv(ilo, jlo) - (i == j ? 1.0 : 0.0));
            const auto bw_i0 = bw(i, 0), bw_i1 = bw(i, 1);
            const auto wb_j0 = wb(0, j), wb_j1 = wb(1, j);
            for (int ileb = 0; ileb != nleb; ++ileb)
            {
                const auto bwq = bw_i0 * qx_leb[ileb] + bw_i1 * qy_leb[ileb];
                const auto qwb = qx_leb[ileb] * wb_j0 + qy_leb[ileb] * wb_j1;
                value += i1_weights[ileb] * bwq * qwb;
            }
            body_average(ilo, jlo) = value;
        }
    }

    auto regular_body_sqrt = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    // The input is diagonal in the fixed Coulomb eigenbasis.  The body starts
    // at channel 1; use the same offset as get_body_inv()/assign_chi0.
    ScalapackConnector::pgemr2d_f(nbody, nbody, regular_coulomb_basis.ptr(), 2, 2,
                                  desc_nabf_nabf_opt.desc, regular_body_sqrt.ptr(), 1, 1,
                                  desc_body.desc, blacs_h.ictxt);
    auto body_tmp = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    auto wc_body = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', nbody, nbody, nbody, C_ONE, regular_body_sqrt.ptr(), 1, 1,
                                desc_body.desc, body_average.ptr(), 1, 1, desc_body.desc, C_ZERO,
                                body_tmp.ptr(), 1, 1, desc_body.desc);
    ScalapackConnector::pgemm_f('N', 'N', nbody, nbody, nbody, C_ONE, body_tmp.ptr(), 1, 1,
                                desc_body.desc, regular_body_sqrt.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, wc_body.ptr(), 1, 1, desc_body.desc);
    ScalapackConnector::pgemr2d_f(nbody, nbody, wc_body.ptr(), 1, 1, desc_body.desc, chi0.ptr(), 2,
                                  2, desc_nabf_nabf_opt.desc, blacs_h.ictxt);

    ArrayDesc desc_body_head(blacs_h);
    desc_body_head.init(nbody, 1, desc_body.mb(), 1, 0, 0);
    ArrayDesc desc_head_body(blacs_h);
    desc_head_body.init(1, nbody, 1, desc_body.nb(), 0, 0);
    auto body_head = init_local_mat<complex<double>>(desc_body_head, MAJOR::COL);
    auto head_body = init_local_mat<complex<double>>(desc_head_body, MAJOR::COL);
    for (int i = 0; i != nbody; ++i)
    {
        std::complex<double> body_head_value = 0.0;
        std::complex<double> head_body_value = 0.0;
        for (int ileb = 0; ileb != nleb; ++ileb)
        {
            const auto bwq = bw(i, 0) * qx_leb[ileb] + bw(i, 1) * qy_leb[ileb];
            const auto qwb = qx_leb[ileb] * wb(0, i) + qy_leb[ileb] * wb(1, i);
            body_head_value += -std::sqrt(TWO_PI) * i0_weights[ileb] * bwq;
            head_body_value += -std::sqrt(TWO_PI) * i0_weights[ileb] * qwb;
        }
        const int ilo = desc_body_head.indx_g2l_r(i);
        const int jlo = desc_body_head.indx_g2l_c(0);
        if (ilo >= 0 && jlo >= 0) body_head(ilo, jlo) = body_head_value;
        const int irow = desc_head_body.indx_g2l_r(0);
        const int jcol = desc_head_body.indx_g2l_c(i);
        if (irow >= 0 && jcol >= 0) head_body(irow, jcol) = head_body_value;
    }

    auto wc_body_head = init_local_mat<complex<double>>(desc_body_head, MAJOR::COL);
    auto wc_head_body = init_local_mat<complex<double>>(desc_head_body, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', nbody, 1, nbody, C_ONE, regular_body_sqrt.ptr(), 1, 1,
                                desc_body.desc, body_head.ptr(), 1, 1, desc_body_head.desc, C_ZERO,
                                wc_body_head.ptr(), 1, 1, desc_body_head.desc);
    ScalapackConnector::pgemm_f('N', 'N', 1, nbody, nbody, C_ONE, head_body.ptr(), 1, 1,
                                desc_head_body.desc, regular_body_sqrt.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, wc_head_body.ptr(), 1, 1, desc_head_body.desc);
    for (std::size_t i = 0; i != wc_body_head.size(); ++i)
        wc_body_head.ptr()[i] *= pw_to_auxiliary_scale;
    for (std::size_t i = 0; i != wc_head_body.size(); ++i)
        wc_head_body.ptr()[i] *= pw_to_auxiliary_scale;
    ScalapackConnector::pgemr2d_f(nbody, 1, wc_body_head.ptr(), 1, 1, desc_body_head.desc,
                                  chi0.ptr(), 2, 1, desc_nabf_nabf_opt.desc, blacs_h.ictxt);
    ScalapackConnector::pgemr2d_f(1, nbody, wc_head_body.ptr(), 1, 1, desc_head_body.desc,
                                  chi0.ptr(), 1, 2, desc_nabf_nabf_opt.desc, blacs_h.ictxt);

    const int ilo_head = desc_nabf_nabf_opt.indx_g2l_r(0);
    const int jlo_head = desc_nabf_nabf_opt.indx_g2l_c(0);
    if (ilo_head >= 0 && jlo_head >= 0)
        chi0(ilo_head, jlo_head) =
            pw_to_auxiliary_scale * pw_to_auxiliary_scale * wc_head;

    if (mpi_comm_global_h.is_root())
        std::cout << "* Success: calculate strict 2D complete Wc average no." << ifreq + 1 << "."
                  << std::endl;
    profiler.stop("cal_strict_2d_wc");
}

void diele_func::assign_chi0(matrix_m<std::complex<double>> &chi0_block,
                             ArrayDesc &desc_nabf_nabf_opt, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    using global::profiler;
    profiler.start("assign_chi0");
    comm_h.barrier();

    ScalapackConnector::pgemr2d_f(n_abf, n_abf, this->chi0.ptr(), 1, 1, desc_nabf_nabf_opt.desc,
                                  chi0_block.ptr(), 1, 1, desc_nabf_nabf_opt.desc, blacs_h.ictxt);

    profiler.stop("assign_chi0");
}

bool use_strict_2d_rpa_trace_log_average(const RpaHeadwingSettings &settings)
{
    return settings.use_2d_dielectric && settings.rpa_headwing_mode == "qavg";
}

double rpa_headwing_reciprocal_cell_volume(const PeriodicBoundaryData &pbc,
                                           const bool use_2d_dielectric)
{
    if (use_2d_dielectric)
    {
        return std::abs(pbc.G.e11 * pbc.G.e22 - pbc.G.e12 * pbc.G.e21);
    }
    return std::abs(pbc.G.Det());
}

double rpa_headwing_gamma_cell_volume(const PeriodicBoundaryData &pbc,
                                      const bool use_2d_dielectric)
{
    const int n_full_bz = std::max(1, pbc.get_n_cells_bvk());
    return rpa_headwing_reciprocal_cell_volume(pbc, use_2d_dielectric)
           / static_cast<double>(n_full_bz);
}

ArrayDesc make_rpa_chi0v_wing_desc(const ArrayDesc &desc_body, const int wing_row_offset,
                                   const int wing_rows_loc, const int wing_cols_loc)
{
    const int n_body = desc_body.m();
    const int wing_rows = wing_row_offset + n_body;
    if (n_body <= 0 || wing_row_offset < 0)
    {
        std::ostringstream oss;
        oss << "RPA chi0*v Schur wing/body mismatch: n_body=" << n_body
            << ", wing_row_offset=" << wing_row_offset;
        throw std::logic_error(oss.str());
    }

    ArrayDesc desc_wing(desc_body.ictxt());
    // The producer stores the three Cartesian wing columns with a unit
    // column block.  Keep this descriptor identical to that storage layout;
    // inferring a different block from the global 3-column shape remaps the
    // local wing entries during the Schur products.
    desc_wing.init(wing_rows, 3, desc_body.mb(), 1, 0, 0);
    if (wing_rows_loc != desc_wing.m_loc() || wing_cols_loc != desc_wing.n_loc())
    {
        std::ostringstream oss;
        oss << "RPA chi0*v Schur wing local descriptor mismatch: global_wing_rows=" << wing_rows
            << ", local_wing=" << wing_rows_loc << "x" << wing_cols_loc
            << ", expected_local_wing=" << desc_wing.m_loc() << "x" << desc_wing.n_loc();
        throw std::logic_error(oss.str());
    }
    return desc_wing;
}

std::complex<double> compute_rpa_chi0v_headwing_trace_log_average(
    const matrix_m<std::complex<double>> &head, const matrix_m<std::complex<double>> &schur_l,
    const std::complex<double> &trace_body, const std::complex<double> &logdet_body,
    const std::vector<double> &qx, const std::vector<double> &qy, const std::vector<double> &qz,
    const std::vector<double> &weights, double *weight_sum_out,
    std::complex<double> *averaged_body_out, std::complex<double> *averaged_head_out,
    std::complex<double> *averaged_schur_log_out)
{
    if (head.nr() != 3 || head.nc() != 3 || schur_l.nr() != 3 || schur_l.nc() != 3)
    {
        throw std::logic_error(
            "RPA chi0*v head/wing trace-log average expects 3x3 head and Schur matrices");
    }
    if (qx.size() != qy.size() || qx.size() != qz.size() || qx.size() != weights.size())
    {
        throw std::logic_error("RPA head/wing trace-log average direction grids are inconsistent");
    }

    double weight_sum = 0.0;
    std::complex<double> averaged_head = 0.0;
    std::complex<double> averaged_schur_log = 0.0;
    for (std::size_t i = 0; i != weights.size(); ++i)
    {
        weight_sum += weights[i];
        const double nx = qx[i];
        const double ny = qy[i];
        const double nz = qz[i];
        const auto directional_head = nx * (nx * head(0, 0) + ny * head(0, 1) + nz * head(0, 2)) +
                                      ny * (nx * head(1, 0) + ny * head(1, 1) + nz * head(1, 2)) +
                                      nz * (nx * head(2, 0) + ny * head(2, 1) + nz * head(2, 2));
        const auto directional_schur =
            nx * (nx * schur_l(0, 0) + ny * schur_l(0, 1) + nz * schur_l(0, 2)) +
            ny * (nx * schur_l(1, 0) + ny * schur_l(1, 1) + nz * schur_l(1, 2)) +
            nz * (nx * schur_l(2, 0) + ny * schur_l(2, 1) + nz * schur_l(2, 2));
        averaged_head += weights[i] * directional_head;
        averaged_schur_log += weights[i] * std::log(directional_schur);
    }

    const auto averaged_body = weight_sum * (trace_body + logdet_body);
    if (weight_sum_out != nullptr) *weight_sum_out = weight_sum;
    if (averaged_body_out != nullptr) *averaged_body_out = averaged_body;
    if (averaged_head_out != nullptr) *averaged_head_out = averaged_head;
    if (averaged_schur_log_out != nullptr) *averaged_schur_log_out = averaged_schur_log;
    return averaged_body + averaged_head + averaged_schur_log;
}

std::complex<double> compute_strict_2d_rpa_chi0v_trace_log_average(
    const matrix_m<std::complex<double>> &head, const matrix_m<std::complex<double>> &schur_l,
    const std::complex<double> &trace_body, const std::complex<double> &logdet_body,
    const std::vector<double> &qx, const std::vector<double> &qy,
    const std::vector<double> &angular_weights, const std::vector<double> &qmax_physical,
    const double gamma_area_physical, double *weight_sum_out,
    std::complex<double> *averaged_body_out, std::complex<double> *averaged_head_out,
    std::complex<double> *averaged_schur_log_out)
{
    if (head.nr() != 3 || head.nc() != 3 || schur_l.nr() != 3 || schur_l.nc() != 3)
    {
        throw std::logic_error(
            "strict 2D RPA trace-log average expects 3x3 head and Schur matrices");
    }
    if (qx.empty() || qx.size() != qy.size() || qx.size() != angular_weights.size() ||
        qx.size() != qmax_physical.size())
    {
        throw std::logic_error("strict 2D RPA trace-log direction grids are inconsistent");
    }
    if (!(gamma_area_physical > 0.0) || !std::isfinite(gamma_area_physical))
    {
        throw std::logic_error("strict 2D RPA trace-log average requires a positive finite area");
    }

    double weight_sum = 0.0;
    std::complex<double> averaged_head = 0.0;
    std::complex<double> averaged_schur_log = 0.0;
    for (std::size_t i = 0; i != qx.size(); ++i)
    {
        const double nx = qx[i];
        const double ny = qy[i];
        const double angular_weight = angular_weights[i];
        const double qmax = qmax_physical[i];
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(angular_weight) ||
            !std::isfinite(qmax) || angular_weight < 0.0 || qmax < 0.0 ||
            std::abs(nx * nx + ny * ny - 1.0) > 1.0e-10)
        {
            throw std::logic_error("strict 2D RPA trace-log average received invalid geometry");
        }

        const auto directional_head =
            nx * (nx * head(0, 0) + ny * head(0, 1)) +
            ny * (nx * head(1, 0) + ny * head(1, 1));
        const auto schur_a = strict_2d_schur_coefficient(schur_l, nx, ny);
        validate_strict_2d_screening_denominator(schur_a, qmax);
        weight_sum += angular_weight * qmax * qmax / (2.0 * gamma_area_physical);
        averaged_head +=
            angular_weight * directional_head * std::pow(qmax, 3) /
            (3.0 * gamma_area_physical);
        averaged_schur_log +=
            angular_weight * strict_2d_radial_log_integral(schur_a, qmax) /
            gamma_area_physical;
    }
    if (!std::isfinite(weight_sum) || std::abs(weight_sum - 1.0) > 1.0e-6)
    {
        std::ostringstream oss;
        oss << "strict 2D RPA Gamma-cell weights are not normalized: " << weight_sum;
        throw std::logic_error(oss.str());
    }

    const auto averaged_body = weight_sum * (trace_body + logdet_body);
    if (weight_sum_out != nullptr) *weight_sum_out = weight_sum;
    if (averaged_body_out != nullptr) *averaged_body_out = averaged_body;
    if (averaged_head_out != nullptr) *averaged_head_out = averaged_head;
    if (averaged_schur_log_out != nullptr) *averaged_schur_log_out = averaged_schur_log;
    return averaged_body + averaged_head + averaged_schur_log;
}

void replace_rpa_response_headwing(matrix_m<std::complex<double>> &response_block,
                                   const matrix_m<std::complex<double>> &head,
                                   const matrix_m<std::complex<double>> &wing,
                                   const ArrayDesc &desc_response)
{
    if (head.nr() != 3 || head.nc() != 3)
    {
        throw std::logic_error("RPA head/wing replacement expects a 3x3 chi0*v head");
    }
    if (wing.nc() != 3)
    {
        throw std::logic_error("RPA head/wing replacement expects wing columns for x/y/z");
    }
    if (desc_response.m() < 1 || desc_response.n() < 1)
    {
        throw std::logic_error("RPA head/wing replacement expects a non-empty response matrix");
    }
    if (wing.nr() > desc_response.m() - 1)
    {
        throw std::logic_error(
            "RPA head/wing replacement wing size does not match the Coulomb body dimension");
    }

    std::complex<double> head_average = 0.0;
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        head_average += head(alpha, alpha);
    }
    head_average /= 3.0;

    const int ilo_head = desc_response.indx_g2l_r(0);
    const int jlo_head = desc_response.indx_g2l_c(0);
    if (ilo_head >= 0 && jlo_head >= 0)
    {
        response_block(ilo_head, jlo_head) = head_average;
    }

    for (int ilambda = 0; ilambda != wing.nr(); ++ilambda)
    {
        std::complex<double> wing_average = 0.0;
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            wing_average += wing(ilambda, alpha);
        }
        wing_average /= 3.0;

        const int global_body = ilambda + 1;
        const int ilo_body = desc_response.indx_g2l_r(global_body);
        const int jlo_body = desc_response.indx_g2l_c(global_body);
        if (ilo_body >= 0 && jlo_head >= 0)
        {
            response_block(ilo_body, jlo_head) = wing_average;
        }
        if (ilo_head >= 0 && jlo_body >= 0)
        {
            response_block(ilo_head, jlo_body) = std::conj(wing_average);
        }
    }
}

void replace_rpa_response_head_only(matrix_m<std::complex<double>> &response_block,
                                    const matrix_m<std::complex<double>> &head,
                                    const ArrayDesc &desc_response)
{
    if (head.nr() != 3 || head.nc() != 3)
    {
        throw std::logic_error("RPA head-only replacement expects a 3x3 chi0*v head");
    }
    if (desc_response.m() < 1 || desc_response.n() < 1)
    {
        throw std::logic_error("RPA head-only replacement expects a non-empty response matrix");
    }

    std::complex<double> head_average = 0.0;
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        head_average += head(alpha, alpha);
    }
    head_average /= 3.0;

    const int ilo_head = desc_response.indx_g2l_r(0);
    const int jlo_head = desc_response.indx_g2l_c(0);
    if (ilo_head >= 0 && jlo_head >= 0)
    {
        response_block(ilo_head, jlo_head) = head_average;
    }
}

void replace_rpa_response_head_only_projected(
    matrix_m<std::complex<double>> &response_block, const matrix_m<std::complex<double>> &head,
    const std::vector<std::complex<double>> &head_direction, const ArrayDesc &desc_response)
{
    if (head.nr() != 3 || head.nc() != 3)
    {
        throw std::logic_error("RPA head-only replacement expects a 3x3 chi0*v head");
    }
    const int n_act = desc_response.m();
    if (n_act < 1 || desc_response.n() != n_act ||
        static_cast<int>(head_direction.size()) != n_act)
    {
        throw std::logic_error(
            "RPA projected head-only replacement expects matching square response and head direction");
    }

    std::complex<double> head_average = 0.0;
    for (int alpha = 0; alpha != 3; ++alpha) head_average += head(alpha, alpha);
    head_average /= 3.0;

    std::complex<double> old_head_loc = 0.0;
    for (int iloc = 0; iloc != desc_response.m_loc(); ++iloc)
    {
        const int i = desc_response.indx_l2g_r(iloc);
        const auto ci_conj = std::conj(head_direction[static_cast<std::size_t>(i)]);
        for (int jloc = 0; jloc != desc_response.n_loc(); ++jloc)
        {
            const int j = desc_response.indx_l2g_c(jloc);
            old_head_loc += ci_conj * response_block(iloc, jloc) *
                            head_direction[static_cast<std::size_t>(j)];
        }
    }
    std::complex<double> old_head = 0.0;
    MPI_Allreduce(&old_head_loc, &old_head, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, desc_response.comm());

    const auto delta = head_average - old_head;
    for (int iloc = 0; iloc != desc_response.m_loc(); ++iloc)
    {
        const int i = desc_response.indx_l2g_r(iloc);
        const auto ci = head_direction[static_cast<std::size_t>(i)];
        for (int jloc = 0; jloc != desc_response.n_loc(); ++jloc)
        {
            const int j = desc_response.indx_l2g_c(jloc);
            response_block(iloc, jloc) +=
                delta * ci * std::conj(head_direction[static_cast<std::size_t>(j)]);
        }
    }
}

void rewrite_eps_abf_space(
    std::complex<double> *epsilon, std::complex<double> *factor,
    std::complex<double> *scratch, std::complex<double> *small,
    const std::complex<double> *complement,
    const std::complex<double> *weighted_wing,
    const std::complex<double> *head,
    const ArrayDesc &desc, const ArrayDesc &desc_y,
    const ArrayDesc &desc_wing, const ArrayDesc &desc_small,
    const ArrayDesc &desc_cart,
    const std::vector<double> &qx, const std::vector<double> &qy,
    const std::vector<double> &qz, const std::vector<double> &rho)
{
    using Z = std::complex<double>;
    using global::profiler;
    const int n = desc.m(), m = desc_y.n();

    // Y=[u|X_filtered], G=E*Y and S=Y^H*G+I. All numerical storage
    // and descriptors belong to the caller, in its selected memory space.
    profiler.start("epsilon_headwing_abf_build_M");
    LaConnector::pgemm('N', 'N', n, m, n, C_ONE, epsilon, 1, 1, desc,
        complement, 1, 1, desc_y, C_ZERO, scratch, 1, 1, desc_y);
    LaConnector::pgemm('C', 'N', m, m, n, C_ONE, complement, 1, 1, desc_y,
        scratch, 1, 1, desc_y, C_ZERO, small, 1, 1, desc_small);
    LaConnector::pdam(1., small, desc_small);
    LaConnector::pgemm('N', 'C', n, n, m, -C_ONE, scratch, 1, 1, desc_y,
        complement, 1, 1, desc_y, C_ONE, epsilon, 1, 1, desc);
    LaConnector::pgemm('N', 'C', n, n, m, -C_ONE, complement, 1, 1, desc_y,
        scratch, 1, 1, desc_y, C_ONE, epsilon, 1, 1, desc);
    LaConnector::pgemm('N', 'N', n, m, m, C_ONE, complement, 1, 1, desc_y,
        small, 1, 1, desc_small, C_ZERO, factor, 1, 1, desc_y);
    LaConnector::pgemm('N', 'C', n, n, m, C_ONE, factor, 1, 1, desc_y,
        complement, 1, 1, desc_y, C_ONE, epsilon, 1, 1, desc);
    profiler.stop("epsilon_headwing_abf_build_M");

    // Solve M*X=I, then D=X-Y*Y^H. The factor buffer becomes D.
    profiler.start("epsilon_headwing_abf_inverse");
    LaConnector::zero_local(factor, std::size_t(desc.lld()) * desc.n_loc(), desc);
    LaConnector::pdam(1., factor, desc);
    // G is dead after building M. Reuse its caller-owned storage for retry.
    solve_dielectric_system(epsilon, factor, desc, desc, true, scratch);
    LaConnector::pgemm('N', 'C', n, n, m, -C_ONE, complement, 1, 1, desc_y,
        complement, 1, 1, desc_y, C_ONE, factor, 1, 1, desc);
    profiler.stop("epsilon_headwing_abf_inverse");

    // The caller supplies Z=sqrt(V)*wing_mu. Form A=D*Z.
    profiler.start("epsilon_headwing_abf_wing");
    LaConnector::pgemm('N', 'N', n, 3, n, C_ONE, factor, 1, 1, desc,
        weighted_wing, 1, 1, desc_wing, C_ZERO, scratch, 1, 1, desc_wing);
    profiler.stop("epsilon_headwing_abf_wing");

    profiler.start("epsilon_headwing_abf_angular");
    LaConnector::pgemm('C', 'N', 3, 3, n, C_ONE, weighted_wing, 1, 1, desc_wing,
        scratch, 1, 1, desc_wing, C_ZERO, small, 1, 1, desc_cart);
    // Only the distributed 3x3 contraction is needed by host quadrature.
    std::array<Z, 9> local{}, zha{};
    const auto cart_count = std::size_t(desc_cart.lld()) * desc_cart.n_loc();
    LaConnector::copy_local(local.data(), small, cart_count, desc_cart);
    LaConnector::synchronize(desc_cart);
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i)
        {
            const int r = desc_cart.indx_g2l_r(i), c = desc_cart.indx_g2l_c(j);
            if (r >= 0 && c >= 0) zha[i + 3 * j] = local[r + desc_cart.lld() * c];
        }
    MPI_Allreduce(MPI_IN_PLACE, zha.data(), 9, MPI_DOUBLE_COMPLEX, MPI_SUM, desc.comm());
    std::array<Z, 9> l{}, k{};
    for (int i = 0; i != 9; ++i) l[i] = head[i] - zha[i];
    Z a0{};
    for (std::size_t p = 0; p != qx.size(); ++p)
    {
        const double x = qx[p], y = qy[p], z = qz[p];
        const auto qlq = x * (x * l[0] + y * l[3] + z * l[6]) +
                         y * (x * l[1] + y * l[4] + z * l[7]) +
                         z * (x * l[2] + y * l[5] + z * l[8]);
        const auto weight = rho[p] / qlq;
        a0 += weight;
        const std::array<double, 3> q{{x, y, z}};
        for (int j = 0; j != 3; ++j)
            for (int i = 0; i != 3; ++i) k[i + 3 * j] += weight * q[i] * q[j];
    }
    local.fill(Z{});
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i)
        {
            const int r = desc_cart.indx_g2l_r(i), c = desc_cart.indx_g2l_c(j);
            if (r >= 0 && c >= 0) local[r + desc_cart.lld() * c] = k[i + 3 * j];
        }
    LaConnector::copy_local(small, local.data(), cart_count, desc_cart);
    profiler.stop("epsilon_headwing_abf_angular");

    profiler.start("epsilon_headwing_abf_assemble");
    LaConnector::copy_local(epsilon, factor, std::size_t(desc.lld()) * desc.n_loc(), desc);
    LaConnector::pgemm('N', 'C', n, n, 1, a0, complement, 1, 1, desc_y,
        complement, 1, 1, desc_y, C_ONE, epsilon, 1, 1, desc);
    LaConnector::pgemm('N', 'N', n, 3, 3, C_ONE, scratch, 1, 1, desc_wing,
        small, 1, 1, desc_cart, C_ZERO, factor, 1, 1, desc_wing);
    LaConnector::pgemm('N', 'C', n, n, 3, C_ONE, factor, 1, 1, desc_wing,
        scratch, 1, 1, desc_wing, C_ONE, epsilon, 1, 1, desc);
    // The host quadrature array can go out of scope after its upload retires.
    LaConnector::synchronize(desc);
    profiler.stop("epsilon_headwing_abf_assemble");
}

void diele_func::rewrite_eps_abf_space(
    std::complex<double> *epsilon, std::complex<double> *factor,
    std::complex<double> *scratch, std::complex<double> *small,
    const std::complex<double> *complement,
    const std::complex<double> *weighted_wing, const int ifreq,
    const ArrayDesc &desc, const ArrayDesc &desc_y,
    const ArrayDesc &desc_wing, const ArrayDesc &desc_small,
    const ArrayDesc &desc_cart)
{
    this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, use_2d_dielectric);
    const int nleb = static_cast<int>(qw_leb.size());
    std::vector<double> rho(nleb);
    for (int ileb = 0; ileb < nleb; ++ileb)
    {
        rho[ileb] = use_2d_dielectric
                        ? qw_leb[ileb] * std::pow(q_gamma[ileb], 2) / (2.0 * vol_gamma)
                        : qw_leb[ileb] * std::pow(q_gamma[ileb], 3) / (3.0 * vol_gamma);
    }
    if (normalize_gamma_cell_weights)
    {
        const double weight = std::accumulate(rho.begin(), rho.end(), 0.0);
        if (!std::isfinite(weight) || weight <= 0.0)
            throw LIBRPA_RUNTIME_ERROR("invalid optical Gamma-cell quadrature weight");
        for (auto &value : rho) value /= weight;
    }
    std::array<std::complex<double>, 9> host_head{};
    for (int j = 0; j != 3; ++j)
        for (int i = 0; i != 3; ++i) host_head[i + 3 * j] = head.at(ifreq)(i, j);
    librpa_int::rewrite_eps_abf_space(epsilon, factor, scratch, small, complement,
        weighted_wing, host_head.data(), desc, desc_y, desc_wing, desc_small,
        desc_cart, qx_leb, qy_leb, qz_leb, rho);
}

void diele_func::rewrite_strict_2d_wc(matrix_m<std::complex<double>> &chi0_block, const int ifreq,
                                      ArrayDesc &desc_nabf_nabf_opt,
                                      const matrix_m<std::complex<double>> &regular_coulomb_basis, const BlacsCtxtHandler *execution_grid)
{
    const auto &blacs_h = execution_grid ? *execution_grid : this->blacs_h;
    const auto &comm_h = blacs_h.comm_h();

    auto desc_body = get_body_inv(chi0_block, desc_nabf_nabf_opt, &blacs_h);
    cal_strict_2d_wc(ifreq, desc_nabf_nabf_opt, desc_body, regular_coulomb_basis, &blacs_h);
    assign_chi0(chi0_block, desc_nabf_nabf_opt, &blacs_h);
    this->last_strict_2d_lind_ = this->Lind.copy();
    this->chi0.clear();
    this->Lind.clear();
    this->body_inv.clear();
}

namespace
{

// Solve A * X = B for small n x n complex matrices (row-major) via partial-pivoting Gaussian elimination.
void solve_small_complex_linear(const int n, std::vector<std::complex<double>> A,
                                std::vector<std::complex<double>> &B)
{
    for (int col = 0; col < n; ++col)
    {
        int piv = col;
        double maxv = std::abs(A[static_cast<std::size_t>(col) * n + col]);
        for (int r = col + 1; r < n; ++r)
        {
            const double v = std::abs(A[static_cast<std::size_t>(r) * n + col]);
            if (v > maxv)
            {
                maxv = v;
                piv = r;
            }
        }
        if (!(maxv > 1.0e-30))
            throw std::logic_error("strict 2D multilayer Wc correction: singular layer matrix");
        if (piv != col)
        {
            for (int j = col; j < n; ++j)
                std::swap(A[static_cast<std::size_t>(col) * n + j],
                          A[static_cast<std::size_t>(piv) * n + j]);
            for (int j = 0; j < n; ++j)
                std::swap(B[static_cast<std::size_t>(col) * n + j],
                          B[static_cast<std::size_t>(piv) * n + j]);
        }
        const auto inv_diag = std::complex<double>(1.0, 0.0) /
                              A[static_cast<std::size_t>(col) * n + col];
        for (int j = col; j < n; ++j) A[static_cast<std::size_t>(col) * n + j] *= inv_diag;
        for (int j = 0; j < n; ++j) B[static_cast<std::size_t>(col) * n + j] *= inv_diag;
        for (int r = 0; r < n; ++r)
        {
            if (r == col) continue;
            const auto fac = A[static_cast<std::size_t>(r) * n + col];
            if (fac == std::complex<double>(0.0, 0.0)) continue;
            for (int j = col; j < n; ++j)
                A[static_cast<std::size_t>(r) * n + j] -=
                    fac * A[static_cast<std::size_t>(col) * n + j];
            for (int j = 0; j < n; ++j)
                B[static_cast<std::size_t>(r) * n + j] -=
                    fac * B[static_cast<std::size_t>(col) * n + j];
        }
    }
}

}  // namespace

void diele_func::apply_strict_2d_multilayer_wc_correction(
    matrix_m<std::complex<double>> &wc_abf_block, const int ifreq,
    const matrix_m<std::complex<double>> &coul_eigen_block,
    const ArrayDesc &desc_nabf_nabf_opt)
{
    if (!use_2d_dielectric || !strict_2d_coulomb_head_configured()) return;
    const int natoms = static_cast<int>(atomic_basis_abf_.n_atoms);
    if (natoms <= 1 || coord_frac.size() < static_cast<std::size_t>(natoms)) return;
    if (last_strict_2d_lind_.nr() != 3 || last_strict_2d_lind_.nc() != 3) return;

    // 1. Project atomic coordinates onto surface normal and unwrap periodically across vacuum gap.
    const auto &a = pbc_.latvec;
    const double nx_raw = a.e12 * a.e23 - a.e13 * a.e22;
    const double ny_raw = a.e13 * a.e21 - a.e11 * a.e23;
    const double nz_raw = a.e11 * a.e22 - a.e12 * a.e21;
    const double area = std::sqrt(nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw);
    if (!(area > 0.0) || !std::isfinite(area)) return;
    const double nhx = nx_raw / area, nhy = ny_raw / area, nhz = nz_raw / area;
    const double lz = std::abs(a.e31 * nhx + a.e32 * nhy + a.e33 * nhz);
    if (!(lz > 0.0) || !std::isfinite(lz)) return;

    std::vector<double> z_mod(static_cast<std::size_t>(natoms), 0.0);
    for (int iat = 0; iat < natoms; ++iat)
    {
        const auto it = coord_frac.find(static_cast<atom_t>(iat));
        if (it == coord_frac.end()) return;
        const auto &f = it->second;
        const double rx = f[0] * a.e11 + f[1] * a.e21 + f[2] * a.e31;
        const double ry = f[0] * a.e12 + f[1] * a.e22 + f[2] * a.e32;
        const double rz = f[0] * a.e13 + f[1] * a.e23 + f[2] * a.e33;
        const double zp = rx * nhx + ry * nhy + rz * nhz;
        double zm = zp - lz * std::floor(zp / lz);
        if (zm >= lz) zm -= lz;
        z_mod[static_cast<std::size_t>(iat)] = zm;
    }

    std::vector<int> z_order(static_cast<std::size_t>(natoms));
    std::iota(z_order.begin(), z_order.end(), 0);
    std::sort(z_order.begin(), z_order.end(), [&](int lhs, int rhs) {
        return z_mod[static_cast<std::size_t>(lhs)] < z_mod[static_cast<std::size_t>(rhs)];
    });

    // Cut at the largest cyclic gap (the vacuum region) so the slab is contiguous.
    int max_gap_idx = natoms - 1;
    double max_gap = (lz - z_mod[static_cast<std::size_t>(z_order[natoms - 1])]) +
                     z_mod[static_cast<std::size_t>(z_order[0])];
    for (int k = 0; k < natoms - 1; ++k)
    {
        const double gap = z_mod[static_cast<std::size_t>(z_order[k + 1])] -
                           z_mod[static_cast<std::size_t>(z_order[k])];
        if (gap > max_gap)
        {
            max_gap = gap;
            max_gap_idx = k;
        }
    }
    std::vector<int> slab_order(static_cast<std::size_t>(natoms));
    std::vector<double> atom_z(static_cast<std::size_t>(natoms), 0.0);
    const int start_k = (max_gap_idx + 1) % natoms;
    const double z_base = z_mod[static_cast<std::size_t>(z_order[start_k])];
    for (int m = 0; m < natoms; ++m)
    {
        const int idx = z_order[static_cast<std::size_t>((start_k + m) % natoms)];
        slab_order[static_cast<std::size_t>(m)] = idx;
        double dz = z_mod[static_cast<std::size_t>(idx)] - z_base;
        if (dz < 0.0) dz += lz;
        atom_z[static_cast<std::size_t>(idx)] = dz;
    }

    // Automatic vdW layer clustering (4.2 Bohr threshold, identical to LibBSE).
    constexpr double layer_gap_bohr = 4.2;
    std::vector<int> atom_layer(static_cast<std::size_t>(natoms), 0);
    int n_layers = 1;
    for (int m = 1; m < natoms; ++m)
    {
        const double dz = atom_z[static_cast<std::size_t>(slab_order[m])] -
                          atom_z[static_cast<std::size_t>(slab_order[m - 1])];
        if (dz > layer_gap_bohr) ++n_layers;
        atom_layer[static_cast<std::size_t>(slab_order[m])] = n_layers - 1;
    }

    // Exact zero-op early return for monolayers: preserves bit-for-bit monolayer results.
    if (n_layers <= 1) return;

    // 2. Gather global column 0 of coul_eigen_block (global monopole eigenvector u_0).
    std::vector<std::complex<double>> u0(static_cast<std::size_t>(n_abf), {0.0, 0.0});
    const int jlo0 = desc_nabf_nabf_opt.indx_g2l_c(0);
    if (jlo0 >= 0)
    {
        for (int ilo = 0; ilo < desc_nabf_nabf_opt.m_loc(); ++ilo)
        {
            const int ig = desc_nabf_nabf_opt.indx_l2g_r(ilo);
            if (ig >= 0 && ig < n_abf)
                u0[static_cast<std::size_t>(ig)] = coul_eigen_block(ilo, jlo0);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, u0.data(), n_abf, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

    // 3. Partition u_0 into disjoint orthonormal layer monopoles u_hat_l with weights N_l and z_l.
    std::vector<int> abf_layer(static_cast<std::size_t>(n_abf), 0);
    std::vector<double> layer_norm2(static_cast<std::size_t>(n_layers), 0.0);
    std::vector<double> layer_z_num(static_cast<std::size_t>(n_layers), 0.0);
    const auto &part_range = atomic_basis_abf_.get_part_range();
    for (int iat = 0; iat < natoms; ++iat)
    {
        const int li = atom_layer[static_cast<std::size_t>(iat)];
        const int off = static_cast<int>(part_range[static_cast<std::size_t>(iat)]);
        const int nb = static_cast<int>(atomic_basis_abf_.get_atom_nb(iat));
        double w_atom = 0.0;
        for (int k = 0; k < nb; ++k)
        {
            const int ig = off + k;
            abf_layer[static_cast<std::size_t>(ig)] = li;
            w_atom += std::norm(u0[static_cast<std::size_t>(ig)]);
        }
        layer_norm2[static_cast<std::size_t>(li)] += w_atom;
        layer_z_num[static_cast<std::size_t>(li)] += w_atom * atom_z[static_cast<std::size_t>(iat)];
    }

    std::vector<double> layer_norm(static_cast<std::size_t>(n_layers), 0.0);
    std::vector<double> layer_z(static_cast<std::size_t>(n_layers), 0.0);
    double sum_norm2 = 0.0;
    for (int l = 0; l < n_layers; ++l)
    {
        if (!(layer_norm2[static_cast<std::size_t>(l)] > 1.0e-20)) return;
        layer_norm[static_cast<std::size_t>(l)] = std::sqrt(layer_norm2[static_cast<std::size_t>(l)]);
        layer_z[static_cast<std::size_t>(l)] =
            layer_z_num[static_cast<std::size_t>(l)] / layer_norm2[static_cast<std::size_t>(l)];
        sum_norm2 += layer_norm2[static_cast<std::size_t>(l)];
    }
    const double inv_total_norm = 1.0 / std::sqrt(sum_norm2);
    for (int l = 0; l < n_layers; ++l) layer_norm[static_cast<std::size_t>(l)] *= inv_total_norm;

    std::vector<std::complex<double>> u_hat(static_cast<std::size_t>(n_abf), {0.0, 0.0});
    for (int ig = 0; ig < n_abf; ++ig)
    {
        const int li = abf_layer[static_cast<std::size_t>(ig)];
        u_hat[static_cast<std::size_t>(ig)] =
            u0[static_cast<std::size_t>(ig)] / std::sqrt(layer_norm2[static_cast<std::size_t>(li)]);
    }

    // 4. Compute rank-N_L differential Gamma-cell average:
    //    Delta Wc_ML = (1/|Omega_Gamma|) \int_{\Omega_\Gamma} d^2q [ Wc_layer(q) - Wc_zero_thick(q) ]
    //    using 5000 uniform angles x 16-pt Gauss-Legendre on [0, qmax(theta)].
    static constexpr std::array<double, 16> gl_x = {
        0.005299532504175034, 0.027712488463383712, 0.06718439880608414, 0.12229779582249848,
        0.19106187779867812,  0.27099161117138630,  0.35919822461037054, 0.45249374508118130,
        0.54750625491881870,  0.64080177538962946,  0.72900838882861370, 0.80893812220132188,
        0.87770220417750152,  0.93281560119391586,  0.97228751153661629, 0.99470046749582497
    };
    static constexpr std::array<double, 16> gl_w = {
        0.013576229705877047, 0.031126761969323946, 0.047579255841246392, 0.062314485627766936,
        0.07479799440828837,  0.08457825969750127,  0.09130170752246179,  0.09472530522753425,
        0.09472530522753425,  0.09130170752246179,  0.08457825969750127,  0.07479799440828837,
        0.062314485627766936, 0.047579255841246392, 0.031126761969323946, 0.013576229705877047
    };

    const double s_scale = get_strict_2d_pw_to_auxiliary_scale();
    const double c0 = TWO_PI * s_scale * s_scale;
    const double gamma_area =
        strict_2d_physical_gamma_cell_area(rpa_headwing_gamma_cell_volume(pbc_, true));
    const int nleb = as_int(qw_leb.size());
    const int nl = n_layers;
    const int nl2 = nl * nl;

    std::vector<std::complex<double>> delta_wc(static_cast<std::size_t>(nl2), {0.0, 0.0});

#pragma omp parallel
    {
        std::vector<std::complex<double>> local_acc(static_cast<std::size_t>(nl2), {0.0, 0.0});
        std::vector<double> vt(static_cast<std::size_t>(nl2), 0.0);
        std::vector<std::complex<double>> lhs(static_cast<std::size_t>(nl2), {0.0, 0.0});
        std::vector<std::complex<double>> rhs(static_cast<std::size_t>(nl2), {0.0, 0.0});

#pragma omp for schedule(static)
        for (int ileb = 0; ileb < nleb; ++ileb)
        {
            const double qmax = strict_2d_physical_q(q_gamma[static_cast<std::size_t>(ileb)]);
            const auto a_schur = strict_2d_schur_coefficient(
                last_strict_2d_lind_, qx_leb[static_cast<std::size_t>(ileb)],
                qy_leb[static_cast<std::size_t>(ileb)]);
            const double ang_pref = (qw_leb[static_cast<std::size_t>(ileb)] / gamma_area) *
                                    qmax * qmax;
            for (int igl = 0; igl < 16; ++igl)
            {
                const double xg = gl_x[static_cast<std::size_t>(igl)];
                const double q = qmax * xg;
                const double wt = ang_pref * xg * gl_w[static_cast<std::size_t>(igl)];
                const auto gamma = (q * a_schur) / c0;
                for (int i = 0; i < nl; ++i)
                {
                    for (int j = 0; j < nl; ++j)
                    {
                        const double dz = std::abs(layer_z[static_cast<std::size_t>(i)] -
                                                   layer_z[static_cast<std::size_t>(j)]);
                        const double v_ij = c0 * layer_norm[static_cast<std::size_t>(i)] *
                                            layer_norm[static_cast<std::size_t>(j)] *
                                            std::exp(-q * dz);
                        const auto idx = static_cast<std::size_t>(i * nl + j);
                        vt[idx] = v_ij;
                        rhs[idx] = std::complex<double>(v_ij, 0.0);
                        lhs[idx] = (i == j ? std::complex<double>(1.0, 0.0)
                                           : std::complex<double>(0.0, 0.0)) +
                                   gamma * v_ij;
                    }
                }
                solve_small_complex_linear(nl, lhs, rhs);

                const auto wc_zt_scalar = (-c0 * a_schur) / (std::complex<double>(1.0, 0.0) + a_schur * q);
                const auto neg_a_over_c0 = -a_schur / c0;
                for (int i = 0; i < nl; ++i)
                {
                    for (int j = 0; j < nl; ++j)
                    {
                        std::complex<double> v_dot_x{0.0, 0.0};
                        for (int k = 0; k < nl; ++k)
                            v_dot_x += vt[static_cast<std::size_t>(i * nl + k)] *
                                       rhs[static_cast<std::size_t>(k * nl + j)];
                        const auto wc_layer_ij = neg_a_over_c0 * v_dot_x;
                        const auto wc_zt_ij = wc_zt_scalar *
                                              layer_norm[static_cast<std::size_t>(i)] *
                                              layer_norm[static_cast<std::size_t>(j)];
                        local_acc[static_cast<std::size_t>(i * nl + j)] +=
                            wt * (wc_layer_ij - wc_zt_ij);
                    }
                }
            }
        }

#pragma omp critical
        {
            for (int k = 0; k < nl2; ++k)
                delta_wc[static_cast<std::size_t>(k)] += local_acc[static_cast<std::size_t>(k)];
        }
    }

    // Symmetrize delta_wc explicitly against tiny floating-point roundoff.
    for (int i = 0; i < nl; ++i)
    {
        for (int j = i + 1; j < nl; ++j)
        {
            const auto avg = 0.5 * (delta_wc[static_cast<std::size_t>(i * nl + j)] +
                                    delta_wc[static_cast<std::size_t>(j * nl + i)]);
            delta_wc[static_cast<std::size_t>(i * nl + j)] = avg;
            delta_wc[static_cast<std::size_t>(j * nl + i)] = avg;
        }
    }

    // 5. Project Delta Wc_ML onto the symmetric head mode |u_0><u_0| only.
    //    All (N_L - 1) antisymmetric interlayer modes already live in the regular
    //    Coulomb body (screened by cal_strict_2d_wc via body_inv - I), so adding
    //    the full rank-N_L matrix here would double-count antisymmetric screening.
    std::complex<double> delta_wc_head{0.0, 0.0};
    for (int i = 0; i < nl; ++i)
        for (int j = 0; j < nl; ++j)
            delta_wc_head += layer_norm[static_cast<std::size_t>(i)] *
                             layer_norm[static_cast<std::size_t>(j)] *
                             delta_wc[static_cast<std::size_t>(i * nl + j)];

#pragma omp parallel for schedule(static)
    for (int jlo = 0; jlo < desc_nabf_nabf_opt.n_loc(); ++jlo)
    {
        const int jg = desc_nabf_nabf_opt.indx_l2g_c(jlo);
        const auto u0j_conj = std::conj(u0[static_cast<std::size_t>(jg)] * inv_total_norm);
        for (int ilo = 0; ilo < desc_nabf_nabf_opt.m_loc(); ++ilo)
        {
            const int ig = desc_nabf_nabf_opt.indx_l2g_r(ilo);
            wc_abf_block(ilo, jlo) +=
                delta_wc_head * (u0[static_cast<std::size_t>(ig)] * inv_total_norm) * u0j_conj;
        }
    }

    if (ifreq == 0 && comm_h.is_root())
    {
        std::cout << "Applied strict 2D multilayer head-projected (" << n_layers
                  << "-layer) finite-thickness Gamma-cell Wc correction (c0=" << c0 << "):"
                  << std::endl;
        for (int l = 0; l < n_layers; ++l)
            std::cout << "  layer " << l << ": z=" << layer_z[static_cast<std::size_t>(l)]
                      << " Bohr, N_l=" << layer_norm[static_cast<std::size_t>(l)] << std::endl;
        std::cout << "  Delta Wc_ML_head(iomega=0)=" << delta_wc_head.real()
                  << " Ha (full [0,0]=" << delta_wc[0].real()
                  << ", [0," << (n_layers - 1) << "]="
                  << delta_wc[static_cast<std::size_t>(n_layers - 1)].real()
                  << " Ha)" << std::endl;
    }
}

std::complex<double> compute_rpa_body_schur(
    Matz& identity_minus_body, const ArrayDesc& body_desc,
    const Matz& wing, const ArrayDesc& wing_desc, const Matz& head, Matz& schur)
{
    struct StageTimer
    {
        StageTimer() { global::profiler.start("rpa_body_schur", LIBRPA_VERBOSE_DEBUG); }
        ~StageTimer() { global::profiler.stop("rpa_body_schur"); }
    } stage_timer;
    if (wing_desc.ictxt() != body_desc.ictxt() ||
        wing_desc.m() != body_desc.m() || wing_desc.n() != 3 || head.nr() != 3 || head.nc() != 3)
        throw std::invalid_argument("RPA Schur requires matching body/three-column wing descriptors and 3x3 head");
    if (body_desc.m() == 0)
    {
        schur = head.copy();
        schur *= -1.;
        for (int i = 0; i < 3; ++i) schur(i, i) += 1.;
        return {0., 0.};
    }
    auto solved_wing = wing.copy();
    std::vector<int> pivots(std::max(1, body_desc.m_loc() + body_desc.mb()));
    int info = 0;
    const auto logdet = compute_pi_det_blacs_2d(
        identity_minus_body, body_desc, pivots.data(), info, &solved_wing, &wing_desc);
    ArrayDesc correction_desc(body_desc.ictxt());
    correction_desc.init(3, 3, wing_desc.nb(), wing_desc.nb(), 0, 0);
    auto correction = init_local_mat<std::complex<double>>(correction_desc, MAJOR::COL);
    // Only W^H A^-1 W is needed. A may be complex and nonsymmetric.
    ScalapackConnector::pgemm_f('C', 'N', 3, 3, body_desc.m(), 1., wing.ptr(), 1, 1,
                                wing_desc.desc, solved_wing.ptr(), 1, 1, wing_desc.desc,
                                0., correction.ptr(), 1, 1, correction_desc.desc);
    schur.resize(3, 3, MAJOR::COL);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            const int row = correction_desc.indx_g2l_r(i), col = correction_desc.indx_g2l_c(j);
            std::complex<double> value = row >= 0 && col >= 0 ? correction(row, col) : 0.;
            MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, body_desc.comm());
            schur(i, j) = (i == j ? 1. : 0.) - head(i, j) - value;
        }
    return logdet;
}

bool diele_func::is_metallic_static_frequency(const int ifreq) const
{
    return meanfield_df.get_fermi_dirac_reference().enabled && ifreq >= 0 &&
           static_cast<std::size_t>(ifreq) < omega.size() && omega.at(as_size(ifreq)) == 0.0;
}

bool diele_func::is_metallic_static_2d_frequency(const int ifreq) const
{
    return use_2d_dielectric && is_metallic_static_frequency(ifreq);
}

void diele_func::rewrite_metallic_static_wc(
    matrix_m<std::complex<double>> &epsilon_block, const int ifreq,
    ArrayDesc &desc_nabf_nabf_opt,
    const matrix_m<std::complex<double>> &projected_coulomb_sqrt)
{
    if (!is_metallic_static_frequency(ifreq))
        throw std::logic_error(
            "metallic complete-Wc replacement requires a finite-temperature zero frequency");
    if (use_2d_dielectric)
        rewrite_metallic_static_2d_wc(epsilon_block, ifreq, desc_nabf_nabf_opt,
                                      projected_coulomb_sqrt);
    else
        rewrite_metallic_static_3d_wc(epsilon_block, ifreq, desc_nabf_nabf_opt,
                                      projected_coulomb_sqrt);
}

void diele_func::rewrite_metallic_static_2d_wc(
    matrix_m<std::complex<double>> &epsilon_block, const int ifreq,
    ArrayDesc &desc_nabf_nabf_opt, const matrix_m<std::complex<double>> &regular_coulomb_basis)
{
    if (!is_metallic_static_2d_frequency(ifreq))
        throw std::logic_error(
            "metallic static complete-Wc replacement requires a 2D finite-temperature zero "
            "frequency");
    if (n_nonsingular < 2 || static_cast<std::size_t>(desc_nabf_nabf_opt.m()) < n_nonsingular ||
        static_cast<std::size_t>(desc_nabf_nabf_opt.n()) < n_nonsingular)
        throw std::logic_error("metallic static 2D complete-Wc Coulomb subspace is inconsistent");
    if (regular_coulomb_basis.nr() != desc_nabf_nabf_opt.m_loc() ||
        regular_coulomb_basis.nc() != desc_nabf_nabf_opt.n_loc())
        throw std::logic_error("metallic static 2D regular Coulomb basis has an invalid local shape");

    const int nbody = as_int(n_nonsingular) - 1;
    if (static_intraband_screening_wavevector_squared_ <= 0.0 ||
        static_intraband_chi0v_wing_.size() != as_size(nbody))
        throw std::logic_error("metallic static 2D intraband coefficients are unavailable");
    // cal_head() stores the intraband head coefficient in plane-wave units,
    // whereas the static wing and regular body below have already been
    // projected to the Coulomb eigenbasis (lambda units).  The strict-2D
    // Coulomb normalization maps the head coefficient with s^2, just as it
    // maps Wc_{00}; use the lambda-unit coefficient in every Schur quantity.
    const double pw_to_auxiliary_scale = get_strict_2d_pw_to_auxiliary_scale();
    // All Schur ingredients (kappa1, static_intraband_chi0v_wing_, body, Lind) are in
    // physical plane-wave units; pw_to_auxiliary_scale applies only to final auxiliary Wc.
    const double static_intraband_screening_wavevector_squared_lambda =
        static_intraband_screening_wavevector_squared_;

    auto desc_body = get_body_inv(epsilon_block, desc_nabf_nabf_opt);
    construct_L(ifreq, desc_body);
    // The finite-q strict-2D diagnostic uses the same regular Gamma Schur
    // limit as the complete-Wc replacement.  Keep the static-frequency
    // regular block alongside the non-static blocks populated by
    // cal_strict_2d_wc(), so ifreq=0 has a valid reference as well.
    strict_2d_lind_by_freq.at(as_size(ifreq)) = Lind.copy();
    strict_2d_metallic_static_ifreq_ = ifreq;
    strict_2d_metallic_static_body_inv_ = body_inv.copy();
    strict_2d_metallic_static_bw_ = bw.copy();
    strict_2d_metallic_static_wb_ = wb.copy();
    strict_2d_metallic_static_regular_coulomb_basis_ = regular_coulomb_basis.copy();

    std::vector<std::complex<double>> body_inv_static_global(as_size(nbody), 0.0);
    std::vector<std::complex<double>> static_adjoint_body_inv_global(as_size(nbody), 0.0);
    for (int iloc = 0; iloc != desc_body.m_loc(); ++iloc)
    {
        const int i = desc_body.indx_l2g_r(iloc);
        for (int jloc = 0; jloc != desc_body.n_loc(); ++jloc)
        {
            const int j = desc_body.indx_l2g_c(jloc);
            if (i >= 0 && i < nbody)
                body_inv_static_global[as_size(i)] +=
                    body_inv(iloc, jloc) * static_intraband_chi0v_wing_.at(as_size(j));
            if (j >= 0 && j < nbody)
                static_adjoint_body_inv_global[as_size(j)] +=
                    std::conj(static_intraband_chi0v_wing_.at(as_size(i))) * body_inv(iloc, jloc);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, body_inv_static_global.data(), nbody, MPI_CXX_DOUBLE_COMPLEX,
                  MPI_SUM, comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, static_adjoint_body_inv_global.data(), nbody,
                  MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

    std::complex<double> schur_qminus1 =
        static_intraband_screening_wavevector_squared_lambda;
    for (int i = 0; i != nbody; ++i)
        schur_qminus1 -= std::conj(static_intraband_chi0v_wing_.at(as_size(i))) *
                         body_inv_static_global.at(as_size(i));
    const double schur_scale = std::max(1.0, std::abs(schur_qminus1));
    if (schur_qminus1.real() <= 0.0 ||
        std::abs(schur_qminus1.imag()) > 1.0e-8 * schur_scale)
    {
        if (comm_h.is_root())
        {
            double wing_norm_squared = 0.0;
            double projected_norm_squared = 0.0;
            for (const auto &value : static_intraband_chi0v_wing_)
                wing_norm_squared += std::norm(value);
            for (const auto &value : body_inv_static_global)
                projected_norm_squared += std::norm(value);
            global::lib_printf(
                "Metallic static 2D GW Schur diagnostic: ifreq=%d nbody=%d "
                "kappa1_lambda=%.16e kappa1_pw=%.16e local_field=(%.16e,%.16e) "
                "schur_qminus1=(%.16e,%.16e) wing_norm=%.16e "
                "body_inv_wing_norm=%.16e\n",
                ifreq, nbody, static_intraband_screening_wavevector_squared_lambda,
                static_intraband_screening_wavevector_squared_,
                (static_intraband_screening_wavevector_squared_lambda - schur_qminus1).real(),
                (static_intraband_screening_wavevector_squared_lambda - schur_qminus1).imag(),
                schur_qminus1.real(), schur_qminus1.imag(), std::sqrt(wing_norm_squared),
                std::sqrt(projected_norm_squared));
        }
        throw std::runtime_error("metallic static 2D Schur 1/q coefficient is not positive real");
    }

    std::array<std::complex<double>, 3> schur_q0{};
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        std::complex<double> left = 0.0;
        std::complex<double> right = 0.0;
        for (int i = 0; i != nbody; ++i)
        {
            left += std::conj(static_intraband_chi0v_wing_.at(as_size(i))) * bw(i, alpha);
            right += wb(alpha, i) * static_intraband_chi0v_wing_.at(as_size(i));
        }
        schur_q0[as_size(alpha)] = -(left + right);
    }

    matrix_m<std::complex<double>> regular_schur = Lind.copy();
    regular_schur(0, 0) -= 1.0;
    regular_schur(1, 1) -= 1.0;
    const double gamma_area = strict_2d_physical_gamma_cell_area(vol_gamma);
    std::vector<double> physical_qmax(q_gamma.size());
    std::transform(q_gamma.cbegin(), q_gamma.cend(), physical_qmax.begin(),
                   strict_2d_physical_q);
    const auto inverse_weights = compute_metallic_static_2d_inverse_weights(
        regular_schur, schur_qminus1, 1.0, schur_q0, qx_leb, qy_leb, qw_leb, physical_qmax,
        gamma_area);
    const double sqrt_two_pi = std::sqrt(TWO_PI);

    auto regular_body_sqrt = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    ScalapackConnector::pgemr2d_f(nbody, nbody, regular_coulomb_basis.ptr(), 2, 2,
                                  desc_nabf_nabf_opt.desc, regular_body_sqrt.ptr(), 1, 1,
                                  desc_body.desc, blacs_h.ictxt);
    auto body_average = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    for (int ilo = 0; ilo != desc_body.m_loc(); ++ilo)
    {
        const int i = desc_body.indx_l2g_r(ilo);
        for (int jlo = 0; jlo != desc_body.n_loc(); ++jlo)
        {
            const int j = desc_body.indx_l2g_c(jlo);
            std::complex<double> value = inverse_weights.volume *
                                         (body_inv(ilo, jlo) - (i == j ? 1.0 : 0.0));
            value += body_inv_static_global.at(as_size(i)) *
                     static_adjoint_body_inv_global.at(as_size(j)) * inverse_weights.inverse_q1;
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                value += (body_inv_static_global.at(as_size(i)) * wb(alpha, j) +
                          bw(i, alpha) * static_adjoint_body_inv_global.at(as_size(j))) *
                         inverse_weights.inverse_q2[as_size(alpha)];
                for (int beta = 0; beta != 3; ++beta)
                    value += bw(i, alpha) * wb(beta, j) * inverse_weights.inverse_q3(alpha, beta);
            }
            body_average(ilo, jlo) = value;
        }
    }

    auto body_tmp = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    auto wc_body = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', nbody, nbody, nbody, C_ONE, regular_body_sqrt.ptr(),
                                1, 1, desc_body.desc, body_average.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, body_tmp.ptr(), 1, 1, desc_body.desc);
    ScalapackConnector::pgemm_f('N', 'N', nbody, nbody, nbody, C_ONE, body_tmp.ptr(), 1, 1,
                                desc_body.desc, regular_body_sqrt.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, wc_body.ptr(), 1, 1, desc_body.desc);

    this->chi0 = init_local_mat<complex<double>>(desc_nabf_nabf_opt, MAJOR::COL);
    this->chi0.zero_out();
    ScalapackConnector::pgemr2d_f(nbody, nbody, wc_body.ptr(), 1, 1, desc_body.desc,
                                  this->chi0.ptr(), 2, 2, desc_nabf_nabf_opt.desc, blacs_h.ictxt);

    ArrayDesc desc_body_head(blacs_h);
    desc_body_head.init(nbody, 1, desc_body.mb(), 1, 0, 0);
    ArrayDesc desc_head_body(blacs_h);
    desc_head_body.init(1, nbody, 1, desc_body.nb(), 0, 0);
    auto body_head = init_local_mat<complex<double>>(desc_body_head, MAJOR::COL);
    auto head_body = init_local_mat<complex<double>>(desc_head_body, MAJOR::COL);
    for (int i = 0; i != nbody; ++i)
    {
        std::complex<double> body_value = body_inv_static_global.at(as_size(i)) *
                                          inverse_weights.inverse_q1;
        std::complex<double> head_value = static_adjoint_body_inv_global.at(as_size(i)) *
                                          inverse_weights.inverse_q1;
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            body_value += bw(i, alpha) * inverse_weights.inverse_q2[as_size(alpha)];
            head_value += wb(alpha, i) * inverse_weights.inverse_q2[as_size(alpha)];
        }
        body_value *= -sqrt_two_pi;
        head_value *= -sqrt_two_pi;
        const int ilo = desc_body_head.indx_g2l_r(i);
        const int jlo = desc_body_head.indx_g2l_c(0);
        if (ilo >= 0 && jlo >= 0) body_head(ilo, jlo) = body_value;
        const int irow = desc_head_body.indx_g2l_r(0);
        const int jcol = desc_head_body.indx_g2l_c(i);
        if (irow >= 0 && jcol >= 0) head_body(irow, jcol) = head_value;
    }
    auto wc_body_head = init_local_mat<complex<double>>(desc_body_head, MAJOR::COL);
    auto wc_head_body = init_local_mat<complex<double>>(desc_head_body, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', nbody, 1, nbody, C_ONE, regular_body_sqrt.ptr(), 1, 1,
                                desc_body.desc, body_head.ptr(), 1, 1, desc_body_head.desc, C_ZERO,
                                wc_body_head.ptr(), 1, 1, desc_body_head.desc);
    ScalapackConnector::pgemm_f('N', 'N', 1, nbody, nbody, C_ONE, head_body.ptr(), 1, 1,
                                desc_head_body.desc, regular_body_sqrt.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, wc_head_body.ptr(), 1, 1, desc_head_body.desc);
    for (std::size_t i = 0; i != wc_body_head.size(); ++i) wc_body_head.ptr()[i] *= pw_to_auxiliary_scale;
    for (std::size_t i = 0; i != wc_head_body.size(); ++i) wc_head_body.ptr()[i] *= pw_to_auxiliary_scale;
    ScalapackConnector::pgemr2d_f(nbody, 1, wc_body_head.ptr(), 1, 1, desc_body_head.desc,
                                  this->chi0.ptr(), 2, 1, desc_nabf_nabf_opt.desc, blacs_h.ictxt);
    ScalapackConnector::pgemr2d_f(1, nbody, wc_head_body.ptr(), 1, 1, desc_head_body.desc,
                                  this->chi0.ptr(), 1, 2, desc_nabf_nabf_opt.desc, blacs_h.ictxt);

    const int ilo_head = desc_nabf_nabf_opt.indx_g2l_r(0);
    const int jlo_head = desc_nabf_nabf_opt.indx_g2l_c(0);
    if (ilo_head >= 0 && jlo_head >= 0)
        this->chi0(ilo_head, jlo_head) = pw_to_auxiliary_scale * pw_to_auxiliary_scale * TWO_PI *
                                         (inverse_weights.inverse_q1 -
                                          inverse_weights.bare_qminus1);
    assign_chi0(epsilon_block, desc_nabf_nabf_opt);
    this->chi0.clear();
    this->Lind.clear();
    this->body_inv.clear();
}

void diele_func::rewrite_metallic_static_2d_wc_at_q(
    matrix_m<std::complex<double>> &wc_coulomb_basis, const int ifreq,
    ArrayDesc &desc_nabf_nabf_opt, const double qhat_x, const double qhat_y,
    const double q_physical) const
{
    if (!is_metallic_static_2d_frequency(ifreq))
        throw std::logic_error(
            "metallic static finite-q Wc reference requires a 2D zero-frequency mode");
    if (ifreq != strict_2d_metallic_static_ifreq_ ||
        strict_2d_metallic_static_body_inv_.size() == 0 ||
        strict_2d_metallic_static_bw_.size() == 0 ||
        strict_2d_metallic_static_wb_.size() == 0 ||
        strict_2d_metallic_static_regular_coulomb_basis_.size() == 0 ||
        static_cast<std::size_t>(ifreq) >= strict_2d_lind_by_freq.size() ||
        strict_2d_lind_by_freq[as_size(ifreq)].size() == 0)
        throw std::logic_error(
            "metallic static finite-q Wc reference was not populated by the Gamma route");
    if (n_nonsingular < 2 || static_cast<std::size_t>(desc_nabf_nabf_opt.m()) < n_nonsingular ||
        static_cast<std::size_t>(desc_nabf_nabf_opt.n()) < n_nonsingular)
        throw std::logic_error("metallic static finite-q Wc Coulomb subspace is inconsistent");
    if (!(q_physical > 0.0) || !std::isfinite(q_physical) ||
        std::abs(qhat_x * qhat_x + qhat_y * qhat_y - 1.0) > 1.0e-10)
        throw std::logic_error("metallic static finite-q Wc received an invalid q vector");

    const int nbody = as_int(n_nonsingular) - 1;
    ArrayDesc desc_body(blacs_h);
    desc_body.init_square_blk(nbody, nbody, 0, 0);
    const auto &body_inv = strict_2d_metallic_static_body_inv_;
    const auto &bw = strict_2d_metallic_static_bw_;
    const auto &wb = strict_2d_metallic_static_wb_;
    if (body_inv.nr() != desc_body.m_loc() || body_inv.nc() != desc_body.n_loc() ||
        bw.nr() != nbody || bw.nc() != 3 || wb.nr() != 3 || wb.nc() != nbody)
        throw std::logic_error("metallic static finite-q Wc cache has an invalid shape");

    std::vector<std::complex<double>> body_inv_static_global(as_size(nbody), 0.0);
    std::vector<std::complex<double>> static_adjoint_body_inv_global(as_size(nbody), 0.0);
    for (int iloc = 0; iloc != desc_body.m_loc(); ++iloc)
    {
        const int i = desc_body.indx_l2g_r(iloc);
        for (int jloc = 0; jloc != desc_body.n_loc(); ++jloc)
        {
            const int j = desc_body.indx_l2g_c(jloc);
            if (i >= 0 && i < nbody)
                body_inv_static_global.at(as_size(i)) +=
                    body_inv(iloc, jloc) * static_intraband_chi0v_wing_.at(as_size(j));
            if (j >= 0 && j < nbody)
                static_adjoint_body_inv_global.at(as_size(j)) +=
                    std::conj(static_intraband_chi0v_wing_.at(as_size(i))) * body_inv(iloc, jloc);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, body_inv_static_global.data(), nbody, MPI_CXX_DOUBLE_COMPLEX,
                  MPI_SUM, comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, static_adjoint_body_inv_global.data(), nbody,
                  MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

    const double pw_to_auxiliary_scale = get_strict_2d_pw_to_auxiliary_scale();
    const double kappa_lambda = static_intraband_screening_wavevector_squared_;
    std::complex<double> schur_qminus1 = kappa_lambda;
    for (int i = 0; i != nbody; ++i)
        schur_qminus1 -= std::conj(static_intraband_chi0v_wing_.at(as_size(i))) *
                         body_inv_static_global.at(as_size(i));

    std::array<std::complex<double>, 3> schur_q0{};
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        std::complex<double> left = 0.0;
        std::complex<double> right = 0.0;
        for (int i = 0; i != nbody; ++i)
        {
            left += std::conj(static_intraband_chi0v_wing_.at(as_size(i))) * bw(i, alpha);
            right += wb(alpha, i) * static_intraband_chi0v_wing_.at(as_size(i));
        }
        schur_q0[as_size(alpha)] = -(left + right);
    }

    auto regular_schur = strict_2d_lind_by_freq.at(as_size(ifreq)).copy();
    regular_schur(0, 0) -= 1.0;
    regular_schur(1, 1) -= 1.0;
    const auto regular_schur_direction =
        qhat_x * (qhat_x * regular_schur(0, 0) + qhat_y * regular_schur(0, 1)) +
        qhat_y * (qhat_x * regular_schur(1, 0) + qhat_y * regular_schur(1, 1));
    const auto schur_q0_direction = 1.0 + qhat_x * schur_q0[0] + qhat_y * schur_q0[1];
    const auto denominator = schur_qminus1 + schur_q0_direction * q_physical +
                             regular_schur_direction * q_physical * q_physical;
    if (std::abs(denominator) <= std::numeric_limits<double>::min())
        throw std::runtime_error("metallic static finite-q Wc Schur denominator is singular");

    auto regular_body_sqrt = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    const auto &regular_coulomb_basis = strict_2d_metallic_static_regular_coulomb_basis_;
    if (regular_coulomb_basis.nr() != desc_nabf_nabf_opt.m_loc() ||
        regular_coulomb_basis.nc() != desc_nabf_nabf_opt.n_loc())
        throw std::logic_error("metallic static finite-q Wc regular basis has an invalid shape");
    ScalapackConnector::pgemr2d_f(
        nbody, nbody, regular_coulomb_basis.ptr(), 2, 2, desc_nabf_nabf_opt.desc,
        regular_body_sqrt.ptr(), 1, 1, desc_body.desc, blacs_h.ictxt);

    const auto body_head_factor = std::sqrt(TWO_PI);
    auto body_response = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    for (int ilo = 0; ilo != desc_body.m_loc(); ++ilo)
    {
        const int i = desc_body.indx_l2g_r(ilo);
        const auto u_i = body_inv_static_global.at(as_size(i)) +
                         q_physical * (bw(i, 0) * qhat_x + bw(i, 1) * qhat_y);
        for (int jlo = 0; jlo != desc_body.n_loc(); ++jlo)
        {
            const int j = desc_body.indx_l2g_c(jlo);
            const auto v_j = static_adjoint_body_inv_global.at(as_size(j)) +
                             q_physical * (wb(0, j) * qhat_x + wb(1, j) * qhat_y);
            body_response(ilo, jlo) = body_inv(ilo, jlo) - (i == j ? 1.0 : 0.0) +
                                      u_i * v_j / denominator;
        }
    }

    wc_coulomb_basis.zero_out();
    auto body_tmp = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    auto wc_body = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', nbody, nbody, nbody, C_ONE, regular_body_sqrt.ptr(),
                                1, 1, desc_body.desc, body_response.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, body_tmp.ptr(), 1, 1, desc_body.desc);
    ScalapackConnector::pgemm_f('N', 'N', nbody, nbody, nbody, C_ONE, body_tmp.ptr(), 1, 1,
                                desc_body.desc, regular_body_sqrt.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, wc_body.ptr(), 1, 1, desc_body.desc);
    ScalapackConnector::pgemr2d_f(nbody, nbody, wc_body.ptr(), 1, 1, desc_body.desc,
                                  wc_coulomb_basis.ptr(), 2, 2, desc_nabf_nabf_opt.desc,
                                  blacs_h.ictxt);

    ArrayDesc desc_body_head(blacs_h);
    desc_body_head.init(nbody, 1, desc_body.mb(), 1, 0, 0);
    ArrayDesc desc_head_body(blacs_h);
    desc_head_body.init(1, nbody, 1, desc_body.nb(), 0, 0);
    auto body_head = init_local_mat<complex<double>>(desc_body_head, MAJOR::COL);
    auto head_body = init_local_mat<complex<double>>(desc_head_body, MAJOR::COL);
    for (int i = 0; i != nbody; ++i)
    {
        const auto u_i = body_inv_static_global.at(as_size(i)) +
                         q_physical * (bw(i, 0) * qhat_x + bw(i, 1) * qhat_y);
        const auto v_i = static_adjoint_body_inv_global.at(as_size(i)) +
                         q_physical * (wb(0, i) * qhat_x + wb(1, i) * qhat_y);
        const int ilo = desc_body_head.indx_g2l_r(i);
        const int jlo = desc_body_head.indx_g2l_c(0);
        if (ilo >= 0 && jlo >= 0)
            body_head(ilo, jlo) = -body_head_factor * u_i / denominator;
        const int irow = desc_head_body.indx_g2l_r(0);
        const int jcol = desc_head_body.indx_g2l_c(i);
        if (irow >= 0 && jcol >= 0)
            head_body(irow, jcol) = -body_head_factor * v_i / denominator;
    }
    auto wc_body_head = init_local_mat<complex<double>>(desc_body_head, MAJOR::COL);
    auto wc_head_body = init_local_mat<complex<double>>(desc_head_body, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', nbody, 1, nbody, C_ONE, regular_body_sqrt.ptr(), 1, 1,
                                desc_body.desc, body_head.ptr(), 1, 1, desc_body_head.desc,
                                C_ZERO, wc_body_head.ptr(), 1, 1, desc_body_head.desc);
    ScalapackConnector::pgemm_f('N', 'N', 1, nbody, nbody, C_ONE, head_body.ptr(), 1, 1,
                                desc_head_body.desc, regular_body_sqrt.ptr(), 1, 1, desc_body.desc,
                                C_ZERO, wc_head_body.ptr(), 1, 1, desc_head_body.desc);
    for (std::size_t i = 0; i != wc_body_head.size(); ++i)
        wc_body_head.ptr()[i] *= pw_to_auxiliary_scale;
    for (std::size_t i = 0; i != wc_head_body.size(); ++i)
        wc_head_body.ptr()[i] *= pw_to_auxiliary_scale;
    ScalapackConnector::pgemr2d_f(nbody, 1, wc_body_head.ptr(), 1, 1, desc_body_head.desc,
                                  wc_coulomb_basis.ptr(), 2, 1, desc_nabf_nabf_opt.desc,
                                  blacs_h.ictxt);
    ScalapackConnector::pgemr2d_f(1, nbody, wc_head_body.ptr(), 1, 1, desc_head_body.desc,
                                  wc_coulomb_basis.ptr(), 1, 2, desc_nabf_nabf_opt.desc,
                                  blacs_h.ictxt);

    const int ilo_head = desc_nabf_nabf_opt.indx_g2l_r(0);
    const int jlo_head = desc_nabf_nabf_opt.indx_g2l_c(0);
    if (ilo_head >= 0 && jlo_head >= 0)
        wc_coulomb_basis(ilo_head, jlo_head) =
            pw_to_auxiliary_scale * pw_to_auxiliary_scale * TWO_PI *
            (1.0 / denominator - 1.0 / q_physical);
}

void diele_func::rewrite_metallic_static_3d_wc(
    matrix_m<std::complex<double>> &epsilon_block, const int ifreq, ArrayDesc &desc_nabf_nabf_opt,
    const matrix_m<std::complex<double>> &projected_coulomb_sqrt)
{
    if (use_2d_dielectric || !is_metallic_static_frequency(ifreq))
        throw std::logic_error(
            "metallic static complete-Wc replacement requires a 3D finite-temperature zero "
            "frequency");
    if (n_nonsingular < 2 || static_cast<std::size_t>(desc_nabf_nabf_opt.m()) < n_nonsingular ||
        static_cast<std::size_t>(desc_nabf_nabf_opt.n()) < n_nonsingular)
        throw std::logic_error("metallic static complete-Wc Coulomb subspace is inconsistent");
    if (projected_coulomb_sqrt.nr() != desc_nabf_nabf_opt.m_loc() ||
        projected_coulomb_sqrt.nc() != desc_nabf_nabf_opt.n_loc())
        throw std::logic_error(
            "metallic static projected Coulomb square root has an invalid local shape");

    const int nbody = as_int(n_nonsingular) - 1;
    if (static_intraband_screening_wavevector_squared_ <= 0.0 ||
        static_intraband_chi0v_wing_.size() != as_size(nbody))
        throw std::logic_error(
            "metallic static complete-Wc intraband coefficients are unavailable");

    auto desc_body = get_body_inv(epsilon_block, desc_nabf_nabf_opt);
    construct_rpa_trace_log_schur(ifreq, desc_body);

    ArrayDesc desc_static_body(blacs_h);
    desc_static_body.init(nbody, 1, desc_body.mb(), 1, 0, 0);
    ArrayDesc desc_static_body_row(blacs_h);
    desc_static_body_row.init(1, nbody, 1, desc_body.nb(), 0, 0);
    auto static_body = init_local_mat<complex<double>>(desc_static_body, MAJOR::COL);
    const int local_static_column = desc_static_body.indx_g2l_c(0);
    if (local_static_column >= 0)
    {
        for (int iloc = 0; iloc != desc_static_body.m_loc(); ++iloc)
        {
            const int ibody = desc_static_body.indx_l2g_r(iloc);
            static_body(iloc, local_static_column) =
                static_intraband_chi0v_wing_.at(as_size(ibody));
        }
    }

    auto body_inv_static = init_local_mat<complex<double>>(desc_static_body, MAJOR::COL);
    auto static_adjoint_body_inv =
        init_local_mat<complex<double>>(desc_static_body_row, MAJOR::COL);
    ScalapackConnector::pgemm_f('N', 'N', nbody, 1, nbody, C_ONE, body_inv.ptr(), 1, 1,
                                desc_body.desc, static_body.ptr(), 1, 1, desc_static_body.desc,
                                C_ZERO, body_inv_static.ptr(), 1, 1, desc_static_body.desc);
    ScalapackConnector::pgemm_f('C', 'N', 1, nbody, nbody, C_ONE, static_body.ptr(), 1, 1,
                                desc_static_body.desc, body_inv.ptr(), 1, 1, desc_body.desc, C_ZERO,
                                static_adjoint_body_inv.ptr(), 1, 1, desc_static_body_row.desc);

    std::vector<std::complex<double>> body_inv_static_global(as_size(nbody), 0.0);
    std::vector<std::complex<double>> static_adjoint_body_inv_global(as_size(nbody), 0.0);
    if (local_static_column >= 0)
    {
        for (int iloc = 0; iloc != desc_static_body.m_loc(); ++iloc)
        {
            const int ibody = desc_static_body.indx_l2g_r(iloc);
            body_inv_static_global.at(as_size(ibody)) = body_inv_static(iloc, local_static_column);
        }
    }
    const int local_static_row = desc_static_body_row.indx_g2l_r(0);
    if (local_static_row >= 0)
    {
        for (int jloc = 0; jloc != desc_static_body_row.n_loc(); ++jloc)
        {
            const int jbody = desc_static_body_row.indx_l2g_c(jloc);
            static_adjoint_body_inv_global.at(as_size(jbody)) =
                static_adjoint_body_inv(local_static_row, jloc);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, body_inv_static_global.data(), nbody, MPI_CXX_DOUBLE_COMPLEX,
                  MPI_SUM, comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, static_adjoint_body_inv_global.data(), nbody,
                  MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

    std::complex<double> static_local_field = 0.0;
    for (int ibody = 0; ibody != nbody; ++ibody)
        static_local_field += std::conj(static_intraband_chi0v_wing_.at(as_size(ibody))) *
                              body_inv_static_global.at(as_size(ibody));
    const auto schur_qminus2 = static_intraband_screening_wavevector_squared_ - static_local_field;
    const double schur_scale = std::max(1.0, std::abs(schur_qminus2));
    if (schur_qminus2.real() <= 0.0 || std::abs(schur_qminus2.imag()) > 1.0e-8 * schur_scale)
    {
        if (comm_h.is_root())
        {
            double body_inv_wing_norm = 0.0;
            for (const auto &value : body_inv_static_global)
                body_inv_wing_norm += std::norm(value);
            global::lib_printf(
                "Metallic static complete-Wc Schur diagnostic: kappa2=(%.16e,%.16e) "
                "local_field=(%.16e,%.16e) schur_qminus2=(%.16e,%.16e) "
                "body_inv_wing_norm=%.16e\n",
                static_intraband_screening_wavevector_squared_, 0.0, static_local_field.real(),
                static_local_field.imag(), schur_qminus2.real(), schur_qminus2.imag(),
                std::sqrt(body_inv_wing_norm));
        }
        throw std::runtime_error(
            "metallic static complete-Wc Schur 1/q^2 coefficient is not positive real");
    }

    std::array<std::complex<double>, 3> schur_qminus1{};
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        std::complex<double> left = 0.0;
        std::complex<double> right = 0.0;
        for (int ibody = 0; ibody != nbody; ++ibody)
        {
            const auto static_value = static_intraband_chi0v_wing_.at(as_size(ibody));
            left += std::conj(static_value) * bw(ibody, alpha);
            right += wb(alpha, ibody) * static_value;
        }
        schur_qminus1[as_size(alpha)] = -(left + right);
    }

    this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, false);
    std::vector<double> physical_q_gamma(q_gamma.size());
    std::transform(q_gamma.cbegin(), q_gamma.cend(), physical_q_gamma.begin(),
                   metallic_static_3d_physical_q);
    const double physical_gamma_volume = metallic_static_3d_physical_gamma_cell_volume(vol_gamma);
    const auto inverse_weights = compute_metallic_static_3d_inverse_weights(
        Lind, schur_qminus2, schur_qminus1, qx_leb, qy_leb, qz_leb, qw_leb, physical_q_gamma,
        physical_gamma_volume);

    std::complex<double> head_sqrt_local = 0.0;
    const int local_head_row = desc_nabf_nabf_opt.indx_g2l_r(0);
    const int local_head_column = desc_nabf_nabf_opt.indx_g2l_c(0);
    if (local_head_row >= 0 && local_head_column >= 0)
        head_sqrt_local = projected_coulomb_sqrt(local_head_row, local_head_column);
    std::complex<double> head_sqrt = 0.0;
    MPI_Allreduce(&head_sqrt_local, &head_sqrt, 1, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

    double maximum_coulomb_local = 0.0;
    for (int iloc = 0; iloc != desc_nabf_nabf_opt.m_loc(); ++iloc)
    {
        const int i = desc_nabf_nabf_opt.indx_l2g_r(iloc);
        for (int jloc = 0; jloc != desc_nabf_nabf_opt.n_loc(); ++jloc)
        {
            const int j = desc_nabf_nabf_opt.indx_l2g_c(jloc);
            const double magnitude = std::abs(projected_coulomb_sqrt(iloc, jloc));
            if (i < as_int(n_nonsingular) && j < as_int(n_nonsingular))
                maximum_coulomb_local = std::max(maximum_coulomb_local, magnitude);
        }
    }
    double maximum_coulomb = 0.0;
    MPI_Allreduce(&maximum_coulomb_local, &maximum_coulomb, 1, MPI_DOUBLE, MPI_MAX, comm_h.comm);
    const double coulomb_scale = std::max(1.0, maximum_coulomb);
    if (head_sqrt.real() <= 0.0 || std::abs(head_sqrt.imag()) > 1.0e-10 * coulomb_scale)
        throw std::runtime_error(
            "metallic static complete-Wc Coulomb head square root is not positive real");
    // Form the existing Gamma model with unit outer Coulomb roots first. The
    // full cut-Coulomb root need not be block diagonal in the full-V basis.
    const double bare_coulomb_head_average = 2.0 * TWO_PI * inverse_weights.bare_qminus2;
    const double head_scale = 1.0 / std::sqrt(bare_coulomb_head_average);
    const double sqrt_four_pi = std::sqrt(2.0 * TWO_PI);

    auto inverse_body_average = init_local_mat<complex<double>>(desc_body, MAJOR::COL);
    for (int iloc = 0; iloc != desc_body.m_loc(); ++iloc)
    {
        const int i = desc_body.indx_l2g_r(iloc);
        for (int jloc = 0; jloc != desc_body.n_loc(); ++jloc)
        {
            const int j = desc_body.indx_l2g_c(jloc);
            auto value = body_inv(iloc, jloc) - (i == j ? 1.0 : 0.0);
            value += body_inv_static_global.at(as_size(i)) *
                     static_adjoint_body_inv_global.at(as_size(j)) * inverse_weights.inverse_q2;
            for (int alpha = 0; alpha != 3; ++alpha)
            {
                value += (body_inv_static_global.at(as_size(i)) * wb(alpha, j) +
                          bw(i, alpha) * static_adjoint_body_inv_global.at(as_size(j))) *
                         inverse_weights.inverse_q1.at(as_size(alpha));
                for (int beta = 0; beta != 3; ++beta)
                    value +=
                        bw(i, alpha) * wb(beta, j) * inverse_weights.inverse_regular(alpha, beta);
            }
            inverse_body_average(iloc, jloc) = value;
        }
    }

    ArrayDesc desc_body_head(blacs_h);
    desc_body_head.init(nbody, 1, desc_body.mb(), 1, 0, 0);
    ArrayDesc desc_head_body(blacs_h);
    desc_head_body.init(1, nbody, 1, desc_body.nb(), 0, 0);
    auto inverse_body_head = init_local_mat<complex<double>>(desc_body_head, MAJOR::COL);
    auto inverse_head_body = init_local_mat<complex<double>>(desc_head_body, MAJOR::COL);
    const int local_body_head_column = desc_body_head.indx_g2l_c(0);
    if (local_body_head_column >= 0)
    {
        for (int iloc = 0; iloc != desc_body_head.m_loc(); ++iloc)
        {
            const int i = desc_body_head.indx_l2g_r(iloc);
            auto value = body_inv_static_global.at(as_size(i)) * inverse_weights.inverse_q2;
            for (int alpha = 0; alpha != 3; ++alpha)
                value += bw(i, alpha) * inverse_weights.inverse_q1.at(as_size(alpha));
            inverse_body_head(iloc, local_body_head_column) = head_scale * sqrt_four_pi * value;
        }
    }
    const int local_head_body_row = desc_head_body.indx_g2l_r(0);
    if (local_head_body_row >= 0)
    {
        for (int jloc = 0; jloc != desc_head_body.n_loc(); ++jloc)
        {
            const int j = desc_head_body.indx_l2g_c(jloc);
            auto value = static_adjoint_body_inv_global.at(as_size(j)) * inverse_weights.inverse_q2;
            for (int alpha = 0; alpha != 3; ++alpha)
                value += wb(alpha, j) * inverse_weights.inverse_q1.at(as_size(alpha));
            inverse_head_body(local_head_body_row, jloc) = head_scale * sqrt_four_pi * value;
        }
    }

    this->chi0 = init_local_mat<complex<double>>(desc_nabf_nabf_opt, MAJOR::COL);
    this->chi0.zero_out();
    ScalapackConnector::pgemr2d_f(nbody, nbody, inverse_body_average.ptr(), 1, 1, desc_body.desc,
                                  this->chi0.ptr(), 2, 2, desc_nabf_nabf_opt.desc, blacs_h.ictxt);
    ScalapackConnector::pgemr2d_f(nbody, 1, inverse_body_head.ptr(), 1, 1, desc_body_head.desc,
                                  this->chi0.ptr(), 2, 1, desc_nabf_nabf_opt.desc, blacs_h.ictxt);
    ScalapackConnector::pgemr2d_f(1, nbody, inverse_head_body.ptr(), 1, 1, desc_head_body.desc,
                                  this->chi0.ptr(), 1, 2, desc_nabf_nabf_opt.desc, blacs_h.ictxt);
    if (local_head_row >= 0 && local_head_column >= 0)
        this->chi0(local_head_row, local_head_column) =
            head_scale * head_scale * 2.0 * TWO_PI *
            (inverse_weights.inverse_q2 - inverse_weights.bare_qminus2);

    // Apply T M T once, including head-body mixing and the complete -T^2 term.
    auto wc_tmp = init_local_mat<complex<double>>(desc_nabf_nabf_opt, MAJOR::COL);
    const int n = as_int(n_nonsingular);
    ScalapackConnector::pgemm_f('N', 'N', n, n, n, C_ONE, projected_coulomb_sqrt.ptr(), 1, 1,
                                desc_nabf_nabf_opt.desc, this->chi0.ptr(), 1, 1,
                                desc_nabf_nabf_opt.desc, C_ZERO, wc_tmp.ptr(), 1, 1,
                                desc_nabf_nabf_opt.desc);
    ScalapackConnector::pgemm_f('N', 'N', n, n, n, C_ONE, wc_tmp.ptr(), 1, 1,
                                desc_nabf_nabf_opt.desc, projected_coulomb_sqrt.ptr(), 1, 1,
                                desc_nabf_nabf_opt.desc, C_ZERO, this->chi0.ptr(), 1, 1,
                                desc_nabf_nabf_opt.desc);

    if (debug && comm_h.is_root())
        global::lib_printf(
            "Metallic static complete Wc Gamma avg: schur_qminus2=(%.12e,%.12e) "
            "normalized_head_scale=%.12e volume=%.12e; full Coulomb congruence\n",
            schur_qminus2.real(), schur_qminus2.imag(), head_scale, inverse_weights.volume);
    assign_chi0(epsilon_block, desc_nabf_nabf_opt);
    this->chi0.clear();
    this->Lind.clear();
    this->body_inv.clear();
}

std::complex<double> diele_func::compute_rpa_trace_log_average(
    matrix_m<std::complex<double>> &response_block, const int ifreq, ArrayDesc &desc_response,
    const RpaHeadwingSettings &settings)
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= head.size() ||
        static_cast<std::size_t>(ifreq) >= wing.size())
    {
        std::ostringstream oss;
        oss << "RPA chi0*v head/wing data unavailable for trace-log average for ifreq=" << ifreq
            << " (head_size=" << head.size() << ", wing_size=" << wing.size() << ")";
        throw std::runtime_error(oss.str());
    }
    if (desc_response.m() < 2 || desc_response.n() < 2)
    {
        throw std::logic_error("RPA head/wing trace-log average needs at least one body channel");
    }
    if (static_cast<std::size_t>(desc_response.m()) != n_nonsingular ||
        static_cast<std::size_t>(desc_response.n()) != n_nonsingular)
    {
        std::ostringstream oss;
        oss << "RPA head/wing trace-log subspace mismatch: response=" << desc_response.m() << "x"
            << desc_response.n() << ", headwing n_nonsingular=" << n_nonsingular;
        throw std::logic_error(oss.str());
    }

    constexpr int body_start = 1;
    constexpr int wing_row_offset = 0;
    // The wing is distributed; a rank may own no rows of a valid global wing.
    const int global_wing_rows = static_cast<int>(n_nonsingular) - 1;
    if (desc_response.m() <= body_start || wing_row_offset >= global_wing_rows)
    {
        std::ostringstream oss;
        oss << "RPA head/wing regular-body split is inconsistent: response_size="
            << desc_response.m() << ", wing_rows=" << global_wing_rows;
        throw std::logic_error(oss.str());
    }

    ArrayDesc desc_body(blacs_h.ictxt);
    desc_body.init_square_blk(desc_response.m() - body_start, desc_response.n() - body_start, 0, 0);
    desc_body.set_linear_algorithm(desc_response.use_ddla_linear() ? "ddla" : "scalapack");
#ifdef LIBRPA_USE_DDLA
    desc_body.set_ddla_handle(desc_response.ddla_handle());
#endif
    auto body = init_local_mat<std::complex<double>>(desc_body, MAJOR::COL);
    ScalapackConnector::pgemr2d_f(desc_response.m() - body_start, desc_response.n() - body_start,
                                  response_block.ptr(), body_start + 1, body_start + 1,
                                  desc_response.desc, body.ptr(), 1, 1, desc_body.desc,
                                  blacs_h.ictxt);

    std::complex<double> trace_body_loc = 0.0;
    for (int i = 0; i != desc_body.m(); ++i)
    {
        const int ilo = desc_body.indx_g2l_r(i);
        const int jlo = desc_body.indx_g2l_c(i);
        if (ilo >= 0 && jlo >= 0) trace_body_loc += body(ilo, jlo);
    }
    std::complex<double> trace_body = 0.0;
    MPI_Allreduce(&trace_body_loc, &trace_body, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

    const int n_body = desc_body.m();
    auto identity_minus_body = body.copy();
    identity_minus_body *= -1.0;
    for (int i = 0; i < n_body; ++i)
    {
        const int row = desc_body.indx_g2l_r(i), col = desc_body.indx_g2l_c(i);
        if (row >= 0 && col >= 0) identity_minus_body(row, col) += 1.0;
    }
    if (meanfield_df.get_fermi_dirac_reference().enabled && omega.at(as_size(ifreq)) == 0.0)
    {
        this->body_inv = identity_minus_body.copy();
        invert_scalapack(this->body_inv, desc_body);
        construct_rpa_trace_log_schur(ifreq, desc_body, wing_row_offset);
    }
    const auto source_wing = get_rpa_chi0v_wing(ifreq);
    const auto source_desc = make_rpa_chi0v_wing_desc(
        desc_body, wing_row_offset, source_wing.nr(), source_wing.nc());
    ArrayDesc rhs_desc(blacs_h.ictxt);
    rhs_desc.init(n_body, 3, desc_body.mb(), 1, 0, 0);
    rhs_desc.set_linear_algorithm(desc_body.use_ddla_linear() ? "ddla" : "scalapack");
#ifdef LIBRPA_USE_DDLA
    rhs_desc.set_ddla_handle(desc_body.ddla_handle());
#endif
    auto original_wing = init_local_mat<std::complex<double>>(rhs_desc, MAJOR::COL);
    ScalapackConnector::pgemr2d_f(n_body, 3, source_wing.ptr(), wing_row_offset + 1, 1,
                                  source_desc.desc, original_wing.ptr(), 1, 1,
                                  rhs_desc.desc, blacs_h.ictxt);
    const auto chi0v_head = get_rpa_chi0v_head(ifreq);
    const auto logdet_body = compute_rpa_body_schur(identity_minus_body, desc_body, original_wing,
                                                    rhs_desc, chi0v_head, this->Lind);

    this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, settings.use_2d_dielectric);

    const bool finite_temperature_static =
        meanfield_df.get_fermi_dirac_reference().enabled && omega.at(as_size(ifreq)) == 0.0;
    if (finite_temperature_static && settings.use_2d_dielectric)
    {
        if (static_intraband_screening_wavevector_squared_ <= 0.0 ||
            static_intraband_chi0v_wing_.size() != as_size(n_nonsingular - 1))
            throw std::logic_error("finite-temperature metallic 2D Gamma coefficients are unavailable");

        const int nbody = as_int(n_nonsingular) - 1;
        std::vector<std::complex<double>> body_inv_static_global(as_size(nbody), 0.0);
        for (int iloc = 0; iloc != desc_body.m_loc(); ++iloc)
        {
            const int i = desc_body.indx_l2g_r(iloc);
            for (int jloc = 0; jloc != desc_body.n_loc(); ++jloc)
            {
                const int j = desc_body.indx_l2g_c(jloc);
                if (i >= 0 && i < nbody)
                    body_inv_static_global[as_size(i)] +=
                        body_inv(iloc, jloc) * static_intraband_chi0v_wing_.at(as_size(j));
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, body_inv_static_global.data(), nbody,
                      MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

        std::complex<double> static_local_field = 0.0;
        double static_wing_norm_squared = 0.0;
        for (int i = 0; i != nbody; ++i)
        {
            const auto static_wing = static_intraband_chi0v_wing_.at(as_size(i));
            static_local_field +=
                std::conj(static_wing) * body_inv_static_global.at(as_size(i));
            static_wing_norm_squared += std::norm(static_wing);
        }

        if (!static_intraband_chi0v_body_audit_.empty())
        {
            if (desc_body.m() != nbody || desc_body.n() != nbody ||
                static_intraband_chi0v_body_audit_.size() != as_size(nbody) * nbody)
                throw std::logic_error("static 2D body audit and Gamma body dimensions differ");

            double gg_norm_squared_local = 0.0;
            double intraband_norm_squared_local = 0.0;
            double residual_norm_squared_local = 0.0;
            std::complex<double> gg_quadratic_local = 0.0;
            std::complex<double> intraband_quadratic_local = 0.0;
            for (int iloc = 0; iloc != desc_body.m_loc(); ++iloc)
            {
                const int i = desc_body.indx_l2g_r(iloc);
                if (i < 0 || i >= nbody) continue;
                for (int jloc = 0; jloc != desc_body.n_loc(); ++jloc)
                {
                    const int j = desc_body.indx_l2g_c(jloc);
                    if (j < 0 || j >= nbody) continue;
                    const auto gg_screening = -body(iloc, jloc);
                    const auto intraband_screening =
                        -static_intraband_chi0v_body_audit_.at(as_size(i) * nbody + j);
                    const auto residual = gg_screening - intraband_screening;
                    gg_norm_squared_local += std::norm(gg_screening);
                    intraband_norm_squared_local += std::norm(intraband_screening);
                    residual_norm_squared_local += std::norm(residual);
                    const auto left = std::conj(static_intraband_chi0v_wing_.at(as_size(i)));
                    const auto right = static_intraband_chi0v_wing_.at(as_size(j));
                    gg_quadratic_local += left * gg_screening * right;
                    intraband_quadratic_local += left * intraband_screening * right;
                }
            }
            double gg_norm_squared = 0.0;
            double intraband_norm_squared = 0.0;
            double residual_norm_squared = 0.0;
            std::complex<double> gg_quadratic = 0.0;
            std::complex<double> intraband_quadratic = 0.0;
            MPI_Allreduce(&gg_norm_squared_local, &gg_norm_squared, 1, MPI_DOUBLE, MPI_SUM,
                          comm_h.comm);
            MPI_Allreduce(&intraband_norm_squared_local, &intraband_norm_squared, 1, MPI_DOUBLE,
                          MPI_SUM, comm_h.comm);
            MPI_Allreduce(&residual_norm_squared_local, &residual_norm_squared, 1, MPI_DOUBLE,
                          MPI_SUM, comm_h.comm);
            MPI_Allreduce(&gg_quadratic_local, &gg_quadratic, 1, MPI_CXX_DOUBLE_COMPLEX, MPI_SUM,
                          comm_h.comm);
            MPI_Allreduce(&intraband_quadratic_local, &intraband_quadratic, 1,
                          MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
            if (comm_h.is_root())
            {
                global::lib_printf(
                    "Metallic static 2D body audit: GG_fro=%.12e intraband_fro=%.12e "
                    "residual_fro=%.12e wing_GG=(%.12e,%.12e) "
                    "wing_intraband=(%.12e,%.12e)\\n",
                    std::sqrt(gg_norm_squared), std::sqrt(intraband_norm_squared),
                    std::sqrt(residual_norm_squared), gg_quadratic.real(), gg_quadratic.imag(),
                    intraband_quadratic.real(), intraband_quadratic.imag());
            }
        }

        // RPA trace-log is basis-invariant; kappa1, static_intraband_chi0v_wing_, and
        // regular head/body are all in physical plane-wave units (no pw_to_auxiliary_scale^2).
        const double static_intraband_screening_wavevector_squared_lambda =
            static_intraband_screening_wavevector_squared_;
        const std::complex<double> schur_qminus1 =
            static_intraband_screening_wavevector_squared_lambda - static_local_field;
        const double schur_scale = std::max(1.0, std::abs(schur_qminus1));
        if (schur_qminus1.real() <= 0.0 ||
            std::abs(schur_qminus1.imag()) > 1.0e-8 * schur_scale)
        {
            if (comm_h.is_root())
            {
                global::lib_printf(
                    "Metallic static 2D RPA Schur failure: ifreq=%d body_start=%d nbody=%d "
                    "kappa1_lambda=%.12e kappa1_pw=%.12e local_field=(%.12e,%.12e) "
                    "schur_qminus1=(%.12e,%.12e) wing_norm2=%.12e\\n",
                    ifreq, body_start, nbody, static_intraband_screening_wavevector_squared_lambda,
                    static_intraband_screening_wavevector_squared_,
                    static_local_field.real(), static_local_field.imag(), schur_qminus1.real(),
                    schur_qminus1.imag(), static_wing_norm_squared);
            }
            throw std::runtime_error("metallic static 2D RPA Schur 1/q coefficient is not positive real");
        }

        std::array<std::complex<double>, 3> schur_q0{};
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            std::complex<double> left = 0.0;
            std::complex<double> right = 0.0;
            for (int i = 0; i != nbody; ++i)
            {
                left += std::conj(static_intraband_chi0v_wing_.at(as_size(i))) * bw(i, alpha);
                right += wb(alpha, i) * static_intraband_chi0v_wing_.at(as_size(i));
            }
            schur_q0[as_size(alpha)] = -(left + right);
        }
        matrix_m<std::complex<double>> regular_schur = Lind.copy();
        regular_schur(0, 0) -= 1.0;
        regular_schur(1, 1) -= 1.0;
        std::vector<double> physical_q_gamma(q_gamma.size());
        std::transform(q_gamma.cbegin(), q_gamma.cend(), physical_q_gamma.begin(),
                       strict_2d_physical_q);
        const auto result = compute_metallic_static_2d_rpa_trace_log_average(
            get_rpa_chi0v_head(ifreq), regular_schur, trace_body, logdet_body,
            static_intraband_screening_wavevector_squared_lambda, schur_qminus1, 1.0, schur_q0,
            qx_leb, qy_leb, qw_leb, physical_q_gamma,
            strict_2d_physical_gamma_cell_area(vol_gamma));
        if (debug && comm_h.is_root())
            global::lib_printf(
                "Metallic static 2D RPA Gamma avg: kappa1_lambda=%.12e kappa1_pw=%.12e "
                "schur_qminus1=(%.12e,%.12e) "
                "result=(%.12e,%.12e)\n",
                static_intraband_screening_wavevector_squared_lambda,
                static_intraband_screening_wavevector_squared_, schur_qminus1.real(),
                schur_qminus1.imag(), result.real(), result.imag());
        this->Lind.clear();
        this->body_inv.clear();
        return result;
    }
    if (finite_temperature_static)
    {
        if (static_intraband_screening_wavevector_squared_ <= 0.0
            || static_intraband_chi0v_wing_.size() != as_size(n_nonsingular - 1))
            throw std::logic_error(
                "finite-temperature metallic static Gamma coefficients are unavailable");

        ArrayDesc desc_static_body(blacs_h);
        desc_static_body.init(desc_body.m(), 1, desc_body.mb(), 1, 0, 0);
        auto static_body = init_local_mat<complex<double>>(desc_static_body, MAJOR::COL);
        auto body_inv_static = init_local_mat<complex<double>>(desc_static_body, MAJOR::COL);
        const int loc_static_col = desc_static_body.indx_g2l_c(0);
        if (loc_static_col >= 0)
        {
            for (int iloc = 0; iloc != desc_static_body.m_loc(); ++iloc)
            {
                const int ibody = desc_static_body.indx_l2g_r(iloc);
                static_body(iloc, loc_static_col) =
                    static_intraband_chi0v_wing_.at(as_size(wing_row_offset + ibody));
            }
        }
        ScalapackConnector::pgemm_f(
            'N', 'N', desc_body.m(), 1, desc_body.n(), C_ONE, body_inv.ptr(), 1, 1,
            desc_body.desc, static_body.ptr(), 1, 1, desc_static_body.desc, C_ZERO,
            body_inv_static.ptr(), 1, 1, desc_static_body.desc);

        std::complex<double> static_local_field_local = 0.0;
        if (loc_static_col >= 0)
        {
            for (int iloc = 0; iloc != desc_static_body.m_loc(); ++iloc)
            {
                const int ibody = desc_static_body.indx_l2g_r(iloc);
                const auto static_value =
                    static_intraband_chi0v_wing_.at(as_size(wing_row_offset + ibody));
                static_local_field_local +=
                    std::conj(static_value) * body_inv_static(iloc, loc_static_col);
            }
        }
        std::complex<double> static_local_field = 0.0;
        MPI_Allreduce(&static_local_field_local, &static_local_field, 1, MPI_DOUBLE_COMPLEX,
                      MPI_SUM, comm_h.comm);
        const auto schur_qminus2 =
            static_intraband_screening_wavevector_squared_ - static_local_field;
        const double schur_scale = std::max(1.0, std::abs(schur_qminus2));
        if (schur_qminus2.real() <= 0.0
            || std::abs(schur_qminus2.imag()) > 1.0e-8 * schur_scale)
            throw std::runtime_error(
                "metallic static Gamma Schur 1/q^2 coefficient is not positive real");

        std::array<std::complex<double>, 3> schur_qminus1{};
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            std::complex<double> left = 0.0;
            std::complex<double> right = 0.0;
            for (int ibody = 0; ibody != desc_body.m(); ++ibody)
            {
                const auto static_value =
                    static_intraband_chi0v_wing_.at(as_size(wing_row_offset + ibody));
                left += std::conj(static_value) * bw(ibody, alpha);
                right += wb(alpha, ibody) * static_value;
            }
            schur_qminus1[alpha] = -(left + right);
        }

        std::vector<double> physical_q_gamma(q_gamma.size());
        std::transform(q_gamma.cbegin(), q_gamma.cend(), physical_q_gamma.begin(),
                       metallic_static_3d_physical_q);
        const double physical_gamma_volume =
            metallic_static_3d_physical_gamma_cell_volume(vol_gamma);
        const auto result = compute_metallic_static_3d_rpa_trace_log_average(
            get_rpa_chi0v_head(ifreq), Lind, trace_body, logdet_body,
            static_intraband_screening_wavevector_squared_, schur_qminus2, schur_qminus1, qx_leb,
            qy_leb, qz_leb, qw_leb, physical_q_gamma, physical_gamma_volume);
        if (debug && comm_h.is_root())
            global::lib_printf(
                "Metallic static RPA Gamma avg: kappa2=%.12e schur_qminus2=(%.12e,%.12e) "
                "result=(%.12e,%.12e)\n",
                static_intraband_screening_wavevector_squared_, schur_qminus2.real(),
                schur_qminus2.imag(), result.real(), result.imag());
        this->Lind.clear();
        this->body_inv.clear();
        return result;
    }

    const bool strict_2d_average = use_strict_2d_rpa_trace_log_average(settings);
    std::vector<double> weights;
    if (!strict_2d_average)
    {
        weights.resize(qw_leb.size());
        for (std::size_t ileb = 0; ileb != qw_leb.size(); ++ileb)
        {
            weights[ileb] = qw_leb[ileb] * std::pow(q_gamma[ileb], 3) / (3.0 * vol_gamma);
        }
    }

    double weight_sum = 0.0;
    std::complex<double> averaged_body = 0.0;
    std::complex<double> averaged_head = 0.0;
    std::complex<double> averaged_schur_log = 0.0;
    std::complex<double> result;
    if (strict_2d_average)
    {
        std::vector<double> qmax_physical(q_gamma.size());
        std::transform(q_gamma.begin(), q_gamma.end(), qmax_physical.begin(),
                       strict_2d_physical_q);
        result = compute_strict_2d_rpa_chi0v_trace_log_average(
            get_rpa_chi0v_head(ifreq), Lind, trace_body, logdet_body, qx_leb, qy_leb, qw_leb,
            qmax_physical, strict_2d_physical_gamma_cell_area(vol_gamma), &weight_sum,
            &averaged_body, &averaged_head, &averaged_schur_log);
    }
    else
    {
        result = compute_rpa_chi0v_headwing_trace_log_average(
            get_rpa_chi0v_head(ifreq), Lind, trace_body, logdet_body, qx_leb, qy_leb, qz_leb,
            weights, &weight_sum, &averaged_body, &averaged_head, &averaged_schur_log);
    }

    if (debug && comm_h.is_root())
    {
        global::lib_printf(
            "RPA HW avg dimension=%s ifreq=%d trace_body=(%.12e,%.12e) "
            "logdet_body=(%.12e,%.12e) "
            "weight_sum=%.12e averaged_body=(%.12e,%.12e) "
            "averaged_head=(%.12e,%.12e) averaged_schur_log=(%.12e,%.12e) "
            "total=(%.12e,%.12e)\n",
            strict_2d_average ? "strict2d" : "3d", ifreq, trace_body.real(), trace_body.imag(),
            logdet_body.real(), logdet_body.imag(), weight_sum, averaged_body.real(),
            averaged_body.imag(), averaged_head.real(), averaged_head.imag(),
            averaged_schur_log.real(), averaged_schur_log.imag(), result.real(), result.imag());
    }

    this->Lind.clear();
    this->body_inv.clear();
    return result;
}

matrix_m<std::complex<double>> diele_func::compute_rpa_chi0v_wing_full(
    const int ifreq, const matrix_m<std::complex<double>> &sqrtveig_blacs,
    const ArrayDesc &desc_nabf_nabf_opt, const ArrayDesc &desc_wing_full) const
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= wing_mu.size())
    {
        throw std::runtime_error("RPA chi0*v auxiliary wing unavailable for full-subspace projection");
    }
    const int n_act = desc_wing_full.m();
    if (n_act < 2 || desc_wing_full.n() != 3)
    {
        throw std::logic_error("RPA full-subspace wing descriptor must be n_act x 3 with n_act >= 2");
    }
    ArrayDesc desc_wing_mu(blacs_h);
    desc_wing_mu.init(n_abf, 3, desc_nabf_nabf_opt.nb(), 1, 0, 0);
    auto wing_mu_dist = init_local_mat<std::complex<double>>(desc_wing_mu, MAJOR::COL);
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        const int loc_alpha = desc_wing_mu.indx_g2l_c(alpha);
        if (loc_alpha < 0) continue;
        for (int mu = 0; mu != n_abf; ++mu)
        {
            const int loc_mu = desc_wing_mu.indx_g2l_r(mu);
            if (loc_mu >= 0) wing_mu_dist(loc_mu, loc_alpha) = this->wing_mu.at(ifreq)(mu, alpha);
        }
    }
    auto wing_full = init_local_mat<std::complex<double>>(desc_wing_full, MAJOR::COL);
    // Negate dielectric-function wing_mu into the chi0*v convention: W_act = sqrtveig^H * (-wing_mu).
    ScalapackConnector::pgemm_f('C', 'N', n_act, 3, n_abf, -C_ONE,
                                const_cast<std::complex<double> *>(sqrtveig_blacs.ptr()), 1, 1,
                                desc_nabf_nabf_opt.desc, wing_mu_dist.ptr(), 1, 1,
                                desc_wing_mu.desc, C_ZERO, wing_full.ptr(), 1, 1,
                                desc_wing_full.desc);
    return wing_full;
}

std::complex<double> diele_func::compute_rpa_trace_log_average_projected(
    matrix_m<std::complex<double>> &response_block,
    const matrix_m<std::complex<double>> &wing_full,
    const std::vector<std::complex<double>> &head_direction, const int ifreq,
    ArrayDesc &desc_response, const ArrayDesc &desc_wing_full,
    const RpaHeadwingSettings &settings)
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= head.size())
    {
        throw std::runtime_error("RPA chi0*v head unavailable for projected trace-log average");
    }
    const int n_act = desc_response.m();
    if (n_act < 2 || desc_response.n() != n_act ||
        static_cast<int>(head_direction.size()) != n_act ||
        desc_wing_full.m() != n_act || desc_wing_full.n() != 3)
    {
        throw std::logic_error(
            "RPA projected trace-log average inputs have inconsistent dimensions");
    }

    // Project out the 1D head subspace span(head_direction): Pi_body = P_perp * Pi_act * P_perp.
    std::vector<std::complex<double>> pi_c(static_cast<std::size_t>(n_act), {0.0, 0.0});
    std::vector<std::complex<double>> pi_h_c(static_cast<std::size_t>(n_act), {0.0, 0.0});
    for (int iloc = 0; iloc != desc_response.m_loc(); ++iloc)
    {
        const int i = desc_response.indx_l2g_r(iloc);
        const auto ci = head_direction[static_cast<std::size_t>(i)];
        for (int jloc = 0; jloc != desc_response.n_loc(); ++jloc)
        {
            const int j = desc_response.indx_l2g_c(jloc);
            const auto val = response_block(iloc, jloc);
            pi_c[static_cast<std::size_t>(i)] += val * head_direction[static_cast<std::size_t>(j)];
            pi_h_c[static_cast<std::size_t>(j)] += std::conj(val) * ci;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, pi_c.data(), n_act, MPI_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, pi_h_c.data(), n_act, MPI_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);
    std::complex<double> head_diag = 0.0;
    for (int i = 0; i != n_act; ++i)
    {
        head_diag += std::conj(head_direction[static_cast<std::size_t>(i)]) *
                     pi_c[static_cast<std::size_t>(i)];
    }

    auto identity_minus_body = init_local_mat<std::complex<double>>(desc_response, MAJOR::COL);
    std::complex<double> trace_body_loc = 0.0;
    for (int iloc = 0; iloc != desc_response.m_loc(); ++iloc)
    {
        const int i = desc_response.indx_l2g_r(iloc);
        const auto ci = head_direction[static_cast<std::size_t>(i)];
        const auto vi = pi_c[static_cast<std::size_t>(i)];
        for (int jloc = 0; jloc != desc_response.n_loc(); ++jloc)
        {
            const int j = desc_response.indx_l2g_c(jloc);
            const auto cj_conj = std::conj(head_direction[static_cast<std::size_t>(j)]);
            const auto wj_conj = std::conj(pi_h_c[static_cast<std::size_t>(j)]);
            const auto pi_body =
                response_block(iloc, jloc) - ci * wj_conj - vi * cj_conj +
                head_diag * ci * cj_conj;
            if (i == j) trace_body_loc += pi_body;
            identity_minus_body(iloc, jloc) = (i == j ? C_ONE : C_ZERO) - pi_body;
        }
    }
    std::complex<double> trace_body = 0.0;
    MPI_Allreduce(&trace_body_loc, &trace_body, 1, MPI_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

    // Project wing orthogonal to head_direction: W_perp = W_act - c_hat * (c_hat^H * W_act).
    std::array<std::complex<double>, 3> overlap_loc{};
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        const int jloc = desc_wing_full.indx_g2l_c(alpha);
        if (jloc < 0) continue;
        for (int iloc = 0; iloc != desc_wing_full.m_loc(); ++iloc)
        {
            const int i = desc_wing_full.indx_l2g_r(iloc);
            overlap_loc[static_cast<std::size_t>(alpha)] +=
                std::conj(head_direction[static_cast<std::size_t>(i)]) * wing_full(iloc, jloc);
        }
    }
    std::array<std::complex<double>, 3> overlap{};
    MPI_Allreduce(overlap_loc.data(), overlap.data(), 3, MPI_DOUBLE_COMPLEX, MPI_SUM, comm_h.comm);

    auto wing_perp = wing_full.copy();
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        const int jloc = desc_wing_full.indx_g2l_c(alpha);
        if (jloc < 0) continue;
        const auto coeff = overlap[static_cast<std::size_t>(alpha)];
        for (int iloc = 0; iloc != desc_wing_full.m_loc(); ++iloc)
        {
            const int i = desc_wing_full.indx_l2g_r(iloc);
            wing_perp(iloc, jloc) -= head_direction[static_cast<std::size_t>(i)] * coeff;
        }
    }

    const auto chi0v_head = get_rpa_chi0v_head(ifreq);
    const auto logdet_body = compute_rpa_body_schur(
        identity_minus_body, desc_response, wing_perp, desc_wing_full, chi0v_head, this->Lind);

    this->vol_gamma = rpa_headwing_gamma_cell_volume(pbc_, settings.use_2d_dielectric);
    const bool strict_2d_average = use_strict_2d_rpa_trace_log_average(settings);
    std::vector<double> weights;
    if (!strict_2d_average)
    {
        weights.resize(qw_leb.size());
        for (std::size_t ileb = 0; ileb != qw_leb.size(); ++ileb)
        {
            weights[ileb] = qw_leb[ileb] * std::pow(q_gamma[ileb], 3) / (3.0 * vol_gamma);
        }
    }

    double weight_sum = 0.0;
    std::complex<double> averaged_body = 0.0;
    std::complex<double> averaged_head = 0.0;
    std::complex<double> averaged_schur_log = 0.0;
    std::complex<double> result;
    if (strict_2d_average)
    {
        std::vector<double> qmax_physical(q_gamma.size());
        std::transform(q_gamma.begin(), q_gamma.end(), qmax_physical.begin(),
                       strict_2d_physical_q);
        result = compute_strict_2d_rpa_chi0v_trace_log_average(
            chi0v_head, Lind, trace_body, logdet_body, qx_leb, qy_leb, qw_leb, qmax_physical,
            strict_2d_physical_gamma_cell_area(vol_gamma), &weight_sum, &averaged_body,
            &averaged_head, &averaged_schur_log);
    }
    else
    {
        result = compute_rpa_chi0v_headwing_trace_log_average(
            chi0v_head, Lind, trace_body, logdet_body, qx_leb, qy_leb, qz_leb, weights,
            &weight_sum, &averaged_body, &averaged_head, &averaged_schur_log);
    }

    if (debug && comm_h.is_root())
    {
        global::lib_printf(
            "RPA HW opt53 avg dimension=%s ifreq=%d trace_body=(%.12e,%.12e) "
            "logdet_body=(%.12e,%.12e) weight_sum=%.12e averaged_body=(%.12e,%.12e) "
            "averaged_head=(%.12e,%.12e) averaged_schur_log=(%.12e,%.12e) "
            "total=(%.12e,%.12e)\n",
            strict_2d_average ? "strict2d" : "3d", ifreq, trace_body.real(), trace_body.imag(),
            logdet_body.real(), logdet_body.imag(), weight_sum, averaged_body.real(),
            averaged_body.imag(), averaged_head.real(), averaged_head.imag(),
            averaged_schur_log.real(), averaged_schur_log.imag(), result.real(), result.imag());
    }

    this->Lind.clear();
    this->body_inv.clear();
    return result;
}

void diele_func::rewrite_rpa_response(matrix_m<std::complex<double>> &eps_minus_identity_block,
                                      const int ifreq, ArrayDesc &desc_nabf_nabf_opt)
{
    if (ifreq < 0 || static_cast<std::size_t>(ifreq) >= head.size() ||
        static_cast<std::size_t>(ifreq) >= wing.size())
    {
        std::ostringstream oss;
        oss << "RPA chi0*v head/wing data unavailable for response replacement for ifreq=" << ifreq
            << " (head_size=" << head.size() << ", wing_size=" << wing.size() << ")";
        throw std::runtime_error(oss.str());
    }

    replace_rpa_response_headwing(eps_minus_identity_block, get_rpa_chi0v_head(ifreq),
                                  get_rpa_chi0v_wing(ifreq), desc_nabf_nabf_opt);
}

}  // namespace librpa_int

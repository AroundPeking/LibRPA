#include "gw.h"

// Public API headers
#include "librpa_enums.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include "../io/fs.h"
#include "../io/global_io.h"
#include "../io/output_gw.h"
#include "../io/output_matrix.h"
#include "../io/stl_io_helper.h"
// #include "../math/utils_matrix_m.h"
#include "../math/utils_matrix_m_mpi.h"
#include "../math/utils_matrix_mpi.h"
#include "../mpi/global_mpi.h"
#include "../utils/constants.h"
#include "../utils/dev_options.h"
#include "../utils/error.h"
#include "../utils/libri_utils.h"
#include "../utils/profiler.h"
#include "../math/la_connector.h"
#include "../math/lapack_connector.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
#include <ddla/ddla.h>
#endif
#include "../utils/utils_mem.h"
#include "symmetry_context.h"
#include "bvk_fft.h"
#include "atom.h"
#include "atomic_basis.h"
#include "chi0.h"
#include "epsilon.h"
#include "geometry.h"
#include "meanfield_mpi.h"
#include "pbc.h"
#include "ri.h"
#include "utils_atomic_basis_blacs.h"
#include "utils_complexmatrix.h"

#ifdef LIBRPA_USE_LIBRI
#include "../utils/libri_contraction_device.h"
#include <RI/global/Tensor.h>
#include <RI/physics/GW.h>
#include "../utils/libri_output_filter.h"
using RI::Tensor;
using RI::Communicate_Tensors_Map_Judge::comm_map2;
using RI::Communicate_Tensors_Map_Judge::comm_map2_first;
#endif

#ifdef LIBRPA_USE_LIBGDLA
#include <optional>
#include <gdla/contractions.hpp>
#include "gdla_backend.h"
#include "gdla_signed_blocks.h"
#endif

namespace librpa_int
{

using std::vector;

bool should_use_sigc_rspace_symmetry(const bool symmetry_available, const bool band_space_complete)
{
    return symmetry_available && band_space_complete &&
           !global::dev_opts.disable_sigc_rspace_symmetry_diag &&
           !global::dev_opts.strict2d_qmember_diag;
}

bool should_enter_wc_rf_collective(const bool output_wc_rf, const bool local_frequency_available)
{
    (void)local_frequency_available;
    return output_wc_rf;
}

bool should_contract_sigc_in_compressed_abfs(const bool use_shrink_abfs)
{
    const bool requested = global::dev_opts.direct_compressed_sigc_diag;
    if (requested && !use_shrink_abfs)
        throw std::invalid_argument("direct_compressed_sigc_diag requires use_shrink_abfs");
    return requested;
}

#ifdef LIBRPA_USE_LIBGDLA
// The Gamma tuning APIs are optional across LibGDLA packages.
template <typename Solver>
static auto configure_gdla_cpu_panels(Solver &solver, int)
    -> decltype(solver.use_dense_panels(8), void())
{
    solver.use_dense_panels(8);
}

template <typename Solver>
static void configure_gdla_cpu_panels(Solver &, long)
{
}

// Keep older GDLA packages and non-periodic solvers usable.
template <class Solver, class Blocks>
static auto set_gdla_signed_g(Solver &solver, const Blocks &plus, const Blocks &minus, double threshold,
                              const std::array<std::string, 2> &names, int)
    -> decltype(solver.set_Gs_pair(plus, minus, threshold, names), void())
{
    solver.set_Gs_pair(plus, minus, threshold, names);
}

template <class Solver, class Blocks>
static void set_gdla_signed_g(Solver &solver, const Blocks &plus, const Blocks &minus, double threshold,
                              const std::array<std::string, 2> &names, long)
{
    solver.set_Gs(plus, threshold, names[0]);
    solver.set_Gs(minus, threshold, names[1]);
}

template <class Solver>
static auto log_gdla_profile(const Solver &solver, int spin, int tau, const char *sign, int)
    -> decltype(solver.compact_profile(), void())
{
    const auto p = solver.compact_profile();
    if (!p.green) return;
    auto &out = global::ofs_myid;
    out << "GW compact spin=" << spin << " tau=" << tau << " sign=" << sign
        << " green=" << p.green << " padded=" << p.padded << " cache_hit=" << p.reused
        << " terms=" << p.cached << " streamed=" << p.streamed << " slices=" << p.slices
        << " plan_s=" << p.plan << " exchange_s=" << p.exchange
        << " agreement_s=" << p.agreement << " products_s=" << p.products << " packed_cg_s=" << p.packed_cg
        << " task_s=" << p.local_work - p.products;
    constexpr const char *names[] = {"left", "right", "close22", "close21", "close12", "pair11", "close11"};
    for (std::size_t i = 0; i < p.stages.size(); ++i)
        out << ' ' << names[i] << "_s=" << p.stages[i];
    out << std::endl;
}

template <class Solver>
static void log_gdla_profile(const Solver &, int, int, const char *, long) {}

template <typename Solver, typename Result>
static auto try_gdla_paired_sigmas(Solver &solver, const std::array<std::string, 2> &signs,
                                  Result &result, int)
    -> decltype(solver.try_cal_Sigmas_pair("", "", signs, result))
{
    return solver.try_cal_Sigmas_pair("", "", signs, result);
}

template <typename Solver, typename Result>
static bool try_gdla_paired_sigmas(Solver &, const std::array<std::string, 2> &, Result &, long)
{
    return false;
}
#endif

static int infer_target_n_bands(
    const MpiCommHandler &comm_h,
    const std::map<int, std::map<int, std::map<int, ComplexMatrix>>> &wfc_target,
    const int fallback)
{
    int n_bands_local = 0;
    for (const auto &spin_wfc : wfc_target)
    {
        for (const auto &spinor_wfc : spin_wfc.second)
        {
            for (const auto &k_wfc : spinor_wfc.second)
            {
                const auto &wfc = k_wfc.second;
                if (wfc.nr <= 0) continue;
                if (n_bands_local != 0 && n_bands_local != wfc.nr)
                    throw LIBRPA_RUNTIME_ERROR("inconsistent target wave-function band counts");
                n_bands_local = wfc.nr;
            }
        }
    }

    int n_bands_max = 0;
    comm_h.allreduce(&n_bands_local, &n_bands_max, 1, MPI_MAX);
    if (n_bands_max == 0) return fallback;

    const int n_bands_min_send = n_bands_local == 0 ? n_bands_max : n_bands_local;
    int n_bands_min = 0;
    comm_h.allreduce(&n_bands_min_send, &n_bands_min, 1, MPI_MIN);
    if (n_bands_min != n_bands_max)
        throw LIBRPA_RUNTIME_ERROR("inconsistent target wave-function band counts");

    return n_bands_max;
}

static void add_phase_weighted_sigc_ijk(const Vector3_Order<int> &R_bvk,
                                        const Vector3_Order<double> &kfrac_ik,
                                        const double weight,
                                        const Matz &sigc,
                                        Matz &sigc_ijk)
{
    const auto ang = (kfrac_ik * R_bvk) * TWO_PI;
    const cplxdb phase{weight * std::cos(ang), weight * std::sin(ang)};
    auto sigc_weighted = sigc.copy();
    sigc_weighted *= phase;
    sigc_ijk += sigc_weighted;
}

#ifdef LIBRPA_USE_LIBRI
using ThermalSigcTensorMap =
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<cplxdb>>>;

// LibRI has completed all four GWc C C-dagger contraction sectors in every
// input tensor. Only then may different real-space images be folded onto the
// original BvK representative.
template <typename Tdata>
static std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>>
fold_tetrahedron_sigc_R(
    const std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>> &unfolded,
    const Vector3_Order<int> &bvk_period)
{
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>> folded;
    for (const auto &[i, blocks] : unfolded)
        for (const auto &[jR, tensor] : blocks)
        {
            const Vector3_Order<int> R{jR.second[0], jR.second[1], jR.second[2]};
            const auto R_folded = fold_tetrahedron_unfolded_translation(R, bvk_period);
            const std::pair<int, std::array<int, 3>> key{
                jR.first, {R_folded.x, R_folded.y, R_folded.z}};
            auto &target = folded[i][key];
            if (target.empty())
                target = tensor.copy();
            else
                target += tensor;
        }
    return folded;
}
#endif

static void add_weighted_sigc_R(std::map<Vector3_Order<int>, Matz> &R_sigc_shift,
                                const Vector3_Order<int> &R_bvk,
                                const Matz &sigc,
                                const double weight)
{
    auto sigc_weighted = sigc.copy();
    sigc_weighted *= weight;
    const auto it = R_sigc_shift.find(R_bvk);
    if (it == R_sigc_shift.end())
    {
        R_sigc_shift.emplace(R_bvk, std::move(sigc_weighted));
    }
    else
    {
        it->second += sigc_weighted;
    }
}

static std::vector<int> collect_target_iks(
    const MpiCommHandler &comm_h,
    const std::map<int, std::map<int, std::map<int, ComplexMatrix>>> &wfc_target,
    const int n_kpts)
{
    std::vector<int> has_local(n_kpts, 0);
    std::vector<int> has_global(n_kpts, 0);

    for (const auto &spin_wfc : wfc_target)
    {
        for (const auto &spinor_wfc : spin_wfc.second)
        {
            for (const auto &k_wfc : spinor_wfc.second)
            {
                const int ik = k_wfc.first;
                if (ik >= 0 && ik < n_kpts) has_local[ik] = 1;
            }
        }
    }

    if (n_kpts > 0)
        comm_h.allreduce(has_local.data(), has_global.data(), n_kpts, MPI_MAX);

    std::vector<int> iks;
    for (int ik = 0; ik != n_kpts; ++ik)
    {
        if (has_global[ik]) iks.emplace_back(ik);
    }
    return iks;
}

static std::string make_sigc_ks_imagfreq_band_stem(const std::string &output_dir, const int index)
{
    std::ostringstream ss;
    ss << path_as_directory(output_dir) << "self_energy_omega_band_"
       << std::setfill('0') << std::setw(5) << index;
    return ss.str();
}

static std::vector<std::string> make_sigc_rf_filenames(
    const std::string &input_dir, const int ispin, const int ispinor_bra,
    const int ispinor_ket, const int n_spinor, const int iomega, const int myid)
{
    const auto dir = path_as_directory(input_dir);
    std::vector<std::string> names{
        rspace_matrix_filename(input_dir, "SigcRF", ispin, ispinor_bra, ispinor_ket, myid, iomega)};

    std::ostringstream ss;
    ss << dir << "SigcRF_ispin_" << std::setfill('0') << std::setw(2) << ispin
       << "_s_" << std::setw(1) << ispinor_bra << std::setw(1) << ispinor_ket
       << "_iomega_" << std::setfill('0') << std::setw(3) << iomega
       << "_myid_" << std::setfill('0') << std::setw(5) << myid << ".dat";
    names.emplace_back(ss.str());

    ss.str("");
    ss.clear();
    // Fallback sigc saved files
    ss << dir << "SigcRF_ispin_" << std::setfill('0') << std::setw(5) << ispin;
    if (n_spinor > 1)
    {
        ss << "_spinor_" << ispinor_bra << "_" << ispinor_ket;
    }
    ss << "_iomega_" << std::setfill('0') << std::setw(5) << iomega
       << "_myid_" << std::setfill('0') << std::setw(5) << myid << ".dat";
    names.emplace_back(ss.str());

    return names;
}

static int parse_sigc_rf_myid(const std::string &file_path, const bool indexed)
{
    const auto name = base_name(file_path);
    const auto tag = std::string{"_myid_"};
    const auto pos = name.rfind(tag);
    const auto suffix = std::string{indexed ? ".bin" : ".dat"};
    if (pos == std::string::npos || name.size() < suffix.size()
        || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
        return -1;

    const auto begin = pos + tag.size();
    const auto end = name.size() - suffix.size();
    if (begin >= end) return -1;

    int myid = 0;
    for (auto i = begin; i != end; ++i)
    {
        const char ch = name[i];
        if (ch < '0' || ch > '9') return -1;
        myid = myid * 10 + (ch - '0');
    }
    return myid;
}

static int discover_sigc_rf_nprocs_old(const std::string &input_dir, bool &indexed)
{
    // Prefer the new format as a set; never mix old and new shards.
    const auto files = discover_files_with_prefix(input_dir, "SigcRF_");
    indexed = std::any_of(files.begin(), files.end(),
                          [](const auto &fn) { return parse_sigc_rf_myid(fn, true) >= 0; });
    int myid_max = -1;
    for (const auto &file_path : files)
        myid_max = std::max(myid_max, parse_sigc_rf_myid(file_path, indexed));
    return myid_max + 1;
}

static int count_sigc_rf_files_for_rank(const int nfiles, const int nprocs, const int myid)
{
    const int count_base = nfiles / nprocs;
    const int count_extra = nfiles % nprocs;
    for (int iextra = 0; iextra != count_extra; ++iextra)
    {
        if (myid == iextra * nprocs / count_extra) return count_base + 1;
    }
    return count_base;
}

static std::pair<int, int> sigc_rf_file_range_for_rank(
    const int nfiles, const int nprocs, const int myid)
{
    int begin = 0;
    for (int rank = 0; rank != myid; ++rank)
    {
        begin += count_sigc_rf_files_for_rank(nfiles, nprocs, rank);
    }
    return {begin, begin + count_sigc_rf_files_for_rank(nfiles, nprocs, myid)};
}

static std::string find_sigc_rf_file(const std::string &input_dir, const int ispin,
                                     const int ispinor_bra, const int ispinor_ket,
                                     const int n_spinor, const int iomega, const int myid,
                                     const bool indexed, bool *found)
{
    const auto candidates = make_sigc_rf_filenames(
        input_dir, ispin, ispinor_bra, ispinor_ket, n_spinor, iomega, myid);
    for (const auto &candidate: candidates)
    {
        if (parse_sigc_rf_myid(candidate, indexed) >= 0 && file_exists(candidate))
        {
            require_readable_file(candidate);
            if (found != nullptr) *found = true;
            return candidate;
        }
    }
    if (found != nullptr) *found = false;
    return candidates[indexed ? 0 : 1];
}

static void read_exact(std::ifstream &ifs, void *dst, const std::streamsize n,
                       const std::string &fn)
{
    if (!ifs.read(static_cast<char *>(dst), n))
        throw LIBRPA_RUNTIME_ERROR("failed to read SigC checkpoint file: " + fn);
}

static void read_indexed_sigc(std::ifstream &ifs, const std::string &fn, const AtomicBasis &basis,
                              const PeriodicBoundaryData &pbc, const double expected_omega,
                              const int expected_nprocs, const int expected_myid,
                              const std::uint64_t expected_run_id,
                              ap_p_map<std::map<Vector3_Order<int>, Matz>> &blocks)
{
    const auto header = read_rspace_header(ifs, fn);
    if (header.kind != RspaceKind::SigcRF)
        throw LIBRPA_RUNTIME_ERROR("file is not a SigC checkpoint (wrong kind): " + fn);
    if (header.nprocs != expected_nprocs || header.myid != expected_myid)
        throw LIBRPA_RUNTIME_ERROR("SigC checkpoint rank information does not match its set: " + fn);
    if (header.run_id != expected_run_id)
        throw LIBRPA_RUNTIME_ERROR(
            "SigC checkpoint belongs to another run (leftover file in the directory?): " + fn);
    if (std::abs(*header.omega - expected_omega) > 1e-12 * std::max(1.0, std::abs(expected_omega)))
        throw LIBRPA_RUNTIME_ERROR("SigC checkpoint frequency mismatch: " + fn);
    if (header.dtype != 1)
        throw LIBRPA_RUNTIME_ERROR("SigC checkpoint requires complex<double> payloads: " + fn);
    const auto n_blocks = static_cast<std::size_t>(header.n_blocks);

    const auto table_start = ifs.tellg();
    ifs.seekg(0, std::ios::end);
    const auto file_end = ifs.tellg();
    const std::size_t record_bytes = 7 * sizeof(int) + sizeof(std::size_t);
    if (file_end < table_start ||
        n_blocks > static_cast<std::size_t>(file_end - table_start) / record_bytes)
        throw LIBRPA_RUNTIME_ERROR("truncated SigC checkpoint index: " + fn);
    const auto table_end = static_cast<std::size_t>(table_start) + n_blocks * record_bytes;
    ifs.seekg(table_start);
    std::vector<std::pair<std::size_t, std::size_t>> payloads;
    payloads.reserve(n_blocks);
    for (std::size_t idx = 0; idx != n_blocks; ++idx)
    {
        int dims[7];
        std::size_t offset;
        read_exact(ifs, dims, sizeof(dims), fn);
        read_exact(ifs, &offset, sizeof(offset), fn);
        const auto next_record = ifs.tellg();
        const int I = dims[3], J = dims[4];
        if (I < 0 || J < 0 || as_size(I) >= basis.n_atoms || as_size(J) >= basis.n_atoms)
            throw LIBRPA_RUNTIME_ERROR("SigC checkpoint atom index is out of range: " + fn);
        if (dims[5] != as_int(basis.get_atom_nb(I)) || dims[6] != as_int(basis.get_atom_nb(J)))
            throw LIBRPA_RUNTIME_ERROR("SigC checkpoint block size mismatch: " + fn);
        const auto nbytes = as_size(dims[5]) * as_size(dims[6]) * sizeof(cplxdb);
        if (offset < table_end || offset > static_cast<std::size_t>(file_end) ||
            nbytes > static_cast<std::size_t>(file_end) - offset)
            throw LIBRPA_RUNTIME_ERROR("SigC checkpoint payload is out of range: " + fn);
        payloads.emplace_back(offset, offset + nbytes);
        const Vector3_Order<int> R{dims[0], dims[1], dims[2]};
        // As in the legacy reader, reject blocks outside the current BvK cell set,
        // for example from a checkpoint of a different k-mesh.
        if (pbc.get_R_index(R) < 0)
            throw LIBRPA_RUNTIME_ERROR("SigC checkpoint R vector is not in the current R list: " +
                                       fn);
        auto &R_blocks = blocks[{I, J}];
        if (R_blocks.count(R)) throw LIBRPA_RUNTIME_ERROR("duplicate SigC checkpoint block: " + fn);
        Matz mat(dims[5], dims[6], MAJOR::ROW);
        ifs.seekg(static_cast<std::streamoff>(offset));
        read_exact(ifs, mat.ptr(), static_cast<std::streamsize>(nbytes), fn);
        R_blocks.emplace(R, std::move(mat));
        ifs.seekg(next_record);
    }
    // Two records must not share payload bytes; the regression backend rejects this as well.
    std::sort(payloads.begin(), payloads.end());
    for (std::size_t i = 1; i < payloads.size(); ++i)
        if (payloads[i - 1].second > payloads[i].first)
            throw LIBRPA_RUNTIME_ERROR("overlapping SigC checkpoint payloads: " + fn);
}

struct ThermalSigcGridMetadata
{
    double beta_ha_inv = 0.0;
    double chemical_potential_ha = 0.0;
    std::vector<int> fermionic_indices;
    bool collected_unique_blocks = false;
};

static ThermalSigcGridMetadata read_thermal_sigc_grid_metadata(const std::string &input_dir)
{
    const auto filename = path_as_directory(input_dir) + "Sigc_fermionic_grid.dat";
    std::ifstream input(filename);
    if (!input) throw LIBRPA_RUNTIME_ERROR("cannot open thermal Sigma grid file: " + filename);

    ThermalSigcGridMetadata metadata;
    bool has_beta = false;
    bool has_chemical_potential = false;
    int expected_ifreq = 0;
    std::string line;
    while (std::getline(input, line))
    {
        if (line.empty()) continue;
        if (line[0] == '#')
        {
            if (line.find("collected_unique_blocks true") != std::string::npos)
                metadata.collected_unique_blocks = true;

            std::istringstream header(line.substr(1));
            std::string key;
            double value = 0.0;
            if (!(header >> key >> value)) continue;
            if (key == "beta_ha_inv")
            {
                if (has_beta)
                    throw LIBRPA_RUNTIME_ERROR("duplicate beta in thermal Sigma grid: " + filename);
                metadata.beta_ha_inv = value;
                has_beta = true;
            }
            else if (key == "chemical_potential_ha")
            {
                if (has_chemical_potential)
                    throw LIBRPA_RUNTIME_ERROR(
                        "duplicate chemical potential in thermal Sigma grid: " + filename);
                metadata.chemical_potential_ha = value;
                has_chemical_potential = true;
            }
            continue;
        }

        std::istringstream row(line);
        int ifreq = -1;
        int fermionic_n = -1;
        double omega_ha = 0.0;
        std::string extra;
        if (!(row >> ifreq >> fermionic_n >> omega_ha) || (row >> extra) ||
            ifreq != expected_ifreq || fermionic_n < 0 || !std::isfinite(omega_ha))
            throw LIBRPA_RUNTIME_ERROR("invalid thermal Sigma grid row in: " + filename);
        if (!metadata.fermionic_indices.empty() && fermionic_n <= metadata.fermionic_indices.back())
            throw LIBRPA_RUNTIME_ERROR("fermionic labels must increase in thermal Sigma grid: " +
                                       filename);
        metadata.fermionic_indices.push_back(fermionic_n);
        ++expected_ifreq;
    }
    if (!input.eof())
        throw LIBRPA_RUNTIME_ERROR("failed while reading thermal Sigma grid file: " + filename);
    if (!has_beta || !has_chemical_potential || !std::isfinite(metadata.beta_ha_inv) ||
        metadata.beta_ha_inv <= 0.0 || !std::isfinite(metadata.chemical_potential_ha) ||
        metadata.fermionic_indices.empty())
        throw LIBRPA_RUNTIME_ERROR("incomplete thermal Sigma grid metadata in: " + filename);

    ThermalFrequencyGrid grid(metadata.beta_ha_inv, metadata.fermionic_indices, true);
    input.clear();
    input.seekg(0);
    while (std::getline(input, line))
    {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line);
        int ifreq = -1;
        int fermionic_n = -1;
        double omega_ha = 0.0;
        row >> ifreq >> fermionic_n >> omega_ha;
        const double expected_omega = grid.get_frequencies_ha().at(as_size(ifreq));
        const double tolerance =
            1e-12 * std::max({1.0, std::abs(omega_ha), std::abs(expected_omega)});
        if (std::abs(omega_ha - expected_omega) > tolerance)
            throw LIBRPA_RUNTIME_ERROR("Matsubara frequency disagrees with beta and label in: " +
                                       filename);
    }
    return metadata;
}

static bool use_symmetry_ibz_root_projection(const SymmetryContext &ctx,
                                             const PeriodicBoundaryData &pbc,
                                             const int n_target_kpoints,
                                             const int n_meanfield_kpoints)
{
    return ctx.available && !ctx.kstars.empty()
        && pbc.klist.size() < static_cast<std::size_t>(pbc.get_n_cells_bvk())
        && ctx.kstars.size() == static_cast<std::size_t>(n_meanfield_kpoints)
        && n_target_kpoints == n_meanfield_kpoints;
}

static std::map<std::pair<int, int>, std::set<std::array<int, 3>>>
convert_symmetry_irreducible_sector_to_libri_gw(
    const symmetry_irreducible_sector_t& irreducible_sector,
    const std::array<int, 3>& period)
{
    auto canonicalize_r = [&period](const std::array<int, 3>& r) {
        auto centered_mod = [](const int value, const int cell_period) {
            if (cell_period <= 0)
            {
                return value;
            }
            return (value % cell_period + 3 * cell_period / 2) % cell_period
                - cell_period / 2;
        };
        return std::array<int, 3>{centered_mod(r[0], period[0]),
                                  centered_mod(r[1], period[1]),
                                  centered_mod(r[2], period[2])};
    };

    std::map<std::pair<int, int>, std::set<std::array<int, 3>>> libri_sector;
    for (const auto& pair_Rs : irreducible_sector)
    {
        const std::pair<int, int> atom_pair{
            static_cast<int>(pair_Rs.first.first),
            static_cast<int>(pair_Rs.first.second)};
        for (const auto& r : pair_Rs.second)
        {
            libri_sector[atom_pair].insert(canonicalize_r(r));
        }
    }
    return libri_sector;
}

#ifdef LIBRPA_USE_LIBRI
template <typename Tdata>
static RI::Tensor<Tdata> convert_complex_matrix_to_libri_tensor_gw(
    const ComplexMatrix& matrix)
{
    RI::Tensor<Tdata> tensor(
        {static_cast<std::size_t>(matrix.nr), static_cast<std::size_t>(matrix.nc)});
    for (int row = 0; row != matrix.nr; ++row)
    {
        for (int col = 0; col != matrix.nc; ++col)
        {
            if constexpr (std::is_same<Tdata, std::complex<double>>::value)
            {
                tensor(row, col) = matrix(row, col);
            }
            else
            {
                tensor(row, col) = matrix(row, col).real();
            }
        }
    }
    return tensor;
}

template <typename Tdata>
static std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>>
restore_symmetry_ao_rspace_tensor_map_gw(
    const std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>>& tensors_ir,
    const SymmetryContext& symmetry_ctx,
    const symmetry_rspace_sector_stars_t& sector_stars,
    const AtomicBasis& atbasis_wfc)
{
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>> tensors_full;
    const auto wfc_layouts = atbasis_wfc.build_species_basis_layouts(symmetry_ctx.atom_to_type);
    for (const auto& i_entry : tensors_ir)
    {
        const auto ir_I = static_cast<atom_t>(i_entry.first);
        for (const auto& jr_entry : i_entry.second)
        {
            const auto ir_J = static_cast<atom_t>(jr_entry.first.first);
            const Vector3_Order<int> ir_R{
                jr_entry.first.second[0], jr_entry.first.second[1], jr_entry.first.second[2]};
            const auto pair_iter = sector_stars.find({ir_I, ir_J});
            if (pair_iter == sector_stars.end() || pair_iter->second.count(ir_R) == 0)
            {
                std::ostringstream oss;
                oss << "Failed to match a symmetry-filtered GW self-energy block with the"
                    << " irreducible-sector restore map for I=" << ir_I
                    << " J=" << ir_J << " R=(" << ir_R.x << "," << ir_R.y << ","
                    << ir_R.z << ")";
                throw std::runtime_error(oss.str());
            }

            const auto nao_I = atbasis_wfc.get_atom_nb(ir_I);
            const auto nao_J = atbasis_wfc.get_atom_nb(ir_J);
            const ComplexMatrix sigma_ir =
                convert_libri_tensor_to_complex_matrix(jr_entry.second, nao_I, nao_J);
            for (const auto& restore_member : pair_iter->second.at(ir_R))
            {
                // Self-energy is an AO operator, unlike the density-like blocks.
                const ComplexMatrix sigma_full = rotate_symmetry_rspace_operator_block(
                    symmetry_ctx, wfc_layouts, restore_member.isym, ir_I, ir_J, sigma_ir);
                auto& target = tensors_full[restore_member.full_atom_pair.first][{
                    static_cast<int>(restore_member.full_atom_pair.second),
                    {restore_member.full_R.x, restore_member.full_R.y, restore_member.full_R.z}}];
                if (!target.empty())
                {
                    throw std::runtime_error(
                        "Duplicate full-sector GW self-energy block appears during symmetry restore");
                }
                target = convert_complex_matrix_to_libri_tensor_gw<Tdata>(sigma_full);
            }
        }
    }
    return tensors_full;
}

//! Four-channel ztensor map set of a spinor two-point AO operator, channel-outermost.
using gw_spinor_ztensor_maps_t = std::array<
    std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<cplxdb>>>, 4>;

/*!
 * @brief Jointly restore the four spin channels of a spinor GW self-energy from
 * the symmetry irreducible sector (Phase 6).
 *
 * Thin LibRI-tensor wrapper around restore_symmetry_spinor_rspace_blocks:
 * converts each channel map to dense ComplexMatrix blocks, runs the
 * four-block (g, U_s, eta) kernel with key union and zero-fill, and converts
 * back. Called in the imaginary-time domain, before the tau -> i omega
 * transform, so antiunitary operations act as the plain Theta remap without
 * touching the fermionic frequency grid.
 */
static gw_spinor_ztensor_maps_t restore_symmetry_spinor_ao_rspace_tensor_map_gw(
    const gw_spinor_ztensor_maps_t& tensors_ir_channels,
    const SymmetryContext& symmetry_ctx,
    const symmetry_rspace_sector_stars_t& sector_stars,
    const AtomicBasis& atbasis_wfc)
{
    const auto wfc_layouts = atbasis_wfc.build_species_basis_layouts(symmetry_ctx.atom_to_type);
    std::vector<int> atom_nb(atbasis_wfc.n_atoms);
    for (std::size_t atom = 0; atom != atbasis_wfc.n_atoms; ++atom)
    {
        atom_nb[atom] = static_cast<int>(atbasis_wfc.get_atom_nb(static_cast<int>(atom)));
    }

    std::array<symmetry_rspace_block_map_t, 4> blocks_ir;
    for (std::size_t channel = 0; channel != 4; ++channel)
    {
        for (const auto& i_entry : tensors_ir_channels[channel])
        {
            const int nao_I = static_cast<int>(atbasis_wfc.get_atom_nb(i_entry.first));
            for (const auto& jr_entry : i_entry.second)
            {
                const int nao_J = static_cast<int>(atbasis_wfc.get_atom_nb(jr_entry.first.first));
                blocks_ir[channel][i_entry.first][jr_entry.first] =
                    convert_libri_tensor_to_complex_matrix(jr_entry.second, nao_I, nao_J);
            }
        }
    }

    auto blocks_full = restore_symmetry_spinor_rspace_blocks(
        blocks_ir, symmetry_ctx, sector_stars, wfc_layouts, atom_nb);

    gw_spinor_ztensor_maps_t tensors_full;
    for (std::size_t channel = 0; channel != 4; ++channel)
    {
        for (auto& i_entry : blocks_full[channel])
        {
            for (auto& jr_entry : i_entry.second)
            {
                tensors_full[channel][i_entry.first][jr_entry.first] =
                    convert_complex_matrix_to_libri_tensor_gw<cplxdb>(jr_entry.second);
            }
        }
    }
    return tensors_full;
}
#endif

template <typename T>
static bool is_effectively_zero_matrix(const matrix_m<T> &mat,
                                       const typename matrix_m<T>::real_t threshold = 1e-15)
{
    const auto data = mat.sptr();
    if (!data) return true;
    for (size_t i = 0; i != mat.size(); ++i)
    {
        if (std::abs((*data)[i]) > threshold) return false;
    }
    return true;
}

static void complete_hermitian_Wc_q_blocks(
    atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old &Wc_q)
{
    std::vector<atom_t> atoms_row;
    for (const auto &atom_i_pair : Wc_q) atoms_row.push_back(atom_i_pair.first);

    for (const auto atom_i : atoms_row)
    {
        std::vector<atom_t> atoms_col;
        for (const auto &atom_j_pair : Wc_q.at(atom_i))
            atoms_col.push_back(atom_j_pair.first);

        for (const auto atom_j : atoms_col)
        {
            for (const auto &q_block : Wc_q.at(atom_i).at(atom_j))
            {
                assert(q_block.second.major() == MAJOR::ROW);
                if (atom_i != atom_j)
                {
                    Wc_q[atom_j][atom_i][q_block.first] = q_block.second.get_transpose(true);
                }
                else
                {
                    auto hermitian_block = q_block.second;
                    hermitian_block =
                        (hermitian_block + hermitian_block.get_transpose(true)) * 0.5;
                    Wc_q[atom_i][atom_i][q_block.first] = hermitian_block;
                }
            }
        }
    }
}

static int wc_rf_checked_ifreq_end(const int start, const int end, const int n_freq)
{
    if (start < 0)
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_start must be non-negative");
    if (start >= n_freq)
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_start is outside the Wc frequency grid");
    if (end >= 0 && end <= start)
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_end must be negative or greater than ifreq_output_wc_start");
    const int checked_end = end < 0 ? n_freq : end;
    if (checked_end > n_freq)
        throw LIBRPA_RUNTIME_ERROR("ifreq_output_wc_end is outside the Wc frequency grid");
    return checked_end;
}

static void write_wc_rf_atom_blocks(
    const atom_mapping<std::map<Vector3_Order<int>, Matz>>::pair_t_old &Wc_R,
    const PeriodicBoundaryData &pbc, const std::string &output_dir, const int ifreq,
    const double freq)
{
    for (const auto &[I, J_RWc] : Wc_R)
    {
        for (const auto &[J, R_Wc] : J_RWc)
        {
            for (const auto &[R, Wc] : R_Wc)
            {
                const auto iR = pbc.get_R_index(R);
                std::ostringstream ss;
                std::string info = "Wc at iR " + std::to_string(iR) + " ( " + std::to_string(R.x) +
                                   " " + std::to_string(R.y) + " " + std::to_string(R.z) +
                                   " ) and ifreq " + std::to_string(ifreq) + " ( " +
                                   std::to_string(freq) + " a.u. )";
                ss << path_as_directory(output_dir)
                   << "Wc_Mu_" << I << "_Nu_" << J
                   << "_iR_" << iR
                   << "_ifreq_" << ifreq << ".mtx";
                print_matrix_mm_file(Wc, ss.str(), info, 1e-10);
            }
        }
    }
}

static void write_wc_rf_full_matrix_from_atom_blocks(
    const atom_mapping<std::map<Vector3_Order<int>, Matz>>::pair_t_old &Wc_R,
    const AtomicBasis &atbasis_abf, const ArrayDesc &ad_Wc,
    const PeriodicBoundaryData &pbc, const std::string &output_dir, const int ifreq,
    const double freq)
{
    // Hermitian completion keeps the transposed atom block on the same rank
    // as its source. That rank need not own its BLACS matrix elements.
    // Elect one source per block (also handles replicated symmetry output),
    // then redistribute with the same communicator as the output descriptor.
    const int nat = as_int(atbasis_abf.n_atoms);
    std::vector<int> owners(nat * nat, ad_Wc.nprocs());
    for (const auto &[I, J_RWc] : Wc_R)
        for (const auto &[J, R_Wc] : J_RWc)
            if (!R_Wc.empty()) owners[I * nat + J] = ad_Wc.myid();
    MPI_Allreduce(MPI_IN_PLACE, owners.data(), as_int(owners.size()), MPI_INT,
                  MPI_MIN, ad_Wc.comm());
    std::map<int, std::set<atpair_t>> map_proc_IJs;
    for (int I = 0; I < nat; ++I)
        for (int J = 0; J < nat; ++J)
            if (owners[I * nat + J] < ad_Wc.nprocs())
                map_proc_IJs[owners[I * nat + J]].insert({I, J});
    IndexScheduler sched;
    sched.init(map_proc_IJs, atbasis_abf, atbasis_abf, ad_Wc, false);

    for (const auto &R : pbc.Rlist)
    {
        Matz Wc(ad_Wc.m_loc(), ad_Wc.n_loc(), MAJOR::COL);
        Wc.zero_out();
        ap_p_map<Matz> blocks;
        for (const auto &[I, J] : sched.atpairs)
        {
            const auto &R_Wc = Wc_R.at(I).at(J);
            const auto it = R_Wc.find(R);
            auto &block = blocks[{I, J}];
            if (it != R_Wc.end()) block = it->second.copy();
            else block = Matz(atbasis_abf[I], atbasis_abf[J], MAJOR::COL);
            block.swap_to_col_major();
        }
        fill_local_mat_from_ap_dist_scheduler(Wc, blocks, sched,
                                              atbasis_abf, atbasis_abf, ad_Wc);

        const auto iR = pbc.get_R_index(R);
        std::stringstream ss;
        std::string info = "Wc at iR " + std::to_string(iR) + " ( " + std::to_string(R.x) +
                           " " + std::to_string(R.y) + " " + std::to_string(R.z) +
                           " ) and ifreq " + std::to_string(ifreq) + " ( " +
                           std::to_string(freq) + " a.u. )";
        ss << path_as_directory(output_dir)
           << "Wc_iR_" << iR << "_ifreq_" << ifreq << ".mtx";
        print_matrix_mm_file_parallel(ss.str(), Wc, ad_Wc, info, 1e-10);
    }
}

static void write_sigc_nao_kf_matrix(const Matz &mat, const ArrayDesc &desc,
                                     const std::string &output_dir, const std::string &source,
                                     const int ispin, const int ispinor_bra,
                                     const int ispinor_ket, const int n_spinor,
                                     const int ik, const int ifreq)
{
    std::ostringstream ss;
    ss << path_as_directory(output_dir) << "SigcKF_" << source
       << "_ispin_" << ispin;
    if (n_spinor > 1)
    {
        ss << "_spinor_" << ispinor_bra << "_" << ispinor_ket;
    }
    ss << "_ik_" << ik << "_ifreq_" << ifreq << ".bin";
    write_matrix_binary_parallel(mat, desc, ss.str());
}

G0W0::G0W0(const MeanField &mf_in, const AtomicBasis &atbasis_wfc_in,
           const PeriodicBoundaryData &pbc_in, const SymmetryContext &symmetry_context_in,
           const TFGrids &tfg_in, const KPointBlacsParallelContext &kblacs_ctxt_in,
           const KPointBlacsParallelContext &band_kblacs_ctxt_in, const ArrayDesc &desc_wfc_in,
           const ArrayDesc &desc_band_wfc_in, bool is_eigvec_k_distributed,
           const bool use_symmetry_context_in, const SymmetryQPointView *screening_qpoint_view)
    : mf(mf_in),
      desc_wfc(desc_wfc_in),
      desc_band_wfc(desc_band_wfc_in),
      atbasis_wfc(atbasis_wfc_in),
      pbc(pbc_in),
      symmetry_context(symmetry_context_in),
      use_symmetry_context(use_symmetry_context_in),
      qpoint_view(
          screening_qpoint_view != nullptr
              ? *screening_qpoint_view
              : build_symmetry_qpoint_view(symmetry_context_in, pbc_in, use_symmetry_context_in)),
      tfg(tfg_in),
      comm_h(kblacs_ctxt_in.comm_global_h),
      kblacs_ctxt(kblacs_ctxt_in),
      band_kblacs_ctxt(band_kblacs_ctxt_in)
{
    comm_h.check_initialized();

    is_eigvec_k_distributed_ = is_eigvec_k_distributed;
    is_rspace_built_ = false;
    is_kspace_built_ = false;
    output_sigc_ks_kf_band_index_ = 0;
    sigc_kspace_source_.clear();

    // Public runtime options
    libri_threshold_C = 0.0;
    libri_threshold_Wc = 0.0;
    libri_threshold_G = 0.0;
    output_dir = "./";  // POSIX
    output_sigc_ks_mat_kf = false;
    output_sigc_ks_kf = false;
    istate_output_mat_start = 0;
    istate_output_mat_end = -1;
    output_sigc_mat_kf = false;
    output_sigc_mat_rt = false;
    output_sigc_mat_rf = false;
    output_wc_rf = false;
    output_wc_rf_atom_pair = false;
    ifreq_output_wc_start = 0;
    ifreq_output_wc_end = -1;
}

void G0W0::reset_rspace()
{
    sigc_is_f_IJ_R.clear();
    is_rspace_built_ = false;
    is_thermal_sigc_ = false;
    sigc_beta_ha_inv_ = 0.0;
    sigc_chemical_potential_ha_ = 0.0;
    sigc_frequency_nodes_.clear();
    sigc_fermionic_indices_.clear();
}

void G0W0::reset_kspace()
{
    sigc_is_ik_f_KS.clear(); sigc_diag_is_ik_f_KS.clear(); is_kspace_built_ = false;
    sigc_kspace_source_.clear();
}

std::vector<double> G0W0::get_sigc_frequency_nodes() const
{
    return is_thermal_sigc_ ? sigc_frequency_nodes_ : tfg.get_freq_nodes();
}

int G0W0::get_sigc_frequency_index(const double frequency) const
{
    if (!is_thermal_sigc_) return tfg.get_freq_index(frequency);
    const auto it =
        std::lower_bound(sigc_frequency_nodes_.begin(), sigc_frequency_nodes_.end(), frequency);
    if (!std::isfinite(frequency) || it == sigc_frequency_nodes_.end() || *it != frequency)
        throw LIBRPA_RUNTIME_ERROR("frequency not found on the positive fermionic Sigma grid");
    return static_cast<int>(std::distance(sigc_frequency_nodes_.begin(), it));
}

void G0W0::set_thermal_sigc(ThermalSigcRspace result)
{
    const auto &grid = result.fermionic_grid;
    const double beta = grid.get_beta_ha_inv();
    const auto &labels = grid.get_indices();
    const auto &frequencies = grid.get_frequencies_ha();
    const auto collective_check = [&](const auto &check)
    {
        std::string message;
        try
        {
            check();
        }
        catch (const std::exception &error)
        {
            message = error.what();
        }
        int failed = !message.empty();
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm_h.comm);
        if (failed)
            throw std::invalid_argument(
                "thermal Sigma import: " +
                (message.empty() ? "invalid input on another rank" : message));
    };

    std::map<int, double> signed_frequencies;
    collective_check(
        [&]
        {
            const auto &fd = mf.get_fermi_dirac_reference();
            if (!fd.enabled || !std::isfinite(fd.kbt_ha) || fd.kbt_ha <= 0.0 ||
                !std::isfinite(beta * fd.kbt_ha) || std::abs(beta * fd.kbt_ha - 1.0) > 1e-10)
                throw std::invalid_argument("positive finite beta does not match the FD reference");
            if (!grid.is_fermionic())
                throw std::invalid_argument("requires a fermionic frequency grid");
            if (!std::isfinite(result.chemical_potential_ha) ||
                !std::isfinite(fd.chemical_potential_ha))
                throw std::invalid_argument("requires a finite FD chemical potential");
            validate_fermi_dirac_chemical_potential(fd, result.chemical_potential_ha);
            validate_fermi_dirac_chemical_potential(fd, mf.get_efermi());
            const int n_spinor = mf.get_n_spinor();
            if (n_spinor != 1 && !(n_spinor == 2 && mf.get_n_spins() == 1))
                throw std::invalid_argument(
                    "requires scalar spin or SOC (n_spins=1, n_spinor=2)");
            // Spatially reduced contractions have already restored full AO/R
            // blocks; the import and its ordinary distributed sum are unchanged.
            if (use_symmetry_context && pbc.klist.size() < pbc.klist_full.size() &&
                (!symmetry_context.available ||
                 symmetry_context.kstars.size() != static_cast<std::size_t>(mf.get_n_kpoints()) ||
                 symmetry_context.count_kstar_members() !=
                     static_cast<std::size_t>(pbc.get_n_cells_bvk())))
                throw std::invalid_argument(
                    "self-energy symmetry import requires complete SCF k-star metadata");
            if (mf.get_n_spins() <= 0 || atbasis_wfc.n_atoms == 0 ||
                atbasis_wfc.nb_total != mf.get_n_aos())
                throw std::invalid_argument("invalid AO/spin dimensions");
            if (labels.empty() || labels.size() != frequencies.size() ||
                labels.size() > std::size_t(std::numeric_limits<int>::max()))
                throw std::invalid_argument("requires nonempty signed fermionic labels");
            bool has_positive = false;
            for (std::size_t i = 0; i < labels.size(); ++i)
            {
                signed_frequencies.emplace(labels[i], frequencies[i]);
                has_positive = has_positive || labels[i] >= 0;
            }
            if (!has_positive)
                throw std::invalid_argument("requires at least one positive fermionic sample");
            const auto validate_freq_blocks =
                [&](const std::map<int, ap_p_map<std::map<Vector3_Order<int>, Matz>>> &samples)
            {
                for (const auto &[n, pairs] : samples)
                {
                    if (signed_frequencies.count(n) == 0)
                        throw std::invalid_argument("sample label is not on the supplied grid");
                    for (const auto &[ij, cells] : pairs)
                    {
                        if (ij.first >= atbasis_wfc.n_atoms || ij.second >= atbasis_wfc.n_atoms)
                            throw std::invalid_argument("atom index is out of range");
                        const auto ni = atbasis_wfc.get_atom_nb(ij.first);
                        const auto nj = atbasis_wfc.get_atom_nb(ij.second);
                        for (const auto &[r, block] : cells)
                        {
                            if (pbc.get_R_index(r) < 0)
                                throw std::invalid_argument("R is not on the SCF BvK grid");
                            if (ni == 0 || nj == 0 || block.nr() != ni || block.nc() != nj ||
                                block.size() != ni * nj || !block.sptr() ||
                                block.sptr()->size() != ni * nj ||
                                (block.major() != MAJOR::ROW && block.major() != MAJOR::COL))
                                throw std::invalid_argument("invalid atom-local AO block storage");
                            for (std::size_t i = 0; i < block.size(); ++i)
                                if (!std::isfinite(block.ptr()[i].real()) ||
                                    !std::isfinite(block.ptr()[i].imag()))
                                    throw std::invalid_argument("nonfinite signed Sigma sample");
                        }
                    }
                }
            };
            if (n_spinor == 1)
            {
                if (!result.spinor_blocks.empty())
                    throw std::invalid_argument(
                        "scalar thermal Sigma must not contain spinor blocks");
                for (const auto &[spin, samples] : result.blocks)
                {
                    if (spin < 0 || spin >= mf.get_n_spins())
                        throw std::invalid_argument("spin index is out of range");
                    validate_freq_blocks(samples);
                }
            }
            else
            {
                if (!result.blocks.empty())
                    throw std::invalid_argument("spinor thermal Sigma must use spinor_blocks");
                for (const auto &[spin, bra_map] : result.spinor_blocks)
                {
                    if (spin < 0 || spin >= mf.get_n_spins())
                        throw std::invalid_argument("spin index is out of range");
                    for (const auto &[is1, ket_map] : bra_map)
                    {
                        if (is1 < 0 || is1 >= n_spinor)
                            throw std::invalid_argument("spinor bra index is out of range");
                        for (const auto &[is2, samples] : ket_map)
                        {
                            if (is2 < 0 || is2 >= n_spinor)
                                throw std::invalid_argument("spinor ket index is out of range");
                            validate_freq_blocks(samples);
                        }
                    }
                }
            }
        });

    // Metadata must agree before rank-local sparse blocks enter projection collectives.
    const int local_shape[]{mf.get_n_spins(), mf.get_n_spinor(), mf.get_n_aos(),
                            as_int(atbasis_wfc.n_atoms), as_int(labels.size())};
    int root_shape[5];
    std::copy(local_shape, local_shape + 5, root_shape);
    MPI_Bcast(root_shape, 5, MPI_INT, 0, comm_h.comm);
    collective_check(
        [&]
        {
            if (!std::equal(local_shape, local_shape + 5, root_shape))
                throw std::invalid_argument("basis/spin/grid dimensions differ across ranks");
        });
    const double local_metadata[]{
        beta, result.chemical_potential_ha, mf.get_fermi_dirac_reference().kbt_ha,
        mf.get_fermi_dirac_reference().chemical_potential_ha, mf.get_efermi()};
    double root_metadata[5];
    std::copy(local_metadata, local_metadata + 5, root_metadata);
    MPI_Bcast(root_metadata, 5, MPI_DOUBLE, 0, comm_h.comm);
    auto root_labels = labels;
    MPI_Bcast(root_labels.data(), root_shape[4], MPI_INT, 0, comm_h.comm);
    auto root_frequencies = frequencies;
    MPI_Bcast(root_frequencies.data(), root_shape[4], MPI_DOUBLE, 0, comm_h.comm);
    std::vector<int> atom_sizes;
    for (std::size_t i = 0; i < atbasis_wfc.n_atoms; ++i)
        atom_sizes.push_back(as_int(atbasis_wfc.get_atom_nb(i)));
    auto root_atom_sizes = atom_sizes;
    MPI_Bcast(root_atom_sizes.data(), root_shape[3], MPI_INT, 0, comm_h.comm);
    collective_check(
        [&]
        {
            if (!std::equal(local_metadata, local_metadata + 5, root_metadata) ||
                root_labels != labels || root_frequencies != frequencies ||
                root_atom_sizes != atom_sizes)
                throw std::invalid_argument(
                    "FD metadata, labels or atom-local sizes differ across ranks");
        });

    SigcRspaceMap imported;
    std::vector<double> positive_nodes;
    std::vector<int> positive_labels;
    collective_check(
        [&]
        {
            const int n_spinor = mf.get_n_spinor();
            for (const auto &[n, omega] : signed_frequencies)
            {
                if (n < 0) continue;
                positive_nodes.push_back(omega);
                positive_labels.push_back(n);
                for (int spin = 0; spin < mf.get_n_spins(); ++spin)
                {
                    if (n_spinor == 1)
                    {
                        auto &destination = imported[spin][0][0][omega];
                        const auto source_spin = result.blocks.find(spin);
                        if (source_spin == result.blocks.end()) continue;
                        const auto source_frequency = source_spin->second.find(n);
                        if (source_frequency == source_spin->second.end()) continue;
                        for (const auto &[ij, cells] : source_frequency->second)
                            for (const auto &[r, block] : cells)
                            {
                                // LibRI projection wraps row-major buffers. Detach shared Matz data.
                                auto copied = block.copy();
                                copied.swap_to_row_major();
                                destination[ij].emplace(r, std::move(copied));
                            }
                    }
                    else
                    {
                        const auto source_spin = result.spinor_blocks.find(spin);
                        for (int is1 = 0; is1 < n_spinor; ++is1)
                            for (int is2 = 0; is2 < n_spinor; ++is2)
                            {
                                auto &destination = imported[spin][is1][is2][omega];
                                if (source_spin == result.spinor_blocks.end()) continue;
                                const auto source_bra = source_spin->second.find(is1);
                                if (source_bra == source_spin->second.end()) continue;
                                const auto source_ket = source_bra->second.find(is2);
                                if (source_ket == source_bra->second.end()) continue;
                                const auto source_frequency = source_ket->second.find(n);
                                if (source_frequency == source_ket->second.end()) continue;
                                for (const auto &[ij, cells] : source_frequency->second)
                                    for (const auto &[r, block] : cells)
                                    {
                                        auto copied = block.copy();
                                        copied.swap_to_row_major();
                                        destination[ij].emplace(r, std::move(copied));
                                    }
                            }
                    }
                }
            }
        });

    sigc_is_f_IJ_R = std::move(imported);
    sigc_frequency_nodes_ = std::move(positive_nodes);
    sigc_fermionic_indices_ = std::move(positive_labels);
    sigc_beta_ha_inv_ = beta;
    sigc_chemical_potential_ha_ = result.chemical_potential_ha;
    is_thermal_sigc_ = true;
    is_rspace_built_ = true;
    reset_kspace();
    global::lib_printf_root(
        "Imported Sigma on %zu independent positive fermionic frequencies "
        "(beta=%.17g Ha^-1, mu=%.17g Ha); bosonic W grid unchanged.\n",
        sigc_frequency_nodes_.size(), sigc_beta_ha_inv_, sigc_chemical_potential_ha_);
    if (output_sigc_mat_rf)
    {
        collect_sigc_rf_output_shards();
        write_sigc_rf_output_files();
    }
}

void G0W0::write_sigc_frequency_grid(const std::string &directory,
                                     const bool collected_unique_blocks) const
{
    if (!is_thermal_sigc_) return;
    const auto filename = path_as_directory(directory) + "Sigc_fermionic_grid.dat";
    int file_ok = 1;
    if (comm_h.is_root())
    {
        std::ofstream output(filename);
        output << "# Independent positive fermionic Sigma grid; not the bosonic W grid\n"
               << "# SigcRF storage: "
               << (collected_unique_blocks ? "collected_unique_blocks true"
                                           : "not exported by this output path")
               << '\n'
               << std::setprecision(17) << "# beta_ha_inv " << sigc_beta_ha_inv_ << '\n'
               << "# chemical_potential_ha " << sigc_chemical_potential_ha_ << '\n'
               << "# ifreq fermionic_n omega_ha\n";
        for (std::size_t i = 0; i < sigc_frequency_nodes_.size(); ++i)
            output << i << ' ' << sigc_fermionic_indices_[i] << ' ' << sigc_frequency_nodes_[i]
                   << '\n';
        output.close();
        file_ok = output.good();
    }
    comm_h.bcast(&file_ok, 1, 0);
    if (!file_ok)
        throw LIBRPA_RUNTIME_ERROR("failed to write thermal Sigma grid file: " + filename);
}

void G0W0::read_thermal_sigc(const std::string &input_dir)
{
    ThermalSigcGridMetadata metadata;
    std::string metadata_error;
    try
    {
        metadata = read_thermal_sigc_grid_metadata(input_dir);
    }
    catch (const std::exception &error)
    {
        metadata_error = error.what();
    }
    int metadata_invalid = !metadata_error.empty();
    MPI_Allreduce(MPI_IN_PLACE, &metadata_invalid, 1, MPI_INT, MPI_MAX, comm_h.comm);
    if (metadata_invalid)
        throw LIBRPA_RUNTIME_ERROR(
            "invalid thermal Sigma restart metadata: " +
            (metadata_error.empty() ? "invalid on another rank" : metadata_error));

    bool indexed = false;
    int nprocs_old = discover_sigc_rf_nprocs_old(input_dir, indexed);
    if (nprocs_old == 0)
        throw LIBRPA_RUNTIME_ERROR("no SigC checkpoint files found in: " +
                                   path_as_directory(input_dir));
    const int n_spinor = mf.get_n_spinor();
    std::uint64_t run_id_old = 0;
    if (indexed)
    {
        const int nprocs_named = nprocs_old;
        int header_ok = 0;
        std::string header_error;
        int info[2] = {0, 0};
        std::uint64_t run_id = 0;
        if (comm_h.is_root())
        {
            const auto fn0 =
                make_sigc_rf_filenames(input_dir, 0, 0, 0, n_spinor, 0, 0).front();
            try
            {
                if (!file_exists(fn0))
                    throw LIBRPA_RUNTIME_ERROR("missing SigC checkpoint file: " + fn0);
                std::ifstream ifs0(fn0, std::ios::binary);
                if (!ifs0) throw LIBRPA_RUNTIME_ERROR("cannot open SigC checkpoint file: " + fn0);
                const auto header0 = read_rspace_header(ifs0, fn0);
                if (header0.kind != RspaceKind::SigcRF || header0.myid != 0)
                    throw LIBRPA_RUNTIME_ERROR("unexpected header of SigC checkpoint file: " + fn0);
                if (header0.nprocs > nprocs_named)
                    throw LIBRPA_RUNTIME_ERROR(
                        "SigC checkpoint was written by " + std::to_string(header0.nprocs) +
                        " ranks, but the directory has files of only " +
                        std::to_string(nprocs_named) + " ranks: " + path_as_directory(input_dir));
                info[0] = header0.nprocs;
                run_id = header0.run_id;
                header_ok = 1;
            }
            catch (const std::exception &e)
            {
                header_error = e.what();
            }
        }
        info[1] = header_ok;
        MPI_Bcast(info, 2, MPI_INT, 0, comm_h.comm);
        MPI_Bcast(&run_id, 1, MPI_UINT64_T, 0, comm_h.comm);
        if (!info[1])
        {
            if (comm_h.is_root()) global::ofs_myid << header_error << std::endl;
            throw LIBRPA_RUNTIME_ERROR("invalid SigC checkpoint header: " +
                                       (comm_h.is_root() ? header_error : std::string("see rank 0")));
        }
        nprocs_old = info[0];
        run_id_old = run_id;
    }
    if (!metadata.collected_unique_blocks && nprocs_old != 1)
        throw LIBRPA_RUNTIME_ERROR(
            "legacy thermal SigcRF checkpoint lacks collected ownership metadata and was "
            "written by more than one MPI rank");

    const auto myid_old_range =
        sigc_rf_file_range_for_rank(nprocs_old, comm_h.nprocs, comm_h.myid);
    int missing_file_local = 0;
    std::string missing_file;
    for (int ispin = 0; ispin != mf.get_n_spins(); ++ispin)
        for (int ispinor_bra = 0; ispinor_bra != n_spinor; ++ispinor_bra)
            for (int ispinor_ket = 0; ispinor_ket != n_spinor; ++ispinor_ket)
                for (std::size_t iomega = 0; iomega != metadata.fermionic_indices.size(); ++iomega)
                    for (int myid_old = myid_old_range.first; myid_old != myid_old_range.second;
                         ++myid_old)
                    {
                        bool found = false;
                        const auto filename =
                            find_sigc_rf_file(input_dir, ispin, ispinor_bra, ispinor_ket, n_spinor,
                                              as_int(iomega), myid_old, indexed, &found);
                        if (!found)
                        {
                            missing_file_local = 1;
                            if (missing_file.empty()) missing_file = filename;
                        }
                    }
    int missing_file_any = 0;
    comm_h.allreduce(&missing_file_local, &missing_file_any, 1, MPI_MAX);
    if (missing_file_any)
    {
        if (missing_file_local)
            global::ofs_myid << "Missing thermal SigC checkpoint file: " << missing_file
                             << std::endl;
        throw LIBRPA_RUNTIME_ERROR("missing thermal SigC checkpoint file(s) in: " +
                                   path_as_directory(input_dir));
    }

    ThermalSigcRspace result{
        ThermalFrequencyGrid(metadata.beta_ha_inv, metadata.fermionic_indices, true),
        {},
        metadata.chemical_potential_ha};
    for (int ispin = 0; ispin != mf.get_n_spins(); ++ispin)
        for (int ispinor_bra = 0; ispinor_bra != n_spinor; ++ispinor_bra)
            for (int ispinor_ket = 0; ispinor_ket != n_spinor; ++ispinor_ket)
                for (std::size_t iomega = 0; iomega != metadata.fermionic_indices.size(); ++iomega)
                    for (int myid_old = myid_old_range.first; myid_old != myid_old_range.second;
                         ++myid_old)
                    {
                        const auto filename =
                            find_sigc_rf_file(input_dir, ispin, ispinor_bra, ispinor_ket, n_spinor,
                                              as_int(iomega), myid_old, indexed, nullptr);
                        std::ifstream input(filename, std::ios::binary);
                        if (!input)
                            throw LIBRPA_RUNTIME_ERROR(
                                "cannot open thermal SigC checkpoint file: " + filename);

                        const int fermionic_n = metadata.fermionic_indices[iomega];
                        auto &target_blocks =
                            (n_spinor == 2)
                                ? result.spinor_blocks[ispin][ispinor_bra][ispinor_ket][fermionic_n]
                                : result.blocks[ispin][fermionic_n];
                        if (indexed)
                        {
                            const double omega = result.fermionic_grid.get_frequencies_ha().at(iomega);
                            read_indexed_sigc(
                                input, filename, atbasis_wfc, pbc, omega, nprocs_old,
                                myid_old, run_id_old, target_blocks);
                            continue;
                        }
                        size_t n_blocks = 0;
                        read_exact(input, &n_blocks, sizeof(n_blocks), filename);
                        for (size_t iblock = 0; iblock != n_blocks; ++iblock)
                        {
                            size_t dims[5];
                            read_exact(input, dims, sizeof(dims), filename);
                            if (dims[0] >= pbc.Rlist.size())
                                throw LIBRPA_RUNTIME_ERROR(
                                    "thermal SigC checkpoint R index is out of range: " + filename);
                            if (dims[1] >= atbasis_wfc.n_atoms || dims[2] >= atbasis_wfc.n_atoms)
                                throw LIBRPA_RUNTIME_ERROR(
                                    "thermal SigC checkpoint atom index is out of range: " +
                                    filename);

                            const int I = as_int(dims[1]);
                            const int J = as_int(dims[2]);
                            const auto n_I = atbasis_wfc.get_atom_nb(I);
                            const auto n_J = atbasis_wfc.get_atom_nb(J);
                            if (dims[3] != n_I || dims[4] != n_J)
                                throw LIBRPA_RUNTIME_ERROR(
                                    "thermal SigC checkpoint block size mismatch: " + filename);

                            Matz sigc(as_int(n_I), as_int(n_J), MAJOR::ROW);
                            read_exact(input, sigc.ptr(),
                                       static_cast<std::streamsize>(n_I * n_J * sizeof(cplxdb)),
                                       filename);
                            const auto inserted = target_blocks[{I, J}].emplace(
                                pbc.Rlist[dims[0]], std::move(sigc));
                            if (!inserted.second)
                                throw LIBRPA_RUNTIME_ERROR(
                                    "duplicate thermal SigC block in checkpoint: " + filename);
                        }
                    }

    set_thermal_sigc(std::move(result));
    global::lib_printf_root(
        "Finished reading thermal real-space imaginary-frequency NAO sigma_c matrices from %s\n",
        path_as_directory(input_dir).c_str());
}

void G0W0::read_sigc(const std::string &input_dir)
{
    const int local_has_thermal_grid =
        file_exists(path_as_directory(input_dir) + "Sigc_fermionic_grid.dat") ? 1 : 0;
    int has_thermal_grid = 0;
    MPI_Allreduce(&local_has_thermal_grid, &has_thermal_grid, 1, MPI_INT, MPI_MAX, comm_h.comm);
    if (has_thermal_grid)
    {
        read_thermal_sigc(input_dir);
        return;
    }
    if (is_thermal_sigc_ || mf.get_fermi_dirac_reference().enabled ||
        tfg.get_finite_beta_ha_inv() > 0.0)
        throw LIBRPA_RUNTIME_ERROR(
            "thermal Sigma restart requires Sigc_fermionic_grid.dat and collected SigcRF files");

    reset_rspace();
    reset_kspace();

    global::lib_printf_root("Reading real-space imaginary-frequency NAO sigma_c matrices from %s\n",
                            path_as_directory(input_dir).c_str());
    global::profiler.start("g0w0_read_sigc(R,iw) in NAO");

    bool indexed = false;
    // Number of ranks suggested by the file names; for legacy files this is the rank count.
    int nprocs_old = discover_sigc_rf_nprocs_old(input_dir, indexed);
    if (nprocs_old == 0)
        throw LIBRPA_RUNTIME_ERROR("no SigC checkpoint files found in: " + path_as_directory(input_dir));
    const int n_spinor = mf.get_n_spinor();
    std::uint64_t run_id_old = 0;
    if (!indexed)
        global::lib_printf_root(
            LIBRPA_VERBOSE_WARN,
            "Warning: legacy SigcRF .dat checkpoints are deprecated and will be removed in a "
            "future release. Reading is still supported; new checkpoints use the .bin format.\n");
    else
    {
        // The header of the first file defines the set of files of the run: the number of
        // ranks and the run identifier. File names alone cannot tell leftovers of an
        // earlier run from this one. Rank 0 reads it and shares the result.
        const int nprocs_named = nprocs_old;
        int header_ok = 0;
        std::string header_error;
        int info[2] = {0, 0};
        std::uint64_t run_id = 0;
        if (comm_h.is_root())
        {
            const auto fn0 =
                make_sigc_rf_filenames(input_dir, 0, 0, 0, n_spinor, 0, 0).front();
            try
            {
                if (!file_exists(fn0))
                    throw LIBRPA_RUNTIME_ERROR("missing SigC checkpoint file: " + fn0);
                std::ifstream ifs0(fn0, std::ios::binary);
                if (!ifs0) throw LIBRPA_RUNTIME_ERROR("cannot open SigC checkpoint file: " + fn0);
                const auto header0 = read_rspace_header(ifs0, fn0);
                if (header0.kind != RspaceKind::SigcRF || header0.myid != 0)
                    throw LIBRPA_RUNTIME_ERROR("unexpected header of SigC checkpoint file: " + fn0);
                // Files of ranks up to nprocs - 1 must all be present among the names.
                if (header0.nprocs > nprocs_named)
                    throw LIBRPA_RUNTIME_ERROR(
                        "SigC checkpoint was written by " + std::to_string(header0.nprocs) +
                        " ranks, but the directory has files of only " +
                        std::to_string(nprocs_named) + " ranks: " + path_as_directory(input_dir));
                info[0] = header0.nprocs;
                run_id = header0.run_id;
                header_ok = 1;
            }
            catch (const std::exception &e)
            {
                header_error = e.what();
            }
        }
        info[1] = header_ok;
        MPI_Bcast(info, 2, MPI_INT, 0, comm_h.comm);
        MPI_Bcast(&run_id, 1, MPI_UINT64_T, 0, comm_h.comm);
        if (!info[1])
        {
            if (comm_h.is_root()) global::ofs_myid << header_error << std::endl;
            throw LIBRPA_RUNTIME_ERROR("invalid SigC checkpoint header: " +
                                       (comm_h.is_root() ? header_error : std::string("see rank 0")));
        }
        nprocs_old = info[0];
        run_id_old = run_id;
        if (nprocs_named > nprocs_old)
            global::lib_printf_root(
                LIBRPA_VERBOSE_WARN,
                "Warning: ignoring SigcRF files of ranks %d and above; the checkpoint in %s was "
                "written by %d rank(s).\n",
                nprocs_old, path_as_directory(input_dir).c_str(), nprocs_old);
    }

    const auto myid_old_range = sigc_rf_file_range_for_rank(
        nprocs_old, comm_h.nprocs, comm_h.myid);
    const int myid_old_begin = myid_old_range.first;
    const int myid_old_end = myid_old_range.second;
    global::lib_printf_root("Detected SigcRF files from %d MPI rank(s); current job has %d rank(s).\n",
                            nprocs_old, comm_h.nprocs);

    int missing_file_local = 0;
    std::string missing_file;
    for (int ispin = 0; ispin != mf.get_n_spins(); ++ispin)
    {
        for (int ispinor_bra = 0; ispinor_bra != n_spinor; ++ispinor_bra)
        {
            for (int ispinor_ket = 0; ispinor_ket != n_spinor; ++ispinor_ket)
            {
                for (size_t iomega = 0; iomega != get_sigc_frequency_nodes().size(); ++iomega)
                {
                    for (int myid_old = myid_old_begin; myid_old != myid_old_end; ++myid_old)
                    {
                        bool found = false;
                        const auto fn =
                            find_sigc_rf_file(input_dir, ispin, ispinor_bra, ispinor_ket, n_spinor,
                                              as_int(iomega), myid_old, indexed, &found);
                        if (!found)
                        {
                            missing_file_local = 1;
                            if (missing_file.empty()) missing_file = fn;
                        }
                    }
                }
            }
        }
    }
    int missing_file_any = 0;
    comm_h.allreduce(&missing_file_local, &missing_file_any, 1, MPI_MAX);
    if (missing_file_any)
    {
        if (missing_file_local)
            global::ofs_myid << "Missing SigC checkpoint file: " << missing_file << std::endl;
        throw LIBRPA_RUNTIME_ERROR("missing SigC checkpoint file(s) in: "
                                  + path_as_directory(input_dir));
    }

    // A read error on one rank must not leave the others waiting in the collectives below:
    // collect the error, then fail on all ranks together.
    auto read_all_files = [&]()
    {
        for (int ispin = 0; ispin != mf.get_n_spins(); ++ispin)
        {
            for (int ispinor_bra = 0; ispinor_bra != n_spinor; ++ispinor_bra)
            {
                for (int ispinor_ket = 0; ispinor_ket != n_spinor; ++ispinor_ket)
                {
                    for (size_t iomega = 0; iomega != get_sigc_frequency_nodes().size(); ++iomega)
                    {
                        for (int myid_old = myid_old_begin; myid_old != myid_old_end; ++myid_old)
                        {
                            const auto fn =
                                find_sigc_rf_file(input_dir, ispin, ispinor_bra, ispinor_ket, n_spinor,
                                                  as_int(iomega), myid_old, indexed, nullptr);
                            std::ifstream ifs_sigmac_r(fn, std::ios::binary);
                            if (!ifs_sigmac_r)
                                throw LIBRPA_RUNTIME_ERROR("cannot open SigC checkpoint file: " + fn);

                            const auto omega = get_sigc_frequency_nodes()[iomega];
                            if (indexed)
                            {
                                read_indexed_sigc(
                                    ifs_sigmac_r, fn, atbasis_wfc, pbc, omega, nprocs_old,
                                    myid_old, run_id_old,
                                    sigc_is_f_IJ_R[ispin][ispinor_bra][ispinor_ket][omega]);
                                continue;
                            }
                            size_t n_IJR_myid = 0;
                            read_exact(ifs_sigmac_r, &n_IJR_myid, sizeof(n_IJR_myid), fn);

                            for (size_t idx = 0; idx != n_IJR_myid; ++idx)
                            {
                                size_t dims[5];
                                read_exact(ifs_sigmac_r, dims, 5 * sizeof(size_t), fn);

                                if (dims[0] >= pbc.Rlist.size())
                                    throw LIBRPA_RUNTIME_ERROR("SigC checkpoint R index is out of range: " + fn);
                                if (dims[1] >= atbasis_wfc.n_atoms || dims[2] >= atbasis_wfc.n_atoms)
                                    throw LIBRPA_RUNTIME_ERROR("SigC checkpoint atom index is out of range: " + fn);

                                const int I = as_int(dims[1]);
                                const int J = as_int(dims[2]);
                                const auto n_I = atbasis_wfc.get_atom_nb(I);
                                const auto n_J = atbasis_wfc.get_atom_nb(J);
                                if (dims[3] != n_I || dims[4] != n_J)
                                    throw LIBRPA_RUNTIME_ERROR("SigC checkpoint block size mismatch: " + fn);

                                Matz sigc(as_int(n_I), as_int(n_J), MAJOR::ROW);
                                read_exact(ifs_sigmac_r, sigc.ptr(),
                                           static_cast<std::streamsize>(n_I * n_J * sizeof(cplxdb)),
                                           fn);
                                sigc_is_f_IJ_R[ispin][ispinor_bra][ispinor_ket][omega][{I, J}]
                                              [pbc.Rlist[dims[0]]] = std::move(sigc);
                            }
                        }
                    }
                }
            }
        }
    };
    std::string read_error;
    try
    {
        read_all_files();
    }
    catch (const std::exception &e)
    {
        read_error = e.what();
    }
    int read_failed_local = read_error.empty() ? 0 : 1;
    int read_failed_any = 0;
    comm_h.allreduce(&read_failed_local, &read_failed_any, 1, MPI_MAX);
    if (read_failed_any)
    {
        if (read_failed_local) global::ofs_myid << read_error << std::endl;
        reset_rspace();
        throw LIBRPA_RUNTIME_ERROR("failed to read SigC checkpoint from " +
                                   path_as_directory(input_dir) + ": " +
                                   (read_failed_local ? read_error : std::string("see the failing rank")));
    }

    is_rspace_built_ = true;
    comm_h.barrier();
    global::lib_printf_root("Finished reading real-space imaginary-frequency NAO sigma_c matrices.\n");
    global::profiler.stop("g0w0_read_sigc(R,iw) in NAO");
}

void G0W0::collect_sigc_rf_output_shards()
{
#ifndef LIBRPA_USE_LIBRI
    throw LIBRPA_RUNTIME_ERROR("collecting SigC(R,iw) output shards requires LibRI");
#else
    std::set<int> all_atoms;
    std::vector<int> atoms;
    atoms.reserve(atbasis_wfc.n_atoms);
    for (std::size_t iatom = 0; iatom != atbasis_wfc.n_atoms; ++iatom)
    {
        all_atoms.insert(as_int(iatom));
        atoms.push_back(as_int(iatom));
    }

    // Disjoint (J,R) requests make comm_map2 sum each global block onto one output shard.
    std::set<std::pair<int, std::array<int, 3>>> local_JRs;
    for (const auto &[J, R] :
         dispatch_vector_prod(atoms, pbc.Rlist, comm_h.myid, comm_h.nprocs, true, false))
    {
        local_JRs.insert({J, {R.x, R.y, R.z}});
    }

    const int n_spinor = mf.get_n_spinor();
    for (int ispin = 0; ispin != mf.get_n_spins(); ++ispin)
    {
        for (int ispinor_bra = 0; ispinor_bra != n_spinor; ++ispinor_bra)
        {
            for (int ispinor_ket = 0; ispinor_ket != n_spinor; ++ispinor_ket)
            {
                for (const auto omega : get_sigc_frequency_nodes())
                {
                    auto &sigc_IJ_R = sigc_is_f_IJ_R[ispin][ispinor_bra][ispinor_ket][omega];
                    std::map<int, std::map<std::pair<int, std::array<int, 3>>, Tensor<cplxdb>>>
                        sigc_I_JR_local;
                    for (const auto &[IJ, R_sigc] : sigc_IJ_R)
                    {
                        const int I = IJ.first;
                        const int J = IJ.second;
                        const auto n_I = atbasis_wfc.get_atom_nb(I);
                        const auto n_J = atbasis_wfc.get_atom_nb(J);
                        for (const auto &[R, sigc] : R_sigc)
                        {
                            sigc_I_JR_local[I][{J, {R.x, R.y, R.z}}] =
                                Tensor<cplxdb>({n_I, n_J}, sigc.sptr());
                        }
                    }

                    auto sigc_I_JR = comm_map2(comm_h.comm, sigc_I_JR_local, all_atoms, local_JRs);
                    ap_p_map<std::map<Vector3_Order<int>, Matz>> sigc_collected;
                    for (const auto &[I, JR_sigc] : sigc_I_JR)
                    {
                        const int n_I = as_int(atbasis_wfc.get_atom_nb(I));
                        for (const auto &[JR, sigc] : JR_sigc)
                        {
                            const int J = JR.first;
                            const int n_J = as_int(atbasis_wfc.get_atom_nb(J));
                            const auto &R = JR.second;
                            sigc_collected[{I, J}][{R[0], R[1], R[2]}] =
                                Matz{n_I, n_J, sigc.data, MAJOR::ROW};
                        }
                    }
                    sigc_IJ_R = std::move(sigc_collected);
                }
            }
        }
    }
#endif
}

void G0W0::write_sigc_rf_output_files() const
{
    write_sigc_frequency_grid(output_dir, true);
    const int n_spinor = mf.get_n_spinor();
    // One identifier for all files of this output, shared by every channel and frequency,
    // so that a restart can reject files left over from another run.
    RspaceFileInfo file_info;
    file_info.kind = RspaceKind::SigcRF;
    file_info.nprocs = comm_h.nprocs;
    file_info.myid = comm_h.myid;
    file_info.run_id = make_rspace_run_id(comm_h.comm);
    for (int ispin = 0; ispin != mf.get_n_spins(); ++ispin)
    {
        for (int ispinor_bra = 0; ispinor_bra != n_spinor; ++ispinor_bra)
        {
            for (int ispinor_ket = 0; ispinor_ket != n_spinor; ++ispinor_ket)
            {
                for (std::size_t iomega = 0; iomega != get_sigc_frequency_nodes().size(); ++iomega)
                {
                    const auto fn =
                        make_sigc_rf_filenames(output_dir, ispin, ispinor_bra, ispinor_ket,
                                               n_spinor, as_int(iomega), comm_h.myid)
                            .front();
                    const auto omega = get_sigc_frequency_nodes()[iomega];
                    const auto &sigc_IJ_R =
                        sigc_is_f_IJ_R.at(ispin).at(ispinor_bra).at(ispinor_ket).at(omega);
                    file_info.omega = omega;
                    int write_ok = write_rspace_matrices_binary<cplxdb>(sigc_IJ_R, atbasis_wfc, fn,
                                                                        file_info);
                    MPI_Allreduce(MPI_IN_PLACE, &write_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);
                    if (!write_ok)
                        throw LIBRPA_RUNTIME_ERROR("failed to write SigC output file: " + fn);
                }
            }
        }
    }
}

void G0W0::write_sigc_matrices_KS_binary(const std::string &output_dir,
                                         const std::string &source) const
{
    const int istate_end =
        istate_output_mat_end < 0 ? desc_sigc_is_ik_f_KS.m() : istate_output_mat_end;
    write_sigc_frequency_grid(output_dir, output_sigc_mat_rf);
    char fn[100];
    for (const auto &ispin_sigc: sigc_is_ik_f_KS)
    {
        const auto &ispin = ispin_sigc.first;
        for (const auto &ik_sigc: ispin_sigc.second)
        {
            const auto &ik = ik_sigc.first;
            for (const auto &freq_sigc: ik_sigc.second)
            {
                const auto ifreq = get_sigc_frequency_index(freq_sigc.first);
                std::snprintf(fn, sizeof(fn), "Sigc_fk_mn_%s_ispin_%d_ik_%d_ifreq_%d.bin",
                              source.c_str(), ispin, ik, ifreq);
                write_matrix_binary_parallel(
                    freq_sigc.second, desc_sigc_is_ik_f_KS,
                    path_as_directory(output_dir) + fn,
                    istate_output_mat_start, istate_end);
            }
        }
    }
}

#ifdef LIBRPA_USE_LIBRI
template <typename Tdata>
static void build_gf_libri_kpara(
    const MeanField &mf,
    const MpiCommHandler &comm_h,
    const AtomicBasis &atbasis_wfc,
    int ispin, int ispinor_bra, int ispinor_ket,
    const vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<double> &taus,
    const std::vector<std::pair<atpair_t, Vector3_Order<int>>> IJRs,
    std::map<double, std::map<int, std::map<std::pair<int,std::array<int,3>>,RI::Tensor<Tdata>>>> &tau_gf_libri)
{
    global::profiler.start("g0w0_build_gf_libri_kpara");
    std::map<Vector3_Order<int>, std::vector<atpair_t>> map_R_IJs;
    for (const auto &[IJ, R]: IJRs)
    {
        map_R_IJs[R].emplace_back(IJ);
    }
    std::vector<Vector3_Order<int>> Rs_this;
    for (const auto &[R, _]: map_R_IJs)
        Rs_this.emplace_back(R);
    const int n_Rs_this = map_R_IJs.size();
    int n_Rs_max = n_Rs_this;
    comm_h.allreduce(MPI_IN_PLACE, &n_Rs_max, 1, MPI_MAX);
    auto gf_taus_Rs_cplx = get_gf_cplx_imagtimes_Rs_kpara(ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, taus, Rs_this, comm_h);
    // global::ofs_myid << "gf_taus_Rs_cplx " << gf_taus_Rs_cplx << std::endl;
    for (const auto &tau_gf_R_cplx: gf_taus_Rs_cplx)
    {
        const auto &tau = tau_gf_R_cplx.first;
        const auto &gf_R_cplx = tau_gf_R_cplx.second;
        for (const auto &R_gf_cplx: gf_R_cplx)
        {
            const auto &R = R_gf_cplx.first;
            const auto &gf_cplx = R_gf_cplx.second;
            std::array<int,3> Ra{R.x,R.y,R.z};
            const auto &map_IJs = map_R_IJs.at(R);
            omp_lock_t gf_lock;
            omp_init_lock(&gf_lock);
#pragma omp parallel for schedule(dynamic)
            for (const auto &IJ: map_IJs)
            {
                const auto &I = IJ.first;
                const auto &J = IJ.second;
                const auto gf_block = get_ap_block_from_global(gf_cplx, IJ, atbasis_wfc, atbasis_wfc);
                if constexpr (is_complex<Tdata>())
                {
                    auto p_gfmat = std::make_shared<std::valarray<Tdata>>(gf_block.c, gf_block.size);
                    omp_set_lock(&gf_lock);
                    tau_gf_libri[tau][I][{J, Ra}] = RI::Tensor<Tdata>({as_size(gf_block.nr), as_size(gf_block.nc)}, p_gfmat);
                    omp_unset_lock(&gf_lock);
                }
                else
                {
                    auto p_gfmat = std::make_shared<std::valarray<Tdata>>(gf_block.real().c, gf_block.size);
                    omp_set_lock(&gf_lock);
                    tau_gf_libri[tau][I][{J, Ra}] = RI::Tensor<Tdata>({as_size(gf_block.nr), as_size(gf_block.nc)}, p_gfmat);
                    omp_unset_lock(&gf_lock);
                }
            }
#pragma omp barrier
            omp_destroy_lock(&gf_lock);
        }
        // global::ofs_myid << R << std::endl;
        // print_complex_matrix("test", dmat_cplx, global::ofs_myid, true);
    }

    global::profiler.stop("g0w0_build_gf_libri_kpara");
}

template <typename Tdata>
static void build_gf_libri_kserial(
    const MeanField &mf,
    const AtomicBasis &atbasis_wfc,
    int ispin, int ispinor_bra, int ispinor_ket,
    const PeriodicBoundaryData &pbc,
    const SymmetryContext &symmetry_context,
    const bool use_symmetry_context,
    const vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<double> &taus,
    const std::vector<std::pair<atpair_t, Vector3_Order<int>>> IJRs,
    std::map<double, std::map<int, std::map<std::pair<int,std::array<int,3>>,RI::Tensor<Tdata>>>> &tau_gf_libri)
{
    global::profiler.start("g0w0_build_gf_libri_kserial");
    std::set<Vector3_Order<int>> Rs_local;
    for (const auto &IJR: IJRs)
    {
        Rs_local.insert(IJR.second);
    }
    const std::vector<Vector3_Order<int>> Rs_vec{Rs_local.cbegin(), Rs_local.cend()};
    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    const bool can_try_symmetry_kstar_restore =
        use_symmetry_context && !wfc_layouts.empty() && !tetrahedron_source_g_requested();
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
    auto member_kfrac_targets = restore_symmetry_kstars_from_full_grid
        ? build_symmetry_full_grid_kstar_member_kfrac_targets(symmetry_context, kfrac_list)
        : restore_symmetry_kstars
        ? build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc)
        : symmetry_kstar_member_kfrac_targets_t{};
    // Spinor mean field: restore all four spin blocks through the unified
    // (g, U_s, eta) kernel, then extract the requested (bra, ket) channel.
    // The per-channel scalar restore would miss the SU(2) block mixing and
    // the antiunitary Theta remap.
    const bool use_spinor_restore = mf.get_n_spinor() == 2;
    const auto restore_gf =
        [&](const std::vector<double> &taus_sel, const std::vector<Vector3_Order<int>> &Rs_sel)
    {
        if (use_spinor_restore)
        {
            return extract_spinor_gf_block(
                get_symmetry_restored_gf_cplx_imagtimes_Rs_spinor(
                    symmetry_context, wfc_layouts, mf, ispin, kfrac_list, taus_sel, Rs_sel, atom_nw,
                    std::vector<bool>{}, &member_kfrac_targets,
                    restore_symmetry_kstars_from_full_grid ? &full_grid_kstar_representatives
                                                           : nullptr),
                ispinor_bra, ispinor_ket);
        }
        return get_symmetry_restored_gf_cplx_imagtimes_Rs(
            symmetry_context, wfc_layouts, mf, ispin, ispinor_bra, ispinor_ket, kfrac_list,
            taus_sel, Rs_sel, atom_nw, std::vector<bool>{}, &member_kfrac_targets,
            restore_symmetry_kstars_from_full_grid ? &full_grid_kstar_representatives : nullptr);
    };
    // Full-grid wavefunctions can carry a gauge that is not reproduced exactly from k-star
    // metadata. Keep the representative route only when every requested tau matches direct full-k
    // on a probe cell (so paired {tau0, tau1} calls cannot pass on tau0 while failing on tau1).
    if (restore_symmetry_kstars_from_full_grid && !taus.empty() && !Rs_vec.empty())
    {
        constexpr double restore_check_tol = 1e-6;
        const std::vector<Vector3_Order<int>> R_check{Rs_vec.front()};
        const auto restored_check = restore_gf(taus, R_check);
        const auto direct_check = mf.get_gf_cplx_imagtimes_Rs(
            ispin, ispinor_bra, ispinor_ket, kfrac_list, taus, R_check);
        for (const double tau_c : taus)
        {
            const auto diff =
                restored_check.at(tau_c).at(R_check.front()) -
                direct_check.at(tau_c).at(R_check.front());
            if (diff.get_max_abs() > restore_check_tol)
            {
                restore_symmetry_kstars_from_full_grid = false;
                member_kfrac_targets.clear();
                break;
            }
        }
    }
    auto gf = (restore_symmetry_kstars || restore_symmetry_kstars_from_full_grid)
                  ? restore_gf(taus, Rs_vec)
                  : mf.get_gf_cplx_imagtimes_Rs(ispin, ispinor_bra, ispinor_ket, kfrac_list, taus,
                                                Rs_vec);
    // global::ofs_myid << "gf " << gf << std::endl;
    tau_gf_libri.clear();
    // TODO: enable threading below
    for (auto t: taus)
    {
        tau_gf_libri[t] = {};
    }
    for (const auto &IJR: IJRs)
    {
        const auto &IJ = IJR.first;
        const auto &I = IJ.first;
        const auto &n_I = atbasis_wfc.get_atom_nb(I);
        const auto &J = IJ.second;
        const auto &n_J = atbasis_wfc.get_atom_nb(J);
        const auto &R = IJR.second;
        for (auto t: taus)
        {
            // skip when this process does not have any local GF data, i.e. Rs_local is empty
            if (gf.count(t) == 0 || gf.at(t).count(R) == 0) continue;
            const auto &gf_global = gf.at(t).at(R);
            std::shared_ptr<std::valarray<Tdata>> mat_ptr = std::make_shared<std::valarray<Tdata>>(n_I * n_J);
            if constexpr (is_complex<Tdata>())
            {
                for (size_t i = 0; i != n_I; i++)
                    for (size_t j = 0; j != n_J; j++)
                    {
                        (*mat_ptr)[i * n_J + j] = gf_global(atbasis_wfc.get_global_index(I, i),
                                                            atbasis_wfc.get_global_index(J, j));
                    }
            }
            else
            {
                for (size_t i = 0; i != n_I; i++)
                    for (size_t j = 0; j != n_J; j++)
                    {
                        (*mat_ptr)[i * n_J + j] = gf_global(atbasis_wfc.get_global_index(I, i),
                                                            atbasis_wfc.get_global_index(J, j)).real();
                    }
            }
            tau_gf_libri[t][as_int(I)][{as_int(J), {R.x, R.y, R.z}}] = RI::Tensor<Tdata>({n_I, n_J}, mat_ptr);
        }
    }
    gf.clear();
    global::profiler.stop("g0w0_build_gf_libri_kserial");
}

static void build_gf_libri_kserial_spinor_all4_multi(
    const MeanField &mf,
    const AtomicBasis &atbasis_wfc,
    int ispin,
    const PeriodicBoundaryData &pbc,
    const SymmetryContext &symmetry_context,
    const bool use_symmetry_context,
    const vector<Vector3_Order<double>> &kfrac_list,
    const std::vector<double> &taus,
    const std::vector<std::pair<atpair_t, Vector3_Order<int>>> &IJRs,
    std::vector<
        std::array<std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<cplxdb>>>, 4>>
        &gf_by_tau,
    std::optional<bool> *full_grid_restore_cache = nullptr)
{
    global::profiler.start("g0w0_build_gf_libri_kserial");
    gf_by_tau.clear();
    gf_by_tau.resize(taus.size());
    if (taus.empty())
    {
        global::profiler.stop("g0w0_build_gf_libri_kserial");
        return;
    }
    std::set<Vector3_Order<int>> Rs_local;
    for (const auto &IJR : IJRs) Rs_local.insert(IJR.second);
    const std::vector<Vector3_Order<int>> Rs_vec{Rs_local.cbegin(), Rs_local.cend()};
    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    const bool can_try_symmetry_kstar_restore =
        use_symmetry_context && !wfc_layouts.empty() && !tetrahedron_source_g_requested();
    const auto full_grid_kstar_representatives =
        can_try_symmetry_kstar_restore
            ? build_symmetry_full_grid_kstar_representative_indices(symmetry_context, kfrac_list)
            : symmetry_kstar_representative_indices_t{};
    bool restore_symmetry_kstars_from_full_grid = !full_grid_kstar_representatives.empty();
    const bool restore_symmetry_kstars =
        can_try_symmetry_kstar_restore && !restore_symmetry_kstars_from_full_grid &&
        can_restore_symmetry_kstar_meanfield(symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw);
    auto member_kfrac_targets = restore_symmetry_kstars_from_full_grid
        ? build_symmetry_full_grid_kstar_member_kfrac_targets(symmetry_context, kfrac_list)
        : restore_symmetry_kstars
        ? build_symmetry_kstar_member_kfrac_targets(symmetry_context, pbc)
        : symmetry_kstar_member_kfrac_targets_t{};

    if (restore_symmetry_kstars_from_full_grid && !Rs_vec.empty())
    {
        if (full_grid_restore_cache && full_grid_restore_cache->has_value())
        {
            restore_symmetry_kstars_from_full_grid = full_grid_restore_cache->value();
            if (!restore_symmetry_kstars_from_full_grid) member_kfrac_targets.clear();
        }
        else
        {
            constexpr double restore_check_tol = 1e-6;
            const std::vector<Vector3_Order<int>> R_check{Rs_vec.front()};
            const auto restored_all = get_symmetry_restored_gf_cplx_imagtimes_Rs_spinor(
                symmetry_context, wfc_layouts, mf, ispin, kfrac_list, taus, R_check, atom_nw,
                std::vector<bool>{}, &member_kfrac_targets, &full_grid_kstar_representatives);
            bool ok = true;
            for (int is1 = 0; is1 < 2 && ok; ++is1)
                for (int is2 = 0; is2 < 2 && ok; ++is2)
                {
                    const auto direct_all =
                        mf.get_gf_cplx_imagtimes_Rs(ispin, is1, is2, kfrac_list, taus, R_check);
                    const std::size_t ch = static_cast<std::size_t>(is1 * 2 + is2);
                    for (const double tau_c : taus)
                    {
                        const auto &rb = restored_all.at(tau_c).at(R_check.front());
                        const std::array<const ComplexMatrix *, 4> rptrs{
                            &rb.b00, &rb.b01, &rb.b10, &rb.b11};
                        if ((*rptrs[ch] - direct_all.at(tau_c).at(R_check.front())).get_max_abs() >
                            restore_check_tol)
                        {
                            ok = false;
                            break;
                        }
                    }
                }
            if (!ok)
            {
                restore_symmetry_kstars_from_full_grid = false;
                member_kfrac_targets.clear();
            }
            if (full_grid_restore_cache) *full_grid_restore_cache = ok;
        }
    }

    auto pack_block = [&](std::size_t it_out, int ch, const ComplexMatrix &gf_global,
                          const atpair_t &IJ, const Vector3_Order<int> &R) {
        const auto I = IJ.first, J = IJ.second;
        const auto n_I = atbasis_wfc.get_atom_nb(I), n_J = atbasis_wfc.get_atom_nb(J);
        auto mat_ptr = std::make_shared<std::valarray<cplxdb>>(n_I * n_J);
        for (size_t i = 0; i != n_I; ++i)
        {
            const auto gi = atbasis_wfc.get_global_index(I, i);
            for (size_t j = 0; j != n_J; ++j)
                (*mat_ptr)[i * n_J + j] = gf_global(gi, atbasis_wfc.get_global_index(J, j));
        }
        gf_by_tau[it_out][static_cast<std::size_t>(ch)][as_int(I)][{as_int(J), {R.x, R.y, R.z}}] =
            RI::Tensor<cplxdb>({n_I, n_J}, mat_ptr);
    };

    if (restore_symmetry_kstars || restore_symmetry_kstars_from_full_grid)
    {
        auto gf_spinor = get_symmetry_restored_gf_cplx_imagtimes_Rs_spinor(
            symmetry_context, wfc_layouts, mf, ispin, kfrac_list, taus, Rs_vec, atom_nw,
            std::vector<bool>{}, &member_kfrac_targets,
            restore_symmetry_kstars_from_full_grid ? &full_grid_kstar_representatives : nullptr);
        for (std::size_t it_out = 0; it_out < taus.size(); ++it_out)
        {
            const auto it_tau = gf_spinor.find(taus[it_out]);
            if (it_tau == gf_spinor.end()) continue;
            for (const auto &IJR : IJRs)
            {
                const auto it_R = it_tau->second.find(IJR.second);
                if (it_R == it_tau->second.end()) continue;
                const auto &blk = it_R->second;
                pack_block(it_out, 0, blk.b00, IJR.first, IJR.second);
                pack_block(it_out, 1, blk.b01, IJR.first, IJR.second);
                pack_block(it_out, 2, blk.b10, IJR.first, IJR.second);
                pack_block(it_out, 3, blk.b11, IJR.first, IJR.second);
            }
        }
    }
    else
    {
        for (int is1 = 0; is1 < 2; ++is1)
            for (int is2 = 0; is2 < 2; ++is2)
            {
                const int ch = is1 * 2 + is2;
                auto gf = mf.get_gf_cplx_imagtimes_Rs(ispin, is1, is2, kfrac_list, taus, Rs_vec);
                for (std::size_t it_out = 0; it_out < taus.size(); ++it_out)
                {
                    const auto it_tau = gf.find(taus[it_out]);
                    if (it_tau == gf.end()) continue;
                    for (const auto &IJR : IJRs)
                    {
                        const auto it_R = it_tau->second.find(IJR.second);
                        if (it_R == it_tau->second.end()) continue;
                        pack_block(it_out, ch, it_R->second, IJR.first, IJR.second);
                    }
                }
            }
    }
    global::profiler.stop("g0w0_build_gf_libri_kserial");
}

template <typename Tdata>
static void build_gf_libri_kblacs_para(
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
    const std::vector<double> &taus,
    const std::vector<Vector3_Order<int>> &Rs,
    std::map<double, std::map<int, std::map<std::pair<int,std::array<int,3>>,RI::Tensor<Tdata>>>> &tau_gf_libri)
{
    global::profiler.start("g0w0_build_gf_libri_kblacs_para", LIBRPA_VERBOSE_DEBUG);

    tau_gf_libri.clear();
    for (auto tau: taus)
        tau_gf_libri[tau] = {};

    const auto atom_nw = atbasis_wfc.get_atom_nb_map();
    const auto wfc_layouts = atbasis_wfc.has_l_shells()
        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
        : std::vector<SpeciesBasisLayout>{};
    const bool restore_symmetry_kstars =
        use_symmetry_context
        && can_restore_symmetry_kstar_meanfield(
            symmetry_context, wfc_layouts, mf, kfrac_list, atom_nw);
    global::ofs_myid << "GW kBLACS GF IBZ-input restore: "
                     << (restore_symmetry_kstars ? "on" : "off") << std::endl;
    std::map<double, std::map<Vector3_Order<int>, Matz>> gf_taus_Rs_cplx;
    if (restore_symmetry_kstars && mf.get_n_spinor() == 2)
    {
        // Spinor mean field: restore all four spin blocks through the unified
        // (g, U_s, eta) kernel, then extract the requested (bra, ket) channel.
        gf_taus_Rs_cplx = extract_spinor_gf_block_kblacs(
            get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para_spinor(
                ispin, mf, kfrac_list, taus, Rs, kblacs_ctxt, desc_wfc, desc_gf, symmetry_context,
                pbc, atbasis_wfc),
            ispinor_bra, ispinor_ket);
    }
    else if (restore_symmetry_kstars || (use_symmetry_context && mf.get_n_spinor() == 1))
    {
        gf_taus_Rs_cplx = get_symmetry_restored_gf_cplx_imagtimes_Rs_kblacs_para(
            ispin, ispinor_bra, ispinor_ket, mf, kfrac_list, taus, Rs, kblacs_ctxt, desc_wfc,
            desc_gf, symmetry_context, pbc, atbasis_wfc);
    }
    else
    {
        gf_taus_Rs_cplx =
            get_gf_cplx_imagtimes_Rs_kblacs_para(ispin, ispinor_bra, ispinor_ket, mf, kfrac_list,
                                                 taus, Rs, kblacs_ctxt, desc_wfc, desc_gf);
    }

    for (auto &tau_gf_R_cplx: gf_taus_Rs_cplx)
    {
        const auto &tau = tau_gf_R_cplx.first;
        auto &gf_R_cplx = tau_gf_R_cplx.second;
        for (auto &R_gf_cplx: gf_R_cplx)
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
                if constexpr (is_complex<Tdata>())
                {
                    tau_gf_libri[tau][I][{J, {R.x, R.y, R.z}}] =
                        RI::Tensor<Tdata>({n_I, n_J}, mat_ap.sptr());
                }
                else
                {
                    tau_gf_libri[tau][I][{J, {R.x, R.y, R.z}}] =
                        RI::Tensor<Tdata>({n_I, n_J}, mat_ap.get_real().sptr());
                }
            }
            mat_blacs.clear();
        }
    }

    global::profiler.stop("g0w0_build_gf_libri_kblacs_para");
}

template <typename Tout, typename Tin>
static RI::Tensor<Tout> make_dense_wc_libri_tensor(matrix_m<Tin> &mat,
                                                    const std::size_t nr,
                                                    const std::size_t nc)
{
    if constexpr (std::is_same_v<Tout, Tin>)
    {
        return RI::Tensor<Tout>({nr, nc}, mat.sptr());
    }
    else
    {
        static_assert(std::is_same_v<Tout, double> && std::is_same_v<Tin, cplxdb>);
        auto real = mat.get_real();
        return RI::Tensor<Tout>({nr, nc}, real.sptr());
    }
}

template <typename Tout, typename Tin>
static void prepare_dense_wc_libri(
    std::map<double, std::map<Vector3_Order<int>, matrix_m<Tin>>> &Wc_tau_R_blacs,
    std::map<double,
             std::map<int,
                      std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tout>>>>
        &tau_Wc_libri,
    const AtomicBasis &atbasis_abf, const ArrayDesc &ad_Wc)
{
    global::profiler.start("g0w0_build_spacetime_get_ap",
                           "Compute balance atom-pairs distribution");
    const auto map_atpairs_balanced =
        get_balanced_ap_distribution_for_consec_descriptor(atbasis_abf, atbasis_abf, ad_Wc);
    const auto it_ap_myid = map_atpairs_balanced.find(ad_Wc.myid());
    if (it_ap_myid != map_atpairs_balanced.cend())
        global::ofs_myid << it_ap_myid->second << std::endl;
    else
        global::ofs_myid << "No atom pairs for Wc on this process" << std::endl;
    global::profiler.stop("g0w0_build_spacetime_get_ap");

    int wc_major_mask = 0;
    for (const auto &[tau, map_R_mat] : Wc_tau_R_blacs)
    {
        for (const auto &[R, mat_blacs] : map_R_mat)
        {
            if (mat_blacs.major() == MAJOR::ROW)
                wc_major_mask |= 1;
            else if (mat_blacs.major() == MAJOR::COL)
                wc_major_mask |= 2;
            else
                wc_major_mask |= 4;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &wc_major_mask, 1, mpi_datatype<int>::value, MPI_BOR,
                  ad_Wc.comm());

    MAJOR wc_major = MAJOR::AUTO;
    if (wc_major_mask == 1)
        wc_major = MAJOR::ROW;
    else if (wc_major_mask == 2)
        wc_major = MAJOR::COL;
    else if (wc_major_mask == 0)
        throw LIBRPA_RUNTIME_ERROR("Wc(R,t) is empty");
    else
        throw LIBRPA_RUNTIME_ERROR("Inconsistent storage order among Wc(R,t) blocks");

    global::ofs_myid << "wc_major == MAJOR::ROW ? " << std::boolalpha
                     << (wc_major == MAJOR::ROW) << std::endl;

    IndexScheduler sched;
    sched.init(map_atpairs_balanced, atbasis_abf, atbasis_abf, ad_Wc,
               wc_major == MAJOR::ROW);
    for (auto &[tau, map_R_mat] : Wc_tau_R_blacs)
    {
        global::profiler.start("g0w0_build_spacetime_prep_Wc_all",
                               "Prepare LibRI Wc object");
        for (auto &[R, mat_blacs] : map_R_mat)
        {
            auto pair_mat = get_ap_map_from_blacs_dist_scheduler(
                mat_blacs, sched, atbasis_abf, atbasis_abf, ad_Wc);
            for (auto &[pair, mat_ap] : pair_mat)
            {
                const auto I = as_int(pair.first);
                const auto J = as_int(pair.second);
                const auto nabf_I = atbasis_abf.get_atom_nb(I);
                const auto nabf_J = atbasis_abf.get_atom_nb(J);
                if (mat_ap.is_col_major()) mat_ap.swap_to_row_major();
                tau_Wc_libri[tau][I][{J, {R.x, R.y, R.z}}] =
                    make_dense_wc_libri_tensor<Tout>(mat_ap, nabf_I, nabf_J);
            }
            mat_blacs.clear();
        }
        map_R_mat.clear();
        release_free_mem();
        global::profiler.stop("g0w0_build_spacetime_prep_Wc_all");
    }
}
#endif

ThermalSigcRspace G0W0::build_thermal_spacetime(
    const AtomicBasis &atbasis_abf, const Cs_LRI &lri_cs,
    std::map<double, std::map<Vector3_Order<double>, Matz>> wc_freq_q, const ArrayDesc &ad_wc,
    const ThermalGWTransform &transform, bool use_gpu, bool wc_positive_even_only,
    LibrpaParallelRouting parallel_routing) const
{
#ifndef LIBRPA_USE_LIBRI
    throw std::runtime_error("thermal spacetime requires LibRI");
#else
    const bool request_gdla = parallel_routing == LIBRPA_ROUTING_LIBGDLA;
#ifndef LIBRPA_USE_LIBGDLA
    if (request_gdla)
        throw LIBRPA_RUNTIME_ERROR("LibGDLA thermal CWCG requires LIBRPA_USE_LIBGDLA=ON");
#endif
    const bool use_tetra_unfolded_grid = collective_tetrahedron_full_gw_requested(comm_h);
    (void)collective_tetrahedron_source_g_requested(comm_h);
    const auto tetra_grid = use_tetra_unfolded_grid
                                ? build_tetrahedron_unfolded_grid(
                                      pbc.period, tetrahedron_unfolded_image_factors())
                                : TetrahedronUnfoldedGrid{pbc.period, pbc.Rlist};
    const auto &thermal_rlist = tetra_grid.Rlist;
    const std::array<int, 3> libri_period =
        use_tetra_unfolded_grid
            ? std::array<int, 3>{tetra_grid.period.x, tetra_grid.period.y, tetra_grid.period.z}
            : pbc.period_array;
    // Keep all preflight failures collective before entering LibRI/BLACS exchanges.
    const auto collective_check = [&](const auto &check)
    {
        std::string message;
        try
        {
            check();
        }
        catch (const std::exception &error)
        {
            message = error.what();
        }
        int failed = !message.empty();
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm_h.comm);
        if (failed)
            throw std::runtime_error("thermal spacetime: " +
                                     (message.empty() ? "invalid input on another rank" : message));
    };
    collective_check(
        [&]
        {
            const auto &fd = mf.get_fermi_dirac_reference();
            if (!fd.enabled || !std::isfinite(transform.get_beta_ha_inv() * fd.kbt_ha) ||
                std::abs(transform.get_beta_ha_inv() * fd.kbt_ha - 1) > 1e-10)
                throw std::invalid_argument("FD beta mismatch");
            validate_fermi_dirac_chemical_potential(fd, mf.get_efermi());
            const int n_spinor = mf.get_n_spinor();
            if ((n_spinor != 1 && !(n_spinor == 2 && mf.get_n_spins() == 1)) ||
                is_eigvec_k_distributed_)
                throw std::invalid_argument(
                    "reference requires scalar or SOC (n_spins=1, n_spinor=2) spin and replicated "
                    "SCF");
            const auto n_bvk_kpoints = static_cast<std::size_t>(pbc.get_n_cells_bvk());
            if (pbc.klist.empty() ||
                pbc.klist.size() != static_cast<std::size_t>(mf.get_n_kpoints()) ||
                pbc.kfrac_list.size() != static_cast<std::size_t>(mf.get_n_kpoints()))
                throw std::invalid_argument("reference requires consistent SCF k-point data");
            if (pbc.klist_full.size() != n_bvk_kpoints ||
                pbc.kfrac_list_full.size() != n_bvk_kpoints)
                throw std::invalid_argument(
                    "reference requires complete SCF k-star metadata");
            if (pbc.klist.size() < pbc.klist_full.size())
            {
                if (!use_symmetry_context || !symmetry_context.available ||
                    symmetry_context.kstars.size() !=
                        static_cast<std::size_t>(mf.get_n_kpoints()) ||
                    symmetry_context.count_kstar_members() != n_bvk_kpoints)
                    throw std::invalid_argument(
                        "a symmetry-reduced SCF k grid requires complete k-star symmetry metadata");
                const auto atom_nw = atbasis_wfc.get_atom_nb_map();
                const auto wfc_layouts =
                    atbasis_wfc.has_l_shells()
                        ? atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type)
                        : std::vector<SpeciesBasisLayout>{};
                if (!can_restore_symmetry_kstar_meanfield(
                        symmetry_context, wfc_layouts, mf, pbc.kfrac_list, atom_nw))
                    throw std::invalid_argument(
                        "the thermal Green builder cannot restore this SCF k-star representation");
            }
            if (!ad_wc.initialized() || !ad_wc.is_row_consec() || !ad_wc.is_col_consec())
                throw std::invalid_argument("Wc requires an initialized consecutive descriptor");
            int relation = MPI_UNEQUAL;
            MPI_Comm_compare(ad_wc.comm(), comm_h.comm, &relation);
            if ((relation != MPI_IDENT && relation != MPI_CONGRUENT) ||
                ad_wc.m() != atbasis_abf.nb_total || ad_wc.n() != atbasis_abf.nb_total ||
                atbasis_abf.n_atoms != atbasis_wfc.n_atoms ||
                atbasis_wfc.nb_total != mf.get_n_aos())
                throw std::invalid_argument("Wc descriptor/basis mismatch");
            for (double threshold : {libri_threshold_C, libri_threshold_Wc, libri_threshold_G})
                if (!std::isfinite(threshold) || threshold < 0)
                    throw std::invalid_argument("invalid LibRI threshold");
            if (wc_freq_q.empty()) throw std::invalid_argument("Wc frequency map is empty");
            for (const auto &[freq, qmap] : wc_freq_q)
                for (const auto &[q, block] : qmap)
                    if (block.nr() != ad_wc.m_loc() || block.nc() != ad_wc.n_loc())
                        throw std::invalid_argument("local Wc shape differs from descriptor");
            for (int spin = 0; spin < mf.get_n_spins(); ++spin)
            {
                const auto &energies = mf.get_eigenvals().at(spin);
                if (energies.nr != mf.get_n_kpoints() || energies.nc != mf.get_n_bands() ||
                    energies.size != std::size_t(energies.nr) * energies.nc || !energies.c)
                    throw std::invalid_argument("invalid SCF energy storage");
                for (int k = 0; k < mf.get_n_kpoints(); ++k)
                {
                    for (int ispinor = 0; ispinor < mf.get_n_spinor(); ++ispinor)
                    {
                        const auto &wfc = mf.get_eigenvectors().at(spin).at(ispinor).at(k);
                        if (wfc.nr != mf.get_n_bands() || wfc.nc != mf.get_n_aos() ||
                            std::size_t(wfc.size) != std::size_t(wfc.nr) * wfc.nc || !wfc.c)
                            throw std::invalid_argument("invalid replicated SCF storage");
                        for (int i = 0; i < wfc.size; ++i)
                            if (!std::isfinite(wfc.c[i].real()) || !std::isfinite(wfc.c[i].imag()))
                                throw std::invalid_argument("nonfinite SCF eigenvector");
                    }
                    for (int band = 0; band < mf.get_n_bands(); ++band)
                        if (!std::isfinite(mf.get_eigenvals().at(spin)(k, band)))
                            throw std::invalid_argument("nonfinite SCF energy");
                }
            }
            for (const auto &[i, jrmap] : lri_cs.data_libri)
                for (const auto &[jr, c] : jrmap)
                {
                    if (i < 0 || jr.first < 0 || i >= atbasis_wfc.n_atoms ||
                        jr.first >= atbasis_wfc.n_atoms || c.shape.size() != 3 ||
                        c.shape[0] != atbasis_abf.get_atom_nb(i) ||
                        c.shape[1] != atbasis_wfc.get_atom_nb(i) ||
                        c.shape[2] != atbasis_wfc.get_atom_nb(jr.first) || !c.data ||
                        c.data->size() != c.get_shape_all())
                        throw std::invalid_argument("invalid LRI coefficient shape");
                    for (std::size_t n = 0; n < c.get_shape_all(); ++n)
                        if (!std::isfinite(c.ptr()[n]))
                            throw std::invalid_argument("nonfinite LRI coefficient");
                }
        });

    const auto n_full_blocks = atbasis_wfc.n_atoms * atbasis_wfc.n_atoms * pbc.Rlist.size();
    const auto n_tetrahedron_blocks =
        atbasis_wfc.n_atoms * atbasis_wfc.n_atoms * thermal_rlist.size();
    bool use_rspace_symmetry = false;
    std::map<std::pair<int, int>, std::set<std::array<int, 3>>> irreducible_sector;
    collective_check(
        [&]
        {
            if (!use_symmetry_context || use_tetra_unfolded_grid) return;
            if (!symmetry_context.available || !atbasis_wfc.has_l_shells() ||
                symmetry_context.rspace_operations.empty() ||
                symmetry_context.rsh_rotations.empty() ||
                (mf.get_n_spinor() == 2 && symmetry_context.spin_operations.empty()) ||
                !symmetry_species_layouts_match_atom_counts(
                    atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type),
                    symmetry_context.atom_to_type, atbasis_wfc.get_atom_nb_map()))
                throw std::invalid_argument(
                    "self-energy symmetry requires complete AO rotation metadata");
            const bool reduces = symmetry_context.count_irreducible_blocks() < n_full_blocks;
            use_rspace_symmetry = should_use_sigc_rspace_symmetry(
                reduces, rspace_symmetry_has_complete_band_space(mf, -1));
            if (!use_rspace_symmetry) return;
            irreducible_sector = convert_symmetry_irreducible_sector_to_libri_gw(
                symmetry_context.irreducible_sector, pbc.period_array);
            // Check the complete restore partition before LibRI communication: a
            // missing or duplicated member must not silently drop or double a block.
            std::set<std::pair<atpair_t, Vector3_Order<int>>> full_blocks;
            const auto layouts =
                atbasis_wfc.build_species_basis_layouts(symmetry_context.atom_to_type);
            for (const auto &[ij, cells] : irreducible_sector)
                for (const auto &r : cells)
                {
                    const auto &members =
                        symmetry_context.rspace_sector_stars.at({ij.first, ij.second})
                            .at({r[0], r[1], r[2]});
                    for (const auto &member : members)
                    {
                        const auto pair = member.full_atom_pair;
                        if (pair.first >= atbasis_wfc.n_atoms ||
                            pair.second >= atbasis_wfc.n_atoms ||
                            pbc.get_R_index(member.full_R) < 0 || member.isym < 0 ||
                            std::size_t(member.isym) >= symmetry_context.rspace_operations.size() ||
                            !full_blocks.emplace(pair, member.full_R).second)
                            throw std::invalid_argument(
                                "invalid self-energy symmetry restore partition");
                        for (const auto atom : {ij.first, ij.second})
                            (void)symmetry_context.get_rotation_matrix(
                                layouts, symmetry_context.atom_to_type.at(atom), member.isym);
                    }
                }
            if (full_blocks.size() != n_full_blocks)
                throw std::invalid_argument("incomplete self-energy symmetry restore partition");
        });
    int symmetry_min = use_rspace_symmetry, symmetry_max = use_rspace_symmetry;
    MPI_Allreduce(MPI_IN_PLACE, &symmetry_min, 1, MPI_INT, MPI_MIN, comm_h.comm);
    MPI_Allreduce(MPI_IN_PLACE, &symmetry_max, 1, MPI_INT, MPI_MAX, comm_h.comm);
    if (symmetry_min != symmetry_max)
        throw std::invalid_argument(
            "thermal self-energy symmetry selection differs between MPI ranks");
    if (comm_h.is_root())
        global::lib_printf(
            "Thermal Sigma real-space symmetry: %s, requested blocks=%zu full blocks=%zu; "
            "k-star G reconstruction requested: %s; full q metadata retained\n",
            use_rspace_symmetry ? "on" : "off",
            use_rspace_symmetry ? symmetry_context.count_irreducible_blocks() : n_full_blocks,
            n_full_blocks, use_symmetry_context ? "on" : "off");
    if (use_tetra_unfolded_grid && comm_h.is_root())
        global::lib_printf(
            "Finite-temperature tetrahedron Sigma: expanded real-space period = (%d,%d,%d), "
            "contraction blocks = %zu, final folding period = (%d,%d,%d)\n",
            tetra_grid.period.x, tetra_grid.period.y, tetra_grid.period.z, n_tetrahedron_blocks,
            pbc.period.x, pbc.period.y, pbc.period.z);

    const auto distribution =
        get_balanced_ap_distribution_for_consec_descriptor(atbasis_abf, atbasis_abf, ad_wc);
    const auto major = wc_freq_q.begin()->second.begin()->second.major();
    IndexScheduler sched_wc;
    sched_wc.init(distribution, atbasis_abf, atbasis_abf, ad_wc, major == MAJOR::ROW);
    std::map<int, std::array<double, 3>> atoms_pos;
    for (int i = 0; i < atbasis_wfc.n_atoms; ++i) atoms_pos[i] = {0, 0, 0};
    const auto pairs = generate_atom_pair_from_nat(atbasis_wfc.n_atoms, true);
    const auto ijrs = dispatch_vector_prod(pairs, thermal_rlist, comm_h.myid, comm_h.nprocs, true,
                                           false);
    const auto &times = transform.get_times();
    const auto f = transform.copy_fermionic_time_to_frequency();
    const auto &labels = transform.get_fermionic_indices();
    const std::size_t n_labels = labels.size();
    ThermalSigcRspace result{
        transform.get_fermionic_grid(), {}, mf.get_fermi_dirac_reference().chemical_potential_ha};

    // Certify collectively across all ranks whether scalar G(R, tau) is strictly real
    // for every tau in times via exact k/-k degenerate spectral-projector TR pairing.
    // Broadcast the development option from rank 0 so rank-local settings cannot diverge.
    const int n_spinor = mf.get_n_spinor();
    int allow_real_flag = global::dev_opts.thermal_real_tensor ? 1 : 0;
    MPI_Bcast(&allow_real_flag, 1, MPI_INT, 0, comm_h.comm);
    const bool allow_real_tensor = (allow_real_flag != 0);
    const bool gf_is_real =
        allow_real_tensor && n_spinor == 1 &&
        thermal_gf_all_times_are_real(comm_h, mf, pbc, symmetry_context,
                                      this->use_symmetry_context, atbasis_wfc, pbc.kfrac_list,
                                      times);

    std::optional<RI::GW<int, int, 3, double>> gw_real;
    std::optional<RI::GW<int, int, 3, cplxdb>> gw_cplx;
#ifdef LIBRPA_USE_LIBGDLA
    std::optional<gdla::contractions::GW> gw_gdla_real;
    using PeriodicCplxGW = gdla::contractions::PeriodicGW<cplxdb>;
    std::optional<PeriodicCplxGW> gw_gdla_cplx;
    const bool periodic_gdla = gdla_periodic_grid(pbc);
    const bool use_gf_symmetry =
        this->use_symmetry_context && symmetry_allows_gf_reuse(mf, symmetry_context, pbc.kfrac_list);
    std::optional<bool> last_gdla_paired;
#endif
    std::optional<bool> full_grid_spinor_restore_cache;
    bool solver_initialized = false;
    bool use_real_gw = false;
    bool use_gdla_gw = false;

    const auto process_time_group =
        [&](auto &gw_solver, auto scalar_tag, auto is_gdla_tag,
            const std::vector<std::size_t> &time_group,
            std::map<Vector3_Order<int>, Matz> &&wc_tau_r)
    {
        using Tdata = decltype(scalar_tag);
        constexpr bool is_gdla = decltype(is_gdla_tag)::value;
        using TMap = std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<Tdata>>>;
        const double start_time = MPI_Wtime();

        // Redistribute all R-vector BLACS Wc(R, tau) matrices in a single coalesced
        // MPI_Alltoallv batch (thread-safe under MPI_THREAD_FUNNELED), then unpack
        // into LibRI/LibGDLA tensors in parallel across R vectors.
        struct WBlock
        {
            int i;
            int j;
            std::array<int, 3> r;
            RI::Tensor<Tdata> tensor;
        };
        std::vector<Vector3_Order<int>> r_keys;
        std::vector<const Matz *> mat_ptrs;
        r_keys.reserve(wc_tau_r.size());
        mat_ptrs.reserve(wc_tau_r.size());
        for (const auto &[r, mat] : wc_tau_r)
        {
            r_keys.push_back(r);
            mat_ptrs.push_back(&mat);
        }
        std::vector<ap_p_map<Matz>> ap_blocks_by_r;
        fill_ap_maps_batch_from_blacs_dist_scheduler(ap_blocks_by_r, mat_ptrs, sched_wc,
                                                     atbasis_abf, atbasis_abf, ad_wc);
        wc_tau_r.clear();
        std::vector<std::vector<WBlock>> blocks_by_r(r_keys.size());
#pragma omp parallel for schedule(static)
        for (std::size_t ir = 0; ir < r_keys.size(); ++ir)
        {
            const auto &r = r_keys[ir];
            auto &blocks = ap_blocks_by_r[ir];
            auto &out_vec = blocks_by_r[ir];
            out_vec.reserve(blocks.size());
            for (auto &[ij, block] : blocks)
            {
                const std::size_t ni = atbasis_abf.get_atom_nb(ij.first);
                const std::size_t nj = atbasis_abf.get_atom_nb(ij.second);
                if constexpr (std::is_same_v<Tdata, double>)
                {
                    auto real_buf = std::make_shared<std::valarray<double>>(ni * nj);
                    if (block.is_row_major())
                    {
                        const cplxdb *src = block.ptr();
                        for (std::size_t k = 0; k < ni * nj; ++k) (*real_buf)[k] = src[k].real();
                    }
                    else
                    {
                        for (std::size_t a = 0; a < ni; ++a)
                            for (std::size_t b = 0; b < nj; ++b)
                                (*real_buf)[a * nj + b] = block(a, b).real();
                    }
                    out_vec.push_back({as_int(ij.first), as_int(ij.second), {r.x, r.y, r.z},
                                       RI::Tensor<double>({ni, nj}, std::move(real_buf))});
                }
                else
                {
                    if (block.is_col_major()) block.swap_to_row_major();
                    out_vec.push_back({as_int(ij.first), as_int(ij.second), {r.x, r.y, r.z},
                                       RI::Tensor<cplxdb>({ni, nj}, block.sptr())});
                }
            }
            blocks.clear();
        }
        ap_blocks_by_r.clear();
        TMap ws;
        for (auto &vec : blocks_by_r)
            for (auto &blk : vec)
                ws[blk.i][{blk.j, blk.r}] = std::move(blk.tensor);
        blocks_by_r.clear();
        gw_solver.set_Ws(ws, libri_threshold_Wc);
        ws.clear();
        const double w_ready_time = MPI_Wtime();

        const auto accumulate_channel =
            [&](const std::size_t itau, const TMap &sigmas,
                std::map<int, ap_p_map<std::map<Vector3_Order<int>, Matz>>> &dest_by_freq)
        {
            struct SigBlock
            {
                const Tdata *src;
                std::size_t size;
            };
            std::vector<SigBlock> sig_blocks;
            std::vector<cplxdb *> dst_ptrs;
            for (const auto &[i, jrmap] : sigmas)
                for (const auto &[jr, sigma] : jrmap)
                {
                    const int j = jr.first;
                    const Vector3_Order<int> r{jr.second[0], jr.second[1], jr.second[2]};
                    const auto ni = atbasis_wfc.get_atom_nb(i),
                               nj = atbasis_wfc.get_atom_nb(j);
                    sig_blocks.push_back({sigma.ptr(), ni * nj});
                    for (std::size_t n = 0; n < n_labels; ++n)
                    {
                        auto &rmap = dest_by_freq[labels[n]][{i, j}];
                        auto entry = rmap.find(r);
                        if (entry == rmap.end())
                            entry = rmap.emplace(r, Matz(ni, nj, MAJOR::ROW)).first;
                        dst_ptrs.push_back(entry->second.ptr());
                    }
                }
            // Upstream #131 fixes G^0(tau) = -<T_tau c(tau) c^dagger(0)>, which flips the
            // sign of the Green's function feeding LibRI/LibGDLA. Apply the minus in Sigma^c = -G^0 W^c.
            std::vector<cplxdb> pos_weights(n_labels);
            for (std::size_t n = 0; n < n_labels; ++n) pos_weights[n] = -f(n, itau);
            int nonfinite_found = 0;
            const std::size_t n_blocks = sig_blocks.size();
#pragma omp parallel for schedule(static) reduction(| : nonfinite_found)
            for (std::size_t ib = 0; ib < n_blocks; ++ib)
            {
                const Tdata *src = sig_blocks[ib].src;
                const std::size_t len = sig_blocks[ib].size;
                for (std::size_t n = 0; n < n_labels; ++n)
                {
                    const cplxdb w = pos_weights[n];
                    cplxdb *dst = dst_ptrs[ib * n_labels + n];
                    for (std::size_t k = 0; k < len; ++k)
                    {
                        dst[k] += w * src[k];
                        if (!std::isfinite(dst[k].real()) || !std::isfinite(dst[k].imag()))
                            nonfinite_found = 1;
                    }
                }
            }
            if (nonfinite_found) throw std::overflow_error("nonfinite thermal Sigma");
        };

        const auto finalize_sigma =
            [&](const std::size_t itau, const int spin, TMap &sigmas, const double w_setup_s,
                const double g_setup_s, const double contract_s)
        {
            const double restore_start = MPI_Wtime();
            if (use_rspace_symmetry)
                collective_check(
                    [&]
                    {
                        sigmas = restore_symmetry_ao_rspace_tensor_map_gw(
                            sigmas, symmetry_context,
                            symmetry_context.rspace_sector_stars, atbasis_wfc);
                    });
            if (use_tetra_unfolded_grid)
                collective_check(
                    [&]
                    {
                        sigmas = fold_tetrahedron_sigc_R(sigmas, pbc.period);
                    });
            const double restored_time = MPI_Wtime();
            collective_check([&] { accumulate_channel(itau, sigmas, result.blocks[spin]); });
            if (comm_h.is_root())
                global::lib_printf(
                    "Thermal Sigma tau %zu/%zu spin %d: W setup %.6fs G setup %.6fs "
                    "%s contraction %.6fs symmetry restore %.6fs frequency accumulation "
                    "%.6fs\n",
                    itau + 1, times.size(), spin, w_setup_s, g_setup_s,
                    is_gdla ? "LibGDLA" : "LibRI", contract_s,
                    restored_time - restore_start, MPI_Wtime() - restored_time);
            sigmas.clear();
        };

#ifdef LIBRPA_USE_LIBGDLA
        if constexpr (is_gdla)
        {
            if (n_spinor == 1 && time_group.size() == 2)
            {
                const std::size_t itau0 = time_group[0];
                const std::size_t itau1 = time_group[1];
                const double tau0 = times[itau0];
                const double tau1 = times[itau1];
                const std::array<std::string, 2> names{"positive", "negative"};
                for (int spin = 0; spin < mf.get_n_spins(); ++spin)
                {
                    const double g_start = MPI_Wtime();
                    std::map<double, TMap> gs_pair;
                    collective_check(
                        [&]
                        {
                            build_gf_libri_kserial(mf, atbasis_wfc, spin, 0, 0, pbc,
                                                   symmetry_context, this->use_symmetry_context,
                                                   pbc.kfrac_list, {tau0, tau1}, ijrs, gs_pair);
                        });
                    set_gdla_signed_g(gw_solver, gs_pair.at(tau0), gs_pair.at(tau1),
                                      libri_threshold_G, names, 0);
                    gs_pair.clear();
                    const double g_ready = MPI_Wtime();
                    std::array<TMap, 2> sigma_pair;
                    const bool paired = try_gdla_paired_sigmas(gw_solver, names, sigma_pair, 0);
                    if (paired)
                    {
                        log_gdla_profile(gw_solver, spin + 1, static_cast<int>(itau0 + 1), "both",
                                         0);
                    }
                    else
                    {
                        for (std::size_t k = 0; k < 2; ++k)
                        {
                            gw_solver.cal_Sigmas({"", "", names[k]});
                            log_gdla_profile(gw_solver, spin + 1,
                                             static_cast<int>(time_group[k] + 1),
                                             names[k].c_str(), 0);
                            sigma_pair[k] = std::move(gw_solver.Sigmas);
                        }
                    }
                    const double contracted = MPI_Wtime();
                    if (comm_h.is_root() && paired != last_gdla_paired)
                    {
                        printf_comm_root(
                            comm_h,
                            "Thermal LibGDLA %s CWCG dispatch spin=%d tau_pair=(%zu,%zu) "
                            "paired_calls=%s\n",
                            use_real_gw ? (periodic_gdla ? "periodic" : "Gamma") : "complex",
                            spin + 1, itau0 + 1, itau1 + 1, paired ? "paired" : "separate");
                        last_gdla_paired = paired;
                    }
                    for (const auto &nm : names) gw_solver.free_Gs(nm);
                    const double w_setup_s = (spin == 0) ? (w_ready_time - start_time) : 0.0;
                    const double half_g = 0.5 * (g_ready - g_start);
                    const double half_c = 0.5 * (contracted - g_ready);
                    finalize_sigma(itau0, spin, sigma_pair[0], w_setup_s, half_g, half_c);
                    finalize_sigma(itau1, spin, sigma_pair[1], 0.0, half_g, half_c);
                }
                gw_solver.free_Ws();
                return;
            }
        }
#endif

        if (n_spinor > 1)
        {
            if constexpr (std::is_same_v<Tdata, cplxdb>)
            {
                std::vector<double> group_taus;
                group_taus.reserve(time_group.size());
                for (const std::size_t idx : time_group) group_taus.push_back(times[idx]);

                const auto finalize_soc_sigma =
                    [&](const std::size_t itau, const int spin, gw_spinor_ztensor_maps_t &channels,
                        const double w_setup_s, const double g_setup_s, const double contract_s,
                        const double group_g_start)
                {
                    const double restore_start_time = MPI_Wtime();
                    if (use_rspace_symmetry)
                        collective_check(
                            [&]
                            {
                                channels = restore_symmetry_spinor_ao_rspace_tensor_map_gw(
                                    channels, symmetry_context,
                                    symmetry_context.rspace_sector_stars, atbasis_wfc);
                            });
                    if (use_tetra_unfolded_grid)
                        collective_check(
                            [&]
                            {
                                for (auto &ch : channels)
                                    ch = fold_tetrahedron_sigc_R(ch, pbc.period);
                            });
                    const double restored_time = MPI_Wtime();
                    collective_check(
                        [&]
                        {
                            for (int is1 = 0; is1 < n_spinor; ++is1)
                                for (int is2 = 0; is2 < n_spinor; ++is2)
                                    accumulate_channel(
                                        itau, channels[static_cast<std::size_t>(is1 * 2 + is2)],
                                        result.spinor_blocks[spin][is1][is2]);
                        });
                    if (comm_h.is_root())
                        global::lib_printf(
                            "Thermal SOC Sigma tau %zu/%zu spin %d: W setup %.6fs G setup %.6fs "
                            "%s contraction %.6fs symmetry restore %.6fs frequency accumulation "
                            "%.6fs (elapsed %.6fs)\n",
                            itau + 1, times.size(), spin, w_setup_s, g_setup_s,
                            is_gdla ? "LibGDLA" : "LibRI", contract_s,
                            restored_time - restore_start_time, MPI_Wtime() - restored_time,
                            MPI_Wtime() - group_g_start);
                    for (auto &ch : channels) ch.clear();
                };

                for (int spin = 0; spin < mf.get_n_spins(); ++spin)
                {
                    const double g_start_time = MPI_Wtime();
                    std::vector<std::array<TMap, 4>> gs_by_tau;
                    collective_check(
                        [&]
                        {
                            build_gf_libri_kserial_spinor_all4_multi(
                                mf, atbasis_wfc, spin, pbc, symmetry_context,
                                this->use_symmetry_context, pbc.kfrac_list, group_taus, ijrs,
                                gs_by_tau, &full_grid_spinor_restore_cache);
                        });
                    const double g_build_s = MPI_Wtime() - g_start_time;

#ifdef LIBRPA_USE_LIBGDLA
                    if constexpr (is_gdla)
                    {
                        if (time_group.size() == 2)
                        {
                            const std::size_t itau0 = time_group[0];
                            const std::size_t itau1 = time_group[1];
                            const std::array<std::string, 2> names{"positive", "negative"};
                            double g_set_total = g_build_s;
                            double contract_total = 0.0;
                            std::array<gw_spinor_ztensor_maps_t, 2> channels_pair;
                            for (std::size_t ch_idx = 0; ch_idx < 4; ++ch_idx)
                            {
                                const double t0 = MPI_Wtime();
                                set_gdla_signed_g(gw_solver, gs_by_tau[0][ch_idx],
                                                  gs_by_tau[1][ch_idx], libri_threshold_G, names,
                                                  0);
                                gs_by_tau[0][ch_idx].clear();
                                gs_by_tau[1][ch_idx].clear();
                                const double t1 = MPI_Wtime();
                                std::array<TMap, 2> sigma_pair;
                                const bool paired =
                                    try_gdla_paired_sigmas(gw_solver, names, sigma_pair, 0);
                                if (paired)
                                {
                                    log_gdla_profile(gw_solver, spin + 1,
                                                     static_cast<int>(itau0 + 1), "both", 0);
                                }
                                else
                                {
                                    for (std::size_t k = 0; k < 2; ++k)
                                    {
                                        gw_solver.cal_Sigmas({"", "", names[k]});
                                        log_gdla_profile(gw_solver, spin + 1,
                                                         static_cast<int>(time_group[k] + 1),
                                                         names[k].c_str(), 0);
                                        sigma_pair[k] = std::move(gw_solver.Sigmas);
                                        gw_solver.Sigmas.clear();
                                    }
                                }
                                const double t2 = MPI_Wtime();
                                g_set_total += t1 - t0;
                                contract_total += t2 - t1;
                                if (comm_h.is_root() && paired != last_gdla_paired)
                                {
                                    printf_comm_root(
                                        comm_h,
                                        "Thermal SOC LibGDLA complex CWCG dispatch spin=%d "
                                        "tau_pair=(%zu,%zu) paired_calls=%s\n",
                                        spin + 1, itau0 + 1, itau1 + 1,
                                        paired ? "paired" : "separate");
                                    last_gdla_paired = paired;
                                }
                                for (const auto &nm : names) gw_solver.free_Gs(nm);
                                channels_pair[0][ch_idx] = std::move(sigma_pair[0]);
                                channels_pair[1][ch_idx] = std::move(sigma_pair[1]);
                            }
                            const double w_setup_s = (spin == 0) ? (w_ready_time - start_time) : 0.0;
                            finalize_soc_sigma(itau0, spin, channels_pair[0], w_setup_s,
                                               0.5 * g_set_total, 0.5 * contract_total,
                                               g_start_time);
                            finalize_soc_sigma(itau1, spin, channels_pair[1], 0.0,
                                               0.5 * g_set_total, 0.5 * contract_total,
                                               g_start_time);
                            continue;
                        }
                    }
#endif
                    const double per_tau_g_build =
                        g_build_s / static_cast<double>(std::max<std::size_t>(1, time_group.size()));
                    for (std::size_t gi = 0; gi < time_group.size(); ++gi)
                    {
                        const std::size_t itau = time_group[gi];
                        double g_total = per_tau_g_build;
                        double contract_total = 0.0;
                        gw_spinor_ztensor_maps_t channels;
                        for (std::size_t ch_idx = 0; ch_idx < 4; ++ch_idx)
                        {
                            const double t0 = MPI_Wtime();
                            gw_solver.set_Gs(gs_by_tau[gi][ch_idx], libri_threshold_G);
                            gs_by_tau[gi][ch_idx].clear();
                            const double t1 = MPI_Wtime();
                            gw_solver.cal_Sigmas();
                            const double t2 = MPI_Wtime();
                            g_total += t1 - t0;
                            contract_total += t2 - t1;
                            channels[ch_idx] = std::move(gw_solver.Sigmas);
                            gw_solver.free_Gs();
                            gw_solver.Sigmas.clear();
                        }
                        const double w_setup_s =
                            (gi == 0 && spin == 0) ? (w_ready_time - start_time) : 0.0;
                        finalize_soc_sigma(itau, spin, channels, w_setup_s, g_total, contract_total,
                                           g_start_time);
                    }
                }
            }
            gw_solver.free_Ws();
            return;
        }

        for (std::size_t gi = 0; gi < time_group.size(); ++gi)
        {
            const std::size_t itau = time_group[gi];
            const double tau = times[itau];
            const double w_setup_s = (gi == 0) ? (w_ready_time - start_time) : 0.0;
            for (int spin = 0; spin < mf.get_n_spins(); ++spin)
            {
                const double g_start_time = MPI_Wtime();
                std::map<double, TMap> gs;
                collective_check(
                    [&]
                    {
                        build_gf_libri_kserial(mf, atbasis_wfc, spin, 0, 0, pbc, symmetry_context,
                                               this->use_symmetry_context, pbc.kfrac_list, {tau},
                                               ijrs, gs);
                    });
                gw_solver.set_Gs(gs.at(tau), libri_threshold_G);
                const double g_ready_time = MPI_Wtime();
                gw_solver.cal_Sigmas();
                const double contracted_time = MPI_Wtime();
                gw_solver.free_Gs();
                finalize_sigma(itau, spin, gw_solver.Sigmas, spin == 0 ? w_setup_s : 0.0,
                               g_ready_time - g_start_time, contracted_time - g_ready_time);
            }
        }
        gw_solver.free_Ws();
    };

    thermal_Wc_freq_q_to_tau_R_stream_grouped(
        comm_h, wc_freq_q, pbc, transform, thermal_rlist,
        [&](const std::vector<std::size_t> &time_group, const bool wc_is_real,
            std::map<Vector3_Order<int>, Matz> &&wc_tau_r)
        {
            if (!solver_initialized)
            {
                use_real_gw = gf_is_real && wc_is_real;
                printf_comm_root(
                    comm_h,
                    "Thermal Sigma real-tensor check: gf_is_real=%d wc_is_real=%d -> scalar=%s\n",
                    gf_is_real ? 1 : 0, wc_is_real ? 1 : 0, use_real_gw ? "real" : "complex");
#ifdef LIBRPA_USE_LIBGDLA
                if (request_gdla)
                {
                    const bool gdla_supported =
                        !use_tetra_unfolded_grid && (periodic_gdla || gdla_gamma_grid(pbc)) &&
                        atbasis_wfc.n_atoms > 0 &&
                        (!use_rspace_symmetry ||
                         (use_real_gw ? gdla_output_sectors<gdla::contractions::GW>
                                      : gdla_output_sectors<PeriodicCplxGW>));
                    if (gdla_supported)
                    {
                        const auto atom_nw = atbasis_wfc.get_atom_nb_map<int>();
                        const auto naux = atbasis_abf.get_atom_nb_map<int>();
                        if (use_real_gw)
                        {
                            gw_gdla_real.emplace();
                            gw_gdla_real->use_gpu(use_gpu);
                            gdla_gw_layout(*gw_gdla_real, atom_nw, naux, use_rspace_symmetry,
                                           periodic_gdla || (use_gpu && comm_h.nprocs > 1));
                            if (!periodic_gdla && !use_rspace_symmetry && !use_gpu)
                                configure_gdla_cpu_panels(*gw_gdla_real, 0);
                            gw_gdla_real->set_parallel(comm_h.comm, atoms_pos, pbc.latvec_array,
                                                       libri_period);
                            gw_gdla_real->set_Cs(lri_cs.data_libri, libri_threshold_C);
                            if (use_rspace_symmetry)
                            {
                                gw_gdla_real->set_symmetry(true, irreducible_sector);
#if __has_include(<gdla/contractions/detail/periodic_gw_stars.hpp>)
                                if (periodic_gdla && use_gf_symmetry &&
                                    mf.get_n_spins() == 1 && mf.get_n_spinor() == 1 &&
                                    atbasis_abf.has_l_shells() && atbasis_wfc.has_l_shells())
                                {
                                    const auto allowed =
                                        gw_x_symmetry_operations(mf, symmetry_context,
                                                                 pbc.kfrac_list);
                                    gw_gdla_real->set_x_stars(
                                        gdla_x_stars(comm_h.comm, symmetry_context, atbasis_abf,
                                                     atbasis_wfc, pbc.period_array, allowed));
                                }
#endif
                            }
                            printf_comm_root(
                                comm_h, "Thermal LibGDLA %s CWCG backend=%s (scalar=real)\n",
                                periodic_gdla ? "periodic" : "Gamma",
                                gdla_contraction_device(use_gpu));
                        }
                        else
                        {
                            gw_gdla_cplx.emplace(atom_nw, naux);
                            gw_gdla_cplx->use_gpu(use_gpu);
                            gw_gdla_cplx->set_parallel(comm_h.comm, atoms_pos, pbc.latvec_array,
                                                       libri_period);
                            std::map<int, std::map<std::pair<int, std::array<int, 3>>,
                                                   RI::Tensor<cplxdb>>> cs;
                            for (const auto &[i, jrmap] : lri_cs.data_libri)
                                for (const auto &[jr, c] : jrmap)
                                    cs[i][jr] = RI::Global_Func::convert<cplxdb>(c);
                            gw_gdla_cplx->set_Cs(cs, libri_threshold_C);
                            if (use_rspace_symmetry)
                                gw_gdla_cplx->set_symmetry(true, irreducible_sector);
                            printf_comm_root(
                                comm_h, "Thermal LibGDLA %s CWCG backend=%s (scalar=complex)\n",
                                periodic_gdla ? "periodic" : "Gamma",
                                gdla_contraction_device(use_gpu));
                        }
                        use_gdla_gw = true;
                    }
                }
#endif
                if (!use_gdla_gw)
                {
                    if (use_real_gw)
                    {
                        gw_real.emplace();
                        if (use_gpu && !configure_libri_contraction_device(
                                           gw_real->lri, atbasis_wfc.get_atom_nb_map<int>(), true))
                            throw std::runtime_error(
                                "thermal GPU contraction requires LIBRPA_USE_LIBRI_GPU");
                        printf_comm_root(comm_h, "Thermal LibRI CWCG backend=%s (scalar=real)\n",
                                         use_gpu ? "GPU" : "CPU");
                        gw_real->set_parallel(comm_h.comm, atoms_pos, pbc.latvec_array,
                                              libri_period);
                        gw_real->set_symmetry(false, {});
                        if (use_rspace_symmetry)
                            gw_real->lri.filter_atom =
                                std::make_shared<
                                    LibriOutputOnlySymmetryFilter<int, std::array<int, 3>, double>>(
                                    gw_real->lri.period, irreducible_sector);
                        gw_real->set_Cs(lri_cs.data_libri, libri_threshold_C);
                    }
                    else
                    {
                        gw_cplx.emplace();
                        if (use_gpu && !configure_libri_contraction_device(
                                           gw_cplx->lri, atbasis_wfc.get_atom_nb_map<int>(), true))
                            throw std::runtime_error(
                                "thermal GPU contraction requires LIBRPA_USE_LIBRI_GPU");
                        printf_comm_root(comm_h, "Thermal LibRI CWCG backend=%s (scalar=complex)\n",
                                         use_gpu ? "GPU" : "CPU");
                        gw_cplx->set_parallel(comm_h.comm, atoms_pos, pbc.latvec_array,
                                              libri_period);
                        gw_cplx->set_symmetry(false, {});
                        if (use_rspace_symmetry)
                            gw_cplx->lri.filter_atom =
                                std::make_shared<
                                    LibriOutputOnlySymmetryFilter<int, std::array<int, 3>, cplxdb>>(
                                    gw_cplx->lri.period, irreducible_sector);
                        std::map<int, std::map<std::pair<int, std::array<int, 3>>,
                                               RI::Tensor<cplxdb>>> cs;
                        for (const auto &[i, jrmap] : lri_cs.data_libri)
                            for (const auto &[jr, c] : jrmap)
                                cs[i][jr] = RI::Global_Func::convert<cplxdb>(c);
                        gw_cplx->set_Cs(cs, libri_threshold_C);
                    }
                }
                solver_initialized = true;
            }
#ifdef LIBRPA_USE_LIBGDLA
            if (use_gdla_gw)
            {
                if (use_real_gw)
                    process_time_group(*gw_gdla_real, 0.0, std::true_type{}, time_group,
                                       std::move(wc_tau_r));
                else
                    process_time_group(*gw_gdla_cplx, cplxdb{}, std::true_type{}, time_group,
                                       std::move(wc_tau_r));
                return;
            }
#endif
            if (use_real_gw)
                process_time_group(*gw_real, 0.0, std::false_type{}, time_group,
                                   std::move(wc_tau_r));
            else
                process_time_group(*gw_cplx, cplxdb{}, std::false_type{}, time_group,
                                   std::move(wc_tau_r));
        },
        wc_positive_even_only, &ad_wc);
    return result;
#endif
}

void G0W0::build_spacetime(
    const LibrpaParallelRouting parallel_routing,
    const AtomicBasis& atbasis_abf,
    const Cs_LRI &LRI_Cs,
    std::map<double, std::map<Vector3_Order<double>, Matz>> &Wc_freq_q,
    const ArrayDesc &ad_Wc,
    std::map<double, atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old>
        *Wc_freq_q_atom_pair,
    std::map<Vector3_Order<double>, ComplexMatrix> *sinvS,
    const AtomicBasis *basis_aux_compressed,
    const AtomicBasis *basis_aux_unfold,
    const BlacsCtxtHandler *blacs_ctxt_h,
    const ArrayDesc *desc_wfc_in,
    std::map<double, std::map<Vector3_Order<int>, Matd>> *Wc_gamma_freq_R,
    [[maybe_unused]] bool use_gpu)
{
    using global::profiler;
    using global::lib_printf_root;
    using global::ofs_myid;

    if (!uses_libri_layout(parallel_routing))
    {
        comm_h.barrier();
        throw LIBRPA_RUNTIME_ERROR("not implemented");
    }

    const bool request_gdla = parallel_routing == LIBRPA_ROUTING_LIBGDLA;
#ifndef LIBRPA_USE_LIBGDLA
    if (request_gdla) throw LIBRPA_RUNTIME_ERROR("LibGDLA CWCG requires LIBRPA_USE_LIBGDLA=ON");
#endif
    lib_printf_root("Calculating correlation self-energy by space-time method\n");
    if (!tfg.has_time_grids())
    {
        lib_printf_root("Parsed time-frequency object do not have time grids, exiting\n");
        comm_h.barrier();
        throw LIBRPA_RUNTIME_ERROR("input TFGrids object has no time grids");
    }
    if (is_thermal_sigc_)
    {
        reset_rspace();
        reset_kspace();
    }
    comm_h.barrier();

    const bool use_complex_tensor = mf.get_n_spinor() > 1;
    if (use_complex_tensor)
        lib_printf_root("Using complex tensor\n");
    else
        lib_printf_root("Using real tensor\n");

    assert(ad_Wc.initialized());
    // assert(blacs_sigc_h.initialized());
    // blacs_sigc_h_ = blacs_sigc_h;

    const int natom = this->atbasis_wfc.n_atoms;

    std::ofstream ofs_sigmac_r;

#ifndef LIBRPA_USE_LIBRI
    if (comm_h.myid == 0)
    {
        std::cout << "LIBRA::G0W0::build_spacetime is only implemented on top of LibRI" << std::endl;
        std::cout << "Please recompiler LibRPA with -DUSE_LIBRI and configure include path" << std::endl;
    }
    comm_h.barrier();
    throw LIBRPA_RUNTIME_ERROR("compilation");
#else
    const bool use_atom_pair_Wc = Wc_freq_q_atom_pair != nullptr;

    using dtensor_map = std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<double>>>;
    using ztensor_map = std::map<int, std::map<std::pair<int, std::array<int, 3>>, RI::Tensor<cplxdb>>>;
    std::map<double, dtensor_map> tau_Wc_libri;
    std::map<double, ztensor_map> tau_Wc_libri_cplx;

    // Keep the time grid compressed until each tau is needed by Sigma_c.
    std::map<double, ap_n_map<std::map<Vector3_Order<double>, Matz>>> Wc_tau_q;
    std::optional<Chi0> unfold_helper;
    int full_q = 0;
    bool restore_wc_symmetry = false;

    if (use_atom_pair_Wc)
    {
        if (sinvS == nullptr || basis_aux_compressed == nullptr || basis_aux_unfold == nullptr ||
            blacs_ctxt_h == nullptr || desc_wfc_in == nullptr)
            throw LIBRPA_RUNTIME_ERROR(
                "shrink Wc build_spacetime requires sinvS, compressed/full ABF bases, BLACS context, and WFC descriptor");

        // Full live KS grids can retain an IBZ producer Coulomb grid. Once
        // screening has restored W to all q, CT must allocate that actual grid;
        // allocating only producer representatives loses (or dereferences) q blocks.
        int local_full_q = 0, local_partial_q = 0;
        for (const auto &[frequency, atoms] : *Wc_freq_q_atom_pair)
            for (const auto &[left, rights] : atoms)
                for (const auto &[right, qs] : rights)
                {
                    if (qs.size() == pbc.get_n_cells_bvk())
                        local_full_q = 1;
                    else if (!qs.empty())
                        local_partial_q = 1;
                }
        int partial_q = 0;
        comm_h.allreduce(&local_full_q, &full_q, 1, MPI_MAX);
        comm_h.allreduce(&local_partial_q, &partial_q, 1, MPI_MAX);
        if (full_q && partial_q)
            throw LIBRPA_RUNTIME_ERROR("compressed W has inconsistent q-grid coverage");
        const auto &wc_qlist = full_q ? pbc.klist_full : pbc.klist_coul;
        restore_wc_symmetry = this->use_symmetry_context && !full_q;

        unfold_helper.emplace(mf, atbasis_wfc, *basis_aux_compressed, pbc, symmetry_context,
                              tfg, kblacs_ctxt, *desc_wfc_in, is_eigvec_k_distributed_,
                              this->use_symmetry_context);

        if (output_wc_rf)
        {
            const int ifreq_end = wc_rf_checked_ifreq_end(
                ifreq_output_wc_start, ifreq_output_wc_end, tfg.get_n_grids());
            profiler.start("write_Wc_freq_R", "Export Wc(R,w) to file");
            for (int ifreq = ifreq_output_wc_start; ifreq != ifreq_end; ++ifreq)
            {
                const auto freq = tfg.get_freq_nodes()[ifreq];
                auto freq_iter = Wc_freq_q_atom_pair->find(freq);
                // Unfold and Fourier/export contain collectives. A rank with
                // no atom pairs must participate with an empty local map.
                atom_mapping<std::map<Vector3_Order<double>, Matz>>::pair_t_old Wc_q;
                if (freq_iter != Wc_freq_q_atom_pair->end()) Wc_q = freq_iter->second;

                profiler.start("unfold_Wc_abfs", "Do shrink transformation");
                unfold_helper->unfold_abfs_Wc_q(*sinvS, Wc_q, wc_qlist, *basis_aux_unfold,
                                                *blacs_ctxt_h);
                profiler.stop("unfold_Wc_abfs");

                profiler.start("construct_Wc_freq_lower_half", "Construct Lower Half of Wc(q,w)");
                complete_hermitian_Wc_q_blocks(Wc_q);
                profiler.stop("construct_Wc_freq_lower_half");

                atom_mapping<std::map<Vector3_Order<int>, Matz>>::pair_t_old Wc_R =
                    FT_Wc_q2R(comm_h, *basis_aux_unfold, symmetry_context, std::move(Wc_q), tfg, pbc,
                                      pbc.Rlist, true, output_dir, restore_wc_symmetry);
                if (output_wc_rf_atom_pair)
                    write_wc_rf_atom_blocks(Wc_R, pbc, output_dir, ifreq, freq);
                else
                    write_wc_rf_full_matrix_from_atom_blocks(
                        Wc_R, atbasis_abf, ad_Wc, pbc, output_dir, ifreq, freq);
            }
            profiler.stop("write_Wc_freq_R");
        }

        profiler.start("g0w0_build_spacetime_wt_ft_wc", "Tranform Wc (q,w) -> (q,t)");
        Wc_tau_q = CT_Wc_freq2time_q(comm_h, *basis_aux_compressed, std::move(*Wc_freq_q_atom_pair),
                                     tfg, pbc.get_n_cells_bvk(), pbc.Rlist, wc_qlist);
        release_free_mem();
        profiler.stop("g0w0_build_spacetime_wt_ft_wc");

        lib_printf_root("Time for Fourier transform of Wc in GW (seconds, Wall/CPU): %f %f\n",
                        profiler.get_wall_time_last("g0w0_build_spacetime_wt_ft_wc"),
                        profiler.get_cpu_time_last("g0w0_build_spacetime_wt_ft_wc"));
    }
    else // !use_atom_pair_Wc
    {
        // Transform from frequency/reciprocal to time/real-space
        profiler.start("g0w0_build_spacetime_ct_ft_wc", "Transform Wc (q,w) -> (R,t)");
        const bool use_real_dense_wc = global::dev_opts.use_real_dense_gw_wc
                                       && !use_complex_tensor && !output_wc_rf;
        if (Wc_gamma_freq_R == nullptr && global::dev_opts.use_real_dense_gw_wc && !use_real_dense_wc)
        {
            lib_printf_root(
                "Developer real dense Wc path disabled for %s\n",
                use_complex_tensor ? "complex/spinor tensors" : "output_wc_rf");
        }

        profiler.start("g0w0_build_spacetime_ct_ft_real_work", "Perform transformation");
        if (Wc_gamma_freq_R != nullptr || use_real_dense_wc)
        {
            if (Wc_gamma_freq_R == nullptr)
                lib_printf_root("Using developer real-storage dense Wc CT/FT path\n");
            auto Wc_tau_R_blacs = Wc_gamma_freq_R != nullptr
                ? CT_Wc_gamma_real(*Wc_gamma_freq_R, pbc, tfg, output_wc_rf,
                    ifreq_output_wc_start, ifreq_output_wc_end, output_wc_rf_atom_pair,
                    output_dir, ad_Wc, atbasis_abf)
                : CT_FT_Wc_freq_q_real(comm_h, Wc_freq_q, pbc, tfg, &ad_Wc, &atbasis_abf,
                                         &qpoint_view, &symmetry_context);
            release_free_mem();
            profiler.stop("g0w0_build_spacetime_ct_ft_real_work");
            prepare_dense_wc_libri<double>(Wc_tau_R_blacs, tau_Wc_libri, atbasis_abf, ad_Wc);
        }
        else
        {
            auto Wc_tau_R_blacs = CT_FT_Wc_freq_q(
                comm_h, Wc_freq_q, pbc, tfg, true, output_wc_rf,
                ifreq_output_wc_start, ifreq_output_wc_end, output_wc_rf_atom_pair,
                output_dir, &ad_Wc, &atbasis_abf, &qpoint_view, &symmetry_context);
            release_free_mem();
            profiler.stop("g0w0_build_spacetime_ct_ft_real_work");
            if (use_complex_tensor)
                prepare_dense_wc_libri<cplxdb>(Wc_tau_R_blacs, tau_Wc_libri_cplx,
                                               atbasis_abf, ad_Wc);
            else
                prepare_dense_wc_libri<double>(Wc_tau_R_blacs, tau_Wc_libri,
                                                atbasis_abf, ad_Wc);
        }
        profiler.stop("g0w0_build_spacetime_ct_ft_wc");
        lib_printf_root("Time for Fourier transform of Wc in GW (seconds, Wall/CPU): %f %f\n",
                        profiler.get_wall_time_last("g0w0_build_spacetime_ct_ft_wc"),
                        profiler.get_cpu_time_last("g0w0_build_spacetime_ct_ft_wc"));
    }

    RI::GW<int, int, 3, double> gw_libri;
    RI::GW<int, int, 3, cplxdb> gw_libri_cplx;

    std::map<int,std::array<double,3>> atoms_pos;
    // Dummy atoms position
    for (int i = 0; i != natom; i++)
        atoms_pos.insert(std::pair<int, std::array<double, 3>>{i, {0, 0, 0}});
    const auto atom_nw = atbasis_wfc.get_atom_nb_map<int>();

    global::profiler.start("g0w0_build_spacetime_2", request_gdla ?
                           "Setup LibGDLA G0W0 object and C data" : "Setup LibRI G0W0 object and C data");
    const auto &symmetry_ctx = this->symmetry_context;
    const auto wfc_layouts = atbasis_wfc.build_species_basis_layouts(symmetry_ctx.atom_to_type);
    const auto n_full_rspace_blocks =
        static_cast<std::size_t>(natom) * static_cast<std::size_t>(natom) * pbc.Rlist.size();
    const bool symmetry_reduces_rspace =
        symmetry_ctx.count_irreducible_blocks() < n_full_rspace_blocks;
    const bool sigc_rspace_symmetry_available =
        this->use_symmetry_context
        && symmetry_ctx.available
        && symmetry_species_layouts_match_atom_counts(
            wfc_layouts, symmetry_ctx.atom_to_type, atbasis_wfc.get_atom_nb_map())
        && !symmetry_ctx.irreducible_sector.empty()
        && !symmetry_ctx.rspace_sector_stars.empty()
        && !symmetry_ctx.rspace_operations.empty()
        && symmetry_ctx.atom_to_type.size() == static_cast<std::size_t>(natom)
        && symmetry_ctx.input_coord_frac.size() == static_cast<std::size_t>(natom)
        && symmetry_reduces_rspace;
    const bool sigc_band_space_complete =
        rspace_symmetry_has_complete_band_space(mf, -1);
    const bool use_gf_symmetry = this->use_symmetry_context &&
        symmetry_allows_gf_reuse(mf, symmetry_ctx, pbc.kfrac_list);
    const bool use_input_sigc_symmetry =
        sigc_rspace_symmetry_available && sigc_band_space_complete;
#ifdef LIBRPA_USE_LIBGDLA
    std::optional<gdla::contractions::GW> gw_gdla;
    using SpinorGW = gdla::contractions::PeriodicGW<cplxdb>;
    std::optional<SpinorGW> gw_gdla_cplx;
    std::optional<bool> last_gdla_cwcg_paired;
    const bool periodic_gdla = gdla_periodic_grid(pbc);
    if (request_gdla)
    {
        const auto time_nodes = tfg.get_time_nodes();
        const bool supported = (periodic_gdla || gdla_gamma_grid(pbc))
                            && natom > 0
                            && (!use_input_sigc_symmetry ||
                                (use_complex_tensor ? gdla_output_sectors<SpinorGW>
                                                    : gdla_output_sectors<gdla::contractions::GW>))
                            && std::all_of(time_nodes.begin(), time_nodes.end(), [](double t) { return t > 0.0; });
        if (supported && use_complex_tensor)
        {
            gw_gdla_cplx.emplace(atom_nw, atbasis_abf.get_atom_nb_map<int>());
            gw_gdla_cplx->use_gpu(use_gpu);
            gw_gdla_cplx->set_parallel(comm_h.comm, atoms_pos, pbc.latvec_array, pbc.period_array);
            printf_comm_root(comm_h, "LibGDLA periodic spinor CWCG enabled (%s, %d MPI ranks)\n",
                             gdla_contraction_device(use_gpu), comm_h.nprocs);
        }
        else if (supported)
        {
            gw_gdla.emplace();
            const auto naux = atbasis_abf.get_atom_nb_map<int>();
            gw_gdla->use_gpu(use_gpu);
            gdla_gw_layout(*gw_gdla, atom_nw, naux, use_input_sigc_symmetry,
                           periodic_gdla || (use_gpu && comm_h.nprocs > 1));
            if (!periodic_gdla && !use_input_sigc_symmetry && !use_gpu)
                configure_gdla_cpu_panels(*gw_gdla, 0);
            gw_gdla->set_parallel(comm_h.comm, atoms_pos, pbc.latvec_array, pbc.period_array);
            gw_gdla->set_Cs(LRI_Cs.data_libri, this->libri_threshold_C);
            printf_comm_root(comm_h, "LibGDLA %s CWCG enabled (%s, %d MPI ranks)\n",
                             periodic_gdla ? "periodic" : "Gamma",
                             gdla_contraction_device(use_gpu), comm_h.nprocs);
        }
        else
            throw LIBRPA_RUNTIME_ERROR("Requested LibGDLA CWCG requires a supported grid, symmetry layout and positive time nodes");
    }
    if (!use_complex_tensor && !gw_gdla)
#else
    if (!use_complex_tensor)
#endif
    {
        const bool libri_gpu = configure_libri_contraction_device(gw_libri.lri, atom_nw, use_gpu);
        printf_comm_root(comm_h, "LibRI CWCG backend=%s\n", libri_gpu ? "GPU" : "CPU");
        gw_libri.set_parallel(comm_h.comm, atoms_pos, pbc.latvec_array, pbc.period_array);
        gw_libri.set_Cs(LRI_Cs.data_libri, this->libri_threshold_C);
    }

    if (use_complex_tensor)
    {
#ifdef LIBRPA_USE_LIBGDLA
        if (!gw_gdla_cplx)
#endif
        {
            const bool libri_gpu = configure_libri_contraction_device(gw_libri_cplx.lri, atom_nw, use_gpu);
            printf_comm_root(comm_h, "LibRI CWCG backend=%s\n", libri_gpu ? "GPU" : "CPU");
            gw_libri_cplx.set_parallel(comm_h.comm, atoms_pos, pbc.latvec_array, pbc.period_array);
        }
        ztensor_map data_libri;
        for (const auto &I_JR_C : LRI_Cs.data_libri)
        {
            const auto I = I_JR_C.first;
            for (const auto &JR_C : I_JR_C.second)
            {
                const auto J = JR_C.first.first;
                const auto R = JR_C.first.second;
                const auto &C = JR_C.second;
                auto JR = std::pair<int, std::array<int, 3>>(J, R);
                data_libri[I][JR] = RI::Global_Func::convert<cplxdb>(C);
            }
        }
#ifdef LIBRPA_USE_LIBGDLA
        if (gw_gdla_cplx)
            gw_gdla_cplx->set_Cs(data_libri, this->libri_threshold_C);
        else
#endif
            gw_libri_cplx.set_Cs(data_libri, this->libri_threshold_C);
    }

    if (sigc_rspace_symmetry_available && !sigc_band_space_complete && comm_h.is_root())
    {
        global::lib_printf(
            "GW real-space self-energy irreducible-sector contraction disabled: "
            "%d response bands do not span the complete %d-state AO space; "
            "k-star and q-star symmetry remain active\n",
            mf.get_n_bands(), mf.get_n_aos() * mf.get_n_spinor());
    }
    const auto libri_sigc_irreducible_sector =
        use_input_sigc_symmetry
            ? convert_symmetry_irreducible_sector_to_libri_gw(
                  symmetry_ctx.irreducible_sector, this->pbc.period_array)
            : std::map<std::pair<int, int>, std::set<std::array<int, 3>>>{};
    const bool restore_input_sigc_output = use_input_sigc_symmetry;
    const auto& symmetry_sector_stars = symmetry_ctx.rspace_sector_stars;
    if (use_input_sigc_symmetry)
    {
        printf_comm_root(comm_h, "Reducing GW real-space self-energy outputs with symmetry irreducible sectors\n");
#ifdef LIBRPA_USE_LIBGDLA
        if (gw_gdla_cplx)
            gw_gdla_cplx->set_symmetry(true, libri_sigc_irreducible_sector);
        else if (gw_gdla)
        {
            gw_gdla->set_symmetry(true, libri_sigc_irreducible_sector);
#if __has_include(<gdla/contractions/detail/periodic_gw_stars.hpp>)
            if (periodic_gdla && use_gf_symmetry && mf.get_n_spins() == 1 && mf.get_n_spinor() == 1 &&
                atbasis_abf.has_l_shells() && atbasis_wfc.has_l_shells())
            {
                const auto allowed = gw_x_symmetry_operations(mf, symmetry_ctx, pbc.kfrac_list);
                if (!allowed.empty())
                    global::ofs_myid << "GW C-G spectrum-compatible operations: "
                                     << std::count(allowed.begin(), allowed.end(), true)
                                     << "/" << allowed.size() << std::endl;
                gw_gdla->set_x_stars(gdla_x_stars(
                    comm_h.comm, symmetry_ctx, atbasis_abf, atbasis_wfc, pbc.period_array, allowed));
            }
#endif
        }
        else
#endif
        if (use_complex_tensor)
        {
            gw_libri_cplx.lri.filter_atom =
                std::make_shared<LibriOutputOnlySymmetryFilter<int, std::array<int, 3>, cplxdb>>(
                    gw_libri_cplx.lri.period, libri_sigc_irreducible_sector);
        }
        else
        {
            gw_libri.lri.filter_atom =
                std::make_shared<LibriOutputOnlySymmetryFilter<int, std::array<int, 3>, double>>(
                    gw_libri.lri.period, libri_sigc_irreducible_sector);
        }
    }
    else if (!request_gdla)
    {
        if (use_complex_tensor)
            gw_libri_cplx.set_symmetry(false, {});
        else
            gw_libri.set_symmetry(false, {});
    }
    profiler.stop("g0w0_build_spacetime_2");
    lib_printf_root("Time for %s G0W0 setup (seconds, Wall/CPU): %f %f\n",
            request_gdla ? "LibGDLA" : "LibRI",
            profiler.get_wall_time_last("g0w0_build_spacetime_2"),
            profiler.get_cpu_time_last("g0w0_build_spacetime_2"));

    const auto tot_atpair_ordered = generate_atom_pair_from_nat(natom, true);
    const auto &Rlist = this->pbc.Rlist;
    auto IJR_local_gf = dispatch_vector_prod(tot_atpair_ordered, Rlist, ad_Wc.myid(), ad_Wc.nprocs(), true, false);
    ofs_myid << "#IJR_local_gf: " << IJR_local_gf.size() << std::endl;

    ArrayDesc desc_gf;
    IndexScheduler sched_gf;
    std::vector<Vector3_Order<int>> Rs_gf;
    if (this->is_eigvec_k_distributed_)
    {
        profiler.start("g0w0_build_spacetime_prepare_gf_index");
        const int n_basis_ao = mf.get_n_aos();
        desc_gf = kblacs_ctxt.create_array_desc(n_basis_ao, n_basis_ao);
        const auto map_gf_atpairs_balanced =
            get_balanced_ap_distribution_for_consec_descriptor(atbasis_wfc, atbasis_wfc, desc_gf);
        sched_gf.init(map_gf_atpairs_balanced, atbasis_wfc, atbasis_wfc, desc_gf, false);
        const auto iRs = dispatcher_balanced(0, Rlist.size(), kblacs_ctxt.kpoints_local().size(),
                                             true, kblacs_ctxt.comm_kpoint_h.comm);
        Rs_gf.reserve(iRs.size());
        for (const auto &iR: iRs)
            Rs_gf.push_back(Rlist[iR]);
        profiler.stop("g0w0_build_spacetime_prepare_gf_index");
    }

    ap_n_map<std::map<Vector3_Order<int>, Matz>> Wc_R;
    // Sample one packed block in debug logs without extending its lifetime.
    const bool trace_wc = global::should_output(LIBRPA_VERBOSE_DEBUG);
    std::optional<std::tuple<atom_t, atom_t, Vector3_Order<int>>> tracked_key;
    std::weak_ptr<std::valarray<cplxdb>> tracked_block;
    // Check the actual LibRI state: a timer alone cannot identify the owner.
    const auto log_wc_state = [&]() {
        if (trace_wc)
            ofs_myid << "LibRI Wc active (real, complex): " << int(gw_libri.flag_finish.Ws)
                     << ' ' << int(gw_libri_cplx.flag_finish.Ws) << '\n';
    };
    double wc_wall = 0.0, wc_cpu = 0.0;
    const auto time_nodes = tfg.get_time_nodes();
    const int nfreq = tfg.get_n_grids();
    for (int itau = 0; itau < nfreq; ++itau)
    {
        const double tau = time_nodes[itau];
        if (use_atom_pair_Wc)
        {
            profiler.start("g0w0_build_spacetime_ct_ft_wc", "Transform Wc (q,t) -> (R,t)");
            if (tracked_key)
                ofs_myid << "Wc R block alive before unfold: " << int(!tracked_block.expired()) << '\n';
            // Ranks without local pairs still participate in unfold and Fourier collectives.
            auto Wc_q = std::move(Wc_tau_q[tau]);
            Wc_tau_q.erase(tau);
            const auto &wc_qlist = full_q ? pbc.klist_full : pbc.klist_coul;
            profiler.start("unfold_Wc_abfs", "Do shrink transformation");
            unfold_helper->unfold_abfs_Wc_q(*sinvS, Wc_q, wc_qlist, *basis_aux_unfold,
                                            *blacs_ctxt_h);
            profiler.stop("unfold_Wc_abfs");
            profiler.start("construct_Wc_tau_lower_half", "Construct Lower Half of Wc(q,t)");
            complete_hermitian_Wc_q_blocks(Wc_q);
            profiler.stop("construct_Wc_tau_lower_half");

            profiler.start("g0w0_build_spacetime_Rq_ft_wc", "Transform Wc (q,t) -> (R,t)");
            Wc_R = FT_Wc_q2R(comm_h, *basis_aux_unfold, symmetry_context, std::move(Wc_q), tfg, pbc,
                             pbc.Rlist, false, output_dir, restore_wc_symmetry, std::move(Wc_R));
            profiler.stop("g0w0_build_spacetime_Rq_ft_wc");

            profiler.start("g0w0_build_spacetime_prep_Wc_all", "Prepare LibRI Wc object");
            // Both ordered pairs were completed in q space. Share each row-major
            // output directly with LibRI for spinors, or extract its real part.
            for (auto &[I, rights] : Wc_R)
                for (auto &[J, cells] : rights)
                    for (auto &[R, block] : cells)
                    {
                        if (is_effectively_zero_matrix(block)) continue;
                        if (trace_wc && (!tracked_key || *tracked_key == std::tie(I, J, R)))
                        {
                            if (tracked_key)
                                ofs_myid << "Wc R block reused: "
                                         << int(tracked_block.lock() == block.sptr()) << '\n';
                            else
                                tracked_key.emplace(I, J, R);
                            tracked_block = block.sptr();
                        }
                        const auto key = std::make_pair(as_int(J), std::array<int, 3>{R.x, R.y, R.z});
                        if (use_complex_tensor)
                            tau_Wc_libri_cplx[tau][as_int(I)][key] =
                                make_dense_wc_libri_tensor<cplxdb>(block, block.nr(), block.nc());
                        else
                            tau_Wc_libri[tau][as_int(I)][key] =
                                make_dense_wc_libri_tensor<double>(block, block.nr(), block.nc());
                    }
            // A full mesh already provides private q tiles for the next in-place FFT.
            // Keep reusable R storage only when the reduced q grid needs separate output.
            if (full_q) Wc_R.clear();
            profiler.stop("g0w0_build_spacetime_prep_Wc_all");
            profiler.stop("g0w0_build_spacetime_ct_ft_wc");
            wc_wall += profiler.get_wall_time_last("g0w0_build_spacetime_ct_ft_wc");
            wc_cpu += profiler.get_cpu_time_last("g0w0_build_spacetime_ct_ft_wc");
        }

        profiler.start("g0w0_setup_wc_entry_wait", LIBRPA_VERBOSE_DEBUG);
        comm_h.barrier();
        profiler.stop("g0w0_setup_wc_entry_wait");
        profiler.start("g0w0_build_spacetime_3", request_gdla ? "Setup LibGDLA Wc" : "Setup LibRI Wc");
        profiler.start("g0w0_setup_wc_set_Ws", LIBRPA_VERBOSE_DEBUG);
        size_t n_obj_wc_libri = 0;
        const auto set_wc = [&](auto &gw, auto &slices)
        {
            // operator[] supplies the empty view on ranks without local blocks.
            const auto &blocks = slices[tau];
            for (const auto &w : blocks) n_obj_wc_libri += w.second.size();
            gw.set_Ws(blocks, this->libri_threshold_Wc);
            log_wc_state();
            slices.erase(tau);
        };
        if (use_complex_tensor)
#ifdef LIBRPA_USE_LIBGDLA
            if (gw_gdla_cplx)
            {
                const auto &blocks = tau_Wc_libri_cplx[tau];
                for (const auto &w : blocks) n_obj_wc_libri += w.second.size();
                gw_gdla_cplx->set_Ws(blocks, this->libri_threshold_Wc);
                log_wc_state();
                tau_Wc_libri_cplx.erase(tau);
            }
            else
#endif
                set_wc(gw_libri_cplx, tau_Wc_libri_cplx);
        else
#ifdef LIBRPA_USE_LIBGDLA
            if (gw_gdla)
            {
                const auto &blocks = tau_Wc_libri[tau];
                for (const auto &w : blocks) n_obj_wc_libri += w.second.size();
                gw_gdla->set_Ws(blocks, this->libri_threshold_Wc);
                log_wc_state();
                tau_Wc_libri.erase(tau);
            }
            else
#endif
                set_wc(gw_libri, tau_Wc_libri);
        profiler.stop("g0w0_setup_wc_set_Ws");
        profiler.start("g0w0_setup_wc_malloc_trim", LIBRPA_VERBOSE_DEBUG);
        release_free_mem();
        profiler.stop("g0w0_setup_wc_malloc_trim");
        profiler.stop("g0w0_build_spacetime_3");

        const int n_spinor = mf.get_n_spinor();

        // Phase 6: under a general (g, U_s, eta) operation the four (bra, ket)
        // spin channels of Sigma_c mix, so the irreducible-sector restore must
        // see all four channels at the same tau. When active, the per-channel
        // Sigmas are stashed unrestored below and restored jointly in the tau
        // domain before the tau -> i omega accumulation.
        const bool defer_spinor_sigc_restore =
            restore_input_sigc_output && use_complex_tensor && n_spinor == 2
            && !symmetry_ctx.spin_operations.empty();

        const auto sigc_t2f_value_cplx =
            [](const cplxdb &sigc_cos, const cplxdb &sigc_sin, double t2f_cos,
               double t2f_sin) -> cplxdb
            {
                return sigc_cos * t2f_cos + sigc_sin * cplxdb(0.0, t2f_sin);
            };
        const auto sigc_t2f_value_real =
            [](double sigc_cos, double sigc_sin, double t2f_cos,
               double t2f_sin) -> cplxdb
            { return cplxdb{sigc_cos * t2f_cos, sigc_sin * t2f_sin}; };

        for (int ispin = 0; ispin != mf.get_n_spins(); ispin++)
        {
            // Irreducible-sector Sigmas stashed per (bra, ket) channel; only
            // populated when defer_spinor_sigc_restore is true.
            std::array<ztensor_map, 4> sigc_posi_tau_ir_channels;
            std::array<ztensor_map, 4> sigc_nega_tau_ir_channels;

            // Symmetrize Sigma_c(R, +/-tau), transform to (R, i omega) and
            // accumulate into sigc_is_f_IJ_R for one (bra, ket) channel.
            auto flush_sigc_channel = [&](int ispinor_bra, int ispinor_ket,
                                          const auto &sigc_posi_tau_in,
                                          const auto &sigc_nega_tau_in,
                                          auto block_scale_factor,
                                          auto make_freq_value, size_t elem_size)
            {
                size_t n_IJR_myid = 0; // for sigcmat output

                if (this->output_sigc_mat_rt)
                {
                    std::stringstream ss;
                    ss << path_as_directory(this->output_dir) << "SigcRT"
                        << "_ispin_" << std::setfill('0') << std::setw(5) << ispin;
                    if (n_spinor > 1)
                    {
                       ss << "_spinor_" << ispinor_bra << "_" << ispinor_ket;
                    }
                    ss << "_itau_" << std::setfill('0') << std::setw(5) << itau
                       << "_myid_" << std::setfill('0') << std::setw(5) << global::myid_global << ".dat";
                    ofs_sigmac_r.open(ss.str(), std::ios::out | std::ios::binary);
                    ofs_sigmac_r.write((char *) &n_IJR_myid, sizeof(size_t)); // placeholder
                }

                auto accumulate_sigc_tau_to_freq = [&](const auto &sigc_posi_tau_in_,
                                                       const auto &sigc_nega_tau_in_,
                                                       auto block_scale_factor_,
                                                       auto make_freq_value_, size_t elem_size_)
                {
                    // LibRI contracts G^0 W^c. Include the minus sign of Sigma^c = -G^0 W^c
                    // in both the even and odd parts before output and Fourier transformation.
                    const auto sigma_prefactor = -block_scale_factor_;
                    for (const auto &[I, J_R_sigc_posi] : sigc_posi_tau_in_)
                    {
                        const auto n_I = this->atbasis_wfc.get_atom_nb(I);

                        auto it_nega_I = sigc_nega_tau_in_.find(I);
                        if (it_nega_I == sigc_nega_tau_in_.cend()) continue;

                        for (const auto &[JR, sigc_posi_block] : J_R_sigc_posi)
                        {
                            const auto J = JR.first;
                            const auto n_J = this->atbasis_wfc.get_atom_nb(J);
                            const auto &Ra = JR.second;

                            auto it_nega_JR = it_nega_I->second.find(JR);
                            if (it_nega_JR == it_nega_I->second.cend()) continue;

                            const auto &sigc_nega_block = it_nega_JR->second;

                            const Vector3_Order<int> R{Ra[0], Ra[1], Ra[2]};

                            const auto it_R = std::find(Rlist.cbegin(), Rlist.cend(), R);
                            const auto iR = std::distance(Rlist.cbegin(), it_R);

                            const auto sigc_cos = sigma_prefactor * (sigc_posi_block + sigc_nega_block);
                            const auto sigc_sin = sigma_prefactor * (sigc_posi_block - sigc_nega_block);

                            ++n_IJR_myid;

                            if (this->output_sigc_mat_rt)
                            {
                                size_t dims[5];
                                dims[0] = as_size(iR);
                                dims[1] = as_size(I);
                                dims[2] = as_size(J);
                                dims[3] = as_size(n_I);
                                dims[4] = as_size(n_J);

                                ofs_sigmac_r.write(reinterpret_cast<const char *>(dims),
                                                   5 * sizeof(size_t));

                                ofs_sigmac_r.write(
                                    reinterpret_cast<const char *>(sigc_cos.ptr()),
                                    n_I * n_J * elem_size_);

                                ofs_sigmac_r.write(
                                    reinterpret_cast<const char *>(sigc_sin.ptr()),
                                    n_I * n_J * elem_size_);
                            }

                            for (size_t iomega = 0; iomega != tfg.get_n_grids(); ++iomega)
                            {
                                const auto omega = tfg.get_freq_nodes()[iomega];
                                const auto t2f_sin = tfg.get_sintrans_t2f()(iomega, itau);
                                const auto t2f_cos = tfg.get_costrans_t2f()(iomega, itau);

                                Matz sigc_temp(n_I, n_J, MAJOR::ROW);

                                for (size_t i = 0; i != static_cast<size_t>(n_I); ++i)
                                {
                                    for (size_t j = 0; j != static_cast<size_t>(n_J); ++j)
                                    {
                                        sigc_temp(i, j) = make_freq_value_(
                                            sigc_cos(i, j), sigc_sin(i, j), t2f_cos, t2f_sin);
                                    }
                                }

                                const atpair_t IJ{I, J};
                                auto &m_IJ =
                                    sigc_is_f_IJ_R[ispin][ispinor_bra][ispinor_ket][omega][IJ];

                                auto it = m_IJ.find(R);
                                if (it == m_IJ.cend())
                                {
                                    m_IJ.emplace(R, std::move(sigc_temp));
                                }
                                else
                                {
                                    it->second += sigc_temp;
                                }
                            }
                        }
                    }
                };

                // symmetrize and perform transformation
                global::profiler.start("g0w0_build_spacetime_6", "Transform Sigc (R,t) -> (R,w)");
                accumulate_sigc_tau_to_freq(sigc_posi_tau_in, sigc_nega_tau_in,
                                            block_scale_factor, make_freq_value, elem_size);
                global::profiler.stop("g0w0_build_spacetime_6");

                if (this->output_sigc_mat_rt)
                {
                    ofs_sigmac_r.seekp(0);
                    ofs_sigmac_r.write((char *) &n_IJR_myid, sizeof(size_t)); // overwrite
                    ofs_sigmac_r.close();
                }
            };

            for (int ispinor_bra = 0; ispinor_bra < n_spinor; ispinor_bra++)
            {
                for (int ispinor_ket = 0; ispinor_ket < n_spinor; ispinor_ket++)
                {
                    dtensor_map sigc_posi_tau, sigc_nega_tau;
                    ztensor_map sigc_posi_tau_cplx, sigc_nega_tau_cplx;

                    profiler.start("g0w0_gf_entry_wait", LIBRPA_VERBOSE_DEBUG);
                    comm_h.barrier();
                    profiler.stop("g0w0_gf_entry_wait");
                    profiler.start("g0w0_build_spacetime_4", "Compute G(R,t) and G(R,-t)",
                                   LIBRPA_VERBOSE_DEBUG);
                    // global::ofs_myid << "gf size " << gf.size() << endl;
                    // global::ofs_myid << "t " << gf[tau].size() << " ; -t " << gf[-tau].size() << endl;
                    std::map<double, dtensor_map> tau_gf_libri;
                    std::map<double, ztensor_map> tau_gf_libri_cplx;
                    const std::vector<double> taus{tau, -tau};
                    if (use_complex_tensor)
                    {
                        if (this->is_eigvec_k_distributed_)
                        {
                            build_gf_libri_kblacs_para(
                                mf, kblacs_ctxt, desc_wfc, desc_gf, sched_gf, atbasis_wfc,
                                ispin, ispinor_bra, ispinor_ket, this->pbc,
                                this->symmetry_context, use_gf_symmetry,
                                this->pbc.kfrac_list, taus, Rs_gf, tau_gf_libri_cplx);
                        }
                        else
                        {
                            build_gf_libri_kserial(mf, atbasis_wfc, ispin, ispinor_bra, ispinor_ket, this->pbc,
                                                this->symmetry_context,
                                                use_gf_symmetry,
                                                this->pbc.kfrac_list,
                                                taus, IJR_local_gf, tau_gf_libri_cplx);
                        }
                    }
                    else
                    {
                        if (this->is_eigvec_k_distributed_)
                            build_gf_libri_kblacs_para(
                                mf, kblacs_ctxt, desc_wfc, desc_gf, sched_gf, atbasis_wfc,
                                ispin, ispinor_bra, ispinor_ket, this->pbc,
                                this->symmetry_context, use_gf_symmetry,
                                this->pbc.kfrac_list, taus, Rs_gf, tau_gf_libri);
                        else
                            build_gf_libri_kserial(mf, atbasis_wfc, ispin, ispinor_bra, ispinor_ket, this->pbc,
                                                this->symmetry_context,
                                                use_gf_symmetry,
                                                this->pbc.kfrac_list,
                                                taus, IJR_local_gf, tau_gf_libri);
                    }
                    // if (itau == 0 && ispin == 0)  // debug
                    // {
                    //     global::ofs_myid << "tau_gf_libri itau=0 ispin=0" << std::endl;
                    //     global::ofs_myid << tau_gf_libri << std::endl;
                    // }
                    profiler.stop("g0w0_build_spacetime_4");

                    if (n_spinor > 1)
                    {
                        lib_printf_root("Time for Green's function, i_spin %d i_spinor_bra %d i_spinor_ket %d i_tau %d (seconds, Wall/CPU): %f %f\n",
                                ispin + 1, ispinor_bra + 1, ispinor_ket + 1, itau + 1,
                                profiler.get_wall_time_last("g0w0_build_spacetime_4"),
                                profiler.get_cpu_time_last("g0w0_build_spacetime_4"));
                    }
                    else
                    {
                        lib_printf_root("Time for Green's function, i_spin %d i_tau %d (seconds, Wall/CPU): %f %f\n",
                                ispin + 1, itau + 1,
                                profiler.get_wall_time_last("g0w0_build_spacetime_4"),
                                profiler.get_cpu_time_last("g0w0_build_spacetime_4"));
                    }

#ifdef LIBRPA_USE_LIBGDLA
                    auto contract_signed = [&](auto &solver, const auto &greens, auto &positive, auto &negative) {
                        using Blocks = std::decay_t<decltype(positive)>;
                        const std::array<std::string, 2> signs{"positive", "negative"};
                        global::profiler.start("g0w0_set_Gs", LIBRPA_VERBOSE_DEBUG);
                        set_gdla_signed_g(solver, greens.at(taus[0]), greens.at(taus[1]),
                                          this->libri_threshold_G, signs, 0);
                        global::profiler.stop("g0w0_set_Gs");

                        std::array<Blocks, 2> sigma;
                        global::profiler.start("g0w0_build_spacetime_5", "Call LibGDLA cal_Sigmas");
                        // The backend can share C^T W across signs when their screened G layouts match.
                        const bool paired = try_gdla_paired_sigmas(solver, signs, sigma, 0);
                        if (paired)
                            log_gdla_profile(solver, ispin + 1, itau + 1, "both", 0);
                        else
                        {
                            for (std::size_t sign = 0; sign < signs.size(); ++sign)
                            {
                                solver.cal_Sigmas({"", "", signs[sign]});
                                log_gdla_profile(solver, ispin + 1, itau + 1, signs[sign].c_str(), 0);
                                sigma[sign] = std::move(solver.Sigmas);
                            }
                            align_gdla_signed_blocks(comm_h.comm, natom, use_input_sigc_symmetry, sigma);
                        }
#if __has_include(<gdla/contractions/detail/periodic_gw_stars.hpp>)
                        if constexpr (std::is_same_v<std::decay_t<decltype(solver)>, gdla::contractions::GW>)
                            if (solver.restored_x_blocks())
                                global::ofs_myid << "LibGDLA GW X stars restored_local_last_call="
                                                 << solver.restored_x_blocks() << std::endl;
#endif
                        if (restore_input_sigc_output && !defer_spinor_sigc_restore)
                            for (auto &blocks : sigma)
                                blocks = restore_symmetry_ao_rspace_tensor_map_gw(
                                    blocks, symmetry_ctx, symmetry_sector_stars, this->atbasis_wfc);
                        global::profiler.stop("g0w0_build_spacetime_5");
                        if (comm_h.is_root() && paired != last_gdla_cwcg_paired)
                        {
                            printf_comm_root(comm_h, "LibGDLA %s CWCG dispatch i_spin=%d i_tau=%d signed_calls=%s\n",
                                             use_complex_tensor ? "spinor" : (periodic_gdla ? "periodic" : "Gamma"),
                                             ispin + 1, itau + 1,
                                             paired ? "paired" : "separate");
                            last_gdla_cwcg_paired = paired;
                        }
                        global::profiler.start("g0w0_build_spacetime_5_clean", LIBRPA_VERBOSE_DEBUG);
                        for (const auto &sign : signs) solver.free_Gs(sign);
                        positive = std::move(sigma[0]);
                        negative = std::move(sigma[1]);
                        release_free_mem();
                        global::profiler.stop("g0w0_build_spacetime_5_clean");
                    };
                    if (gw_gdla_cplx)
                    {
                        contract_signed(*gw_gdla_cplx, tau_gf_libri_cplx, sigc_posi_tau_cplx, sigc_nega_tau_cplx);
                        if (defer_spinor_sigc_restore)
                        {
                            const auto channel = static_cast<std::size_t>(ispinor_bra * 2 + ispinor_ket);
                            sigc_posi_tau_ir_channels[channel] = std::move(sigc_posi_tau_cplx);
                            sigc_nega_tau_ir_channels[channel] = std::move(sigc_nega_tau_cplx);
                        }
                    }
                    else if (gw_gdla)
                        contract_signed(*gw_gdla, tau_gf_libri, sigc_posi_tau, sigc_nega_tau);
                    else
#endif
                    for (auto t: taus)
                    {
                        size_t n_obj_gf_libri = 0;
                        double wtime_g0w0_cal_sigc = omp_get_wtime();
                        if (use_complex_tensor)
                        {
                            const auto &gf_libri = tau_gf_libri_cplx.at(t);
                            for (const auto &gf: gf_libri)
                                n_obj_gf_libri += gf.second.size();

                            global::profiler.start("g0w0_set_Gs", LIBRPA_VERBOSE_DEBUG);
                            gw_libri_cplx.set_Gs(gf_libri, this->libri_threshold_G);
                            global::profiler.stop("g0w0_set_Gs");
                            global::profiler.start("g0w0_cal_sigc_entry_wait", LIBRPA_VERBOSE_DEBUG);
                            comm_h.barrier();
                            global::profiler.stop("g0w0_cal_sigc_entry_wait");
                            global::profiler.start("g0w0_build_spacetime_5", "Call libRI cal_Sigc");
                            gw_libri_cplx.cal_Sigmas();
                            if (restore_input_sigc_output && !defer_spinor_sigc_restore)
                            {
                                gw_libri_cplx.Sigmas =
                                    restore_symmetry_ao_rspace_tensor_map_gw(
                                        gw_libri_cplx.Sigmas, symmetry_ctx,
                                        symmetry_sector_stars, this->atbasis_wfc);
                            }
                            global::profiler.stop("g0w0_build_spacetime_5");
                            global::profiler.start("g0w0_cal_sigc_malloc_trim",
                                                   LIBRPA_VERBOSE_DEBUG);
                            release_free_mem();
                            global::profiler.stop("g0w0_cal_sigc_malloc_trim");
                            global::profiler.start("g0w0_build_spacetime_5_clean",
                                                   LIBRPA_VERBOSE_DEBUG);
                            gw_libri_cplx.free_Gs();
                            release_free_mem();
                            global::profiler.stop("g0w0_build_spacetime_5_clean");

                            // Check size of data
                            double mem_mb = get_tensor_map_bytes(gw_libri_cplx.Sigmas) * 1e-6;
                            global::ofs_myid << "Temporary Sigc_tau size for time " << t << " [MB]: " << mem_mb << std::endl;

                            if (defer_spinor_sigc_restore)
                            {
                                // Stash the irreducible-sector Sigmas; the joint
                                // four-channel restore runs after the (bra, ket)
                                // loops, still in the tau domain.
                                auto &sigc_tau_stash =
                                    (t > 0 ? sigc_posi_tau_ir_channels
                                           : sigc_nega_tau_ir_channels)[static_cast<std::size_t>(
                                        ispinor_bra * 2 + ispinor_ket)];
                                sigc_tau_stash = std::move(gw_libri_cplx.Sigmas);
                            }
                            else if (t > 0)
                                sigc_posi_tau_cplx = std::move(gw_libri_cplx.Sigmas);
                            else
                                sigc_nega_tau_cplx = std::move(gw_libri_cplx.Sigmas);
                            gw_libri_cplx.Sigmas.clear();
                        }
                        else
                        {
                            // ofs_myid << tau_gf_libri << std::endl;
                            const auto &gf_libri = tau_gf_libri.at(t);
                            for (const auto &gf: gf_libri)
                                n_obj_gf_libri += gf.second.size();
                            // if (t > 0)  // debug
                            // {
                            //     global::ofs_myid << "gf_libri posi ispin=0 itau " << itau << " " << get_num_keys(gf_libri)  << std::endl;
                            //     print_keys(global::ofs_myid, gf_libri);
                            //     // global::ofs_myid << gf_libri << std::endl;
                            //     for (const auto &[I, JR_gf]: gf_libri)
                            //     {
                            //         for (const auto &[JR, gf]: JR_gf)
                            //         {
                            //             std::stringstream ss;
                            //             Vector3_Order<int> R(JR.second[0], JR.second[1], JR.second[2]);
                            //             ss << "gf_libri_posi"
                            //                 << "_itau_" << std::setfill('0') << std::setw(5) << itau
                            //                 << "_I_" << std::setfill('0') << std::setw(5) << I
                            //                 << "_J_" << std::setfill('0') << std::setw(5) << JR.first
                            //                 << "_iR_" << std::setfill('0') << std::setw(5) << get_R_index(pbc.Rlist, R) << ".dat";
                            //             global::ofs_myid << "Writing GF to " << ss.str() << " " << tau << " " << I << " " << JR.second << " " << R << std::endl;
                            //             std::ofstream ofs(ss.str());
                            //             ofs << gf << std::endl;
                            //             ofs.close();
                            //         }
                            //     }
                            // }
                            // else
                            // {
                            //     global::ofs_myid << "gf_libri nega ispin=0 itau " << itau << " " << get_num_keys(gf_libri) << std::endl;
                            //     print_keys(global::ofs_myid, gf_libri);
                            //     // global::ofs_myid << gf_libri << std::endl;
                            //     for (const auto &[I, JR_gf]: gf_libri)
                            //     {
                            //         for (const auto &[JR, gf]: JR_gf)
                            //         {
                            //             std::stringstream ss;
                            //             Vector3_Order<int> R(JR.second[0], JR.second[1], JR.second[2]);
                            //             ss << "gf_libri_nega"
                            //                 << "_itau_" << std::setfill('0') << std::setw(5) << itau
                            //                 << "_I_" << std::setfill('0') << std::setw(5) << I
                            //                 << "_J_" << std::setfill('0') << std::setw(5) << JR.first
                            //                 << "_iR_" << std::setfill('0') << std::setw(5) << get_R_index(pbc.Rlist, R) << ".dat";
                            //             global::ofs_myid << "Writing GF to " << ss.str() << " " << tau << " " << I << " " << JR.second << " " << R << std::endl;
                            //             std::ofstream ofs(ss.str());
                            //             ofs << gf << std::endl;
                            //             ofs.close();
                            //         }
                            //     }
                            // }
	                            global::profiler.start("g0w0_set_Gs", LIBRPA_VERBOSE_DEBUG);
	                            gw_libri.set_Gs(gf_libri, this->libri_threshold_G);
	                            global::profiler.stop("g0w0_set_Gs");
	                            global::profiler.start("g0w0_cal_sigc_entry_wait",
	                                                   LIBRPA_VERBOSE_DEBUG);
	                            comm_h.barrier();
	                            global::profiler.stop("g0w0_cal_sigc_entry_wait");
	                            global::profiler.start("g0w0_build_spacetime_5", "Call libRI cal_Sigc");
	                            gw_libri.cal_Sigmas();
	                            if (restore_input_sigc_output)
	                            {
	                                gw_libri.Sigmas =
	                                    restore_symmetry_ao_rspace_tensor_map_gw(
	                                        gw_libri.Sigmas, symmetry_ctx,
	                                        symmetry_sector_stars, this->atbasis_wfc);
	                            }
	                            global::profiler.stop("g0w0_build_spacetime_5");
                            global::profiler.start("g0w0_build_spacetime_5_clean", LIBRPA_VERBOSE_DEBUG);
                            gw_libri.free_Gs();
                            release_free_mem();
                            global::profiler.stop("g0w0_build_spacetime_5_clean");

                            // Check size of data
                            double mem_mb = get_tensor_map_bytes(gw_libri.Sigmas) * 1e-6;
                            global::ofs_myid << "Temporary Sigc_tau size for time " << t << " [MB]: " << mem_mb << std::endl;

                            if (t > 0)
                                sigc_posi_tau = std::move(gw_libri.Sigmas);
                            else
                                sigc_nega_tau = std::move(gw_libri.Sigmas);
                            gw_libri.Sigmas.clear();
                            // if (itau == 0 && ispin == 0)
                            // {
                            //     if (t > 0)
                            //     {
                            //         global::ofs_myid << "sigc_posi_tau itau=0 ispin=0 " << get_num_keys(sigc_posi_tau) << std::endl;
                            //         print_keys(global::ofs_myid, sigc_posi_tau);
                            //         global::ofs_myid << sigc_posi_tau << std::endl;
                            //     }
                            //     if (t < 0)
                            //     {
                            //         global::ofs_myid << "sigc_nega_tau itau=0 ispin=0 " << get_num_keys(sigc_nega_tau) << std::endl;
                            //         print_keys(global::ofs_myid, sigc_nega_tau);
                            //         global::ofs_myid << sigc_nega_tau << std::endl;
                            //     }
                            // }
                        }
                        wtime_g0w0_cal_sigc = omp_get_wtime() - wtime_g0w0_cal_sigc;
                        if (n_spinor > 1)
                            printf_comm_coll(
                                comm_h,
                                "Task %4d. libRI G0W0, spin %1d, bra %1d, ket %1d, time grid %12.6f. Wc size %zu, GF "
                                "size %zu. Wall time %f\n",
                                comm_h.myid, ispin, ispinor_bra, ispinor_ket, t, n_obj_wc_libri, n_obj_gf_libri,
                                wtime_g0w0_cal_sigc);
                        else
                            printf_comm_coll(
                                comm_h,
                                "Task %4d. libRI G0W0, spin %1d, time grid %12.6f. Wc size %zu, GF "
                                "size %zu. Wall time %f\n",
                                comm_h.myid, ispin, t, n_obj_wc_libri, n_obj_gf_libri,
                                wtime_g0w0_cal_sigc);
                    }

                    if (!defer_spinor_sigc_restore)
                    {
                        if (use_complex_tensor)
                        {
                            flush_sigc_channel(ispinor_bra, ispinor_ket,
                                               sigc_posi_tau_cplx, sigc_nega_tau_cplx,
                                               cplxdb(0.5, 0.0), sigc_t2f_value_cplx,
                                               sizeof(cplxdb));
                            sigc_posi_tau_cplx.clear();
                            sigc_nega_tau_cplx.clear();
                        }
                        else
                        {
                            flush_sigc_channel(ispinor_bra, ispinor_ket,
                                               sigc_posi_tau, sigc_nega_tau,
                                               0.5, sigc_t2f_value_real, sizeof(double));
                            sigc_posi_tau.clear();
                            sigc_nega_tau.clear();
                        }
                    }
                }
            }
            if (defer_spinor_sigc_restore)
            {
                // Joint four-channel restore of the stashed irreducible-sector
                // Sigmas, still in the tau domain (Phase 6): the (g, U_s, eta)
                // kernel mixes the (bra, ket) channels, and the antiunitary
                // Theta remap acts on the tau blocks before the tau -> i omega
                // transform inside flush_sigc_channel.
                auto sigc_posi_tau_full_channels =
                    restore_symmetry_spinor_ao_rspace_tensor_map_gw(
                        sigc_posi_tau_ir_channels, symmetry_ctx,
                        symmetry_sector_stars, this->atbasis_wfc);
                auto sigc_nega_tau_full_channels =
                    restore_symmetry_spinor_ao_rspace_tensor_map_gw(
                        sigc_nega_tau_ir_channels, symmetry_ctx,
                        symmetry_sector_stars, this->atbasis_wfc);
                sigc_posi_tau_ir_channels = {};
                sigc_nega_tau_ir_channels = {};
                for (int ispinor_bra = 0; ispinor_bra != n_spinor; ispinor_bra++)
                {
                    for (int ispinor_ket = 0; ispinor_ket != n_spinor; ispinor_ket++)
                    {
                        const auto channel =
                            static_cast<std::size_t>(ispinor_bra * 2 + ispinor_ket);
                        flush_sigc_channel(ispinor_bra, ispinor_ket,
                                           sigc_posi_tau_full_channels[channel],
                                           sigc_nega_tau_full_channels[channel],
                                           cplxdb(0.5, 0.0), sigc_t2f_value_cplx,
                                           sizeof(cplxdb));
                        sigc_posi_tau_full_channels[channel].clear();
                        sigc_nega_tau_full_channels[channel].clear();
                    }
                }
            }
        }
        global::profiler.start("g0w0_build_spacetime_free_Ws");
        // Drop LibRI's references only after both time signs and all spin
        // channels have finished, before the next transform overwrites Wc_R.
#ifdef LIBRPA_USE_LIBGDLA
        if (gw_gdla_cplx)
            gw_gdla_cplx->free_Ws();
        else if (gw_gdla)
            gw_gdla->free_Ws();
        else
#endif
        if (use_complex_tensor)
            gw_libri_cplx.free_Ws();
        else
            gw_libri.free_Ws();
        log_wc_state();
        global::profiler.stop("g0w0_build_spacetime_free_Ws");
        // Release freed memory to OS, to resolve memory fragments in LibRI
        release_free_mem();
    }
    Wc_R.clear();
    if (use_atom_pair_Wc)
        lib_printf_root("Time for Fourier transform of Wc in GW (seconds, Wall/CPU): %f %f\n",
                        wc_wall, wc_cpu);
    is_rspace_built_ = true;
#endif

    // Export real-space imaginary-frequency NAO sigma_c matrices
    if (is_rspace_built_ && this->output_sigc_mat_rf)
    {
        collect_sigc_rf_output_shards();
        write_sigc_rf_output_files();
    }
}

void G0W0::build_sigc_matrix_KS(const std::map<int, std::map<int, std::map<int, ComplexMatrix>>> &wfc_target,
                                const std::vector<Vector3_Order<double>> &kfrac_target,
                                const AtomPairBvKRemap<atom_t> &bvk_remap)
{
    throw LIBRPA_RUNTIME_ERROR("Not implemented yet");
}

void G0W0::build_sigc_matrix_KS_blacs(const std::map<int, std::map<int, std::map<int, ComplexMatrix>>> &wfc_target,
                                      const std::vector<Vector3_Order<double>> &kfrac_target,
                                      const AtomPairBvKRemap<atom_t> &bvk_remap,
                                      const BlacsCtxtHandler &blacs_ctxt_h,
                                      const bool use_gpu_replace_scalapack,
                                      const std::string &source)
{
    assert(blacs_ctxt_h.comm() == this->comm_h.comm);
    assert(this->is_rspace_built_);

    if (output_sigc_ks_mat_kf || output_sigc_ks_kf || output_sigc_mat_kf)
        write_sigc_frequency_grid(output_dir, output_sigc_mat_rf);

    if (this->is_kspace_built_)
    {
        global::lib_printf(LIBRPA_VERBOSE_WARN, "Warning: reset Sigmac_c k-space matrices\n");
        this->reset_kspace();
    }

    const int n_aos = mf.get_n_aos();
    const int n_bands = mf.get_n_bands();
    const int n_spins = mf.get_n_spins();
    const int n_spinor = mf.get_n_spinor();
    const int n_target_kpoints = static_cast<int>(kfrac_target.size());
    const bool use_klocal_rotation = is_eigvec_k_distributed_;
    const bool source_is_band_path = source.rfind("band_", 0) == 0;
    const KPointBlacsParallelContext &target_kblacs_ctxt =
        source_is_band_path ? band_kblacs_ctxt : kblacs_ctxt;
    const KPointBlacsParallelContext *rotation_kblacs_ctxt =
        use_klocal_rotation ? &target_kblacs_ctxt : nullptr;
    if (use_klocal_rotation)
    {
        if (rotation_kblacs_ctxt == nullptr || !rotation_kblacs_ctxt->is_initialized())
            throw LIBRPA_RUNTIME_ERROR("k-point BLACS context is not initialized");
        if (rotation_kblacs_ctxt->n_kpoints() != n_target_kpoints)
            throw LIBRPA_RUNTIME_ERROR("k-point BLACS context has inconsistent number of target k-points");
    }
    const BlacsCtxtHandler &rotation_blacs_h =
        use_klocal_rotation ? rotation_kblacs_ctxt->blacs_h : blacs_ctxt_h;
    const ArrayDesc &desc_wfc_target = source_is_band_path ? desc_band_wfc : desc_wfc;
    if (use_klocal_rotation &&
        (!desc_wfc_target.is_initialized() || desc_wfc_target.m() != n_aos ||
         desc_wfc_target.n() != n_bands ||
         desc_wfc_target.ictxt() != rotation_blacs_h.ictxt))
        throw LIBRPA_RUNTIME_ERROR("SigC source wave-function descriptor is inconsistent");

    global::profiler.start("g0w0_build_sigc_KS");

#ifndef LIBRPA_USE_LIBRI
    if (global::mpi_comm_global_h.myid == 0)
    {
        std::cout << "LIBRA::G0W0::build_sigc_matrix_KS is only implemented on top of LibRI" << std::endl;
        std::cout << "Please recompile LibRPA with -DLIBRPA_USE_LIBRI and optionally configure include path" << std::endl;
    }
    global::mpi_comm_global_h.barrier();
    throw LIBRPA_RUNTIME_ERROR("G0W0 needs compilation with LibRI");
#else
    ArrayDesc desc_nband_nao(rotation_blacs_h);
    desc_nband_nao.init_1b1p(n_bands, n_aos, 0, 0);
    ArrayDesc desc_nao_nao(rotation_blacs_h);
    desc_nao_nao.init_1b1p(n_aos, n_aos, 0, 0);
    ArrayDesc desc_nband_nband(rotation_blacs_h);
    desc_nband_nband.init_1b1p(n_bands, n_bands, 0, 0);

    const int expected_block_nao =
        get_capped_blacs_block_size(n_aos, wfc_gemm_block_size_opt, rotation_blacs_h);
    const int expected_block_nband =
        get_capped_blacs_block_size(n_bands, wfc_gemm_block_size_opt, rotation_blacs_h);
    if (use_klocal_rotation &&
        (desc_wfc_target.mb() != expected_block_nao ||
         desc_wfc_target.nb() != expected_block_nband))
        throw LIBRPA_RUNTIME_ERROR(
            "SigC source wave functions do not use the permanent capped rectangular layout");
    const int block_nao =
        use_klocal_rotation ? desc_wfc_target.mb() : expected_block_nao;
    const int block_nband =
        use_klocal_rotation ? desc_wfc_target.nb() : expected_block_nband;
    ArrayDesc desc_nband_nao_opt(rotation_blacs_h), desc_nao_nao_opt(rotation_blacs_h);
    ArrayDesc desc_wfc_device(rotation_blacs_h), desc_nband_nband_opt(rotation_blacs_h);
    desc_nband_nao_opt.init(n_bands, n_aos, block_nband, block_nao, 0, 0);
    desc_nao_nao_opt.init(n_aos, n_aos, block_nao, block_nao, 0, 0);
    desc_nband_nband_opt.init(n_bands, n_bands, block_nband, block_nband, 0, 0);
    desc_wfc_device.init(n_aos, n_bands, block_nao, block_nband,
                         use_klocal_rotation ? desc_wfc_target.irsrc() : 0,
                         use_klocal_rotation ? desc_wfc_target.icsrc() : 0);
    desc_sigc_is_ik_f_KS.reset_handler(rotation_blacs_h);
    desc_sigc_is_ik_f_KS.init(n_bands, n_bands, block_nband, block_nband, 0, 0);

    auto sigc_nao_nao_opt = init_local_mat<complex<double>>(desc_nao_nao_opt, MAJOR::COL);
    auto sigc_nband_nband_opt = init_local_mat<complex<double>>(desc_nband_nband_opt, MAJOR::COL);

#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    std::complex<double> *d_wfc_bra = nullptr, *d_wfc_ket = nullptr,
                         *d_sigc_nao = nullptr, *d_temp = nullptr,
                         *d_sigc_nband = nullptr;
    size_t size_wfc = 0, size_sigc_nao = 0, size_temp = 0, size_sigc_nband = 0;
    if (use_gpu_replace_scalapack && use_klocal_rotation)
    {
        auto &rotation_blacs_h_nc = const_cast<BlacsCtxtHandler &>(rotation_blacs_h);
        if (rotation_blacs_h_nc.ddla_handle == nullptr)
            rotation_blacs_h_nc.init_ddla_handle();
        ddla::DDLA_CHECK(ddla::ddlaSetDevice(rotation_blacs_h.ddla_handle));
        desc_wfc_device.set_ddla_handle(rotation_blacs_h.ddla_handle);
        desc_nao_nao_opt.set_ddla_handle(rotation_blacs_h.ddla_handle);
        desc_nband_nao_opt.set_ddla_handle(rotation_blacs_h.ddla_handle);
        desc_nband_nband_opt.set_ddla_handle(rotation_blacs_h.ddla_handle);

        size_wfc = static_cast<size_t>(desc_wfc_device.m_loc()) *
                   desc_wfc_device.n_loc();
        size_sigc_nao = static_cast<size_t>(desc_nao_nao_opt.m_loc()) *
                        desc_nao_nao_opt.n_loc();
        size_temp = static_cast<size_t>(desc_nband_nao_opt.m_loc()) *
                    desc_nband_nao_opt.n_loc();
        size_sigc_nband = static_cast<size_t>(desc_nband_nband_opt.m_loc()) *
                          desc_nband_nband_opt.n_loc();
        ddla::DDLA_CHECK(ddla::ddlaMalloc(rotation_blacs_h.ddla_handle, (void**)&d_wfc_bra, std::max<size_t>(size_wfc, 1) * sizeof(std::complex<double>)));
        ddla::DDLA_CHECK(ddla::ddlaMalloc(rotation_blacs_h.ddla_handle, (void**)&d_wfc_ket, std::max<size_t>(size_wfc, 1) * sizeof(std::complex<double>)));
        ddla::DDLA_CHECK(ddla::ddlaMalloc(rotation_blacs_h.ddla_handle, (void**)&d_sigc_nao, std::max<size_t>(size_sigc_nao, 1) * sizeof(std::complex<double>)));
        ddla::DDLA_CHECK(ddla::ddlaMalloc(rotation_blacs_h.ddla_handle, (void**)&d_temp, std::max<size_t>(size_temp, 1) * sizeof(std::complex<double>)));
        ddla::DDLA_CHECK(ddla::ddlaMalloc(rotation_blacs_h.ddla_handle, (void**)&d_sigc_nband, std::max<size_t>(size_sigc_nband, 1) * sizeof(std::complex<double>)));
    }
#endif

    ArrayDesc desc_nao_nband_fb(rotation_blacs_h);  // For k-parallel
    ArrayDesc desc_nao_nao_fb(rotation_blacs_h);
    ArrayDesc desc_nband_nband_fb(rotation_blacs_h);
    const bool use_root_dense_projection =
        this->use_symmetry_context
        && use_symmetry_ibz_root_projection(this->symmetry_context,
                                               this->pbc,
                                               n_target_kpoints,
                                               this->mf.get_n_kpoints());
    if (use_root_dense_projection)
    {
        desc_nao_nao_fb.init(n_aos, n_aos, n_aos, n_aos, 0, 0);
    }
    const auto set_IJ_nao_nao_rotation = get_necessary_IJ_from_block_2D(
        this->atbasis_wfc, this->atbasis_wfc, desc_nao_nao);

    const SigcRspaceMap *sigc_rotation_source = &sigc_is_f_IJ_R;
    SigcRspaceMap sigc_is_f_IJ_R_redist;
    if (!use_klocal_rotation)
    {
        global::profiler.start("g0w0_build_sigc_KS_rspace_redist");
        const auto s0_s1 = get_s0_s1_for_comm_map2_first(set_IJ_nao_nao_rotation);
        const auto &sigc_redist_source = sigc_is_f_IJ_R;
        for (int isp = 0; isp < n_spins; isp++)
        {
            for (int ispn_bra = 0; ispn_bra < n_spinor; ispn_bra++)
            {
                for (int ispn_ket = 0; ispn_ket < n_spinor; ispn_ket++)
                {
                    const auto sigc_orig =
                        find_nested_int_map_3(sigc_redist_source, isp, ispn_bra, ispn_ket);
                    for (const auto &freq : this->get_sigc_frequency_nodes())
                    {
                        std::map<int, std::map<std::pair<int, std::array<int, 3>>, Tensor<cplxdb>>> sigc_I_JR_local;
                        if (sigc_orig != nullptr)
                        {
                            auto it_sp_f = sigc_orig->find(freq);
                            if (it_sp_f != sigc_orig->cend())
                            {
                                for (const auto &IJ_R_sigc: it_sp_f->second)
                                {
                                    const auto IJ = IJ_R_sigc.first;
                                    const int I = IJ.first;
                                    const int J = IJ.second;
                                    const auto &n_I = this->atbasis_wfc.get_atom_nb(I);
                                    const auto &n_J = this->atbasis_wfc.get_atom_nb(J);
                                    for (const auto &[R, sigc]: IJ_R_sigc.second)
                                    {
                                        const std::array<int, 3> Ra{R.x, R.y, R.z};
                                        sigc_I_JR_local[I][{J, Ra}] = Tensor<complex<double>>({n_I, n_J}, sigc.sptr());
                                    }
                                }
                            }
                        }
                        // for certain spin and frequency
                        auto sigc_I_JR = comm_map2_first(comm_h.comm, sigc_I_JR_local, s0_s1.first, s0_s1.second);
                        // NOTE: sigc_I_JR may be empty for some process. This is a corner case 
                        //       of very small basis and large MPI tasks. However, it must be stored
                        //       to preserve the [spin][spinor][spinor][freq] key structure,
                        //       otherwise it will lead to map error in the subsequent rotation.
                        sigc_I_JR_local.clear();
                        ap_p_map<std::map<Vector3_Order<int>, Matz>> sigc_new;
                        for (const auto &[I, JRmat]: sigc_I_JR)
                        {
                            const int n_I = this->atbasis_wfc.get_atom_nb(I);
                            for (const auto &[JR, mat]: JRmat)
                            {
                                const atom_t J = JR.first;
                                atpair_t IJ{I, J};
                                const int n_J = this->atbasis_wfc.get_atom_nb(J);
                                const auto &Ra = JR.second;
                                const Vector3_Order<int> R{Ra[0], Ra[1], Ra[2]};
                                sigc_new[IJ][R] = Matz{n_I, n_J, mat.data, MAJOR::ROW};
                            }
                        }
                        auto sigc_dest =
                            find_nested_int_map_3(sigc_is_f_IJ_R_redist, isp, ispn_bra, ispn_ket);
                        if (sigc_dest == nullptr)
                            sigc_is_f_IJ_R_redist[isp][ispn_bra][ispn_ket][freq] = std::move(sigc_new);
                        else
                        {
                            auto it_sp_f = sigc_dest->find(freq);
                            if (it_sp_f == sigc_dest->cend())
                                sigc_dest->emplace(freq, std::move(sigc_new));
                            else
                                it_sp_f->second.swap(sigc_new);
                        }
                        sigc_I_JR.clear();
                    }
                }
            }
        }

        sigc_rotation_source = &sigc_is_f_IJ_R_redist;
        global::profiler.stop("g0w0_build_sigc_KS_rspace_redist");
    }

    sigc_is_ik_f_KS.clear(); sigc_diag_is_ik_f_KS.clear();
    auto store_sigc_local = [this](int isp, int ik, double freq, const Matz &sigc)
    {
        if (!this->output_sigc_ks_mat_kf) return;
        auto &mat_map = this->sigc_is_ik_f_KS[isp][ik];
        auto it = mat_map.find(freq);
        if (it == mat_map.end())
            mat_map[freq] = sigc.copy();
        else
            it->second += sigc;
    };
    using SigcIJKAtomKey = std::size_t;
    using SigcIJKKey = std::pair<SigcIJKAtomKey, int>; // (J, ik); J stays first for atom-pair routing.
    std::set<SigcIJKAtomKey> sigc_ijk_s0;
    std::set<SigcIJKKey> sigc_ijk_s1;
    if (use_klocal_rotation)
    {
        for (const auto &IJ: set_IJ_nao_nao_rotation)
        {
            sigc_ijk_s0.insert(IJ.first);
            for (const int ik: rotation_kblacs_ctxt->kpoints_local())
                sigc_ijk_s1.insert({IJ.second, ik});
        }
    }
    auto collect_sigc_nao_from_ijk =
        [this, &desc_nao_nao](Matz &sigc_nao_nao,
                              const std::map<int, std::map<int, Matz>> &sigc_ij)
    {
        sigc_nao_nao.zero_out();
        for (const auto &[I, J_sigc]: sigc_ij)
        {
            for (const auto &[J, sigc]: J_sigc)
            {
                collect_block_from_IJ_storage(
                    sigc_nao_nao, desc_nao_nao, this->atbasis_wfc, this->atbasis_wfc,
                    I, J, complex<double>{1.0, 0.0}, sigc.ptr(), sigc.major());
            }
        }
    };

    // local 2D-block submatrices
    auto sigc_nao_nao = init_local_mat<complex<double>>(desc_nao_nao, MAJOR::COL);
    auto sigc_nband_nband = init_local_mat<complex<double>>(desc_nband_nband, MAJOR::COL);

    for (int isp = 0; isp < n_spins; isp++)
    {
	// Initialize, make sure the map on every access has the isp key
        this->sigc_is_ik_f_KS[isp] = {}; this->sigc_diag_is_ik_f_KS[isp] = {};

        for (int ispn_bra = 0; ispn_bra < n_spinor; ispn_bra++)
        {
            for (int ispn_ket = 0; ispn_ket < n_spinor; ispn_ket++)
            {
                if (use_klocal_rotation)
                {
                    global::profiler.start("g0w0_build_sigc_KS_rotate_kpara_klocal_blacs");
                    auto temp_nband_nao_opt = init_local_mat<complex<double>>(desc_nband_nao_opt, MAJOR::COL);
                    std::vector<complex<double>> dummy(1, complex<double>{0.0, 0.0});
                    release_free_mem();
                    for (const auto &freq : this->get_sigc_frequency_nodes())
                    {
                        std::map<SigcIJKAtomKey, std::map<SigcIJKKey, Matz>> sigc_I_Jik_mat;
                        global::profiler.start("g0w0_build_sigc_KS_fourier_world");
                        const auto sigc_orig =
                            find_nested_int_map_3(sigc_is_f_IJ_R, isp, ispn_bra, ispn_ket);
                        if (sigc_orig != nullptr)
                        {
                            auto it_sp_f = sigc_orig->find(freq);
                            if (it_sp_f != sigc_orig->cend())
                            {
                                using SigcFreqBlocks = std::decay_t<decltype(it_sp_f->second)>;
                                using RSigcMap = typename SigcFreqBlocks::mapped_type;
                                struct FourierSigcTask
                                {
                                    SigcIJKAtomKey I;
                                    SigcIJKAtomKey J;
                                    int ik;
                                    int n_I;
                                    int n_J;
                                    const RSigcMap *R_sigc;
                                };

                                const std::optional<std::array<int, 3>> mesh =
                                    SpatialFFT::mesh_period(kfrac_target);
                                std::optional<SpatialFFT> fft;
                                std::vector<FourierSigcTask> fourier_tasks;
                                for (const auto &[IJ, R_sigc]: it_sp_f->second)
                                {
                                    if (R_sigc.empty()) continue;
                                    const SigcIJKAtomKey I = IJ.first;
                                    const SigcIJKAtomKey J = IJ.second;
                                    const int n_I = static_cast<int>(
                                        this->atbasis_wfc.get_atom_nb(static_cast<int>(I)));
                                    const int n_J = static_cast<int>(
                                        this->atbasis_wfc.get_atom_nb(static_cast<int>(J)));
                                    if (mesh && n_target_kpoints > 1 && R_sigc.size() > 1)
                                    {
                                        if (!fft)
                                            fft.emplace(SpatialFFT::Kind::complex_r_to_q, *mesh,
                                                        Matrix3::IDENTITY, kfrac_target);
                                        global::profiler.start("gw_projection_fft");
                                        project_bvk_pair(*fft, bvk_remap, IJ, R_sigc, n_I, n_J,
                                                         n_target_kpoints, sigc_I_Jik_mat[I]);
                                        global::profiler.stop("gw_projection_fft");
                                        continue;
                                    }
                                    for (int ik = 0; ik != n_target_kpoints; ++ik)
                                        fourier_tasks.push_back({I, J, ik, n_I, n_J, &R_sigc});
                                }

                                std::vector<Matz> fourier_results(fourier_tasks.size());
                                const auto n_fourier_tasks =
                                    static_cast<std::ptrdiff_t>(fourier_tasks.size());
                                #pragma omp parallel for schedule(dynamic) if (n_fourier_tasks > 1)
                                for (std::ptrdiff_t itask = 0; itask < n_fourier_tasks; ++itask)
                                {
                                    const auto &task = fourier_tasks[static_cast<std::size_t>(itask)];
                                    const auto kfrac_ik = kfrac_target[task.ik];
                                    Matz sigc_ijk(task.n_I, task.n_J, MAJOR::ROW);
                                    sigc_ijk.zero_out();

                                    for (const auto &[R, sigc]: *task.R_sigc)
                                    {
                                        const atpair_t IJ{task.I, task.J};
                                        const auto *R_bvks = bvk_remap.find_R_bvk(IJ, R);
                                        if (R_bvks == nullptr || R_bvks->empty())
                                        {
                                            add_phase_weighted_sigc_ijk(
                                                R, kfrac_ik, 1.0, sigc, sigc_ijk);
                                        }
                                        else if (R_bvks->size() == 1)
                                        {
                                            add_phase_weighted_sigc_ijk(
                                                R_bvks->front(), kfrac_ik, 1.0, sigc,
                                                sigc_ijk);
                                        }
                                        else
                                        {
                                            const auto weight = 1.0 / static_cast<double>(R_bvks->size());
                                            for (const auto &R_bvk: *R_bvks)
                                                add_phase_weighted_sigc_ijk(
                                                    R_bvk, kfrac_ik, weight, sigc, sigc_ijk);
                                        }
                                    }
                                    fourier_results[static_cast<std::size_t>(itask)] = std::move(sigc_ijk);
                                }

                                for (std::size_t itask = 0; itask != fourier_tasks.size(); ++itask)
                                {
                                    const auto &task = fourier_tasks[itask];
                                    sigc_I_Jik_mat[task.I][{task.J, task.ik}] =
                                        std::move(fourier_results[itask]);
                                }
                            }
                        }
                        global::profiler.stop("g0w0_build_sigc_KS_fourier_world");

                        global::profiler.start("g0w0_build_sigc_KS_ijk_redist");
                        std::map<SigcIJKAtomKey, std::map<SigcIJKKey, Tensor<cplxdb>>> sigc_I_Jik_tensor;
                        for (auto &[I, Jik_sigc]: sigc_I_Jik_mat)
                        {
                            const std::size_t n_I =
                                this->atbasis_wfc.get_atom_nb(static_cast<int>(I));
                            for (auto &[Jik, sigc]: Jik_sigc)
                            {
                                const std::size_t n_J =
                                    this->atbasis_wfc.get_atom_nb(static_cast<int>(Jik.first));
                                sigc_I_Jik_tensor[I][Jik] = Tensor<cplxdb>({n_I, n_J}, sigc.sptr());
                            }
                        }
                        auto sigc_I_Jik =
                            comm_map2(comm_h.comm, sigc_I_Jik_tensor, sigc_ijk_s0, sigc_ijk_s1);
                        sigc_I_Jik_tensor.clear();
                        sigc_I_Jik_mat.clear();
                        std::map<int, std::map<int, std::map<int, Matz>>> sigc_ijk_local;
                        for (const auto &[I, Jik_sigc]: sigc_I_Jik)
                        {
                            const int I_int = static_cast<int>(I);
                            const int n_I = static_cast<int>(this->atbasis_wfc.get_atom_nb(I_int));
                            for (const auto &[Jik, mat]: Jik_sigc)
                            {
                                const int J = static_cast<int>(Jik.first);
                                const int ik = Jik.second;
                                const int n_J = static_cast<int>(this->atbasis_wfc.get_atom_nb(J));
                                sigc_ijk_local[ik][I_int][J] = Matz{n_I, n_J, mat.data, MAJOR::ROW};
                            }
                        }
                        sigc_I_Jik.clear();
                        global::profiler.stop("g0w0_build_sigc_KS_ijk_redist");

                        for (const int ik: rotation_kblacs_ctxt->kpoints_local())
                        {
                            if (ik < 0 || ik >= n_target_kpoints)
                                throw LIBRPA_RUNTIME_ERROR("k-point index out of range for k-local SigC rotation");
                            const auto it_sigc_ik = sigc_ijk_local.find(ik);
                            if (it_sigc_ik == sigc_ijk_local.cend())
                                sigc_nao_nao.zero_out();
                            else
                                collect_sigc_nao_from_ijk(sigc_nao_nao, it_sigc_ik->second);
                            if (this->output_sigc_mat_kf)
                            {
                                const int ifreq = this->get_sigc_frequency_index(freq);
                                write_sigc_nao_kf_matrix(sigc_nao_nao, desc_nao_nao,
                                                         this->output_dir, source, isp, ispn_bra,
                                                         ispn_ket, n_spinor, ik, ifreq);
                            }
                            ScalapackConnector::pgemr2d_f(n_aos, n_aos, sigc_nao_nao.ptr(), 1, 1,
                                                          desc_nao_nao.desc, sigc_nao_nao_opt.ptr(),
                                                          1, 1, desc_nao_nao_opt.desc, desc_nao_nao.ictxt());
                            const auto *wfc_bra =
                                find_nested_int_map_3(wfc_target, isp, ispn_bra, ik);
                            const auto *wfc_ket =
                                find_nested_int_map_3(wfc_target, isp, ispn_ket, ik);
                            const std::size_t wfc_size_local =
                                static_cast<std::size_t>(desc_wfc_target.m_loc()) *
                                desc_wfc_target.n_loc();
                            const int bad_wfc_local =
                                (wfc_size_local > 0 &&
                                 (wfc_bra == nullptr || wfc_ket == nullptr)) ||
                                (wfc_bra != nullptr &&
                                 static_cast<std::size_t>(wfc_bra->size) != wfc_size_local) ||
                                (wfc_ket != nullptr &&
                                 static_cast<std::size_t>(wfc_ket->size) != wfc_size_local);
                            int bad_wfc = 0;
                            MPI_Allreduce(&bad_wfc_local, &bad_wfc, 1, MPI_INT, MPI_MAX,
                                          rotation_blacs_h.comm());
                            if (bad_wfc)
                                throw LIBRPA_RUNTIME_ERROR(
                                    "SigC local wave-function block is inconsistent with its descriptor");
                            const auto *wfc_bra_ptr =
                                wfc_bra == nullptr ? dummy.data() : wfc_bra->c;
                            const auto *wfc_ket_ptr =
                                wfc_ket == nullptr ? dummy.data() : wfc_ket->c;
                            release_free_mem();
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
                            if (use_gpu_replace_scalapack)
                            {
                                ddla::DDLA_CHECK(ddla::ddlaSetDevice(rotation_blacs_h.ddla_handle));
                                if (size_wfc > 0)
                                {
                                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(rotation_blacs_h.ddla_handle, d_wfc_bra, wfc_bra_ptr, size_wfc * sizeof(std::complex<double>)));
                                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(rotation_blacs_h.ddla_handle, d_wfc_ket, wfc_ket_ptr, size_wfc * sizeof(std::complex<double>)));
                                }
                                if (size_sigc_nao > 0)
                                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(rotation_blacs_h.ddla_handle, d_sigc_nao, sigc_nao_nao_opt.ptr(), size_sigc_nao * sizeof(std::complex<double>)));
                                LaConnector::pgemm(
                                    'C', 'N', n_bands, n_aos, n_aos, std::complex<double>{1.0, 0.0},
                                    d_wfc_bra, 1, 1, desc_wfc_device,
                                    d_sigc_nao, 1, 1, desc_nao_nao_opt,
                                    std::complex<double>{0.0, 0.0},
                                    d_temp, 1, 1, desc_nband_nao_opt);
                                LaConnector::pgemm(
                                    'N', 'N', n_bands, n_bands, n_aos, std::complex<double>{1.0, 0.0},
                                    d_temp, 1, 1, desc_nband_nao_opt,
                                    d_wfc_ket, 1, 1, desc_wfc_device,
                                    std::complex<double>{0.0, 0.0},
                                    d_sigc_nband, 1, 1, desc_nband_nband_opt);
                                if (size_sigc_nband > 0)
                                    ddla::DDLA_CHECK(ddla::ddlaMemcpy(rotation_blacs_h.ddla_handle, sigc_nband_nband_opt.ptr(), d_sigc_nband, size_sigc_nband * sizeof(std::complex<double>)));
                                ddla::DDLA_CHECK(ddla::ddlaSynchronize(rotation_blacs_h.ddla_handle));
                            }
                            else
#endif
                            {
                                ScalapackConnector::pgemm_f('C', 'N', n_bands, n_aos, n_aos, 1.0,
                                                            wfc_bra_ptr, 1, 1, desc_wfc_target.desc,
                                                            sigc_nao_nao_opt.ptr(), 1, 1, desc_nao_nao_opt.desc,
                                                            0.0,
                                                            temp_nband_nao_opt.ptr(), 1, 1, desc_nband_nao_opt.desc);
                                ScalapackConnector::pgemm_f('N', 'N', n_bands, n_bands, n_aos, 1.0,
                                                            temp_nband_nao_opt.ptr(), 1, 1, desc_nband_nao_opt.desc,
                                                            wfc_ket_ptr, 1, 1, desc_wfc_target.desc,
                                                            0.0,
                                                            sigc_nband_nband_opt.ptr(), 1, 1, desc_nband_nband_opt.desc);
                            }
                            if (this->output_sigc_ks_mat_kf)
                            {
                                store_sigc_local(isp, ik, freq, sigc_nband_nband_opt);
                            }
                            std::vector<cplxdb> diag_send(n_bands, cplxdb{0.0, 0.0});
                            for (int ib = 0; ib != n_bands; ++ib)
                            {
                                const int ilo = desc_nband_nband_opt.indx_g2l_r(ib);
                                if (ilo < 0) continue;
                                const int jlo = desc_nband_nband_opt.indx_g2l_c(ib);
                                if (jlo < 0) continue;
                                diag_send[ib] = sigc_nband_nband_opt.ptr()[ilo + desc_nband_nband_opt.lld() * jlo];
                            }
                            std::vector<cplxdb> diag_recv(n_bands);
                            rotation_kblacs_ctxt->comm_blacs_h.reduce(diag_send.data(), diag_recv.data(),
                                                                       n_bands, 0, MPI_SUM);
                            if (rotation_kblacs_ctxt->comm_blacs_h.is_root())
                            {
                                auto &diag_map = this->sigc_diag_is_ik_f_KS[isp][ik];
                                auto it = diag_map.find(freq);
                                if (it == diag_map.end())
                                {
                                    diag_map[freq] = std::move(diag_recv);
                                }
                                else
                                {
                                    for (int ib = 0; ib != n_bands; ++ib)
                                        it->second[ib] += diag_recv[ib];
                                }
                            }
                            release_free_mem();
                        }
                    }
                    global::profiler.stop("g0w0_build_sigc_KS_rotate_kpara_klocal_blacs");
                }
                else
                {
                    std::map<double, std::map<atom_t, std::map<atom_t, std::map<Vector3_Order<int>, Matz>>>> sigc_isp_local;
                    global::profiler.start("g0w0_build_sigc_KS_find_bvk");
                    for (const auto &freq : this->get_sigc_frequency_nodes())
                    {
                        const auto &sigc_IJ_R =
                            sigc_rotation_source->at(isp).at(ispn_bra).at(ispn_ket).at(freq);
                        sigc_isp_local[freq] = {};

                        // Convert each <I,<J, R>> pair to the configured BvK counterpart
                        // to speed up later Fourier transform while keeping band interpolation accurate.
                        // A missing remap entry means that R is already the desired counterpart.
                        // NOTE: from local redistribution, sigc_rotation_source has all [spin][freq] keys,
                        // but each value (atom-pair map) can be empty.
                        for (const auto &[IJ, R_sigc]: sigc_IJ_R)
                        {
                            const auto &I = IJ.first;
                            const auto &J = IJ.second;
                            auto &R_sigc_shift = sigc_isp_local[freq][I][J];
                            for (auto &[R, sigc]: R_sigc)
                            {
                                const auto *R_bvks = bvk_remap.find_R_bvk(IJ, R);
                                if (R_bvks == nullptr || R_bvks->empty())
                                {
                                    R_sigc_shift[R] = sigc;
                                }
                                else if (R_bvks->size() == 1)
                                {
                                    R_sigc_shift[R_bvks->front()] = sigc;
                                }
                                else
                                {
                                    const auto weight = 1.0 / static_cast<double>(R_bvks->size());
                                    for (const auto &R_bvk: *R_bvks)
                                    {
                                        add_weighted_sigc_R(R_sigc_shift, R_bvk, sigc, weight);
                                    }
                                }
                            }
                        }
                    }
                    global::profiler.stop("g0w0_build_sigc_KS_find_bvk");

                    global::profiler.start("g0w0_build_sigc_KS_rotate_kserial");
                    const auto &freqs_vec = this->get_sigc_frequency_nodes();
                    const std::size_t n_freq = freqs_vec.size();
                    const std::size_t n_k = kfrac_target.size();

                    // Frequency-distributed dense BLAS zgemm + OpenMP fast path:
                    // distributes frequencies round-robin across MPI ranks, performs R->k
                    // in one BLAS zgemm per frequency, and projects AO->KS in parallel over k.
                    int allow_fast_sigc_ks = global::dev_opts.sigc_ks_fast ? 1 : 0;
                    MPI_Bcast(&allow_fast_sigc_ks, 1, MPI_INT, 0, comm_h.comm);

                    bool used_fast_sigc_ks = false;
                    if (allow_fast_sigc_ks != 0 && !this->output_sigc_mat_kf &&
                        n_aos > 0 && n_bands > 0 && n_aos <= 1024 && n_bands <= 1024 &&
                        n_freq > 0 && n_k > 0)
                    {
                        // Gather sorted union of BvK-remapped R vectors across all frequencies and ranks.
                        std::set<Vector3_Order<int>> local_R_set;
                        for (const auto &freq : freqs_vec)
                        {
                            for (const auto &[I, J_map] : sigc_isp_local.at(freq))
                                for (const auto &[J, R_map] : J_map)
                                    for (const auto &[R, mat] : R_map)
                                        local_R_set.insert(R);
                        }
                        std::vector<int> local_R_flat;
                        local_R_flat.reserve(local_R_set.size() * 3);
                        for (const auto &R : local_R_set)
                        {
                            local_R_flat.push_back(R.x);
                            local_R_flat.push_back(R.y);
                            local_R_flat.push_back(R.z);
                        }
                        const int my_r_ints = static_cast<int>(local_R_flat.size());
                        std::vector<int> r_counts(comm_h.nprocs, 0);
                        MPI_Allgather(&my_r_ints, 1, MPI_INT, r_counts.data(), 1, MPI_INT,
                                      comm_h.comm);
                        std::vector<int> r_displs(comm_h.nprocs, 0);
                        std::size_t total_r_ints = 0;
                        bool counts_fit_int = true;
                        constexpr std::size_t kIntMax =
                            static_cast<std::size_t>(std::numeric_limits<int>::max());
                        for (int p = 0; p < comm_h.nprocs; ++p)
                        {
                            if (total_r_ints > kIntMax) counts_fit_int = false;
                            r_displs[p] = static_cast<int>(std::min(total_r_ints, kIntMax));
                            total_r_ints += static_cast<std::size_t>(r_counts[p]);
                        }
                        if (total_r_ints > kIntMax) counts_fit_int = false;

                        std::vector<Vector3_Order<int>> R_list_all;
                        if (counts_fit_int)
                        {
                            std::vector<int> all_R_flat(total_r_ints);
                            int dummy_int = 0;
                            MPI_Allgatherv(
                                local_R_flat.empty() ? &dummy_int : local_R_flat.data(),
                                my_r_ints, MPI_INT,
                                all_R_flat.empty() ? &dummy_int : all_R_flat.data(),
                                r_counts.data(), r_displs.data(), MPI_INT, comm_h.comm);
                            std::set<Vector3_Order<int>> global_R_set;
                            for (std::size_t i = 0; i + 2 < all_R_flat.size(); i += 3)
                                global_R_set.emplace(all_R_flat[i], all_R_flat[i + 1],
                                                     all_R_flat[i + 2]);
                            R_list_all.assign(global_R_set.begin(), global_R_set.end());
                        }

                        const std::size_t n_R = R_list_all.size();
                        const std::size_t nao_sz = static_cast<std::size_t>(n_aos);
                        const std::size_t nb_sz = static_cast<std::size_t>(n_bands);
                        const std::size_t nao2 = nao_sz * nao_sz;
                        const std::size_t nb2 = nb_sz * nb_sz;
                        const std::size_t nprocs_sz = static_cast<std::size_t>(comm_h.nprocs);

                        int wfc_valid_local = 1;
                        const auto &wfc_bra_map = wfc_target.at(isp).at(ispn_bra);
                        const auto &wfc_ket_map = wfc_target.at(isp).at(ispn_ket);
                        for (std::size_t ik = 0; ik < n_k; ++ik)
                        {
                            const auto it_b = wfc_bra_map.find(static_cast<int>(ik));
                            const auto it_k = wfc_ket_map.find(static_cast<int>(ik));
                            if (it_b == wfc_bra_map.end() || it_k == wfc_ket_map.end() ||
                                it_b->second.nr != n_bands || it_b->second.nc != n_aos ||
                                it_k->second.nr != n_bands || it_k->second.nc != n_aos)
                            {
                                wfc_valid_local = 0;
                                break;
                            }
                        }

                        constexpr std::size_t kMaxFastBytes = 512ULL * 1024ULL * 1024ULL;
                        const std::size_t ao_buf_elems = (n_R + n_k) * nao2;
                        const std::size_t ks_buf_elems =
                            this->output_sigc_ks_mat_kf ? (n_k * nb2) : 0;
                        const std::size_t ao_send_max =
                            nprocs_sz * n_R *
                            static_cast<std::size_t>(desc_nao_nao.m_loc()) *
                            static_cast<std::size_t>(desc_nao_nao.n_loc());
                        const std::size_t ks_recv_max =
                            this->output_sigc_ks_mat_kf
                                ? (nprocs_sz * n_k *
                                   static_cast<std::size_t>(desc_sigc_is_ik_f_KS.m_loc()) *
                                   static_cast<std::size_t>(desc_sigc_is_ik_f_KS.n_loc()))
                                : 0;
                        const std::size_t diag_gather_elems = nprocs_sz * n_k * nb_sz;

                        int fast_ok =
                            (counts_fit_int && wfc_valid_local &&
                             (ao_buf_elems + ks_buf_elems) <=
                                 kMaxFastBytes / sizeof(cplxdb) &&
                             n_R * nao2 <= kIntMax &&
                             n_k * nao2 <= kIntMax &&
                             n_k * nb2 <= kIntMax &&
                             ao_send_max <= kIntMax &&
                             ks_recv_max <= kIntMax &&
                             diag_gather_elems <= kIntMax)
                                ? 1
                                : 0;
                        MPI_Allreduce(MPI_IN_PLACE, &fast_ok, 1, MPI_INT, MPI_MIN, comm_h.comm);

                        if (fast_ok)
                        {
                            used_fast_sigc_ks = true;

                            // Share desc_nao_nao local-to-global row/col maps across all ranks.
                            const int my_ao_m = desc_nao_nao.m_loc();
                            const int my_ao_n = desc_nao_nao.n_loc();
                            std::vector<int> ao_m_all(nprocs_sz), ao_n_all(nprocs_sz);
                            MPI_Allgather(&my_ao_m, 1, MPI_INT, ao_m_all.data(), 1, MPI_INT,
                                          comm_h.comm);
                            MPI_Allgather(&my_ao_n, 1, MPI_INT, ao_n_all.data(), 1, MPI_INT,
                                          comm_h.comm);
                            std::vector<int> my_ao_rows(my_ao_m), my_ao_cols(my_ao_n);
                            for (int i = 0; i < my_ao_m; ++i)
                                my_ao_rows[i] = desc_nao_nao.indx_l2g_r(i);
                            for (int j = 0; j < my_ao_n; ++j)
                                my_ao_cols[j] = desc_nao_nao.indx_l2g_c(j);

                            std::vector<int> ao_row_off(nprocs_sz, 0), ao_col_off(nprocs_sz, 0);
                            int ao_rows_tot = 0, ao_cols_tot = 0;
                            for (int p = 0; p < comm_h.nprocs; ++p)
                            {
                                ao_row_off[p] = ao_rows_tot;
                                ao_rows_tot += ao_m_all[p];
                                ao_col_off[p] = ao_cols_tot;
                                ao_cols_tot += ao_n_all[p];
                            }
                            std::vector<int> ao_rows_all(ao_rows_tot), ao_cols_all(ao_cols_tot);
                            int dummy_int = 0;
                            MPI_Allgatherv(
                                my_ao_rows.empty() ? &dummy_int : my_ao_rows.data(), my_ao_m,
                                MPI_INT,
                                ao_rows_all.empty() ? &dummy_int : ao_rows_all.data(),
                                ao_m_all.data(), ao_row_off.data(), MPI_INT, comm_h.comm);
                            MPI_Allgatherv(
                                my_ao_cols.empty() ? &dummy_int : my_ao_cols.data(), my_ao_n,
                                MPI_INT,
                                ao_cols_all.empty() ? &dummy_int : ao_cols_all.data(),
                                ao_n_all.data(), ao_col_off.data(), MPI_INT, comm_h.comm);

                            // Index locally owned AO rows/cols by atom for zero-overhead packing.
                            std::vector<std::vector<std::pair<int, int>>> my_atom_rows(
                                this->atbasis_wfc.n_atoms);
                            std::vector<std::vector<std::pair<int, int>>> my_atom_cols(
                                this->atbasis_wfc.n_atoms);
                            for (int il = 0; il < my_ao_m; ++il)
                            {
                                int iat = 0, local_i = 0;
                                this->atbasis_wfc.get_local_index(my_ao_rows[il], iat, local_i);
                                my_atom_rows[iat].emplace_back(local_i, il);
                            }
                            for (int jl = 0; jl < my_ao_n; ++jl)
                            {
                                int jat = 0, local_j = 0;
                                this->atbasis_wfc.get_local_index(my_ao_cols[jl], jat, local_j);
                                my_atom_cols[jat].emplace_back(local_j, jl);
                            }

                            std::map<Vector3_Order<int>, std::size_t> R_to_idx;
                            for (std::size_t ir = 0; ir < n_R; ++ir)
                                R_to_idx.emplace(R_list_all[ir], ir);

                            // Precompute R->k Fourier phase matrix Phase(n_k x n_R) once.
                            std::vector<cplxdb> phase_kR(n_k * n_R);
                            if (n_R > 0)
                            {
                                const auto nk_signed = static_cast<std::ptrdiff_t>(n_k);
#pragma omp parallel for schedule(static) if (n_k * n_R >= 1024)
                                for (std::ptrdiff_t ik_s = 0; ik_s < nk_signed; ++ik_s)
                                {
                                    const auto ik = static_cast<std::size_t>(ik_s);
                                    const auto &kf = kfrac_target[ik];
                                    cplxdb *row = phase_kR.data() + ik * n_R;
                                    for (std::size_t ir = 0; ir < n_R; ++ir)
                                    {
                                        const double ang = (kf * R_list_all[ir]) * TWO_PI;
                                        row[ir] = cplxdb{std::cos(ang), std::sin(ang)};
                                    }
                                }
                            }

                            // If exporting full KS matrices, share desc_sigc_is_ik_f_KS maps once.
                            std::vector<int> ks_m_all, ks_n_all, ks_row_off, ks_col_off;
                            std::vector<int> ks_rows_all, ks_cols_all;
                            std::vector<std::size_t> ks_local_count;
                            if (this->output_sigc_ks_mat_kf)
                            {
                                const int my_ks_m = desc_sigc_is_ik_f_KS.m_loc();
                                const int my_ks_n = desc_sigc_is_ik_f_KS.n_loc();
                                ks_m_all.resize(nprocs_sz);
                                ks_n_all.resize(nprocs_sz);
                                MPI_Allgather(&my_ks_m, 1, MPI_INT, ks_m_all.data(), 1, MPI_INT,
                                              comm_h.comm);
                                MPI_Allgather(&my_ks_n, 1, MPI_INT, ks_n_all.data(), 1, MPI_INT,
                                              comm_h.comm);
                                std::vector<int> my_ks_rows(my_ks_m), my_ks_cols(my_ks_n);
                                for (int i = 0; i < my_ks_m; ++i)
                                    my_ks_rows[i] = desc_sigc_is_ik_f_KS.indx_l2g_r(i);
                                for (int j = 0; j < my_ks_n; ++j)
                                    my_ks_cols[j] = desc_sigc_is_ik_f_KS.indx_l2g_c(j);
                                ks_row_off.assign(nprocs_sz, 0);
                                ks_col_off.assign(nprocs_sz, 0);
                                ks_local_count.resize(nprocs_sz);
                                int ks_rows_tot = 0, ks_cols_tot = 0;
                                for (int p = 0; p < comm_h.nprocs; ++p)
                                {
                                    ks_row_off[p] = ks_rows_tot;
                                    ks_rows_tot += ks_m_all[p];
                                    ks_col_off[p] = ks_cols_tot;
                                    ks_cols_tot += ks_n_all[p];
                                    ks_local_count[p] =
                                        static_cast<std::size_t>(ks_m_all[p]) *
                                        static_cast<std::size_t>(ks_n_all[p]);
                                }
                                ks_rows_all.resize(ks_rows_tot);
                                ks_cols_all.resize(ks_cols_tot);
                                MPI_Allgatherv(
                                    my_ks_rows.empty() ? &dummy_int : my_ks_rows.data(), my_ks_m,
                                    MPI_INT,
                                    ks_rows_all.empty() ? &dummy_int : ks_rows_all.data(),
                                    ks_m_all.data(), ks_row_off.data(), MPI_INT, comm_h.comm);
                                MPI_Allgatherv(
                                    my_ks_cols.empty() ? &dummy_int : my_ks_cols.data(), my_ks_n,
                                    MPI_INT,
                                    ks_cols_all.empty() ? &dummy_int : ks_cols_all.data(),
                                    ks_n_all.data(), ks_col_off.data(), MPI_INT, comm_h.comm);
                            }

                            const std::size_t my_ao_block =
                                static_cast<std::size_t>(my_ao_m) *
                                static_cast<std::size_t>(my_ao_n);
                            std::vector<cplxdb> sigc_R_dense(n_R * nao2);
                            std::vector<cplxdb> sigc_k_dense(n_k * nao2);
                            std::vector<cplxdb> my_diag(n_k * nb_sz);
                            std::vector<cplxdb> all_diag(
                                comm_h.is_root() ? (nprocs_sz * n_k * nb_sz) : 0);
                            cplxdb dummy_cplx{0.0, 0.0};

                            for (std::size_t wave = 0; wave < n_freq; wave += nprocs_sz)
                            {
                                const std::size_t n_active = std::min(nprocs_sz, n_freq - wave);
                                const bool active = static_cast<std::size_t>(comm_h.myid) < n_active;

                                // 1. Pack locally owned disjoint AO tiles for active frequencies in this wave.
                                std::vector<int> ao_scounts(nprocs_sz, 0), ao_sdispls(nprocs_sz, 0);
                                std::vector<int> ao_rcounts(nprocs_sz, 0), ao_rdispls(nprocs_sz, 0);
                                std::size_t ao_send_total = 0;
                                for (std::size_t r = 0; r < n_active; ++r)
                                {
                                    ao_scounts[r] = static_cast<int>(n_R * my_ao_block);
                                    ao_sdispls[r] = static_cast<int>(ao_send_total);
                                    ao_send_total += n_R * my_ao_block;
                                }
                                std::size_t ao_recv_total = 0;
                                if (active)
                                {
                                    for (int p = 0; p < comm_h.nprocs; ++p)
                                    {
                                        const std::size_t cnt =
                                            n_R * static_cast<std::size_t>(ao_m_all[p]) *
                                            static_cast<std::size_t>(ao_n_all[p]);
                                        ao_rcounts[p] = static_cast<int>(cnt);
                                        ao_rdispls[p] = static_cast<int>(ao_recv_total);
                                        ao_recv_total += cnt;
                                    }
                                }

                                std::vector<cplxdb> ao_send_buf(ao_send_total, cplxdb{0.0, 0.0});
                                if (n_R > 0 && my_ao_block > 0)
                                {
                                    for (std::size_t r = 0; r < n_active; ++r)
                                    {
                                        cplxdb *seg = ao_send_buf.data() + ao_sdispls[r];
                                        const auto &freq_map = sigc_isp_local.at(freqs_vec[wave + r]);
                                        for (const auto &[I, J_map] : freq_map)
                                        {
                                            const auto &rows_I = my_atom_rows[I];
                                            if (rows_I.empty()) continue;
                                            for (const auto &[J, R_map] : J_map)
                                            {
                                                const auto &cols_J = my_atom_cols[J];
                                                if (cols_J.empty()) continue;
                                                for (const auto &[R, mat] : R_map)
                                                {
                                                    const std::size_t ir = R_to_idx.at(R);
                                                    cplxdb *dst_r = seg + ir * my_ao_block;
                                                    for (const auto &[li, il] : rows_I)
                                                    {
                                                        cplxdb *dst_row =
                                                            dst_r +
                                                            static_cast<std::size_t>(il) *
                                                                static_cast<std::size_t>(my_ao_n);
                                                        for (const auto &[lj, jl] : cols_J)
                                                            dst_row[jl] = mat(li, lj);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                std::vector<cplxdb> ao_recv_buf(ao_recv_total);
                                MPI_Alltoallv(
                                    ao_send_buf.empty() ? &dummy_cplx : ao_send_buf.data(),
                                    ao_scounts.data(), ao_sdispls.data(), MPI_CXX_DOUBLE_COMPLEX,
                                    ao_recv_buf.empty() ? &dummy_cplx : ao_recv_buf.data(),
                                    ao_rcounts.data(), ao_rdispls.data(), MPI_CXX_DOUBLE_COMPLEX,
                                    comm_h.comm);
                                ao_send_buf.clear();

                                // 2. Reconstruct dense Sigc_R, Fourier transform via zgemm, and rotate AO->KS.
                                std::fill(my_diag.begin(), my_diag.end(), cplxdb{0.0, 0.0});
                                std::vector<int> ks_scounts(nprocs_sz, 0), ks_sdispls(nprocs_sz, 0);
                                std::vector<int> ks_rcounts(nprocs_sz, 0), ks_rdispls(nprocs_sz, 0);
                                std::size_t ks_send_total = 0;
                                if (this->output_sigc_ks_mat_kf && active)
                                {
                                    for (int p = 0; p < comm_h.nprocs; ++p)
                                    {
                                        const std::size_t cnt = n_k * ks_local_count[p];
                                        ks_scounts[p] = static_cast<int>(cnt);
                                        ks_sdispls[p] = static_cast<int>(ks_send_total);
                                        ks_send_total += cnt;
                                    }
                                }
                                std::vector<cplxdb> ks_send_buf(ks_send_total, cplxdb{0.0, 0.0});

                                if (active && n_R > 0)
                                {
                                    std::fill(sigc_R_dense.begin(), sigc_R_dense.end(),
                                              cplxdb{0.0, 0.0});
                                    const auto nr_signed = static_cast<std::ptrdiff_t>(n_R);
#pragma omp parallel for schedule(static) if (n_R > 1)
                                    for (std::ptrdiff_t ir_s = 0; ir_s < nr_signed; ++ir_s)
                                    {
                                        const auto ir = static_cast<std::size_t>(ir_s);
                                        cplxdb *dst_mat = sigc_R_dense.data() + ir * nao2;
                                        for (int p = 0; p < comm_h.nprocs; ++p)
                                        {
                                            const int mp = ao_m_all[p];
                                            const int np = ao_n_all[p];
                                            if (mp == 0 || np == 0) continue;
                                            const std::size_t blk_p =
                                                static_cast<std::size_t>(mp) *
                                                static_cast<std::size_t>(np);
                                            const cplxdb *src =
                                                ao_recv_buf.data() + ao_rdispls[p] + ir * blk_p;
                                            const int *rows_p = ao_rows_all.data() + ao_row_off[p];
                                            const int *cols_p = ao_cols_all.data() + ao_col_off[p];
                                            for (int il = 0; il < mp; ++il)
                                            {
                                                cplxdb *dst_row =
                                                    dst_mat +
                                                    static_cast<std::size_t>(rows_p[il]) * nao_sz;
                                                const cplxdb *src_row =
                                                    src +
                                                    static_cast<std::size_t>(il) *
                                                        static_cast<std::size_t>(np);
                                                for (int jl = 0; jl < np; ++jl)
                                                    dst_row[cols_p[jl]] = src_row[jl];
                                            }
                                        }
                                    }

                                    // Single BLAS zgemm for R -> k across all target k-points.
                                    LapackConnector::gemm(
                                        'N', 'N',
                                        static_cast<int>(n_k), static_cast<int>(nao2),
                                        static_cast<int>(n_R),
                                        cplxdb{1.0, 0.0}, phase_kR.data(), static_cast<int>(n_R),
                                        sigc_R_dense.data(), static_cast<int>(nao2),
                                        cplxdb{0.0, 0.0}, sigc_k_dense.data(),
                                        static_cast<int>(nao2));

                                    const auto nk_signed = static_cast<std::ptrdiff_t>(n_k);
                                    const bool want_ks_mat = this->output_sigc_ks_mat_kf;
#pragma omp parallel
                                    {
                                        std::vector<cplxdb> bra_conj(nb_sz * nao_sz);
                                        std::vector<cplxdb> temp_ba(nb_sz * nao_sz);
                                        std::vector<cplxdb> sigc_ks(want_ks_mat ? nb2 : 0);
#pragma omp for schedule(static)
                                        for (std::ptrdiff_t ik_s = 0; ik_s < nk_signed; ++ik_s)
                                        {
                                            const auto ik = static_cast<std::size_t>(ik_s);
                                            const auto &wfc_bra =
                                                wfc_bra_map.at(static_cast<int>(ik));
                                            const auto &wfc_ket =
                                                wfc_ket_map.at(static_cast<int>(ik));
                                            const cplxdb *bra_ptr = wfc_bra.c;
                                            const cplxdb *ket_ptr = wfc_ket.c;
                                            for (std::size_t idx = 0; idx < nb_sz * nao_sz; ++idx)
                                                bra_conj[idx] = std::conj(bra_ptr[idx]);
                                            const cplxdb *sigc_ao_k =
                                                sigc_k_dense.data() + ik * nao2;
                                            LapackConnector::gemm(
                                                'N', 'N', n_bands, n_aos, n_aos,
                                                cplxdb{1.0, 0.0}, bra_conj.data(), n_aos,
                                                sigc_ao_k, n_aos,
                                                cplxdb{0.0, 0.0}, temp_ba.data(), n_aos);
                                            cplxdb *diag_k = my_diag.data() + ik * nb_sz;
                                            if (want_ks_mat)
                                            {
                                                LapackConnector::gemm(
                                                    'N', 'T', n_bands, n_bands, n_aos,
                                                    cplxdb{1.0, 0.0}, temp_ba.data(), n_aos,
                                                    ket_ptr, n_aos,
                                                    cplxdb{0.0, 0.0}, sigc_ks.data(), n_bands);
                                                for (std::size_t ib = 0; ib < nb_sz; ++ib)
                                                    diag_k[ib] = sigc_ks[ib * nb_sz + ib];
                                                for (int p = 0; p < comm_h.nprocs; ++p)
                                                {
                                                    const int mp = ks_m_all[p];
                                                    const int np = ks_n_all[p];
                                                    if (mp == 0 || np == 0) continue;
                                                    cplxdb *dst =
                                                        ks_send_buf.data() + ks_sdispls[p] +
                                                        ik * ks_local_count[p];
                                                    const int *rp =
                                                        ks_rows_all.data() + ks_row_off[p];
                                                    const int *cp =
                                                        ks_cols_all.data() + ks_col_off[p];
                                                    for (int jl = 0; jl < np; ++jl)
                                                    {
                                                        const std::size_t gcol =
                                                            static_cast<std::size_t>(cp[jl]);
                                                        cplxdb *dst_col =
                                                            dst +
                                                            static_cast<std::size_t>(jl) *
                                                                static_cast<std::size_t>(mp);
                                                        for (int il = 0; il < mp; ++il)
                                                            dst_col[il] =
                                                                sigc_ks[static_cast<std::size_t>(
                                                                            rp[il]) *
                                                                            nb_sz +
                                                                        gcol];
                                                    }
                                                }
                                            }
                                            else
                                            {
                                                for (std::size_t ib = 0; ib < nb_sz; ++ib)
                                                {
                                                    const cplxdb *t_row =
                                                        temp_ba.data() + ib * nao_sz;
                                                    const cplxdb *k_row = ket_ptr + ib * nao_sz;
                                                    cplxdb acc{0.0, 0.0};
                                                    for (std::size_t iao = 0; iao < nao_sz; ++iao)
                                                        acc += t_row[iao] * k_row[iao];
                                                    diag_k[ib] = acc;
                                                }
                                            }
                                        }
                                    }
                                }

                                // 3. Gather diagonal elements to root and redistribute KS blocks if requested.
                                const int diag_count = static_cast<int>(n_k * nb_sz);
                                MPI_Gather(
                                    my_diag.empty() ? &dummy_cplx : my_diag.data(), diag_count,
                                    MPI_CXX_DOUBLE_COMPLEX,
                                    all_diag.empty() ? &dummy_cplx : all_diag.data(), diag_count,
                                    MPI_CXX_DOUBLE_COMPLEX, 0, comm_h.comm);
                                if (comm_h.is_root())
                                {
                                    for (std::size_t r = 0; r < n_active; ++r)
                                    {
                                        const double freq = freqs_vec[wave + r];
                                        const cplxdb *src_r =
                                            all_diag.data() + r * n_k * nb_sz;
                                        for (std::size_t ik = 0; ik < n_k; ++ik)
                                        {
                                            auto &diag_map =
                                                this->sigc_diag_is_ik_f_KS[isp][static_cast<int>(ik)];
                                            auto it = diag_map.find(freq);
                                            const cplxdb *src_k = src_r + ik * nb_sz;
                                            if (it == diag_map.end())
                                            {
                                                diag_map.emplace(
                                                    freq, std::vector<cplxdb>(src_k, src_k + nb_sz));
                                            }
                                            else
                                            {
                                                for (std::size_t ib = 0; ib < nb_sz; ++ib)
                                                    it->second[ib] += src_k[ib];
                                            }
                                        }
                                    }
                                }

                                if (this->output_sigc_ks_mat_kf)
                                {
                                    const std::size_t my_ks_blk = ks_local_count[comm_h.myid];
                                    std::size_t ks_recv_total = 0;
                                    for (std::size_t r = 0; r < n_active; ++r)
                                    {
                                        const std::size_t cnt = n_k * my_ks_blk;
                                        ks_rcounts[r] = static_cast<int>(cnt);
                                        ks_rdispls[r] = static_cast<int>(ks_recv_total);
                                        ks_recv_total += cnt;
                                    }
                                    std::vector<cplxdb> ks_recv_buf(ks_recv_total);
                                    MPI_Alltoallv(
                                        ks_send_buf.empty() ? &dummy_cplx : ks_send_buf.data(),
                                        ks_scounts.data(), ks_sdispls.data(),
                                        MPI_CXX_DOUBLE_COMPLEX,
                                        ks_recv_buf.empty() ? &dummy_cplx : ks_recv_buf.data(),
                                        ks_rcounts.data(), ks_rdispls.data(),
                                        MPI_CXX_DOUBLE_COMPLEX, comm_h.comm);
                                    const int my_ks_m = ks_m_all[comm_h.myid];
                                    const int my_ks_n = ks_n_all[comm_h.myid];
                                    for (std::size_t r = 0; r < n_active; ++r)
                                    {
                                        const double freq = freqs_vec[wave + r];
                                        const cplxdb *src_r = ks_recv_buf.data() + ks_rdispls[r];
                                        for (std::size_t ik = 0; ik < n_k; ++ik)
                                        {
                                            Matz mat_local(my_ks_m, my_ks_n, MAJOR::COL);
                                            if (my_ks_blk > 0)
                                                std::copy_n(src_r + ik * my_ks_blk, my_ks_blk,
                                                            mat_local.ptr());
                                            store_sigc_local(isp, static_cast<int>(ik), freq,
                                                             mat_local);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (!used_fast_sigc_ks)
                    {
                    desc_nband_nband_fb.init(n_bands, n_bands, n_bands, n_bands, 0, 0);
                    auto sigc_nband_nband_fb =
                        init_local_mat<complex<double>>(desc_nband_nband_fb, MAJOR::COL);
                    for (const auto &freq : this->get_sigc_frequency_nodes())
                    {
                        // Perform Fourier transform and rotate
                        for (size_t ik = 0; ik < kfrac_target.size(); ik++)
                        {
                            const auto kfrac = kfrac_target[ik];
                            // const std::function<complex<double>(const atom_t, const atom_t, const Vector3_Order<int> &)>
                            const std::function<complex<double>(const atom_t, const atom_t, const Vector3_Order<int> &)>
                                fourier = [kfrac](const atom_t I, const atom_t J, const Vector3_Order<int> &R)
                                {
                                    const auto ang = (kfrac * R) * TWO_PI;
                                    return complex<double>{std::cos(ang), std::sin(ang)};
                                };

                            sigc_nao_nao.zero_out();
                            sigc_nband_nband_fb.zero_out();
                            collect_block_from_IJ_storage_matrix_transform(
                                sigc_nao_nao, desc_nao_nao,
                                this->atbasis_wfc, this->atbasis_wfc,
                                fourier, sigc_isp_local.at(freq));
                            if (this->output_sigc_mat_kf)
                            {
                                const int ifreq = this->get_sigc_frequency_index(freq);
                                write_sigc_nao_kf_matrix(sigc_nao_nao, desc_nao_nao,
                                                         this->output_dir, source, isp, ispn_bra,
                                                         ispn_ket, n_spinor, ik, ifreq);
                            }
                            if (use_root_dense_projection)
                            {
                                auto sigc_nao_nao_fb =
                                    init_local_mat<complex<double>>(desc_nao_nao_fb, MAJOR::COL);
                                ScalapackConnector::pgemr2d_f(
                                    n_aos, n_aos,
                                    sigc_nao_nao.ptr(), 1, 1, desc_nao_nao.desc,
                                    sigc_nao_nao_fb.ptr(), 1, 1, desc_nao_nao_fb.desc,
                                    desc_nao_nao_fb.ictxt());

                                ComplexMatrix sigc_nband_nband_dense;
                                if (comm_h.is_root())
                                {
                                    ComplexMatrix sigc_nao_nao_dense(n_aos, n_aos);
                                    for (int iao = 0; iao != n_aos; ++iao)
                                    {
                                        for (int jao = 0; jao != n_aos; ++jao)
                                        {
                                            sigc_nao_nao_dense(iao, jao) =
                                                sigc_nao_nao_fb(iao, jao);
                                        }
                                    }
                                    const auto &wfc_bra =
                                        wfc_target.at(isp).at(ispn_bra).at(ik);
                                    const auto &wfc_ket =
                                        wfc_target.at(isp).at(ispn_ket).at(ik);
                                    sigc_nband_nband_dense =
                                        conj(wfc_bra) * sigc_nao_nao_dense
                                        * transpose(wfc_ket, false);
                                }
                                broadcast_ComplexMatrix(
                                    sigc_nband_nband_dense, 0, comm_h.comm);
                                if (this->output_sigc_ks_mat_kf)
                                {
                                    const Matz sigc_dense(n_bands, n_bands,
                                                          sigc_nband_nband_dense.c,
                                                          MAJOR::ROW);
                                    const auto sigc_dense_opt =
                                        get_local_mat(sigc_dense, desc_sigc_is_ik_f_KS, MAJOR::COL);
                                    store_sigc_local(isp, ik, freq, sigc_dense_opt);
                                }
                                if (comm_h.is_root())
                                {
                                    std::vector<cplxdb> diag(n_bands);
                                    for (int ib = 0; ib != n_bands; ++ib)
                                        diag[ib] = sigc_nband_nband_dense(ib, ib);
                                    auto &diag_map = this->sigc_diag_is_ik_f_KS[isp][ik];
                                    auto it = diag_map.find(freq);
                                    if (it == diag_map.end())
                                        diag_map[freq] = std::move(diag);
                                    else
                                        for (int ib = 0; ib != n_bands; ++ib)
                                            it->second[ib] += diag[ib];
                                }
                                continue;
                            }
                            // prepare wave function BLACS
                            // FIXME: check if bra and ket are correct
                            const auto &wfc_bra = wfc_target.at(isp).at(ispn_bra).at(ik);
                            const auto &wfc_ket = wfc_target.at(isp).at(ispn_ket).at(ik);
                            blacs_ctxt_h.barrier();
                            const auto wfc_block = get_local_mat(wfc_bra.c, MAJOR::ROW, desc_nband_nao, MAJOR::COL).conj();
                            auto temp_nband_nao = multiply_scalapack(wfc_block, desc_nband_nao, sigc_nao_nao, desc_nao_nao, desc_nband_nao);
                            if (ispn_bra == ispn_ket)
                                ScalapackConnector::pgemm_f('N', 'C', n_bands, n_bands, n_aos, 1.0,
                                                            temp_nband_nao.ptr(), 1, 1, desc_nband_nao.desc,
                                                            wfc_block.ptr(), 1, 1, desc_nband_nao.desc, 0.0,
                                                            sigc_nband_nband.ptr(), 1, 1, desc_nband_nband.desc);
                            else
                            {
                                const auto wfc_ket_block = get_local_mat(wfc_ket.c, MAJOR::ROW, desc_nband_nao, MAJOR::COL);
                                ScalapackConnector::pgemm_f('N', 'T', n_bands, n_bands, n_aos, 1.0,
                                                            temp_nband_nao.ptr(), 1, 1, desc_nband_nao.desc,
                                                            wfc_ket_block.ptr(), 1, 1, desc_nband_nao.desc, 0.0,
                                                            sigc_nband_nband.ptr(), 1, 1, desc_nband_nband.desc);
                            }
                            if (this->output_sigc_ks_mat_kf)
                            {
                                ScalapackConnector::pgemr2d_f(n_bands, n_bands,
                                                              sigc_nband_nband.ptr(), 1, 1, desc_nband_nband.desc,
                                                              sigc_nband_nband_opt.ptr(), 1, 1, desc_nband_nband_opt.desc,
                                                              desc_nband_nband_opt.ictxt());
                                store_sigc_local(isp, ik, freq, sigc_nband_nband_opt);
                            }
                            // collect the full matrix to master
                            // TODO: would need a different strategy for large system
                            ScalapackConnector::pgemr2d_f(n_bands, n_bands,
                                                          sigc_nband_nband.ptr(), 1, 1, desc_nband_nband.desc,
                                                          sigc_nband_nband_fb.ptr(), 1, 1, desc_nband_nband_fb.desc,
                                                          desc_nband_nband_fb.ictxt());
                            // Only the matrix at the master process is meaningful; extract its diagonal
                            // instead of storing the full n_bands x n_bands matrix.
                            if (comm_h.is_root())
                            {
                                std::vector<cplxdb> diag(n_bands);
                                for (int ib = 0; ib != n_bands; ++ib)
                                    diag[ib] = sigc_nband_nband_fb(ib, ib);
                                auto &diag_map = this->sigc_diag_is_ik_f_KS[isp][ik];
                                auto it = diag_map.find(freq);
                                if (it == diag_map.end())
                                    diag_map[freq] = std::move(diag);
                                else
                                    for (int ib = 0; ib != n_bands; ++ib)
                                        it->second[ib] += diag[ib];
                            }
                        }
                    }
                    }
                    global::profiler.stop("g0w0_build_sigc_KS_rotate_kserial");
                }
            }
        }
    }
#if defined(LIBRPA_USE_CUDA) || defined(LIBRPA_USE_HIP)
    if (use_gpu_replace_scalapack && use_klocal_rotation)
    {
        ddla::DDLA_CHECK(ddla::ddlaFree(rotation_blacs_h.ddla_handle, d_wfc_bra));
        ddla::DDLA_CHECK(ddla::ddlaFree(rotation_blacs_h.ddla_handle, d_wfc_ket));
        ddla::DDLA_CHECK(ddla::ddlaFree(rotation_blacs_h.ddla_handle, d_sigc_nao));
        ddla::DDLA_CHECK(ddla::ddlaFree(rotation_blacs_h.ddla_handle, d_temp));
        ddla::DDLA_CHECK(ddla::ddlaFree(rotation_blacs_h.ddla_handle, d_sigc_nband));
    }
#endif
#endif
    this->is_kspace_built_ = true;
    this->sigc_kspace_source_ = source;
    global::profiler.stop("g0w0_build_sigc_KS");
}

void G0W0::build_sigc_matrix_KS_kgrid(const Atoms &geometry)
{
    comm_h.barrier();
    global::ofs_myid << "build_sigc_matrix_KS_kgrid: constructing self-energy matrix for SCF k-grid" << std::endl;
    if (is_eigvec_k_distributed_)
        throw LIBRPA_RUNTIME_ERROR(
            "G0W0::build_sigc_matrix_KS_kgrid cannot consume k-distributed eigenvectors; use build_sigc_matrix_KS_kgrid_blacs");
    this->build_sigc_matrix_KS(this->mf.get_eigenvectors(), this->pbc.kfrac_list, {});
    if (this->output_sigc_ks_kf)
    {
        const auto fn = path_as_directory(this->output_dir) + "self_energy_omega.dat";
        write_self_energy_omega(fn.c_str(), *this, this->mf.get_n_kpoints(),
                                this->mf.get_n_bands());
    }
}

void G0W0::build_sigc_matrix_KS_band(const std::map<int, std::map<int, std::map<int, ComplexMatrix>>> &wfc,
                                     const std::vector<Vector3_Order<double>> &kfrac_band,
                                     const AtomPairBvKRemap<atom_t> &bvk_remap,
                                     const std::vector<int> *output_iks)
{
    comm_h.barrier();
    if (comm_h.myid == 0)
    {
        global::lib_printf("build_sigc_matrix_KS_kgrid: constructing self-energy matrix for band k-path\n");
    }
    if (is_eigvec_k_distributed_)
        throw LIBRPA_RUNTIME_ERROR(
            "G0W0::build_sigc_matrix_KS_band cannot consume k-distributed eigenvectors; use build_sigc_matrix_KS_band_blacs");
    this->build_sigc_matrix_KS(wfc, kfrac_band, bvk_remap);
    if (this->output_sigc_ks_kf)
    {
        const int n_bands = infer_target_n_bands(comm_h, wfc, this->mf.get_n_bands());
        const auto iks = output_iks == nullptr
                             ? collect_target_iks(comm_h, wfc, static_cast<int>(kfrac_band.size()))
                             : *output_iks;
        const auto stem = make_sigc_ks_imagfreq_band_stem(
            this->output_dir, output_sigc_ks_kf_band_index_++);
        write_self_energy_omega((stem + ".dat").c_str(), *this, iks, n_bands);
        write_self_energy_omega_kpoints((stem + ".kidx").c_str(), *this, iks);
    }
}

void G0W0::build_sigc_matrix_KS_kgrid_blacs(const BlacsCtxtHandler &blacs_ctxt_h,
                                                   const bool use_gpu_replace_scalapack)
{
    comm_h.barrier();
    global::ofs_myid << "build_sigc_matrix_KS_kgrid: constructing self-energy matrix for SCF k-grid with BLACS" << std::endl;
    this->build_sigc_matrix_KS_blacs(this->mf.get_eigenvectors(), this->pbc.kfrac_list,
                                     {}, blacs_ctxt_h, use_gpu_replace_scalapack,
                                     "kgrid");
    if (this->output_sigc_ks_kf)
    {
        const auto fn = path_as_directory(this->output_dir) + "self_energy_omega.dat";
        write_self_energy_omega(fn.c_str(), *this, this->mf.get_n_kpoints(),
                                this->mf.get_n_bands());
    }
}

void G0W0::build_sigc_matrix_KS_band_blacs(
    const std::map<int, std::map<int, std::map<int, ComplexMatrix>>> &wfc,
    const std::vector<Vector3_Order<double>> &kfrac_band,
    const AtomPairBvKRemap<atom_t> &bvk_remap,
    const BlacsCtxtHandler &blacs_ctxt_h,
    const bool use_gpu_replace_scalapack,
    const std::vector<int> *output_iks)
{
    comm_h.barrier();
    if (comm_h.myid == 0)
    {
        global::lib_printf("build_sigc_matrix_KS_band: constructing self-energy matrix for band k-path with BLACS\n");
    }
    const int output_band_index = output_sigc_ks_kf_band_index_;
    this->build_sigc_matrix_KS_blacs(wfc, kfrac_band, bvk_remap, blacs_ctxt_h,
                                     use_gpu_replace_scalapack,
                                     "band_" + std::to_string(output_band_index));
    if (this->output_sigc_ks_kf)
    {
        const int n_bands = is_eigvec_k_distributed_
                                ? desc_band_wfc.n()
                                : infer_target_n_bands(comm_h, wfc,
                                                       this->mf.get_n_bands());
        const auto iks = output_iks == nullptr
                             ? collect_target_iks(comm_h, wfc, static_cast<int>(kfrac_band.size()))
                             : *output_iks;
        const auto stem = make_sigc_ks_imagfreq_band_stem(
            this->output_dir, output_band_index);
        write_self_energy_omega((stem + ".dat").c_str(), *this, iks, n_bands);
        write_self_energy_omega_kpoints((stem + ".kidx").c_str(), *this, iks);
    }
    if (this->output_sigc_ks_kf || this->output_sigc_mat_kf)
        ++output_sigc_ks_kf_band_index_;
}

} // namespace librpa_int

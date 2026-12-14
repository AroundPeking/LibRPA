#include "sternheimer_chi0_inject.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "dataset.h"

#include "../core/chi0.h"
#include "../io/fs.h"
#include "../io/global_io.h"
#include "../math/complexmatrix.h"
#include "../math/lapack_connector.h"
#include "../math/utils_matrix_mpi.h"
#include "../math/vector3_order.h"
#include "../utils/error.h"

namespace librpa_int
{
namespace
{

constexpr std::int32_t kSternheimerChi0V1Marker = -41073291;
constexpr std::int32_t kRealFlag = 0;
constexpr std::int32_t kComplexFlag = 1;
const char *const kResponsePattern = "v1_sternheimer_chi0_";
const char *const kQpointManifest = "v1_sternheimer_qpoints.dat";

struct SternheimerResponseFile
{
    int iq = 0;
    int ifreq = 0;
    double omega = 0.0;
    std::vector<int> atom_naux;
    ComplexMatrix matrix;
};

struct QpointRow
{
    int iq = 0;
    Vector3_Order<double> q;
    double weight = 1.0;
};

ComplexMatrix hermitize(const ComplexMatrix &mat)
{
    if (mat.nr != mat.nc)
        throw LIBRPA_RUNTIME_ERROR("Cannot hermitize a non-square matrix");

    ComplexMatrix result(mat);
    for (int i = 0; i != mat.nr; ++i)
    {
        result(i, i) = {result(i, i).real(), 0.0};
        for (int j = i + 1; j != mat.nc; ++j)
        {
            const auto value = 0.5 * (mat(i, j) + std::conj(mat(j, i)));
            result(i, j) = value;
            result(j, i) = std::conj(value);
        }
    }
    return result;
}

template <typename T>
T read_scalar(std::ifstream &input, const std::string &path)
{
    T value{};
    input.read(reinterpret_cast<char *>(&value), sizeof(T));
    if (!input.good())
        throw LIBRPA_RUNTIME_ERROR("Failed to read binary scalar from " + path);
    return value;
}

//! Read one plain-flavor Sternheimer chi0 v1 file (marker -41073291) into a
//! full matrix, filling lower atom-pair blocks as conjugate transposes of the
//! stored upper blocks, mirroring the layout rules of the driver-side reader.
SternheimerResponseFile read_response_file(const std::string &path)
{
    require_readable_file(path);
    std::ifstream input(path, std::ios::binary);

    const auto marker = read_scalar<std::int32_t>(input, path);
    SternheimerResponseFile file;
    file.iq = read_scalar<std::int32_t>(input, path);
    file.ifreq = read_scalar<std::int32_t>(input, path);
    const auto naux = read_scalar<std::int32_t>(input, path);
    const auto value_flag = read_scalar<std::int32_t>(input, path);
    const auto natoms = read_scalar<std::int32_t>(input, path);
    file.omega = read_scalar<double>(input, path);
    const auto weight = read_scalar<double>(input, path);
    const auto nblocks = read_scalar<std::int32_t>(input, path);
    (void)weight;
    if (marker != kSternheimerChi0V1Marker)
        throw LIBRPA_RUNTIME_ERROR(path + ": invalid Sternheimer chi0 v1 marker");
    if (file.iq <= 0 || file.ifreq <= 0 || naux <= 0 || natoms <= 0)
        throw LIBRPA_RUNTIME_ERROR(path + ": invalid v1 matrix dimensions");
    if (value_flag != kRealFlag && value_flag != kComplexFlag)
        throw LIBRPA_RUNTIME_ERROR(path + ": invalid v1 value flag");

    file.atom_naux.resize(static_cast<std::size_t>(natoms));
    std::int64_t naux_sum = 0;
    for (auto &atom_naux : file.atom_naux)
    {
        atom_naux = read_scalar<std::int32_t>(input, path);
        if (atom_naux <= 0)
            throw LIBRPA_RUNTIME_ERROR(path + ": non-positive atom_naux entry");
        naux_sum += atom_naux;
    }
    if (naux_sum != naux)
        throw LIBRPA_RUNTIME_ERROR(path + ": atom_naux does not sum to naux");

    const auto npairs =
        static_cast<std::size_t>(natoms) * (static_cast<std::size_t>(natoms) + 1) / 2;
    if (static_cast<std::size_t>(nblocks) != npairs)
        throw LIBRPA_RUNTIME_ERROR(
            path + ": injection expects a complete single-shard v1 file with all "
            + std::to_string(npairs) + " upper atom-pair blocks, got "
            + std::to_string(nblocks));

    struct BlockRecord
    {
        int pair_index = -1;
        std::int64_t offset = -1;
    };
    std::vector<BlockRecord> blocks(static_cast<std::size_t>(nblocks));
    std::vector<bool> seen(npairs, false);
    for (auto &block : blocks)
    {
        block.pair_index = read_scalar<std::int32_t>(input, path);
        block.offset = read_scalar<std::int64_t>(input, path);
        if (block.pair_index < 0 || static_cast<std::size_t>(block.pair_index) >= npairs)
            throw LIBRPA_RUNTIME_ERROR(path + ": invalid atom-pair index");
        if (seen[static_cast<std::size_t>(block.pair_index)])
            throw LIBRPA_RUNTIME_ERROR(path + ": duplicate atom-pair block");
        seen[static_cast<std::size_t>(block.pair_index)] = true;
    }

    const auto table_end = static_cast<std::streamoff>(input.tellg());
    input.seekg(0, std::ios::end);
    const auto file_size = static_cast<std::streamoff>(input.tellg());
    if (table_end < 0 || file_size < 0)
        throw LIBRPA_RUNTIME_ERROR(path + ": failed to determine v1 file extents");

    std::vector<std::pair<std::size_t, std::size_t>> atom_pairs;
    for (std::size_t iatom = 0; iatom != static_cast<std::size_t>(natoms); ++iatom)
        for (std::size_t jatom = iatom; jatom != static_cast<std::size_t>(natoms); ++jatom)
            atom_pairs.emplace_back(iatom, jatom);
    std::vector<int> offsets(file.atom_naux.size() + 1, 0);
    for (std::size_t iatom = 0; iatom != file.atom_naux.size(); ++iatom)
        offsets[iatom + 1] = offsets[iatom] + file.atom_naux[iatom];

    file.matrix = ComplexMatrix(naux, naux);
    const auto value_bytes = value_flag == kComplexFlag ? sizeof(std::complex<double>)
                                                         : sizeof(double);
    for (const auto &block : blocks)
    {
        const auto [iatom, jatom] = atom_pairs[static_cast<std::size_t>(block.pair_index)];
        const auto inaux = file.atom_naux[iatom];
        const auto jnaux = file.atom_naux[jatom];
        const auto nvalues = static_cast<std::size_t>(inaux) * static_cast<std::size_t>(jnaux);
        const auto payload_size = static_cast<std::streamoff>(nvalues * value_bytes);
        const auto payload_offset = static_cast<std::streamoff>(block.offset);
        if (payload_offset < table_end || payload_offset > file_size
            || payload_size > file_size - payload_offset)
            throw LIBRPA_RUNTIME_ERROR(path + ": invalid v1 byte offset for atom-pair block");

        input.seekg(payload_offset);
        if (!input.good())
            throw LIBRPA_RUNTIME_ERROR(path + ": failed to seek atom-pair block");
        std::vector<std::complex<double>> values(nvalues);
        if (value_flag == kComplexFlag)
        {
            input.read(reinterpret_cast<char *>(values.data()),
                       static_cast<std::streamsize>(payload_size));
        }
        else
        {
            std::vector<double> buffer(nvalues);
            input.read(reinterpret_cast<char *>(buffer.data()),
                       static_cast<std::streamsize>(payload_size));
            for (std::size_t ivalue = 0; ivalue != nvalues; ++ivalue)
                values[ivalue] = {buffer[ivalue], 0.0};
        }
        if (!input.good())
            throw LIBRPA_RUNTIME_ERROR(path + ": failed to read atom-pair block payload");

        for (int imu = 0; imu != inaux; ++imu)
        {
            for (int jmu = 0; jmu != jnaux; ++jmu)
            {
                const auto value =
                    values[static_cast<std::size_t>(imu) * static_cast<std::size_t>(jnaux)
                           + static_cast<std::size_t>(jmu)];
                file.matrix(offsets[iatom] + imu, offsets[jatom] + jmu) = value;
                if (iatom != jatom)
                    file.matrix(offsets[jatom] + jmu, offsets[iatom] + imu) = std::conj(value);
            }
        }
    }
    return file;
}

std::vector<QpointRow> read_qpoint_manifest(const std::string &path)
{
    require_readable_file(path);
    std::ifstream input(path);
    std::vector<QpointRow> rows;
    std::string line;
    while (std::getline(input, line))
    {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream parser(line);
        QpointRow row;
        double qx = 0.0;
        double qy = 0.0;
        double qz = 0.0;
        if (!(parser >> row.iq >> qx >> qy >> qz >> row.weight))
            throw LIBRPA_RUNTIME_ERROR("Malformed q-point manifest line in " + path + ": "
                                       + line);
        if (row.iq <= 0)
            throw LIBRPA_RUNTIME_ERROR("Non-positive q index in " + path);
        row.q = {qx, qy, qz};
        rows.push_back(row);
    }
    if (rows.empty())
        throw LIBRPA_RUNTIME_ERROR("Empty q-point manifest " + path);
    return rows;
}

bool same_qpoint_mod_lattice(const Vector3_Order<double> &lhs, const Vector3_Order<double> &rhs,
                             const double tol = 1e-5)
{
    const auto same_component = [tol](const double lhs_component, const double rhs_component)
    {
        const auto difference = lhs_component - rhs_component;
        return std::abs(difference - std::round(difference)) < tol;
    };
    return same_component(lhs.x, rhs.x) && same_component(lhs.y, rhs.y)
           && same_component(lhs.z, rhs.z);
}

const ComplexMatrix *find_coulomb_block(const atpair_k_cplx_mat_t &vq,
                                        const atom_t iatom, const atom_t jatom,
                                        const Vector3_Order<double> &q,
                                        bool &is_transposed)
{
    const auto lookup_pair = [&](const atom_t a, const atom_t b) -> const ComplexMatrix *
    {
        const auto it_a = vq.find(a);
        if (it_a == vq.end()) return nullptr;
        const auto it_b = it_a->second.find(b);
        if (it_b == it_a->second.end()) return nullptr;
        const auto &qmap = it_b->second;
        const auto it_exact = qmap.find(q);
        if (it_exact != qmap.end() && it_exact->second != nullptr)
            return it_exact->second.get();
        for (const auto &[qk, mat_ptr] : qmap)
        {
            if (mat_ptr != nullptr && same_qpoint_mod_lattice(qk, q))
                return mat_ptr.get();
        }
        return nullptr;
    };

    if (const auto *direct = lookup_pair(iatom, jatom))
    {
        is_transposed = false;
        return direct;
    }
    if (iatom != jatom)
    {
        if (const auto *rev = lookup_pair(jatom, iatom))
        {
            is_transposed = true;
            return rev;
        }
    }
    is_transposed = false;
    return nullptr;
}

ComplexMatrix assemble_coulomb_q_matrix(const Dataset &ds,
                                        const Vector3_Order<double> &q,
                                        const AtomicBasis &basis)
{
    const std::size_t natoms = static_cast<std::size_t>(basis.n_atoms);
    std::vector<int> offsets(natoms + 1, 0);
    for (std::size_t iatom = 0; iatom != natoms; ++iatom)
        offsets[iatom + 1] = offsets[iatom] + static_cast<int>(basis.get_atom_nb(static_cast<int>(iatom)));
    const int naux = offsets.back();

    std::vector<std::pair<atom_t, atom_t>> upper_pairs;
    upper_pairs.reserve(natoms * (natoms + 1) / 2);
    for (std::size_t iatom = 0; iatom != natoms; ++iatom)
        for (std::size_t jatom = iatom; jatom != natoms; ++jatom)
            upper_pairs.emplace_back(static_cast<atom_t>(iatom), static_cast<atom_t>(jatom));

    const int npairs = static_cast<int>(upper_pairs.size());
    std::vector<const ComplexMatrix *> local_ptrs(static_cast<std::size_t>(npairs), nullptr);
    std::vector<bool> local_transposed(static_cast<std::size_t>(npairs), false);
    std::vector<int> local_owner(static_cast<std::size_t>(npairs), ds.comm_h.nprocs);
    for (int ipair = 0; ipair != npairs; ++ipair)
    {
        const auto [iatom, jatom] = upper_pairs[static_cast<std::size_t>(ipair)];
        bool transposed = false;
        const auto *block = find_coulomb_block(ds.vq, iatom, jatom, q, transposed);
        if (block != nullptr)
        {
            local_ptrs[static_cast<std::size_t>(ipair)] = block;
            local_transposed[static_cast<std::size_t>(ipair)] = transposed;
            local_owner[static_cast<std::size_t>(ipair)] = ds.comm_h.myid;
        }
    }

    std::vector<int> global_owner = local_owner;
    if (ds.comm_h.nprocs > 1)
    {
        ds.comm_h.allreduce(local_owner.data(), global_owner.data(), npairs, MPI_MIN);
    }

    ComplexMatrix dense_local(naux, naux);
    for (int ipair = 0; ipair != npairs; ++ipair)
    {
        const auto [iatom, jatom] = upper_pairs[static_cast<std::size_t>(ipair)];
        if (global_owner[static_cast<std::size_t>(ipair)] >= ds.comm_h.nprocs)
        {
            std::ostringstream message;
            message << "use_sternheimer_chi0_deweight: missing bare Coulomb block ("
                    << iatom << ", " << jatom << ") for q=("
                    << q.x << ", " << q.y << ", " << q.z << ")";
            throw LIBRPA_RUNTIME_ERROR(message.str());
        }
        if (global_owner[static_cast<std::size_t>(ipair)] != ds.comm_h.myid)
            continue;

        const auto *block = local_ptrs[static_cast<std::size_t>(ipair)];
        const bool transposed = local_transposed[static_cast<std::size_t>(ipair)];
        const int ni = static_cast<int>(basis.get_atom_nb(static_cast<int>(iatom)));
        const int nj = static_cast<int>(basis.get_atom_nb(static_cast<int>(jatom)));
        const int expected_nr = transposed ? nj : ni;
        const int expected_nc = transposed ? ni : nj;
        if (block->nr != expected_nr || block->nc != expected_nc)
        {
            std::ostringstream message;
            message << "use_sternheimer_chi0_deweight: bare Coulomb block ("
                    << iatom << ", " << jatom << ") has shape " << block->nr << "x" << block->nc
                    << ", expected " << expected_nr << "x" << expected_nc;
            throw LIBRPA_RUNTIME_ERROR(message.str());
        }
        const int row_off = offsets[static_cast<std::size_t>(iatom)];
        const int col_off = offsets[static_cast<std::size_t>(jatom)];
        for (int imu = 0; imu != ni; ++imu)
        {
            for (int jmu = 0; jmu != nj; ++jmu)
            {
                const auto value = transposed ? std::conj((*block)(jmu, imu))
                                              : (*block)(imu, jmu);
                dense_local(row_off + imu, col_off + jmu) = value;
                if (iatom != jatom)
                    dense_local(col_off + jmu, row_off + imu) = std::conj(value);
            }
        }
    }

    if (ds.comm_h.nprocs <= 1)
        return hermitize(dense_local);

    ComplexMatrix dense_global(naux, naux);
    allreduce_ComplexMatrix(dense_local, dense_global, ds.comm_h.comm);
    return hermitize(dense_global);
}

}  // namespace

ComplexMatrix compute_filtered_inverse_hermitian(const ComplexMatrix &coulomb,
                                                 const double threshold,
                                                 int *n_retained)
{
    if (coulomb.nr != coulomb.nc || coulomb.nr <= 0)
        throw LIBRPA_RUNTIME_ERROR(
            "compute_filtered_inverse_hermitian: Coulomb matrix must be square and non-empty");
    if (!std::isfinite(threshold) || threshold < 0.0)
        throw LIBRPA_RUNTIME_ERROR(
            "compute_filtered_inverse_hermitian: threshold must be finite and non-negative");

    ComplexMatrix mat = hermitize(coulomb);
    const char jobz = 'V';
    const char uplo = 'U';
    const int n = mat.nc;
    const int nb = LapackConnector::ilaenv(1, "zheev", "VU", n, -1, -1, -1);
    const int lwork = std::max(1, n * (nb + 1));
    int info = 0;
    std::vector<double> eigenvalues(static_cast<std::size_t>(n));
    std::vector<std::complex<double>> work(static_cast<std::size_t>(lwork));
    std::vector<double> rwork(static_cast<std::size_t>(std::max(1, 3 * n - 2)));

    mat *= -1.0;
    LapackConnector::zheev(jobz, uplo, n, mat, n, eigenvalues.data(), work.data(), lwork,
                           rwork.data(), &info);
    if (info != 0)
        throw LIBRPA_RUNTIME_ERROR(
            "compute_filtered_inverse_hermitian: zheev failed with info=" + std::to_string(info));

    std::vector<double> inv_eval(static_cast<std::size_t>(n), 0.0);
    int retained = 0;
    for (int i = 0; i != n; ++i)
    {
        eigenvalues[static_cast<std::size_t>(i)] = -eigenvalues[static_cast<std::size_t>(i)];
        if (eigenvalues[static_cast<std::size_t>(i)] > threshold)
        {
            inv_eval[static_cast<std::size_t>(i)] = 1.0 / eigenvalues[static_cast<std::size_t>(i)];
            ++retained;
        }
    }
    if (n_retained != nullptr)
        *n_retained = retained;

    ComplexMatrix evconj = transpose(mat, true);
    for (int i = 0; i != mat.nr; ++i)
    {
        const double scale = inv_eval[static_cast<std::size_t>(i)];
        for (int j = 0; j != mat.nc; ++j)
            evconj.c[i * mat.nc + j] *= scale;
    }
    return hermitize(mat * evconj);
}

ComplexMatrix deweight_sternheimer_response(const ComplexMatrix &coulomb,
                                            const ComplexMatrix &response_m,
                                            const double threshold,
                                            int *n_retained)
{
    if (coulomb.nr != coulomb.nc || response_m.nr != response_m.nc || coulomb.nr != response_m.nr)
        throw LIBRPA_RUNTIME_ERROR(
            "deweight_sternheimer_response: Coulomb and response matrices must be square and same-size");

    const auto v_inv = compute_filtered_inverse_hermitian(coulomb, threshold, n_retained);
    return hermitize(v_inv * hermitize(response_m) * v_inv);
}

void inject_sternheimer_chi0(Dataset &ds, const LibrpaOptions &opts)
{
    auto &chi0 = *(ds.p_chi0);
    const std::string dir(opts.sternheimer_chi0_dir);
    if (dir.empty())
        throw LIBRPA_RUNTIME_ERROR("use_sternheimer_chi0 requires sternheimer_chi0_dir");
    const bool use_shrink_abfs = opts.use_shrink_abfs == LIBRPA_SWITCH_ON;
    if (use_shrink_abfs)
    {
        if (!ds.basis_aux_shrink.initialized())
            throw LIBRPA_RUNTIME_ERROR(
                "use_sternheimer_chi0 with use_shrink_abfs requires initialized basis_aux_shrink");
        if (ds.sinvS.empty())
            throw LIBRPA_RUNTIME_ERROR(
                "use_sternheimer_chi0 with use_shrink_abfs requires populated shrink_sinvS");
    }
    if (ds.atpairs_local.empty())
        throw LIBRPA_RUNTIME_ERROR("use_sternheimer_chi0 requires populated local atom pairs");

    const bool deweight = opts.use_sternheimer_chi0_deweight == LIBRPA_SWITCH_ON;
    const bool additive = opts.use_sternheimer_chi0_additive == LIBRPA_SWITCH_ON;
    if (deweight)
    {
        if (!std::isfinite(opts.sternheimer_chi0_deweight_threshold) ||
            opts.sternheimer_chi0_deweight_threshold < 0.0)
            throw LIBRPA_RUNTIME_ERROR(
                "use_sternheimer_chi0_deweight requires finite non-negative "
                "sternheimer_chi0_deweight_threshold");
    }

    const auto &active_basis = use_shrink_abfs ? ds.basis_aux_shrink : ds.basis_aux;
    const auto manifest = read_qpoint_manifest(dir + kQpointManifest);
    const auto &freq_nodes = chi0.tfg.get_freq_nodes();
    const int nfreq = static_cast<int>(freq_nodes.size());
    if (nfreq <= 0 || (opts.tfgrids_type != LIBRPA_TFGRID_FD_MATSUBARA && nfreq != opts.nfreq))
        throw LIBRPA_RUNTIME_ERROR(
            "use_sternheimer_chi0: frequency grid size " + std::to_string(nfreq)
            + " does not match nfreq " + std::to_string(opts.nfreq));

    const auto &qlist = chi0.active_qpoints();
    std::size_t n_q_filled = 0;
    int min_retained = std::numeric_limits<int>::max();
    int max_retained = 0;
    for (const auto &q : qlist)
    {
        const QpointRow *match = nullptr;
        std::size_t n_matches = 0;
        for (const auto &row : manifest)
        {
            if (same_qpoint_mod_lattice(row.q, q))
            {
                ++n_matches;
                if (match == nullptr)
                    match = &row;
            }
        }
        if (match == nullptr)
        {
            std::ostringstream message;
            message << "use_sternheimer_chi0: no manifest q matches dataset k-point ("
                    << q.x << ", " << q.y << ", " << q.z
                    << "); check that " << kQpointManifest << " covers the active q mesh";
            throw LIBRPA_RUNTIME_ERROR(message.str());
        }
        if (n_matches > 1)
            throw LIBRPA_RUNTIME_ERROR(
                "use_sternheimer_chi0: q-point manifest matches dataset k-point ("
                + std::to_string(q.x) + ", " + std::to_string(q.y) + ", " + std::to_string(q.z)
                + ") more than once modulo reciprocal-lattice integers");

        ComplexMatrix v_inv;
        if (deweight)
        {
            const auto v_q = assemble_coulomb_q_matrix(ds, q, active_basis);
            int retained = 0;
            v_inv = compute_filtered_inverse_hermitian(
                v_q, opts.sternheimer_chi0_deweight_threshold, &retained);
            min_retained = std::min(min_retained, retained);
            max_retained = std::max(max_retained, retained);
        }

        for (int ifreq = 1; ifreq <= nfreq; ++ifreq)
        {
            const auto path = dir + kResponsePattern + "iq_" + std::to_string(match->iq)
                              + "_ifreq_" + std::to_string(ifreq) + "_rank0.dat";
            auto response = read_response_file(path);
            if (response.ifreq != ifreq)
                throw LIBRPA_RUNTIME_ERROR(path + ": header ifreq " +
                                           std::to_string(response.ifreq)
                                           + " does not match the file name");
            const auto &node = freq_nodes[ifreq - 1];
            // Tolerance 1e-6 relative: the in-tree GreenX regeneration of the
            // same minimax grid differs from the producer-side grid by a
            // systematic ~2.6e-8 relative offset on every node, while a wrong
            // band range or node count is off at the percent level.
            if (std::abs(response.omega - node) > 1e-6 * std::max(1.0, std::abs(node)))
            {
                std::ostringstream message;
                message << "use_sternheimer_chi0: imaginary-frequency grid mismatch for iq "
                        << match->iq << " ifreq " << ifreq << ": response file omega "
                        << response.omega << " versus generated grid node " << node
                        << ". The external responses were produced on a different frequency "
                           "grid; regenerate them or adjust the grid parameters.";
                throw LIBRPA_RUNTIME_ERROR(message.str());
            }
            if (deweight)
            {
                if (response.matrix.nr != v_inv.nr || response.matrix.nc != v_inv.nc)
                    throw LIBRPA_RUNTIME_ERROR(
                        path + ": response matrix size " + std::to_string(response.matrix.nr)
                        + "x" + std::to_string(response.matrix.nc)
                        + " does not match Coulomb size " + std::to_string(v_inv.nr)
                        + "x" + std::to_string(v_inv.nc));
                response.matrix = hermitize(v_inv * hermitize(response.matrix) * v_inv);
            }
            chi0.set_chi0_q_from_full_matrix(node, q, ds.atpairs_local, response.atom_naux,
                                             response.matrix, additive);
        }
        ++n_q_filled;
    }
    ds.comm_h.barrier();
    if (ds.comm_h.is_root())
    {
        const std::size_t naux_total = active_basis.nb_total;
        const char *mode_label = additive ? "additive" : "replace";
        if (deweight)
        {
            global::lib_printf(
                "Sternheimer chi0 injection (%s, M -> V^{-1} M V^{-1} deweighted, thr=%.3e, "
                "retained=%d..%d/%zu): filled %zu q points x %d frequencies into %s basis "
                "(naux=%zu) from %s\n",
                mode_label, opts.sternheimer_chi0_deweight_threshold, min_retained, max_retained,
                naux_total, n_q_filled, nfreq,
                use_shrink_abfs ? "compressed (shrink_abfs)" : "full", naux_total, dir.c_str());
        }
        else
        {
            global::lib_printf(
                "Sternheimer chi0 injection (%s): filled %zu q points x %d frequencies into %s basis "
                "(naux=%zu) from %s\n",
                mode_label, n_q_filled, nfreq,
                use_shrink_abfs ? "compressed (shrink_abfs)" : "full", naux_total, dir.c_str());
        }
    }
}

}  // namespace librpa_int

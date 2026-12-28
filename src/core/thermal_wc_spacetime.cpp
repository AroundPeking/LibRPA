#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../utils/dev_options.h"
#include "../utils/constants.h"
#include "epsilon.h"
#include "meanfield.h"

namespace librpa_int
{
namespace
{
using WcFrequency = std::map<double, std::map<Vector3_Order<double>, Matz>>;

bool finite(const cplxdb value)
{
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}

bool finite(const Vector3<double>& value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

void collective_rethrow(const MpiCommHandler& comm, const std::exception_ptr& error)
{
    int failed = error ? 1 : 0;
    comm.allreduce(MPI_IN_PLACE, &failed, 1, MPI_MAX);
    if (failed)
    {
        if (error) std::rethrow_exception(error);
        throw std::runtime_error("thermal Wc spacetime transform failed on another MPI rank");
    }
}

void validate_pbc(const PeriodicBoundaryData& pbc)
{
    const auto& a = pbc.latvec;
    for (double value : {a.e11, a.e12, a.e13, a.e21, a.e22, a.e23, a.e31, a.e32, a.e33})
        if (!std::isfinite(value))
            throw std::invalid_argument("thermal Wc requires a finite lattice");

    std::size_t cells = 1;
    for (int period : {pbc.period.x, pbc.period.y, pbc.period.z})
    {
        if (period <= 0 || cells > std::size_t(std::numeric_limits<int>::max()) / period)
            throw std::invalid_argument("thermal Wc requires a positive representable BvK grid");
        cells *= period;
    }
    if (pbc.Rlist.size() != cells || pbc.klist_full.size() != cells)
        throw std::invalid_argument("thermal Wc requires complete full-q and R grids");

    std::set<Vector3_Order<int>> unique_r;
    for (const auto& r : pbc.Rlist)
    {
        // Use the same canonical BvK cell as construct_R_grid, independent of list order.
        if (r.x < -pbc.period.x / 2 || r.x > (pbc.period.x - 1) / 2 || r.y < -pbc.period.y / 2 ||
            r.y > (pbc.period.y - 1) / 2 || r.z < -pbc.period.z / 2 ||
            r.z > (pbc.period.z - 1) / 2 || !unique_r.insert(r).second)
            throw std::invalid_argument("thermal Wc Rlist must uniquely cover the BvK cell");
    }
    std::set<Vector3_Order<double>> unique_q;
    for (const auto& q : pbc.klist_full)
        if (!finite(q) || !unique_q.insert(q).second)
            throw std::invalid_argument("thermal Wc full-q metadata must be finite and unique");
}

void validate_rlist(const std::vector<Vector3_Order<int>>& rlist)
{
    if (rlist.empty())
        throw std::invalid_argument("thermal Wc requires a nonempty real-space image list");
    std::set<Vector3_Order<int>> unique;
    for (const auto& r : rlist)
        if (!unique.insert(r).second)
            throw std::invalid_argument("thermal Wc real-space image list contains duplicates");
}

void validate_matrix(const Matz& matrix)
{
    const int rows = matrix.nr(), cols = matrix.nc();
    if (rows < 0 || cols < 0 || (matrix.major() != ROW && matrix.major() != COL) ||
        (cols != 0 && std::size_t(rows) > std::size_t(std::numeric_limits<int>::max()) / cols))
        throw std::invalid_argument("thermal Wc local matrix has invalid dimensions or major");
    const auto size = std::size_t(rows) * cols;
    const auto storage = matrix.sptr();
    if (matrix.size() != size || matrix.ld() != (matrix.major() == ROW ? cols : rows) ||
        (size != 0 && (!storage || storage->size() != size)) ||
        (size == 0 && storage && storage->size() > 1))
        throw std::invalid_argument("thermal Wc local matrix has inconsistent storage");
    // Empty matrix_m objects may have null storage or a dummy entry, neither is a sample.
    for (std::size_t k = 0; k < size; ++k)
        if (!finite(matrix.ptr()[k]))
            throw std::invalid_argument("thermal Wc local matrix contains a nonfinite value");
}

void validate_samples(const WcFrequency& wc, const PeriodicBoundaryData& pbc,
                      const std::vector<double>& frequencies)
{
    if (frequencies.empty() || wc.size() != frequencies.size())
        throw std::invalid_argument("thermal Wc requires the exact signed physical frequency set");
    for (const auto& [frequency, qmap] : wc)
        if (!std::isfinite(frequency))
            throw std::invalid_argument("thermal Wc frequency keys must be finite");
    const Matz* layout = nullptr;
    for (double frequency : frequencies)
    {
        const auto it = wc.find(frequency);
        if (it == wc.end())
            throw std::invalid_argument("thermal Wc is missing an exact signed physical frequency");
        const auto& qmap = it->second;
        if (qmap.size() != pbc.klist_full.size())
            throw std::invalid_argument(
                "thermal Wc requires every full-q matrix at every frequency");
        for (const auto& [q, matrix] : qmap)
            if (!finite(q)) throw std::invalid_argument("thermal Wc q keys must be finite");
        for (const auto& q : pbc.klist_full)
        {
            const auto iq = qmap.find(q);
            if (iq == qmap.end())
                throw std::invalid_argument("thermal Wc is missing an explicit full-q matrix");
            const auto& matrix = iq->second;
            validate_matrix(matrix);
            if (layout && (matrix.nr() != layout->nr() || matrix.nc() != layout->nc() ||
                           matrix.major() != layout->major()))
                throw std::invalid_argument("thermal Wc local shapes and majors must agree");
            layout = &matrix;
        }
    }
}

constexpr std::size_t MAX_DENSE_ENTRIES =
    std::min(std::size_t(std::numeric_limits<int>::max()),
             std::numeric_limits<std::size_t>::max() / sizeof(cplxdb));

void validate_dense_dimensions(std::size_t rows, std::size_t cols)
{
    // ComplexMatrix forms its storage size and all element indices in int arithmetic.
    if (rows == 0 || cols == 0 || rows > MAX_DENSE_ENTRIES || cols > MAX_DENSE_ENTRIES ||
        rows > MAX_DENSE_ENTRIES / cols)
        throw std::overflow_error("thermal Wc dense dimensions must fit positive int storage");
}

struct SpatialBatch
{
    std::size_t r_count;
    std::size_t elements;
};

SpatialBatch choose_spatial_batch(std::size_t nq, std::size_t nr, std::size_t nb, std::size_t nt,
                                  std::size_t elements)
{
    validate_dense_dimensions(nq, 1);
    validate_dense_dimensions(nr, 1);
    validate_dense_dimensions(nb, 1);
    validate_dense_dimensions(nt, 1);
    constexpr std::size_t MAX_R_COUNT = 64;
    constexpr std::size_t TARGET_ENTRIES = 8 * 1024 * 1024 / sizeof(cplxdb);
    const auto max_grid = std::max(nb, nt);
    auto r_count =
        std::min({MAX_R_COUNT, nr, MAX_DENSE_ENTRIES / nq, MAX_DENSE_ENTRIES / max_grid});
    for (;; --r_count)
    {
        const auto phase_entries = r_count * nq;
        // Count phase + qpack + spatial result + B input + B output together.
        // Each product fits int; their sum uses wider arithmetic for large grids.
        const std::uint64_t entries_per_element =
            std::uint64_t(nq) + r_count + r_count * nb + r_count * nt;
        const auto budget_elements =
            phase_entries < TARGET_ENTRIES
                ? std::size_t((TARGET_ENTRIES - phase_entries) / entries_per_element)
                : 0;
        if (budget_elements != 0 || r_count == 1)
        {
            // If a single R/element exceeds 8 MiB, use that unavoidable minimum.
            // The int-storage limits remain mandatory even in this fallback.
            return {r_count, std::min({std::max<std::size_t>(1, elements), MAX_DENSE_ENTRIES / nq,
                                       MAX_DENSE_ENTRIES / (r_count * max_grid),
                                       std::max<std::size_t>(1, budget_elements)})};
        }
    }
}

bool collective_wc_option_flag(const MpiCommHandler& comm, bool (*query)(), const char* name)
{
    int val = 0;
    int err = 0;
    std::string msg;
    try
    {
        val = query() ? 1 : 0;
    }
    catch (const std::exception& caught)
    {
        err = 1;
        msg = caught.what();
    }
    int state[3]{err, val, -val};
    comm.allreduce(MPI_IN_PLACE, state, 3, MPI_MAX);
    if (state[0] != 0)
        throw std::invalid_argument(msg.empty()
                                        ? (std::string(name) + " failed on another MPI rank")
                                        : msg);
    if (-state[2] != state[1])
        throw std::invalid_argument(std::string(name) + " setting differs between MPI ranks");
    return state[1] != 0;
}

bool tetra_q2r_requested()
{
    return global::dev_opts.tetra_q2r_diag || global::dev_opts.tetra_full_gw;
}

bool tetra_gamma_cell_average_requested()
{
    return global::dev_opts.tetra_gamma_cell_average;
}

std::size_t find_gamma_q_index(const PeriodicBoundaryData& pbc)
{
    if (pbc.kfrac_list_full.size() != pbc.klist_full.size())
        throw std::invalid_argument("tetra Gamma-cell treatment requires fractional q metadata");

    constexpr double tolerance = 1.0e-10;
    std::size_t gamma_index = pbc.kfrac_list_full.size();
    for (std::size_t iq = 0; iq < pbc.kfrac_list_full.size(); ++iq)
    {
        const auto& q = pbc.kfrac_list_full[iq];
        const bool is_gamma = std::abs(q.x - std::round(q.x)) <= tolerance &&
                              std::abs(q.y - std::round(q.y)) <= tolerance &&
                              std::abs(q.z - std::round(q.z)) <= tolerance;
        if (is_gamma)
        {
            if (gamma_index != pbc.kfrac_list_full.size())
                throw std::invalid_argument("tetra Gamma-cell treatment found duplicate Gamma q");
            gamma_index = iq;
        }
    }
    if (gamma_index == pbc.kfrac_list_full.size())
        throw std::invalid_argument("tetra Gamma-cell treatment requires Gamma on the q grid");
    return gamma_index;
}

double sinc(const double value)
{
    return std::abs(value) < 1.0e-14 ? 1.0 : std::sin(value) / value;
}

cplxdb gamma_cell_fourier_moment(const PeriodicBoundaryData& pbc,
                                  const Vector3_Order<int>& r)
{
    if (pbc.period.x <= 0 || pbc.period.y <= 0 || pbc.period.z <= 0)
        throw std::invalid_argument("tetra Gamma-cell treatment requires positive q-grid periods");
    // The Gamma control volume is the centered rectangular cell of the
    // uniform fractional q mesh. Its normalized Fourier average is a product
    // of one-dimensional sinc factors.
    const double phase = sinc(PI * r.x / pbc.period.x) *
                         sinc(PI * r.y / pbc.period.y) *
                         sinc(PI * r.z / pbc.period.z);
    return {phase, 0.0};
}

void isolate_static_gamma_cell_average(const ComplexMatrix& phases, const ComplexMatrix& qpack,
                                       ComplexMatrix& spatial, const PeriodicBoundaryData& pbc,
                                       const std::vector<Vector3_Order<int>>& rlist,
                                       const std::size_t r_offset,
                                       const std::size_t gamma_index, const double frequency)
{
    if (std::abs(frequency) > 1.0e-14) return;
    const auto n_q = static_cast<std::size_t>(qpack.nr);
    if (n_q == 0 || gamma_index >= n_q || qpack.nc != spatial.nc || phases.nr != spatial.nr ||
        phases.nc != qpack.nr)
        throw std::invalid_argument("invalid dimensions in tetra Gamma-cell treatment");

    // The metallic static Gamma sample is already the average over the Gamma
    // control volume. Remove its ordinary tetrahedral nodal shape function and
    // add the control-volume Fourier average of the centered uniform q cell.
    const cplxdb gamma_weight = 1.0 / static_cast<double>(n_q);
    for (int ir = 0; ir < spatial.nr; ++ir)
        for (int column = 0; column < spatial.nc; ++column)
            spatial(ir, column) +=
                (gamma_weight * gamma_cell_fourier_moment(pbc, rlist[r_offset + ir]) -
                 phases(ir, static_cast<int>(gamma_index))) *
                qpack(static_cast<int>(gamma_index), column);
}

ComplexMatrix build_tetra_q2r_phases(const PeriodicBoundaryData& pbc,
                                     const std::vector<Vector3_Order<int>>& rlist,
                                     const std::size_t r_offset, const std::size_t r_count)
{
    const auto& qfrac = pbc.kfrac_list_full;
    const auto n_q = pbc.klist_full.size();
    if (qfrac.size() != n_q || n_q != static_cast<std::size_t>(pbc.get_n_cells_bvk()))
        throw std::invalid_argument("tetra q->R requires a complete uniform full-q grid");

    ComplexMatrix phases(static_cast<int>(r_count), static_cast<int>(n_q));
    for (std::size_t ir = 0; ir < r_count; ++ir)
    {
        const auto weights = build_tetrahedron_fourier_weights(qfrac, rlist[r_offset + ir]);
        for (std::size_t iq = 0; iq < n_q; ++iq)
            phases(static_cast<int>(ir), static_cast<int>(iq)) = weights[iq];
    }
    return phases;
}

ComplexMatrix build_spatial_phases(const PeriodicBoundaryData& pbc,
                                   const std::vector<Vector3_Order<int>>& rlist,
                                   const std::size_t r_offset, const std::size_t r_count,
                                   const bool use_tetra)
{
    const auto& qlist = pbc.klist_full;
    if (use_tetra) return build_tetra_q2r_phases(pbc, rlist, r_offset, r_count);

    ComplexMatrix phases(static_cast<int>(r_count), static_cast<int>(qlist.size()));
    for (std::size_t ir = 0; ir < r_count; ++ir)
    {
        const auto cartesian_r = rlist[r_offset + ir] * pbc.latvec;
        if (!finite(cartesian_r))
            throw std::overflow_error("thermal Wc lattice translation is nonfinite");
        for (std::size_t q = 0; q < qlist.size(); ++q)
        {
            const double angle = -TWO_PI * (qlist[q] * cartesian_r);
            if (!std::isfinite(angle))
                throw std::overflow_error("thermal Wc spatial phase is nonfinite");
            phases(static_cast<int>(ir), static_cast<int>(q)) =
                cplxdb(std::cos(angle), std::sin(angle)) / double(qlist.size());
        }
    }
    return phases;
}
}  // namespace

std::map<double, std::map<Vector3_Order<int>, Matz>> thermal_Wc_freq_q_to_tau_R(
    const MpiCommHandler& comm_h,
    const std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform)
{
    return thermal_Wc_freq_q_to_tau_R(comm_h, Wc_freq_q, pbc, transform, pbc.Rlist);
}

std::map<double, std::map<Vector3_Order<int>, Matz>> thermal_Wc_freq_q_to_tau_R(
    const MpiCommHandler& comm_h,
    const std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const std::vector<Vector3_Order<int>>& rlist)
{
    std::exception_ptr error;
    std::vector<double> frequencies;
    try
    {
        validate_pbc(pbc);
        validate_rlist(rlist);
        frequencies = transform.get_bosonic_frequencies_ha();
        if (transform.get_times().empty())
            throw std::invalid_argument("thermal Wc requires a nonempty time grid");
        validate_samples(Wc_freq_q, pbc, frequencies);
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_rethrow(comm_h, error);

    const auto& layout = Wc_freq_q.begin()->second.begin()->second;
    int major_mask = 1 << layout.major();
    comm_h.allreduce(MPI_IN_PLACE, &major_mask, 1, MPI_BOR);
    if (major_mask != (1 << ROW) && major_mask != (1 << COL))
        throw std::invalid_argument("thermal Wc storage major must agree on every MPI rank");

    const bool use_tetra =
        collective_wc_option_flag(comm_h, &tetra_q2r_requested, "tetra_q2r_diag");
    const bool isolate_gamma =
        use_tetra && collective_wc_option_flag(comm_h, &tetra_gamma_cell_average_requested,
                                            "tetra_gamma_cell_average");
    std::map<double, std::map<Vector3_Order<int>, Matz>> result;
    try
    {
        const auto& times = transform.get_times();
        const auto& qlist = pbc.klist_full;
        const auto gamma_index = isolate_gamma ? find_gamma_q_index(pbc) : qlist.size();
        if (comm_h.is_root())
            global::lib_printf_root("Thermal Wc q->R integration: %s\n",
                                    use_tetra ? "periodic tetrahedron interpolation" : "uniform grid");
        if (comm_h.is_root() && isolate_gamma)
            global::lib_printf_root(
                "Thermal Wc q->R Gamma treatment: isolated static Gamma-cell average\n");
        const auto size = layout.size();
        for (double time : times)
            for (const auto& r : rlist)
                result[time].emplace(r, Matz(layout.nr(), layout.nc(), layout.major()));

        // Full Wc input/output stays resident. The O(NB*Nq) pointer index is separate
        // metadata, not part of the 8 MiB numerical work-buffer target below.
        std::vector<const Matz*> indexed_samples;
        if (frequencies.size() > std::numeric_limits<std::size_t>::max() / qlist.size() ||
            frequencies.size() * qlist.size() > indexed_samples.max_size())
            throw std::overflow_error("thermal Wc frequency/q pointer index is too large");
        indexed_samples.reserve(frequencies.size() * qlist.size());
        for (double frequency : frequencies)
        {
            const auto& qmap = Wc_freq_q.at(frequency);
            for (const auto& q : qlist) indexed_samples.push_back(&qmap.at(q));
        }

        const auto batch = choose_spatial_batch(qlist.size(), rlist.size(), frequencies.size(),
                                                times.size(), size);
        for (std::size_t r_offset = 0; r_offset < rlist.size(); r_offset += batch.r_count)
        {
            const auto r_count = std::min(batch.r_count, rlist.size() - r_offset);
            validate_dense_dimensions(r_count, qlist.size());
            const auto phases =
                build_spatial_phases(pbc, rlist, r_offset, r_count, use_tetra);
            // Empty owners still validate every R/phase and join the final collective,
            // but never call either spatial GEMM or the B helper with empty storage.
            for (std::size_t offset = 0; offset < size; offset += batch.elements)
            {
                const auto count = std::min(batch.elements, size - offset);
                validate_dense_dimensions(qlist.size(), count);
                validate_dense_dimensions(r_count, count);
                const auto columns = r_count * count;
                validate_dense_dimensions(frequencies.size(), columns);
                validate_dense_dimensions(times.size(), columns);
                ComplexMatrix qpack(static_cast<int>(qlist.size()), static_cast<int>(count));
                ComplexMatrix samples(static_cast<int>(frequencies.size()),
                                      static_cast<int>(columns));
                for (std::size_t m = 0; m < frequencies.size(); ++m)
                {
                    for (std::size_t q = 0; q < qlist.size(); ++q)
                        std::copy_n(indexed_samples[m * qlist.size() + q]->ptr() + offset, count,
                                    qpack.c + q * count);
                    auto spatial = phases * qpack;
                    if (isolate_gamma)
                        isolate_static_gamma_cell_average(phases, qpack, spatial, pbc, rlist,
                                                          r_offset, gamma_index, frequencies[m]);
                    // B columns enumerate (R, flat local entry), without changing ROW/COL
                    // semantics or completing any complex entries by conjugation.
                    std::copy_n(spatial.c, columns, samples.c + m * columns);
                }
                const auto transformed = transform.apply_bosonic_frequency_to_time(samples);
                for (std::size_t j = 0; j < times.size(); ++j)
                    for (std::size_t ir = 0; ir < r_count; ++ir)
                        std::copy_n(
                            transformed.c + j * columns + ir * count, count,
                            result.at(times[j]).at(rlist[r_offset + ir]).ptr() + offset);
            }
        }
    }
    catch (...)
    {
        error = std::current_exception();
    }
    // No collectives inside the local batch loops: ranks can have different local sizes,
    // including zero, and any rank-local allocation/arithmetic failure reaches this point.
    collective_rethrow(comm_h, error);
    return result;
}

void thermal_Wc_freq_q_to_tau_R_stream_impl(
    const MpiCommHandler& comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const std::vector<Vector3_Order<int>>& rlist, const ThermalWcGroupedTimeConsumer& consume,
    const bool positive_even_only, const bool group_identical_times,
    const ArrayDesc* ad_Wc)
{
    std::exception_ptr error;
    std::vector<double> frequencies;
    std::vector<double> required_freqs;
    try
    {
        validate_pbc(pbc);
        validate_rlist(rlist);
        frequencies = transform.get_bosonic_frequencies_ha();
        if (transform.get_times().empty())
            throw std::invalid_argument("thermal Wc requires a nonempty time grid");
        if (!consume) throw std::invalid_argument("thermal Wc requires a time-slice consumer");
        if (positive_even_only)
        {
            std::set<double> nonneg;
            for (double f : frequencies) nonneg.insert(std::abs(f));
            required_freqs.assign(nonneg.begin(), nonneg.end());
            validate_samples(Wc_freq_q, pbc, required_freqs);
        }
        else
        {
            required_freqs = frequencies;
            validate_samples(Wc_freq_q, pbc, frequencies);
        }
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_rethrow(comm_h, error);

    const auto& input_layout = Wc_freq_q.begin()->second.begin()->second;
    const int rows = input_layout.nr();
    const int columns = input_layout.nc();
    const auto major = input_layout.major();
    const auto matrix_size = input_layout.size();
    int major_mask = 1 << major;
    comm_h.allreduce(MPI_IN_PLACE, &major_mask, 1, MPI_BOR);
    if (major_mask != (1 << ROW) && major_mask != (1 << COL))
        throw std::invalid_argument("thermal Wc storage major must agree on every MPI rank");

    // Detect even frequency symmetry Wc(q, -iw) == Wc(q, +iw) elementwise using exact integer
    // Matsubara indices (avoiding both intra-block masking and float frequency aliasing at huge beta).
    const auto& bosonic_indices = transform.get_bosonic_indices();
    std::map<long long, std::size_t> signed_idx_to_pos;
    for (std::size_t m = 0; m < bosonic_indices.size(); ++m)
        signed_idx_to_pos[static_cast<long long>(bosonic_indices[m])] = m;
    bool use_even_folding = positive_even_only;
    if (!use_even_folding)
    {
        int all_even_local = 1;
        const std::size_t n_q = pbc.klist_full.size();
        for (std::size_t m = 0; m < bosonic_indices.size() && all_even_local; ++m)
        {
            const long long b_idx = static_cast<long long>(bosonic_indices[m]);
            if (b_idx >= 0) continue;
            const auto pos_it = signed_idx_to_pos.find(-b_idx);
            if (pos_it == signed_idx_to_pos.end())
            {
                all_even_local = 0;
                break;
            }
            const auto it_neg = Wc_freq_q.find(frequencies[m]);
            const auto it_pos = Wc_freq_q.find(frequencies[pos_it->second]);
            if (it_neg == Wc_freq_q.end() || it_pos == Wc_freq_q.end())
            {
                all_even_local = 0;
                break;
            }
            if (matrix_size == 0) continue;
            std::vector<double> r_max(static_cast<std::size_t>(std::max(0, rows)), 0.0);
            std::vector<double> c_max(static_cast<std::size_t>(std::max(0, columns)), 0.0);
            for (std::size_t iq = 0; iq < n_q && all_even_local; ++iq)
            {
                const auto& q = pbc.klist_full[iq];
                const auto& m_neg = it_neg->second.at(q);
                const auto& m_pos = it_pos->second.at(q);
                std::fill(r_max.begin(), r_max.end(), 0.0);
                std::fill(c_max.begin(), c_max.end(), 0.0);
                for (int r = 0; r < rows; ++r)
                {
                    for (int c = 0; c < columns; ++c)
                    {
                        const double s = std::max(std::abs(m_pos(r, c)), std::abs(m_neg(r, c)));
                        if (s > r_max[static_cast<std::size_t>(r)])
                            r_max[static_cast<std::size_t>(r)] = s;
                        if (s > c_max[static_cast<std::size_t>(c)])
                            c_max[static_cast<std::size_t>(c)] = s;
                    }
                }
                for (int r = 0; r < rows && all_even_local; ++r)
                {
                    const double rm = r_max[static_cast<std::size_t>(r)];
                    for (int c = 0; c < columns; ++c)
                    {
                        const cplxdb vp = m_pos(r, c);
                        const cplxdb vn = m_neg(r, c);
                        const double d = std::abs(vn - vp);
                        const double rc_scale =
                            std::sqrt(rm * c_max[static_cast<std::size_t>(c)]);
                        const double scale =
                            std::max(1.0, std::max(std::max(std::abs(vp), std::abs(vn)), rc_scale));
                        if (d > 1.0e-12 * scale)
                        {
                            all_even_local = 0;
                            break;
                        }
                    }
                }
            }
        }
        comm_h.allreduce(MPI_IN_PLACE, &all_even_local, 1, MPI_MIN);
        if (all_even_local != 0)
        {
            use_even_folding = true;
            for (auto it = Wc_freq_q.begin(); it != Wc_freq_q.end();)
            {
                if (it->first < 0.0)
                    it = Wc_freq_q.erase(it);
                else
                    ++it;
            }
        }
    }

    // Build folded bosonic transform coefficients indexed strictly by exact integer |m|
    // so arbitrarily large beta (small 2*pi/beta) can never alias distinct Matsubara modes.
    std::vector<double> unique_freqs;
    std::vector<std::size_t> freq_to_unique(frequencies.size(), 0);
    if (use_even_folding)
    {
        std::map<long long, double> abs_idx_to_freq;
        for (std::size_t m = 0; m < bosonic_indices.size(); ++m)
        {
            const long long b_idx = static_cast<long long>(bosonic_indices[m]);
            const long long abs_idx = std::llabs(b_idx);
            if (b_idx >= 0)
                abs_idx_to_freq[abs_idx] = frequencies[m];
            else
                abs_idx_to_freq.emplace(abs_idx, std::abs(frequencies[m]));
        }
        std::map<long long, std::size_t> abs_idx_to_slot;
        unique_freqs.reserve(abs_idx_to_freq.size());
        for (const auto& [abs_idx, freq_val] : abs_idx_to_freq)
        {
            abs_idx_to_slot[abs_idx] = unique_freqs.size();
            unique_freqs.push_back(freq_val);
        }
        for (std::size_t m = 0; m < bosonic_indices.size(); ++m)
        {
            const long long abs_idx = std::llabs(static_cast<long long>(bosonic_indices[m]));
            freq_to_unique[m] = abs_idx_to_slot.at(abs_idx);
        }
    }
    else
    {
        unique_freqs = frequencies;
    }
    const auto bosonic = transform.copy_bosonic_frequency_to_time();
    const std::size_t n_times = transform.get_times().size();
    const std::size_t n_unique = unique_freqs.size();
    std::vector<cplxdb> bosonic_folded(n_times * n_unique, cplxdb{0.0, 0.0});
    if (use_even_folding)
    {
        for (std::size_t it = 0; it < n_times; ++it)
            for (std::size_t m = 0; m < frequencies.size(); ++m)
                bosonic_folded[it * n_unique + freq_to_unique[m]] += bosonic(it, m);
    }
    else
    {
        for (std::size_t it = 0; it < n_times; ++it)
            for (std::size_t m = 0; m < n_unique; ++m)
                bosonic_folded[it * n_unique + m] = bosonic(it, m);
    }

    // An even-folded bosonic transform B(tau, +iw_m) + B(tau, -iw_m) is analytically real for
    // cosine/IR kernels, whereas complex SVD pseudoinverses (e.g. sparse-ir) leave ~1e-14 *
    // ||B_row||_inf imaginary rounding noise across the row, including on low-frequency columns
    // where |Re B| ~ 1/beta << ||B_row||_inf. Certify whether every row of bosonic_folded is real
    // relative to its own real amplitude, and strip SVD rounding noise when even-folded.
    bool b_all_real = (n_unique > 0);
    for (std::size_t it = 0; it < n_times && b_all_real; ++it)
    {
        double row_max_re = 0.0;
        double row_max_im = 0.0;
        for (std::size_t u = 0; u < n_unique; ++u)
        {
            const cplxdb c = bosonic_folded[it * n_unique + u];
            row_max_re = std::max(row_max_re, std::abs(c.real()));
            row_max_im = std::max(row_max_im, std::abs(c.imag()));
        }
        if (row_max_im > 1.0e-12 * row_max_re) b_all_real = false;
    }
    if (use_even_folding && b_all_real)
    {
        for (cplxdb& c : bosonic_folded) c = cplxdb{c.real(), 0.0};
    }

    const bool use_tetra =
        collective_wc_option_flag(comm_h, &tetra_q2r_requested, "tetra_q2r_diag");
    const bool isolate_gamma =
        use_tetra && collective_wc_option_flag(comm_h, &tetra_gamma_cell_average_requested,
                                            "tetra_gamma_cell_average");
    using SpatialMap = std::map<Vector3_Order<int>, Matz>;
    std::map<double, SpatialMap> frequency_r;
    try
    {
        const auto& qlist = pbc.klist_full;
        const auto gamma_index = isolate_gamma ? find_gamma_q_index(pbc) : qlist.size();
        if (comm_h.is_root())
            global::lib_printf_root("Thermal Wc q->R integration: %s (freqs=%zu%s)\n",
                                    use_tetra ? "periodic tetrahedron diagnostic" : "uniform grid",
                                    n_unique, use_even_folding ? ", even-folded" : "");
        if (comm_h.is_root() && isolate_gamma)
            global::lib_printf_root(
                "Thermal Wc q->R Gamma treatment: isolated static Gamma-cell average\n");
        const auto spatial_batch =
            choose_spatial_batch(qlist.size(), rlist.size(), 1, 1, matrix_size);
        // Keep per-thread work tiles compact (~1 MiB) for OpenMP q->R parallelization,
        // and stream spatial phase slabs if total phase storage would exceed 64 MiB/rank.
        const std::size_t tile_elements = std::max<std::size_t>(
            1, std::min<std::size_t>(
                   spatial_batch.elements,
                   (1024ULL * 1024ULL / sizeof(cplxdb)) /
                       std::max<std::size_t>(1, qlist.size() + spatial_batch.r_count)));
        const bool cache_all_phases =
            (rlist.size() <= (64ULL << 20) / std::max<std::size_t>(1, qlist.size() * sizeof(cplxdb)));
        struct RSlab
        {
            std::size_t r_offset;
            std::size_t r_count;
        };
        std::vector<RSlab> r_slabs;
        std::vector<ComplexMatrix> phase_batches;
        struct Q2RTile
        {
            std::size_t slab_idx;
            std::size_t r_offset;
            std::size_t r_count;
            std::size_t offset;
            std::size_t count;
        };
        std::vector<Q2RTile> q2r_tiles;
        for (std::size_t r_offset = 0; r_offset < rlist.size();
             r_offset += spatial_batch.r_count)
        {
            const auto r_count = std::min(spatial_batch.r_count, rlist.size() - r_offset);
            validate_dense_dimensions(r_count, qlist.size());
            const std::size_t sidx = r_slabs.size();
            r_slabs.push_back({r_offset, r_count});
            if (cache_all_phases && matrix_size > 0)
                phase_batches.emplace_back(
                    build_spatial_phases(pbc, rlist, r_offset, r_count, use_tetra));
            for (std::size_t offset = 0; offset < matrix_size; offset += tile_elements)
            {
                const auto count = std::min(tile_elements, matrix_size - offset);
                validate_dense_dimensions(qlist.size(), count);
                validate_dense_dimensions(r_count, count);
                q2r_tiles.push_back({sidx, r_offset, r_count, offset, count});
            }
        }
        std::vector<const cplxdb*> q_ptrs(qlist.size(), nullptr);
        std::vector<cplxdb*> r_ptrs(rlist.size(), nullptr);
        while (!Wc_freq_q.empty())
        {
            auto frequency_node = Wc_freq_q.begin();
            const double frequency = frequency_node->first;
            const auto& qmap = frequency_node->second;
            auto& rmap = frequency_r[frequency];
            for (std::size_t ir = 0; ir < rlist.size(); ++ir)
            {
                auto inserted = rmap.emplace(rlist[ir], Matz(rows, columns, major)).first;
                r_ptrs[ir] = matrix_size > 0 ? inserted->second.ptr() : nullptr;
            }
            if (matrix_size > 0)
            {
                for (std::size_t q = 0; q < qlist.size(); ++q)
                    q_ptrs[q] = qmap.at(qlist[q]).ptr();

                if (cache_all_phases)
                {
                    const std::size_t n_tiles = q2r_tiles.size();
#pragma omp parallel for schedule(dynamic)
                    for (std::size_t itile = 0; itile < n_tiles; ++itile)
                    {
                        const auto& tile = q2r_tiles[itile];
                        const auto& phases = phase_batches[tile.slab_idx];
                        ComplexMatrix qpack(static_cast<int>(qlist.size()),
                                            static_cast<int>(tile.count));
                        for (std::size_t q = 0; q < qlist.size(); ++q)
                            std::copy_n(q_ptrs[q] + tile.offset, tile.count,
                                        qpack.c + q * tile.count);
                        auto spatial = phases * qpack;
                        if (isolate_gamma)
                            isolate_static_gamma_cell_average(phases, qpack, spatial, pbc, rlist,
                                                              tile.r_offset, gamma_index,
                                                              frequency);
                        for (std::size_t ir = 0; ir < tile.r_count; ++ir)
                            std::copy_n(spatial.c + ir * tile.count, tile.count,
                                        r_ptrs[tile.r_offset + ir] + tile.offset);
                    }
                }
                else
                {
                    for (std::size_t sidx = 0; sidx < r_slabs.size(); ++sidx)
                    {
                        const auto& slab = r_slabs[sidx];
                        const auto phases = build_spatial_phases(pbc, rlist, slab.r_offset,
                                                                 slab.r_count, use_tetra);
                        const std::size_t n_elem_tiles =
                            (matrix_size + tile_elements - 1) / tile_elements;
#pragma omp parallel for schedule(dynamic)
                        for (std::size_t et = 0; et < n_elem_tiles; ++et)
                        {
                            const std::size_t offset = et * tile_elements;
                            const std::size_t count = std::min(tile_elements, matrix_size - offset);
                            ComplexMatrix qpack(static_cast<int>(qlist.size()),
                                                static_cast<int>(count));
                            for (std::size_t q = 0; q < qlist.size(); ++q)
                                std::copy_n(q_ptrs[q] + offset, count, qpack.c + q * count);
                            auto spatial = phases * qpack;
                            if (isolate_gamma)
                                isolate_static_gamma_cell_average(phases, qpack, spatial, pbc,
                                                                  rlist, slab.r_offset,
                                                                  gamma_index, frequency);
                            for (std::size_t ir = 0; ir < slab.r_count; ++ir)
                                std::copy_n(spatial.c + ir * count, count,
                                            r_ptrs[slab.r_offset + ir] + offset);
                        }
                    }
                }
            }
            Wc_freq_q.erase(frequency_node);
        }
    }
    catch (...)
    {
        error = std::current_exception();
    }
    collective_rethrow(comm_h, error);

    // Pre-index flat source pointers once before the time loop (zero std::map lookups per tau)
    // and collect per-frequency global max |Re|, |Im|, |abs| to certify realness and time-row
    // equivalence directly on the transformed output amplitude.
    const std::size_t n_r = rlist.size();
    std::vector<cplxdb*> freq_ptrs(n_unique * n_r, nullptr);
    for (std::size_t u = 0; u < n_unique; ++u)
    {
        auto it_f = frequency_r.find(unique_freqs[u]);
        if (it_f == frequency_r.end())
            throw std::logic_error("thermal Wc missing resident R-space frequency");
        auto& rmap = it_f->second;
        if (matrix_size > 0)
        {
            for (std::size_t ir = 0; ir < n_r; ++ir)
                freq_ptrs[u * n_r + ir] = rmap.at(rlist[ir]).ptr();
        }
    }

    // Per-frequency stats layout: [3*u + 0] = max|Re|, [3*u + 1] = max|Im|, [3*u + 2] = max|abs|.
    constexpr std::size_t kIntMax = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const bool stats_fit_int = (n_unique <= kIntMax / 3);
    const std::size_t rows_sz = static_cast<std::size_t>(std::max(0, rows));
    const std::size_t cols_sz = static_cast<std::size_t>(std::max(0, columns));

    // When a 2D BLACS descriptor is supplied, off-diagonal process-grid ranks own zero global
    // diagonal blocks; reduce global row/column maxima collectively across comm_h so Cauchy-Schwarz
    // scaling is identical to single-rank execution while staying safe on zero-local-size ranks.
    int desc_vote_min = -1;
    int desc_vote_max = -1;
    int desc_m_max = 0;
    int desc_n_max = 0;
    int local_m = 0;
    int local_n = 0;
    if (ad_Wc != nullptr)
    {
        if (ad_Wc->initialized())
        {
            bool indices_valid = ad_Wc->m() > 0 && ad_Wc->n() > 0 && ad_Wc->m_loc() == rows &&
                                 ad_Wc->n_loc() == columns;
            for (int i = 0; i < rows && indices_valid; ++i)
            {
                const int gr = ad_Wc->indx_l2g_r(i);
                if (gr < 0 || gr >= ad_Wc->m()) indices_valid = false;
            }
            for (int j = 0; j < columns && indices_valid; ++j)
            {
                const int gc = ad_Wc->indx_l2g_c(j);
                if (gc < 0 || gc >= ad_Wc->n()) indices_valid = false;
            }
            if (indices_valid)
            {
                desc_vote_min = 1;
                desc_vote_max = 1;
                local_m = ad_Wc->m();
                local_n = ad_Wc->n();
                desc_m_max = local_m;
                desc_n_max = local_n;
            }
        }
        else if (rows == 0 && columns == 0)
        {
            desc_vote_min = 0;
            desc_vote_max = 0;
        }
    }
    comm_h.allreduce(MPI_IN_PLACE, &desc_vote_min, 1, MPI_MIN);
    comm_h.allreduce(MPI_IN_PLACE, &desc_vote_max, 1, MPI_MAX);
    comm_h.allreduce(MPI_IN_PLACE, &desc_m_max, 1, MPI_MAX);
    comm_h.allreduce(MPI_IN_PLACE, &desc_n_max, 1, MPI_MAX);
    int dim_match =
        ((local_m == 0 || local_m == desc_m_max) && (local_n == 0 || local_n == desc_n_max)) ? 1
                                                                                              : 0;
    comm_h.allreduce(MPI_IN_PLACE, &dim_match, 1, MPI_MIN);
    const bool has_global_desc =
        (desc_vote_min >= 0 && desc_vote_max == 1 && dim_match == 1 && desc_m_max > 0 &&
         desc_n_max > 0);

    const std::size_t glob_rows_sz =
        has_global_desc ? static_cast<std::size_t>(desc_m_max) : rows_sz;
    const std::size_t glob_cols_sz =
        has_global_desc ? static_cast<std::size_t>(desc_n_max) : cols_sz;
    std::vector<std::size_t> row_g(rows_sz);
    std::vector<std::size_t> col_g(cols_sz);
    for (std::size_t r = 0; r < rows_sz; ++r)
        row_g[r] = has_global_desc
                       ? static_cast<std::size_t>(ad_Wc->indx_l2g_r(static_cast<int>(r)))
                       : r;
    for (std::size_t c = 0; c < cols_sz; ++c)
        col_g[c] = has_global_desc
                       ? static_cast<std::size_t>(ad_Wc->indx_l2g_c(static_cast<int>(c)))
                       : c;

    const std::size_t nu_denom = std::max<std::size_t>(1, n_unique);
    const bool rc_stats_fit_int =
        stats_fit_int && glob_rows_sz <= kIntMax / nu_denom && glob_cols_sz <= kIntMax / nu_denom;
    std::vector<double> freq_stats(stats_fit_int ? 3 * n_unique : 0, 0.0);
    std::vector<double> freq_row_max(rc_stats_fit_int ? n_unique * glob_rows_sz : 0, 0.0);
    std::vector<double> freq_col_max(rc_stats_fit_int ? n_unique * glob_cols_sz : 0, 0.0);
    std::vector<double> peak_row_max_re(rc_stats_fit_int ? glob_rows_sz : 0, 0.0);
    std::vector<double> peak_col_max_re(rc_stats_fit_int ? glob_cols_sz : 0, 0.0);
    if (stats_fit_int && matrix_size > 0)
    {
        for (std::size_t u = 0; u < n_unique; ++u)
        {
            double max_re = 0.0;
            double max_im = 0.0;
            double max_ab = 0.0;
            double* u_rmax = rc_stats_fit_int ? (freq_row_max.data() + u * glob_rows_sz) : nullptr;
            double* u_cmax = rc_stats_fit_int ? (freq_col_max.data() + u * glob_cols_sz) : nullptr;
#pragma omp parallel
            {
                std::vector<double> thr_rmax(rc_stats_fit_int ? rows_sz : 0, 0.0);
                std::vector<double> thr_cmax(rc_stats_fit_int ? cols_sz : 0, 0.0);
                std::vector<double> thr_rmax_re(rc_stats_fit_int ? rows_sz : 0, 0.0);
                std::vector<double> thr_cmax_re(rc_stats_fit_int ? cols_sz : 0, 0.0);
                double thr_re = 0.0, thr_im = 0.0, thr_ab = 0.0;
#pragma omp for schedule(static)
                for (std::size_t ir = 0; ir < n_r; ++ir)
                {
                    const cplxdb* p = freq_ptrs[u * n_r + ir];
                    if (major == COL)
                    {
                        for (std::size_t c = 0; c < cols_sz; ++c)
                        {
                            double cm = rc_stats_fit_int ? thr_cmax[c] : 0.0;
                            double cm_re = rc_stats_fit_int ? thr_cmax_re[c] : 0.0;
                            const cplxdb* col_p = p + c * rows_sz;
                            for (std::size_t r = 0; r < rows_sz; ++r)
                            {
                                const cplxdb val = col_p[r];
                                const double re = std::abs(val.real());
                                const double im = std::abs(val.imag());
                                const double ab = std::abs(val);
                                if (re > thr_re) thr_re = re;
                                if (im > thr_im) thr_im = im;
                                if (ab > thr_ab) thr_ab = ab;
                                if (rc_stats_fit_int)
                                {
                                    if (ab > thr_rmax[r]) thr_rmax[r] = ab;
                                    if (ab > cm) cm = ab;
                                    if (re > thr_rmax_re[r]) thr_rmax_re[r] = re;
                                    if (re > cm_re) cm_re = re;
                                }
                            }
                            if (rc_stats_fit_int)
                            {
                                thr_cmax[c] = cm;
                                thr_cmax_re[c] = cm_re;
                            }
                        }
                    }
                    else
                    {
                        for (std::size_t r = 0; r < rows_sz; ++r)
                        {
                            double rm = rc_stats_fit_int ? thr_rmax[r] : 0.0;
                            double rm_re = rc_stats_fit_int ? thr_rmax_re[r] : 0.0;
                            const cplxdb* row_p = p + r * cols_sz;
                            for (std::size_t c = 0; c < cols_sz; ++c)
                            {
                                const cplxdb val = row_p[c];
                                const double re = std::abs(val.real());
                                const double im = std::abs(val.imag());
                                const double ab = std::abs(val);
                                if (re > thr_re) thr_re = re;
                                if (im > thr_im) thr_im = im;
                                if (ab > thr_ab) thr_ab = ab;
                                if (rc_stats_fit_int)
                                {
                                    if (ab > rm) rm = ab;
                                    if (ab > thr_cmax[c]) thr_cmax[c] = ab;
                                    if (re > rm_re) rm_re = re;
                                    if (re > thr_cmax_re[c]) thr_cmax_re[c] = re;
                                }
                            }
                            if (rc_stats_fit_int)
                            {
                                thr_rmax[r] = rm;
                                thr_rmax_re[r] = rm_re;
                            }
                        }
                    }
                }
#pragma omp critical
                {
                    if (thr_re > max_re) max_re = thr_re;
                    if (thr_im > max_im) max_im = thr_im;
                    if (thr_ab > max_ab) max_ab = thr_ab;
                    if (rc_stats_fit_int)
                    {
                        for (std::size_t r = 0; r < rows_sz; ++r)
                        {
                            if (thr_rmax[r] > u_rmax[row_g[r]]) u_rmax[row_g[r]] = thr_rmax[r];
                            if (thr_rmax_re[r] > peak_row_max_re[row_g[r]])
                                peak_row_max_re[row_g[r]] = thr_rmax_re[r];
                        }
                        for (std::size_t c = 0; c < cols_sz; ++c)
                        {
                            if (thr_cmax[c] > u_cmax[col_g[c]]) u_cmax[col_g[c]] = thr_cmax[c];
                            if (thr_cmax_re[c] > peak_col_max_re[col_g[c]])
                                peak_col_max_re[col_g[c]] = thr_cmax_re[c];
                        }
                    }
                }
            }
            freq_stats[3 * u + 0] = max_re;
            freq_stats[3 * u + 1] = max_im;
            freq_stats[3 * u + 2] = max_ab;
        }
    }
    if (!freq_stats.empty())
        comm_h.allreduce(MPI_IN_PLACE, freq_stats.data(), static_cast<int>(freq_stats.size()),
                         MPI_MAX);
    if (has_global_desc && rc_stats_fit_int)
    {
        if (!freq_row_max.empty())
            comm_h.allreduce(MPI_IN_PLACE, freq_row_max.data(),
                             static_cast<int>(freq_row_max.size()), MPI_MAX);
        if (!freq_col_max.empty())
            comm_h.allreduce(MPI_IN_PLACE, freq_col_max.data(),
                             static_cast<int>(freq_col_max.size()), MPI_MAX);
        if (!peak_row_max_re.empty())
            comm_h.allreduce(MPI_IN_PLACE, peak_row_max_re.data(),
                             static_cast<int>(peak_row_max_re.size()), MPI_MAX);
        if (!peak_col_max_re.empty())
            comm_h.allreduce(MPI_IN_PLACE, peak_col_max_re.data(),
                             static_cast<int>(peak_col_max_re.size()), MPI_MAX);
    }

    // First check whether both the folded bosonic operator B(tau, u) and the R-space frequency
    // response Wc(R, iw_u) are individually real before B(tau -> 0, iw_max) (which can be ~1e2 in
    // sparse-ir while 1/beta ~ 1e-3) amplifies ~1e-15 * ||V|| high-frequency dielectric-inversion
    // rounding noise by ~1e5. When both factors are certified real, clear the residual frequency-
    // space imaginary rounding noise; otherwise fall back to checking the transformed tau slices.
    double max_freq_re = 0.0;
    double max_freq_im = 0.0;
    for (std::size_t u = 0; u < n_unique; ++u)
    {
        max_freq_re = std::max(max_freq_re, freq_stats[3 * u + 0]);
        max_freq_im = std::max(max_freq_im, freq_stats[3 * u + 1]);
    }
    bool all_slices_real = false;
    if (stats_fit_int && b_all_real)
    {
        int freq_real_local = 1;
        if (max_freq_im > 0.0 && matrix_size > 0)
        {
            for (std::size_t u = 0; u < n_unique && freq_real_local; ++u)
            {
                if (freq_stats[3 * u + 1] == 0.0) continue;
                int freq_bad = 0;
#pragma omp parallel for schedule(static) reduction(| : freq_bad)
                for (std::size_t ir = 0; ir < n_r; ++ir)
                {
                    if (freq_bad) continue;
                    const cplxdb* p = freq_ptrs[u * n_r + ir];
                    for (std::size_t k = 0; k < matrix_size; ++k)
                    {
                        const std::size_t r = (major == COL) ? (k % rows_sz) : (k / cols_sz);
                        const std::size_t c = (major == COL) ? (k / rows_sz) : (k % cols_sz);
                        const cplxdb val = p[k];
                        const double im = std::abs(val.imag());
                        // Use peak-across-frequency real row/column Cauchy-Schwarz scale with the
                        // library's 1e-10 q-star symmetry-unfolding relative tolerance (epsilon.cpp
                        // validate_dense_wc_real_residual), so both ~1e-12 RSH/q-mesh unfolding
                        // residuals and decayed high-frequency modes stay bounded per channel
                        // without masking intra-block mixed-scale counterexamples.
                        const double rc_peak =
                            rc_stats_fit_int
                                ? std::sqrt(peak_row_max_re[row_g[r]] * peak_col_max_re[col_g[c]])
                                : 0.0;
                        const double chan_scale = std::max(std::abs(val.real()), rc_peak);
                        const double tol = std::max(1.0e-10 * chan_scale, 5.0e-14 * max_freq_re);
                        if (im > tol)
                        {
                            freq_bad = 1;
                            break;
                        }
                    }
                }
                if (freq_bad) freq_real_local = 0;
            }
        }
        comm_h.allreduce(MPI_IN_PLACE, &freq_real_local, 1, MPI_MIN);
        if (freq_real_local != 0)
        {
            all_slices_real = true;
            if (max_freq_im > 0.0 && matrix_size > 0)
            {
                const std::size_t total_blocks = n_unique * n_r;
#pragma omp parallel for schedule(static)
                for (std::size_t blk = 0; blk < total_blocks; ++blk)
                {
                    cplxdb* p = freq_ptrs[blk];
                    for (std::size_t k = 0; k < matrix_size; ++k)
                        p[k] = cplxdb{p[k].real(), 0.0};
                }
                for (std::size_t u = 0; u < n_unique; ++u)
                {
                    freq_stats[3 * u + 1] = 0.0;
                    freq_stats[3 * u + 2] = freq_stats[3 * u + 0];
                }
            }
        }
    }

    if (!all_slices_real && stats_fit_int)
    {
        all_slices_real = true;
        bool need_direct_slice_real_check = false;
        for (std::size_t it = 0; it < n_times; ++it)
        {
            double im_bound = 0.0;
            double term_sum = 0.0;
            for (std::size_t u = 0; u < n_unique; ++u)
            {
                const cplxdb c = bosonic_folded[it * n_unique + u];
                im_bound += std::abs(c.real()) * freq_stats[3 * u + 1] +
                            std::abs(c.imag()) * freq_stats[3 * u + 0];
                term_sum += std::abs(c) * freq_stats[3 * u + 2];
            }
            if (im_bound > 1.0e-12 * term_sum || im_bound > 1.0e-12)
            {
                need_direct_slice_real_check = true;
                break;
            }
        }
        if (need_direct_slice_real_check)
        {
            int all_real_local = 1;
            if (matrix_size > 0)
            {
                std::vector<double> r_it(rc_stats_fit_int ? glob_rows_sz : 0, 0.0);
                std::vector<double> c_it(rc_stats_fit_int ? glob_cols_sz : 0, 0.0);
                for (std::size_t it = 0; it < n_times && all_real_local; ++it)
                {
                    const cplxdb* row_coeffs = bosonic_folded.data() + it * n_unique;
                    std::fill(r_it.begin(), r_it.end(), 0.0);
                    std::fill(c_it.begin(), c_it.end(), 0.0);
                    double real_term_sum = 0.0;
                    for (std::size_t u = 0; u < n_unique; ++u)
                    {
                        const double cw = std::abs(row_coeffs[u]);
                        real_term_sum += std::abs(row_coeffs[u].real()) * freq_stats[3 * u + 0];
                        if (rc_stats_fit_int)
                        {
                            const double* u_rmax = freq_row_max.data() + u * glob_rows_sz;
                            const double* u_cmax = freq_col_max.data() + u * glob_cols_sz;
                            for (std::size_t r = 0; r < glob_rows_sz; ++r)
                                r_it[r] += cw * u_rmax[r];
                            for (std::size_t c = 0; c < glob_cols_sz; ++c)
                                c_it[c] += cw * u_cmax[c];
                        }
                    }
                    int slice_bad = 0;
#pragma omp parallel for schedule(static) reduction(| : slice_bad)
                    for (std::size_t ir = 0; ir < n_r; ++ir)
                    {
                        if (slice_bad) continue;
                        for (std::size_t k = 0; k < matrix_size; ++k)
                        {
                            const std::size_t r = (major == COL) ? (k % rows_sz) : (k / cols_sz);
                            const std::size_t c = (major == COL) ? (k / rows_sz) : (k % cols_sz);
                            cplxdb acc{0.0, 0.0};
                            double elem_scale = 0.0;
                            for (std::size_t u = 0; u < n_unique; ++u)
                            {
                                const cplxdb v = freq_ptrs[u * n_r + ir][k];
                                acc += row_coeffs[u] * v;
                                elem_scale += std::abs(row_coeffs[u]) * std::abs(v);
                            }
                            const double im = std::abs(acc.imag());
                            const double rc_scale =
                                rc_stats_fit_int ? std::sqrt(r_it[row_g[r]] * c_it[col_g[c]])
                                                 : 0.0;
                            const double scale =
                                std::max(std::max(std::abs(acc.real()), elem_scale),
                                         std::max(rc_scale, 1.0e-3 * real_term_sum));
                            if (im > 1.0e-11 * scale)
                            {
                                slice_bad = 1;
                                break;
                            }
                        }
                    }
                    if (slice_bad) all_real_local = 0;
                }
            }
            comm_h.allreduce(MPI_IN_PLACE, &all_real_local, 1, MPI_MIN);
            all_slices_real = (all_real_local != 0);
        }
    }
    if (group_identical_times && comm_h.is_root())
    {
        global::lib_printf_root(
            "Thermal Wc R-space real check: max|Re|=%.3e max|Im|=%.3e b_real=%d -> real=%d\n",
            max_freq_re, max_freq_im, b_all_real ? 1 : 0, all_slices_real ? 1 : 0);
    }

    // Group time slices with equivalent bosonic_folded rows, weighting row differences by
    // both per-frequency sample magnitudes and the downstream fermionic transform L1 norm
    // so large samples or large fermionic quadrature weights can never amplify output drift.
    std::vector<std::vector<std::size_t>> time_groups;
    if (group_identical_times && stats_fit_int)
    {
        double fermionic_cond = 1.0;
        {
            const auto fermionic = transform.copy_fermionic_time_to_frequency();
            double max_row_l1 = 0.0;
            for (int ifreq = 0; ifreq < fermionic.nr; ++ifreq)
            {
                double row_l1 = 0.0;
                for (int it = 0; it < fermionic.nc; ++it)
                    row_l1 += std::abs(fermionic(ifreq, it));
                max_row_l1 = std::max(max_row_l1, row_l1);
            }
            const double beta_scale = std::max(1.0, std::abs(transform.get_beta_ha_inv()));
            fermionic_cond = std::max(1.0, max_row_l1 / beta_scale);
        }
        std::vector<char> assigned(n_times, 0);
        for (std::size_t it = 0; it < n_times; ++it)
        {
            if (assigned[it]) continue;
            assigned[it] = 1;
            std::vector<std::size_t> grp{it};
            double row_max = 0.0;
            for (std::size_t u = 0; u < n_unique; ++u)
                row_max = std::max(row_max, std::abs(bosonic_folded[it * n_unique + u]));
            const double raw_tol = 1.0e-11 * std::max(1.0, row_max);
            for (std::size_t jt = it + 1; jt < n_times; ++jt)
            {
                if (assigned[jt]) continue;
                bool same = true;
                double weighted_diff = 0.0;
                for (std::size_t u = 0; u < n_unique; ++u)
                {
                    const double d = std::abs(bosonic_folded[it * n_unique + u] -
                                              bosonic_folded[jt * n_unique + u]);
                    if (d > raw_tol)
                    {
                        same = false;
                        break;
                    }
                    weighted_diff += d * freq_stats[3 * u + 2];
                }
                if (same && weighted_diff * fermionic_cond <= 1.0e-9)
                {
                    assigned[jt] = 1;
                    grp.push_back(jt);
                }
            }
            time_groups.push_back(std::move(grp));
        }
    }
    else
    {
        time_groups.reserve(n_times);
        for (std::size_t it = 0; it < n_times; ++it) time_groups.push_back({it});
    }

    constexpr std::size_t kChunk = 1024;
    const std::size_t n_chunks = matrix_size > 0 ? (matrix_size + kChunk - 1) / kChunk : 0;
    const std::size_t total_tasks = n_r * n_chunks;
    std::vector<cplxdb*> out_ptrs(n_r, nullptr);
    for (const auto& grp : time_groups)
    {
        const std::size_t rep_index = grp.front();
        const cplxdb* row_coeffs = bosonic_folded.data() + rep_index * n_unique;
        SpatialMap time_r;
        try
        {
            for (std::size_t ir = 0; ir < n_r; ++ir)
            {
                auto inserted = time_r.emplace(rlist[ir], Matz(rows, columns, major)).first;
                out_ptrs[ir] = matrix_size > 0 ? inserted->second.ptr() : nullptr;
            }
            int nonfinite_found = 0;
            if (matrix_size > 0)
            {
#pragma omp parallel for schedule(static) reduction(| : nonfinite_found)
                for (std::size_t task = 0; task < total_tasks; ++task)
                {
                    const std::size_t ir = task / n_chunks;
                    const std::size_t k0 = (task % n_chunks) * kChunk;
                    const std::size_t len = std::min(kChunk, matrix_size - k0);
                    cplxdb* dst = out_ptrs[ir] + k0;
                    std::fill_n(dst, len, cplxdb{0.0, 0.0});
                    for (std::size_t u = 0; u < n_unique; ++u)
                    {
                        const cplxdb coeff = row_coeffs[u];
                        if (coeff == cplxdb{0.0, 0.0}) continue;
                        const cplxdb* src = freq_ptrs[u * n_r + ir] + k0;
                        for (std::size_t j = 0; j < len; ++j)
                            dst[j] += coeff * src[j];
                    }
                    for (std::size_t j = 0; j < len; ++j)
                        if (!finite(dst[j])) nonfinite_found = 1;
                }
            }
            if (nonfinite_found)
                throw std::overflow_error("thermal Wc time transform produced a nonfinite result");
        }
        catch (...)
        {
            error = std::current_exception();
        }
        collective_rethrow(comm_h, error);
        consume(grp, all_slices_real, std::move(time_r));
    }
}

void thermal_Wc_freq_q_to_tau_R_stream(
    const MpiCommHandler& comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const ThermalWcTimeConsumer& consume)
{
    thermal_Wc_freq_q_to_tau_R_stream(comm_h, Wc_freq_q, pbc, transform, pbc.Rlist, consume);
}

void thermal_Wc_freq_q_to_tau_R_stream(
    const MpiCommHandler& comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const std::vector<Vector3_Order<int>>& rlist, const ThermalWcTimeConsumer& consume)
{
    if (!consume)
    {
        thermal_Wc_freq_q_to_tau_R_stream_impl(comm_h, Wc_freq_q, pbc, transform, rlist,
                                               ThermalWcGroupedTimeConsumer{}, false, false,
                                               nullptr);
        return;
    }
    const auto& times = transform.get_times();
    thermal_Wc_freq_q_to_tau_R_stream_impl(
        comm_h, Wc_freq_q, pbc, transform, rlist,
        [&](const std::vector<std::size_t>& grp, bool, std::map<Vector3_Order<int>, Matz>&& slice)
        {
            const std::size_t idx = grp.front();
            consume(idx, times[idx], std::move(slice));
        },
        false, false, nullptr);
}

void thermal_Wc_freq_q_to_tau_R_stream_grouped(
    const MpiCommHandler& comm_h,
    std::map<double, std::map<Vector3_Order<double>, Matz>>& Wc_freq_q,
    const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
    const std::vector<Vector3_Order<int>>& rlist, const ThermalWcGroupedTimeConsumer& consume,
    const bool positive_even_only, const ArrayDesc* ad_Wc)
{
    thermal_Wc_freq_q_to_tau_R_stream_impl(comm_h, Wc_freq_q, pbc, transform, rlist, consume,
                                           positive_even_only, true, ad_Wc);
}
}  // namespace librpa_int

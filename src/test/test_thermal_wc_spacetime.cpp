#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <valarray>
#include <vector>

#include "../utils/dev_options.h"
#include "../core/epsilon.h"

using namespace librpa_int;

namespace
{
using Complex = std::complex<double>;
using WcFrequency = std::map<double, std::map<Vector3_Order<double>, Matz>>;
using WcTime = std::map<double, std::map<Vector3_Order<int>, Matz>>;
const double PI = std::acos(-1.0);

void require(bool condition, const std::string& message);

double sinc(const double value)
{
    return std::abs(value) < 1.0e-14 ? 1.0 : std::sin(value) / value;
}

double gamma_cell_fourier_moment(const PeriodicBoundaryData& pbc,
                                 const Vector3_Order<int>& r)
{
    return sinc(PI * r.x / pbc.period.x) * sinc(PI * r.y / pbc.period.y) *
           sinc(PI * r.z / pbc.period.z);
}

int wrap_periodic_index(const int index, const int period)
{
    const int remainder = index % period;
    return remainder < 0 ? remainder + period : remainder;
}

std::map<Vector3_Order<int>, Complex> high_order_tetra_q_to_r_reference(
    const PeriodicBoundaryData& pbc, const std::vector<Complex>& nodal_values)
{
    using GridKey = std::array<int, 3>;
    require(nodal_values.size() == pbc.klist_full.size(),
            "high-order tetrahedron reference has inconsistent nodal values");

    std::map<GridKey, std::size_t> q_index;
    for (std::size_t iq = 0; iq < pbc.kfrac_list_full.size(); ++iq)
    {
        const auto& q = pbc.kfrac_list_full[iq];
        const std::array<double, 3> scaled{
            q.x * pbc.period.x, q.y * pbc.period.y, q.z * pbc.period.z};
        GridKey key{};
        for (int axis = 0; axis != 3; ++axis)
        {
            const double nearest = std::round(scaled[axis]);
            require(std::abs(scaled[axis] - nearest) < 1.0e-10,
                    "high-order tetrahedron reference requires a mesh-aligned q point");
            const int period = axis == 0 ? pbc.period.x : axis == 1 ? pbc.period.y : pbc.period.z;
            key[axis] = wrap_periodic_index(static_cast<int>(nearest), period);
        }
        require(q_index.emplace(key, iq).second,
                "high-order tetrahedron reference found duplicate q point");
    }
    require(q_index.size() == nodal_values.size(),
            "high-order tetrahedron reference did not index the complete q grid");

    static constexpr std::array<std::array<std::array<int, 3>, 4>, 6> tetra_vertices{{
        {{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}}},
        {{{0, 0, 0}, {1, 1, 0}, {0, 1, 0}, {1, 1, 1}}},
        {{{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {1, 1, 1}}},
        {{{0, 0, 0}, {0, 1, 1}, {0, 0, 1}, {1, 1, 1}}},
        {{{0, 0, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}}},
        {{{0, 0, 0}, {1, 0, 1}, {1, 0, 0}, {1, 1, 1}}}}};
    static constexpr std::array<double, 8> gauss_x{{
        -0.9602898564975363, -0.7966664774136267, -0.5255324099163290,
        -0.1834346424956498, 0.1834346424956498,  0.5255324099163290,
        0.7966664774136267,  0.9602898564975363}};
    static constexpr std::array<double, 8> gauss_w{{
        0.1012285362903763, 0.2223810344533745, 0.3137066458778873,
        0.3626837833783620, 0.3626837833783620, 0.3137066458778873,
        0.2223810344533745, 0.1012285362903763}};

    std::map<Vector3_Order<int>, Complex> result;
    for (const auto& r : pbc.Rlist) result.emplace(r, Complex{0.0, 0.0});
    const double cell_jacobian = 1.0 / static_cast<double>(nodal_values.size());
    for (int ix = 0; ix < pbc.period.x; ++ix)
        for (int iy = 0; iy < pbc.period.y; ++iy)
            for (int iz = 0; iz < pbc.period.z; ++iz)
                for (const auto& tetra : tetra_vertices)
                {
                    std::array<std::size_t, 4> vertices{};
                    std::array<Vector3_Order<double>, 4> coordinates{};
                    for (int vertex = 0; vertex != 4; ++vertex)
                    {
                        const auto& offset = tetra[vertex];
                        const GridKey key{wrap_periodic_index(ix + offset[0], pbc.period.x),
                                          wrap_periodic_index(iy + offset[1], pbc.period.y),
                                          wrap_periodic_index(iz + offset[2], pbc.period.z)};
                        vertices[vertex] = q_index.at(key);
                        coordinates[vertex] = {
                            static_cast<double>(ix + offset[0]) / pbc.period.x,
                            static_cast<double>(iy + offset[1]) / pbc.period.y,
                            static_cast<double>(iz + offset[2]) / pbc.period.z};
                    }
                    for (std::size_t iu = 0; iu < gauss_x.size(); ++iu)
                        for (std::size_t iv = 0; iv < gauss_x.size(); ++iv)
                            for (std::size_t iw = 0; iw < gauss_x.size(); ++iw)
                            {
                                const double u = 0.5 * (gauss_x[iu] + 1.0);
                                const double v = 0.5 * (gauss_x[iv] + 1.0);
                                const double w = 0.5 * (gauss_x[iw] + 1.0);
                                const std::array<double, 4> lambda{{
                                    1.0 - u, u * (1.0 - v), u * v * (1.0 - w), u * v * w}};
                                Vector3_Order<double> point{0.0, 0.0, 0.0};
                                Complex value{0.0, 0.0};
                                for (int vertex = 0; vertex != 4; ++vertex)
                                {
                                    point.x += lambda[vertex] * coordinates[vertex].x;
                                    point.y += lambda[vertex] * coordinates[vertex].y;
                                    point.z += lambda[vertex] * coordinates[vertex].z;
                                    value += lambda[vertex] * nodal_values[vertices[vertex]];
                                }
                                const double weight = cell_jacobian * gauss_w[iu] * gauss_w[iv] *
                                                      gauss_w[iw] * u * u * v / 8.0;
                                for (auto& [r, integral] : result)
                                {
                                    const double angle = -2.0 * PI *
                                                         (point.x * r.x + point.y * r.y +
                                                          point.z * r.z);
                                    integral += weight * std::exp(Complex(0.0, angle)) * value;
                                }
                            }
                }
    return result;
}

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

void close(Complex actual, Complex expected)
{
    require(std::isfinite(actual.real()) && std::isfinite(actual.imag()) &&
                std::abs(actual - expected) <= 3e-12 * std::max(1.0, std::abs(expected)),
            "independent full complex spatial/time sum differs");
}

Complex bosonic_coefficient(int j, int m)
{
    return {0.13 + 0.04 * j - 0.07 * m, -0.05 + 0.03 * j * m + 0.02 * m};
}

ThermalGWTransform make_transform()
{
    ComplexMatrix b(3, 5), f(2, 3);
    for (int j = 0; j < b.nr; ++j)
        for (int m = 0; m < b.nc; ++m) b(j, m) = bosonic_coefficient(j, m);
    return ThermalGWTransform(2.7, {0.2, 0.7, 1.6}, {2, 0, -3, -1, 1}, {-2, 0}, b, f);
}

PeriodicBoundaryData make_pbc(int nx, int ny, int nz)
{
    PeriodicBoundaryData pbc;
    pbc.set_latvec({2.0, 0.5, 0.25, 0.0, 3.0, 0.75, 0.0, 0.0, 4.0});
    pbc.set_period(nx, ny, nz);
    pbc.klist_full.clear();
    for (int x = 0; x < pbc.period.x; ++x)
        for (int y = 0; y < pbc.period.y; ++y)
            for (int z = 0; z < pbc.period.z; ++z)
            {
                // Solve latvec*q = fractional q explicitly, in internal 2*pi/Bohr units.
                const double qz = double(z) / pbc.period.z / 4.0;
                const double qy = (double(y) / pbc.period.y - 0.75 * qz) / 3.0;
                const double qx = (double(x) / pbc.period.x - 0.5 * qy - 0.25 * qz) / 2.0;
                pbc.klist_full.emplace_back(qx, qy, qz);
            }
    std::reverse(pbc.klist_full.begin(), pbc.klist_full.end());
    std::reverse(pbc.Rlist.begin(), pbc.Rlist.end());
    // Deliberately irrelevant reduced-q metadata: the thermal route must never consult it.
    pbc.klist_coul = {{0.0, 0.0, 0.0}};
    pbc.weight_q = {17.0};
    return pbc;
}

PeriodicBoundaryData make_pbc(bool gamma = false)
{
    return make_pbc(gamma ? 1 : 3, gamma ? 1 : 2, gamma ? 1 : 2);
}

WcFrequency make_samples(const PeriodicBoundaryData& pbc, const ThermalGWTransform& transform,
                         int rank, int rows, int cols, MAJOR major, bool nonseparable = false)
{
    WcFrequency wc;
    const auto frequencies = transform.get_bosonic_frequencies_ha();
    for (std::size_t m = 0; m < frequencies.size(); ++m)
        for (std::size_t q = 0; q < pbc.klist_full.size(); ++q)
        {
            Matz matrix(rows, cols, major);
            for (int row = 0; row < rows; ++row)
                for (int col = 0; col < cols; ++col)
                {
                    matrix(row, col) =
                        Complex(0.4 + 0.7 * m - 0.23 * q + 0.011 * row - 0.019 * col + rank,
                                -0.3 + 0.09 * m * m + 0.17 * q + 0.007 * row + 0.013 * col * col -
                                    0.4 * rank);
                    if (nonseparable)
                    {
                        // Bounded q/mode/element cross terms retain element differences at
                        // nonzero R; purely additive fixture terms can cancel there.
                        const double phase = 0.013 * (q + 1) * (m + 1) * (row + 1) +
                                             0.017 * (q + 2) * (m + 2) * (col + 1);
                        matrix(row, col) +=
                            Complex(0.37 * std::sin(phase),
                                    0.29 * std::cos(0.83 * phase +
                                                    0.011 * (q + 1) * (m + 2) * (row + col + 1)));
                    }
                }
            wc[frequencies[m]].emplace(pbc.klist_full[q], std::move(matrix));
        }
    return wc;
}

struct MatrixSnapshot
{
    double frequency;
    Vector3_Order<double> q;
    int rows;
    int cols;
    MAJOR major;
    Matz::container_t storage;
    std::vector<Complex> values;
};

std::vector<MatrixSnapshot> snapshot(const WcFrequency& wc)
{
    std::vector<MatrixSnapshot> result;
    for (const auto& [frequency, qmap] : wc)
        for (const auto& [q, matrix] : qmap)
        {
            result.push_back(
                {frequency, q, matrix.nr(), matrix.nc(), matrix.major(), matrix.sptr(), {}});
            if (matrix.size())
                result.back().values.assign(matrix.ptr(), matrix.ptr() + matrix.size());
        }
    return result;
}

void unchanged(const WcFrequency& wc, const std::vector<MatrixSnapshot>& before)
{
    const auto after = snapshot(wc);
    require(after.size() == before.size(), "input keys changed");
    for (std::size_t k = 0; k < before.size(); ++k)
    {
        const auto& a = after[k];
        const auto& b = before[k];
        require(a.frequency == b.frequency && a.q == b.q && a.rows == b.rows && a.cols == b.cols &&
                    a.major == b.major && a.storage == b.storage && a.values == b.values,
                "input metadata, storage or values mutated");
    }
}

void check_sum(const WcTime& output, const WcFrequency& input, const PeriodicBoundaryData& pbc,
               const ThermalGWTransform& transform, int rows, int cols, MAJOR major,
               bool quadrature = false, const std::vector<std::size_t>& selected_elements = {})
{
    const auto& times = transform.get_times();
    const auto frequencies = transform.get_bosonic_frequencies_ha();
    auto elements = selected_elements;
    if (elements.empty())
    {
        elements.resize(std::size_t(rows) * cols);
        std::iota(elements.begin(), elements.end(), std::size_t(0));
    }
    require(output.size() == times.size(), "time keys missing (thermal Wc not implemented)");
    for (std::size_t j = 0; j < times.size(); ++j)
    {
        const auto& rmap = output.at(times[j]);
        require(rmap.size() == pbc.Rlist.size(), "R keys missing");
        for (const auto& r : pbc.Rlist)
        {
            const auto& actual = rmap.at(r);
            require(actual.nr() == rows && actual.nc() == cols && actual.major() == major &&
                        actual.size() == std::size_t(rows) * cols,
                    "local dimensions or storage order changed");
            if (actual.size() == 0) continue;
            std::vector<Complex> phases;
            for (const auto& q : pbc.klist_full)
            {
                const auto& a = pbc.latvec;
                const double dot = q.x * (r.x * a.e11 + r.y * a.e21 + r.z * a.e31) +
                                   q.y * (r.x * a.e12 + r.y * a.e22 + r.z * a.e32) +
                                   q.z * (r.x * a.e13 + r.y * a.e23 + r.z * a.e33);
                phases.push_back(std::exp(Complex(0.0, -2.0 * PI * dot)) /
                                 double(pbc.klist_full.size()));
            }
            for (const auto element : elements)
            {
                require(element < actual.size(), "oracle element is outside the local matrix");
                const int row = major == ROW ? element / cols : element % rows;
                const int col = major == ROW ? element % cols : element / rows;
                Complex expected = 0.0;
                // Independent old sum: complete q sum for each caller-ordered signed mode,
                // followed by explicit B arithmetic. No production GEMM or apply helper.
                for (std::size_t m = 0; m < frequencies.size(); ++m)
                {
                    Complex spatial = 0.0;
                    const auto& qmap = input.at(frequencies[m]);
                    for (std::size_t q = 0; q < pbc.klist_full.size(); ++q)
                        spatial += phases[q] * qmap.at(pbc.klist_full[q])(row, col);
                    const auto b = quadrature ? std::exp(Complex(0.0, -frequencies[m] * times[j])) /
                                                    transform.get_beta_ha_inv()
                                              : bosonic_coefficient(j, m);
                    expected += b * spatial;
                }
                close(actual(row, col), expected);
            }
        }
    }
}

void check_success(const MpiCommHandler& comm, MAJOR major, int rows = 2, int cols = 3,
                   const PeriodicBoundaryData& pbc = make_pbc(), bool quadrature = false,
                   const std::vector<std::size_t>& selected_elements = {})
{
    const auto transform =
        quadrature ? ThermalGWTransform::from_quadrature(2.7, {0.2, 0.7, 1.6}, {0.4, 0.8, 1.5},
                                                         {2, 0, -3, -1, 1}, {-2, 0})
                   : make_transform();
    const auto wc =
        make_samples(pbc, transform, comm.myid, rows, cols, major, !selected_elements.empty());
    const auto before = snapshot(wc);
    auto output = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);
    check_sum(output, wc, pbc, transform, rows, cols, major, quadrature, selected_elements);
    if (!selected_elements.empty() && rows != 0 && cols != 0)
    {
        // Negative control: the oracle must detect broadcasting (0,0) into the final
        // element of the final R tile, even when other selected elements are correct.
        auto& last = output.at(transform.get_times().front()).at(pbc.Rlist.back());
        const auto tail = selected_elements.back();
        const auto saved = last.ptr()[tail];
        last.ptr()[tail] = last(0, 0);
        bool rejected = false;
        try
        {
            check_sum(output, wc, pbc, transform, rows, cols, major, quadrature, {tail});
        }
        catch (const std::runtime_error&)
        {
            rejected = true;
        }
        last.ptr()[tail] = saved;
        require(rejected, "boundary oracle did not detect the final R/element broadcast");
    }
    // Output must own its storage, including the singleton-Gamma path.
    for (auto& [time, rmap] : output)
        for (auto& [r, matrix] : rmap)
            if (matrix.size()) matrix(0, 0) += Complex(99.0, -77.0);
    unchanged(wc, before);
}

void check_stream_matches_full(const MpiCommHandler& comm)
{
    const auto pbc = make_pbc(2, 2, 2);
    const auto transform = make_transform();
    const auto wc = make_samples(pbc, transform, comm.myid, 2, 3, COL, true);
    const auto full = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);
    auto streamed_input = wc;
    std::size_t callbacks = 0;
    thermal_Wc_freq_q_to_tau_R_stream(
        comm, streamed_input, pbc, transform,
        [&](std::size_t index, double time, std::map<Vector3_Order<int>, Matz>&& streamed)
        {
            require(index == callbacks, "stream callback time index is not ordered");
            const auto& expected = full.at(time);
            require(streamed.size() == expected.size(), "stream callback dropped an R block");
            for (const auto& [r, matrix] : streamed)
            {
                const auto& reference = expected.at(r);
                require(matrix.nr() == reference.nr() && matrix.nc() == reference.nc() &&
                            matrix.major() == reference.major(),
                        "stream callback changed an R block shape");
                for (std::size_t element = 0; element < matrix.size(); ++element)
                    close(matrix.ptr()[element], reference.ptr()[element]);
            }
            ++callbacks;
        });
    require(callbacks == transform.get_times().size(), "stream callback missed a time point");
    require(streamed_input.empty(), "stream transform retained consumed q-space matrices");
}

void check_grouped_stream_even_and_asymmetric(const MpiCommHandler& comm)
{
    const auto pbc = make_pbc(2, 2, 2);
    // Case 1: symmetric time grid + even real-R Hermitian response -> grouped mirror times & real slices.
    {
        const double beta = 2.7;
        const auto transform = ThermalGWTransform::from_quadrature(
            beta, {0.35, 1.35, 2.35}, {0.9, 0.9, 0.9}, {-2, -1, 0, 1, 2}, {0, -1});
        const auto freqs = transform.get_bosonic_frequencies_ha();
        WcFrequency full_wc, pos_wc;
        for (double f : freqs)
        {
            const double af = std::abs(f);
            for (const auto& q : pbc.klist_full)
            {
                const auto qf = pbc.latvec * q;
                Matz m(2, 3, COL);
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 3; ++c)
                    {
                        const double v = (0.5 + 0.13 * r - 0.09 * c) / (1.0 + af * af) *
                                         (1.0 + 0.25 * std::cos(2.0 * PI * qf.x) +
                                          0.15 * std::cos(2.0 * PI * qf.y));
                        m(r, c) = Complex(v, 0.0);
                    }
                if (f >= 0.0) pos_wc[f].emplace(q, m.copy());
                full_wc[f].emplace(q, std::move(m));
            }
        }
        const auto ref = thermal_Wc_freq_q_to_tau_R(comm, full_wc, pbc, transform);
        for (bool pos_only : {false, true})
        {
            auto input = pos_only ? pos_wc : full_wc;
            std::size_t groups_seen = 0;
            std::vector<int> seen(transform.get_times().size(), 0);
            thermal_Wc_freq_q_to_tau_R_stream_grouped(
                comm, input, pbc, transform, pbc.Rlist,
                [&](const std::vector<std::size_t>& grp, bool all_real,
                    std::map<Vector3_Order<int>, Matz>&& slice)
                {
                    require(all_real, "even real-R response was not detected as strictly real");
                    require(!grp.empty(), "grouped callback returned an empty time group");
                    for (const std::size_t idx : grp)
                    {
                        seen.at(idx) += 1;
                        const auto& expected = ref.at(transform.get_times()[idx]);
                        for (const auto& [r, mat] : slice)
                            for (std::size_t k = 0; k < mat.size(); ++k)
                                close(mat.ptr()[k], expected.at(r).ptr()[k]);
                    }
                    ++groups_seen;
                },
                pos_only);
            require(groups_seen == 2, "symmetric 3-tau even Wc did not fold into 2 groups");
            for (int c : seen) require(c == 1, "grouped stream missed or duplicated a tau index");
            require(input.empty(), "grouped stream retained consumed q-space input");
        }
    }
    // Case 2: asymmetric complex non-even response -> safe complex ungrouped fallback.
    {
        const auto transform = make_transform();
        const auto wc = make_samples(pbc, transform, comm.myid, 2, 3, COL, true);
        const auto ref = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);
        auto input = wc;
        std::vector<int> seen(transform.get_times().size(), 0);
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc, transform, pbc.Rlist,
            [&](const std::vector<std::size_t>& grp, bool all_real,
                std::map<Vector3_Order<int>, Matz>&& slice)
            {
                require(!all_real, "complex asymmetric Wc was falsely marked real");
                for (const std::size_t idx : grp)
                {
                    seen.at(idx) += 1;
                    const auto& expected = ref.at(transform.get_times()[idx]);
                    for (const auto& [r, mat] : slice)
                        for (std::size_t k = 0; k < mat.size(); ++k)
                            close(mat.ptr()[k], expected.at(r).ptr()[k]);
                }
            },
            false);
        for (int c : seen) require(c == 1, "asymmetric grouped stream missed a tau index");
        require(input.empty(), "asymmetric grouped stream retained consumed q-space input");
    }
    // Case 3: mixed-scale non-even Wc (-1e12 at q0, -1 +/- 0.25i at q1) must NOT false-fold.
    {
        const auto pbc2 = make_pbc(2, 1, 1);
        const double beta = 2.7;
        const auto transform = ThermalGWTransform::from_quadrature(
            beta, {0.35, 1.35, 2.35}, {0.9, 0.9, 0.9}, {-1, 0, 1}, {0, -1});
        const auto freqs = transform.get_bosonic_frequencies_ha();
        WcFrequency wc;
        const auto q0 = pbc2.klist_full.at(0);
        const auto q1 = pbc2.klist_full.at(1);
        for (double f : freqs)
        {
            Matz m0(1, 1, COL), m1(1, 1, COL);
            m0(0, 0) = Complex(-1.0e12, 0.0);
            m1(0, 0) = f == 0.0 ? Complex(-1.0, 0.0)
                                : Complex(-1.0, f > 0.0 ? 0.25 : -0.25);
            wc[f].emplace(q0, std::move(m0));
            wc[f].emplace(q1, std::move(m1));
        }
        const auto ref = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc2, transform);
        auto input = wc;
        std::size_t groups_seen = 0;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc2, transform, pbc2.Rlist,
            [&](const std::vector<std::size_t>& grp, bool,
                std::map<Vector3_Order<int>, Matz>&& slice)
            {
                ++groups_seen;
                for (const std::size_t idx : grp)
                {
                    const auto& expected = ref.at(transform.get_times()[idx]);
                    for (const auto& [r, mat] : slice)
                        for (std::size_t k = 0; k < mat.size(); ++k)
                        {
                            const auto actual = mat.ptr()[k];
                            const auto exp = expected.at(r).ptr()[k];
                            // False-folding errs by O(0.5) while 1e12 transform-order FP noise is ~1e-4.
                            require(std::abs(actual - exp) < 1e-2,
                                    "mixed-scale non-even grouped stream drifted from reference");
                        }
                }
            },
            false);
        require(groups_seen == transform.get_times().size(),
                "mixed-scale non-even Wc was falsely even-folded");
    }
    // Case 4: large-amplitude sample with near-identical time rows differing by 9e-14 must NOT merge.
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const double beta = 4.0;
        const auto transform = ThermalGWTransform::from_quadrature(
            beta, {1.0, 3.0 + 9.0e-14}, {2.0, 2.0}, {-1, 0, 1}, {0, -1});
        const auto freqs = transform.get_bosonic_frequencies_ha();
        WcFrequency wc;
        for (double f : freqs)
        {
            Matz m(1, 1, COL);
            m(0, 0) = Complex(1.0e12, 0.0);
            wc[f].emplace(pbc1.klist_full.front(), std::move(m));
        }
        const auto ref = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc1, transform);
        auto input = wc;
        std::size_t groups_seen = 0;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>& grp, bool,
                std::map<Vector3_Order<int>, Matz>&& slice)
            {
                ++groups_seen;
                for (const std::size_t idx : grp)
                {
                    const auto& expected = ref.at(transform.get_times()[idx]);
                    for (const auto& [r, mat] : slice)
                        for (std::size_t k = 0; k < mat.size(); ++k)
                            require(std::abs(mat.ptr()[k] - expected.at(r).ptr()[k]) < 1e-3,
                                    "large-sample near-identical time rows lost accuracy");
                }
            },
            false);
        require(groups_seen == 2,
                "near-identical time rows with 1e12 sample amplitude were falsely merged");
    }
    // Case 5: empty null-backed Matz() on zero-owner ranks + kChunk boundary sizes (0,1023,1024,1025).
    {
        const auto pbc2 = make_pbc(2, 1, 1);
        const auto transform = make_transform();
        for (const bool all_empty : {true, false})
        {
            const int r_loc = (all_empty || (comm.nprocs > 1 && comm.myid == comm.nprocs - 1)) ? 0 : 2;
            const int c_loc = r_loc == 0 ? 0 : 3;
            auto wc = make_samples(pbc2, transform, comm.myid, r_loc, c_loc, ROW, true);
            if (r_loc == 0)
                for (auto& [f, qmap] : wc)
                    for (auto& [q, m] : qmap) m = Matz();
            const auto ref = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc2, transform);
            auto input = wc;
            std::vector<int> seen(transform.get_times().size(), 0);
            thermal_Wc_freq_q_to_tau_R_stream_grouped(
                comm, input, pbc2, transform, pbc2.Rlist,
                [&](const std::vector<std::size_t>& grp, bool,
                    std::map<Vector3_Order<int>, Matz>&& slice)
                {
                    for (const std::size_t idx : grp)
                    {
                        seen.at(idx) += 1;
                        const auto& expected = ref.at(transform.get_times()[idx]);
                        require(slice.size() == expected.size(),
                                "empty-rank grouped stream changed R count");
                        for (const auto& [r, mat] : slice)
                        {
                            const auto& exp = expected.at(r);
                            require(mat.nr() == exp.nr() && mat.nc() == exp.nc(),
                                    "empty-rank grouped stream changed matrix shape");
                            for (std::size_t k = 0; k < mat.size(); ++k)
                                close(mat.ptr()[k], exp.ptr()[k]);
                        }
                    }
                },
                false);
            for (int c : seen) require(c == 1, "empty-rank grouped stream missed a tau index");
        }
        for (const int ncols : {0, 1023, 1024, 1025})
        {
            const int nrows = ncols == 0 ? 0 : 1;
            auto wc = make_samples(pbc2, transform, comm.myid, nrows, ncols, COL, true);
            const auto ref = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc2, transform);
            auto input = wc;
            thermal_Wc_freq_q_to_tau_R_stream_grouped(
                comm, input, pbc2, transform, pbc2.Rlist,
                [&](const std::vector<std::size_t>& grp, bool,
                    std::map<Vector3_Order<int>, Matz>&& slice)
                {
                    for (const std::size_t idx : grp)
                    {
                        const auto& expected = ref.at(transform.get_times()[idx]);
                        for (const auto& [r, mat] : slice)
                            for (std::size_t k = 0; k < mat.size(); ++k)
                                close(mat.ptr()[k], expected.at(r).ptr()[k]);
                    }
                },
                false);
        }
    }
    // Case 6: single-q intra-block mixed-scale non-even W_+ = [[-1e12, 0.04], [-0.04, -1]],
    // W_- = W_+^dag must NOT even-fold; [W(tau)]_{01} imaginary part must match reference.
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const double beta = 4.0;
        const auto transform = ThermalGWTransform::from_quadrature(
            beta, {1.0, 2.0, 3.0}, {1.0, 2.0, 1.0}, {-1, 0, 1}, {0, -1});
        const auto freqs = transform.get_bosonic_frequencies_ha();
        WcFrequency wc;
        const auto q0 = pbc1.klist_full.front();
        for (double f : freqs)
        {
            Matz m(2, 2, COL);
            m(0, 0) = Complex(-1.0e12, 0.0);
            m(1, 1) = Complex(-1.0, 0.0);
            if (f > 0.0)
            {
                m(0, 1) = Complex(0.04, 0.0);
                m(1, 0) = Complex(-0.04, 0.0);
            }
            else if (f < 0.0)
            {
                m(0, 1) = Complex(-0.04, 0.0);
                m(1, 0) = Complex(0.04, 0.0);
            }
            else
            {
                m(0, 1) = Complex(0.0, 0.0);
                m(1, 0) = Complex(0.0, 0.0);
            }
            wc[f].emplace(q0, std::move(m));
        }
        const auto ref = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc1, transform);
        auto input = wc;
        std::size_t groups_seen = 0;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>& grp, bool all_real,
                std::map<Vector3_Order<int>, Matz>&& slice)
            {
                require(!all_real, "intra-block mixed-scale non-even Wc was falsely marked real");
                ++groups_seen;
                for (const std::size_t idx : grp)
                {
                    const auto& expected = ref.at(transform.get_times()[idx]).at(pbc1.Rlist.front());
                    const auto& actual = slice.at(pbc1.Rlist.front());
                    require(std::abs(actual(0, 1) - expected(0, 1)) < 1e-12,
                            "intra-block mixed-scale [W(tau)]_01 lost imaginary component");
                }
            },
            false);
        require(groups_seen == 3, "intra-block mixed-scale non-even Wc was falsely folded");
    }
    // Case 7: direct all_slices_real check with diag(1e12, 1) + off-diagonal 0.125i
    // (im_bound / term_sum ~ 1e-13 triggers direct slice scan, which must reject realness).
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const double beta = 4.0;
        const auto transform =
            ThermalGWTransform::from_quadrature(beta, {1.0, 3.0}, {2.0, 2.0}, {0}, {0});
        WcFrequency wc;
        Matz m(2, 2, COL);
        m(0, 0) = Complex(1.0e12, 0.0);
        m(1, 1) = Complex(1.0, 0.0);
        m(0, 1) = Complex(0.0, 0.5);
        m(1, 0) = Complex(0.0, -0.5);
        wc[0.0].emplace(pbc1.klist_full.front(), std::move(m));
        auto input = wc;
        bool saw_slice = false;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>&, bool all_real,
                std::map<Vector3_Order<int>, Matz>&&)
            {
                saw_slice = true;
                require(!all_real,
                        "direct all_slices_real masked 0.125i off-diagonal behind 1e12 diagonal");
            },
            false);
        require(saw_slice, "direct all_slices_real test did not emit a slice");
    }
    // Case 8: beta = 1e13 with bosonic indices {-1, 0, 1} (omega_{+/-1} = +/- 6.28e-13)
    // must map by exact integer |m| with zero frequency aliasing onto m = 0.
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const double beta = 1.0e13;
        const auto transform = ThermalGWTransform::from_quadrature(
            beta, {0.25 * beta, 0.5 * beta, 0.75 * beta}, {0.25 * beta, 0.5 * beta, 0.25 * beta},
            {-1, 0, 1}, {0, -1});
        const auto freqs = transform.get_bosonic_frequencies_ha();
        const auto b_idx = transform.get_bosonic_indices();
        WcFrequency wc;
        const auto q0 = pbc1.klist_full.front();
        for (std::size_t m = 0; m < freqs.size(); ++m)
        {
            Matz mat(1, 1, COL);
            mat(0, 0) = (b_idx[m] == 0) ? Complex(3.0e13, 0.0) : Complex(-1.7e13, 0.0);
            wc[freqs[m]].emplace(q0, std::move(mat));
        }
        const auto ref = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc1, transform);
        auto input = wc;
        std::size_t groups_seen = 0;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>& grp, bool,
                std::map<Vector3_Order<int>, Matz>&& slice)
            {
                ++groups_seen;
                for (const std::size_t idx : grp)
                {
                    const auto& expected = ref.at(transform.get_times()[idx]).at(pbc1.Rlist.front());
                    const auto& actual = slice.at(pbc1.Rlist.front());
                    require(std::abs(actual(0, 0) - expected(0, 0)) < 1e-10,
                            "huge-beta bosonic frequency aliased m=+/-1 onto m=0");
                }
            },
            false);
        require(groups_seen == 2, "huge-beta symmetric even Wc did not fold cleanly into 2 groups");
    }
    // Case 9: large fermionic transform weight (1e8) must prevent merging time rows
    // differing by 2e-14 even when unit-amplitude weighted_diff < 1e-13.
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const double beta = 4.0;
        ComplexMatrix bmat(2, 1), fmat(1, 2);
        bmat(0, 0) = Complex(1.0, 0.0);
        bmat(1, 0) = Complex(1.0 + 2.0e-14, 0.0);
        fmat(0, 0) = Complex(1.0e8, 0.0);
        fmat(0, 1) = Complex(-1.0e8, 0.0);
        const ThermalGWTransform transform(beta, {1.0, 3.0}, {0}, {0}, bmat, fmat);
        WcFrequency wc;
        Matz m(1, 1, COL);
        m(0, 0) = Complex(1.0, 0.0);
        wc[0.0].emplace(pbc1.klist_full.front(), std::move(m));
        auto input = wc;
        std::size_t groups_seen = 0;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>&, bool, std::map<Vector3_Order<int>, Matz>&&)
            {
                ++groups_seen;
            },
            false);
        require(groups_seen == 2,
                "large fermionic transform weight failed to prevent time-row merging");
    }
    // Case 10: tiny purely-imaginary sample (1e-13i) must NOT be falsely certified real.
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const auto transform =
            ThermalGWTransform::from_quadrature(4.0, {1.0, 3.0}, {2.0, 2.0}, {0}, {0});
        WcFrequency wc;
        Matz m(1, 1, COL);
        m(0, 0) = Complex(0.0, 1.0e-13);
        wc[0.0].emplace(pbc1.klist_full.front(), std::move(m));
        auto input = wc;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>&, bool all_real,
                std::map<Vector3_Order<int>, Matz>&&)
            {
                require(!all_real, "tiny purely-imaginary 1e-13i Wc was falsely marked real");
            },
            false);
    }
    // Case 11: large-scale real Wc (1e4) with 1e-11-level rounding noise (im/scale ~ 1e-15)
    // must be certified real rather than rejected by an unscaled 1e-12 cutoff.
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const auto transform =
            ThermalGWTransform::from_quadrature(4.0, {1.0, 3.0}, {2.0, 2.0}, {0}, {0});
        WcFrequency wc;
        Matz m(2, 2, COL);
        m(0, 0) = Complex(1.0e4, 1.2e-11);
        m(1, 1) = Complex(-5.0e3, -8.0e-12);
        m(0, 1) = Complex(2.5e3, 4.0e-12);
        m(1, 0) = Complex(2.5e3, -4.0e-12);
        wc[0.0].emplace(pbc1.klist_full.front(), std::move(m));
        auto input = wc;
        bool saw_slice = false;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>&, bool all_real,
                std::map<Vector3_Order<int>, Matz>&&)
            {
                saw_slice = true;
                require(all_real,
                        "large-scale real Wc with 1e-15 relative imaginary noise was rejected");
            },
            false);
        require(saw_slice, "large-scale real Wc test did not emit a slice");
    }
    // Case 12: room-temperature (beta = 1052 Ha^-1) metallic-scale even Wc (~5e3) with 1-ULP
    // (~1.5e-12) +/-omega rounding must even-fold, certify real, and pair KMS mirror slices.
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const double beta = 1052.0;
        const auto transform = ThermalGWTransform::from_quadrature(
            beta, {1.0, 0.5 * beta, beta - 1.0}, {0.25 * beta, 0.5 * beta, 0.25 * beta},
            {-1, 0, 1}, {0, -1});
        const auto freqs = transform.get_bosonic_frequencies_ha();
        const auto b_idx = transform.get_bosonic_indices();
        WcFrequency wc;
        const auto q0 = pbc1.klist_full.front();
        for (std::size_t m = 0; m < freqs.size(); ++m)
        {
            Matz mat(2, 2, COL);
            mat(0, 0) = Complex(-8.0e3, 0.0);
            mat(1, 1) = Complex(-3.0e3, 0.0);
            const double ulp_noise = (b_idx[m] > 0) ? 1.5e-12 : 0.0;
            mat(0, 1) = Complex(2.0e3 + ulp_noise, 0.0);
            mat(1, 0) = Complex(2.0e3 + ulp_noise, 0.0);
            wc[freqs[m]].emplace(q0, std::move(mat));
        }
        auto input = wc;
        std::size_t groups_seen = 0;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>&, bool all_real,
                std::map<Vector3_Order<int>, Matz>&&)
            {
                require(all_real, "room-temperature metallic even Wc was not certified real");
                ++groups_seen;
            },
            false);
        require(groups_seen == 2,
                "room-temperature metallic KMS mirror time rows failed to group into 2 slices");
    }
    // Case 13: symmetry-cancelled zero off-diagonal (1.5e-11 +/- 1.2e-11i rounding noise next to
    // -8e3 and -2e2 diagonals) + decayed high-frequency (eps^-1 - I) mode (~1.5e-13 noise)
    // must even-fold, certify all_real == true, and pair KMS mirror slices.
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const double beta = 1052.0;
        const auto transform = ThermalGWTransform::from_quadrature(
            beta, {1.0, 0.5 * beta, beta - 1.0}, {0.25 * beta, 0.5 * beta, 0.25 * beta},
            {-2, -1, 0, 1, 2}, {0, -1});
        const auto freqs = transform.get_bosonic_frequencies_ha();
        const auto b_idx = transform.get_bosonic_indices();
        WcFrequency wc;
        const auto q0 = pbc1.klist_full.front();
        for (std::size_t m = 0; m < freqs.size(); ++m)
        {
            Matz mat(2, 2, COL);
            if (std::abs(b_idx[m]) == 2)
            {
                const double sgn = (b_idx[m] > 0) ? 1.0 : -1.0;
                mat(0, 0) = Complex(-1.0e-7, 0.0);
                mat(1, 1) = Complex(-5.0e-8, 0.0);
                mat(0, 1) = Complex(1.2e-13 * sgn, 1.5e-13);
                mat(1, 0) = Complex(-0.9e-13 * sgn, -1.1e-13);
            }
            else
            {
                const double sgn = (b_idx[m] > 0) ? 1.0 : (b_idx[m] < 0 ? -1.0 : 0.5);
                mat(0, 0) = Complex(-8.0e3, 1.0e-12 * sgn);
                mat(1, 1) = Complex(-2.0e2, -0.5e-12 * sgn);
                mat(0, 1) = Complex(1.5e-11 * sgn, 1.2e-11);
                mat(1, 0) = Complex(-0.8e-11 * sgn, -0.9e-11);
            }
            wc[freqs[m]].emplace(q0, std::move(mat));
        }
        auto input = wc;
        std::size_t groups_seen = 0;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, input, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>&, bool all_real,
                std::map<Vector3_Order<int>, Matz>&&)
            {
                require(all_real,
                        "symmetry-cancelled off-diagonal metallic Wc was not certified real");
                ++groups_seen;
            },
            false);
        require(groups_seen == 2,
                "symmetry-cancelled off-diagonal metallic Wc failed to fold KMS mirror slices");
    }
    // Case 14: sparse-ir-conditioned folded bosonic matrix (~1e-3 low-freq weight carrying
    // ~4e-14i SVD pseudoinverse noise next to ~186 high-freq weight + 6e-12*row_max high-freq KMS
    // mirror discrepancy) on a 2D consecutive BLACS grid (where off-diagonal MPI ranks own zero
    // diagonal elements) must certify all_real == true and pair KMS mirror time slices.
    {
        const auto pbc1 = make_pbc(1, 1, 1);
        const double beta = 1052.58;
        ComplexMatrix bmat(3, 3), fmat(1, 3);
        // Columns correspond to bosonic_indices {-76696, 0, +76696}:
        // row 0 (tau_0) and row 2 (beta - tau_0) have ||row||_inf ~ 186 at |m|=76696 (where
        // Wc ~ 1e-6) and ~9.5e-4 at m=0 (where Wc ~ -8e3), with ~4e-14i SVD noise at m=0 and
        // ~6e-12*row_max mirror discrepancy at |m|=76696.
        bmat(0, 0) = Complex(93.2125, -3.30e-12);
        bmat(0, 1) = Complex(9.5004e-4, 4.20e-14);
        bmat(0, 2) = Complex(93.2125, -3.33e-12);
        bmat(1, 0) = Complex(-6.48e-3, 5.0e-17);
        bmat(1, 1) = Complex(9.5004e-4, 6.0e-17);
        bmat(1, 2) = Complex(-6.48e-3, 6.0e-17);
        bmat(2, 0) = Complex(93.2125 + 5.6e-10, 3.29e-12);
        bmat(2, 1) = Complex(9.5004e-4 + 1.0e-15, -4.15e-14);
        bmat(2, 2) = Complex(93.2125 + 5.6e-10, 3.31e-12);
        fmat(0, 0) = Complex(0.25 * beta, 0.0);
        fmat(0, 1) = Complex(0.50 * beta, 0.0);
        fmat(0, 2) = Complex(0.25 * beta, 0.0);
        const ThermalGWTransform transform(beta, {1.0e-3, 0.5 * beta, beta - 1.0e-3},
                                           {-76696, 0, 76696}, {0}, bmat, fmat);
        const auto freqs = transform.get_bosonic_frequencies_ha();
        const auto b_idx = transform.get_bosonic_indices();

        BlacsCtxtHandler blacs(comm.comm);
        blacs.init();
        blacs.set_square_grid();
        ArrayDesc desc(blacs);
        desc.init_square_blk(4, 4, 0, 0);

        WcFrequency wc;
        const auto q0 = pbc1.klist_full.front();
        // Realistic R-space scales (~25 Ha^-1 after 1/N_q averaging) with ~2.5e-11i (~1e-12 *
        // max|Re|) q-star RSH/mesh symmetry-unfolding residual at m=0 and ~1e-11i dielectric-
        // inversion residual persisting at |m|=76696 where Re(Wc) ~ 1e-6.
        const std::array<double, 4> diag_lo{{-25.0, -18.0, -6.0, -4.0}};
        const std::array<double, 4> diag_hi{{-1.2e-6, -8.0e-7, -5.0e-8, -3.0e-8}};
        for (std::size_t m = 0; m < freqs.size(); ++m)
        {
            if (b_idx[m] < 0) continue;  // positive_even_only = true
            Matz mat(desc.m_loc(), desc.n_loc(), COL);
            const bool hi = (b_idx[m] > 0);
            for (int j = 0; j < desc.n_loc(); ++j)
            {
                const int gc = desc.indx_l2g_c(j);
                for (int i = 0; i < desc.m_loc(); ++i)
                {
                    const int gr = desc.indx_l2g_r(i);
                    if (gr == gc)
                    {
                        mat(i, j) = Complex(hi ? diag_hi[static_cast<std::size_t>(gr)]
                                               : diag_lo[static_cast<std::size_t>(gr)],
                                            hi ? 1.0e-11 : 2.5e-11);
                    }
                    else
                    {
                        // Off-diagonal Ni-O block (sole resident data on BLACS ranks (0,1) & (1,0))
                        // vanishes by crystal symmetry up to ~1.5e-11 unfolding/cancellation noise.
                        const double sgn = (gr < gc) ? 1.0 : -1.0;
                        mat(i, j) =
                            hi ? Complex(8.0e-12 * sgn, -1.0e-11 * sgn)
                               : Complex(1.4e-11 * sgn, 1.8e-11 * sgn);
                    }
                }
            }
            wc[freqs[m]].emplace(q0, std::move(mat));
        }
        std::size_t groups_seen = 0;
        thermal_Wc_freq_q_to_tau_R_stream_grouped(
            comm, wc, pbc1, transform, pbc1.Rlist,
            [&](const std::vector<std::size_t>&, bool all_real,
                std::map<Vector3_Order<int>, Matz>&&)
            {
                require(all_real,
                        "2D-BLACS sparse-ir metallic Wc failed real-slice certification");
                ++groups_seen;
            },
            true, &desc);
        require(groups_seen == 2,
                "2D-BLACS sparse-ir metallic Wc failed to pair KMS mirror slices");
    }
}

void check_unfolded_rlist_preserves_bvk_values(const MpiCommHandler& comm)
{
    const auto pbc = make_pbc(2, 2, 2);
    const auto transform = make_transform();
    const auto wc = make_samples(pbc, transform, comm.myid, 2, 3, COL, true);
    const auto reference = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);
    const auto unfolded_grid = build_tetrahedron_unfolded_grid(pbc.period, {3, 3, 3});
    const auto unfolded =
        thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform, unfolded_grid.Rlist);

    for (const auto& time : transform.get_times())
    {
        const auto& expanded_blocks = unfolded.at(time);
        require(expanded_blocks.size() == unfolded_grid.Rlist.size(),
                "unfolded Wc transform dropped a real-space image");
        for (const auto& r : pbc.Rlist)
        {
            const auto& actual = expanded_blocks.at(r);
            const auto& expected = reference.at(time).at(r);
            for (std::size_t element = 0; element < actual.size(); ++element)
                close(actual.ptr()[element], expected.ptr()[element]);
        }
        for (const auto& r : unfolded_grid.Rlist)
        {
            const auto& block = expanded_blocks.at(r);
            for (std::size_t element = 0; element < block.size(); ++element)
                require(std::isfinite(block.ptr()[element].real()) &&
                            std::isfinite(block.ptr()[element].imag()),
                        "unfolded Wc transform produced a nonfinite image");
        }
    }
}

void check_tetra_q2r_diagnostic(const MpiCommHandler& comm)
{
    auto pbc = make_pbc(2, 2, 2);
    for (const auto& q : pbc.klist_full) pbc.kfrac_list_full.push_back(pbc.latvec * q);
    const auto transform = ThermalGWTransform::from_quadrature(
        2.0, {0.4}, {1.0}, {0}, {0});
    WcFrequency wc;
    for (const auto& q : pbc.klist_full)
    {
        const auto qfrac = pbc.latvec * q;
        Matz matrix(1, 1, ROW);
        matrix(0, 0) = 0.7 + 0.31 * qfrac.x * qfrac.x + 0.17 * qfrac.y * qfrac.z;
        wc[0.0].emplace(q, std::move(matrix));
    }

    global::dev_opts.tetra_q2r_diag = false;
    const auto uniform = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);
    global::dev_opts.tetra_q2r_diag = true;
    const auto tetra = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);

    const Vector3_Order<int> gamma_r{0, 0, 0};
    require(std::isfinite(tetra.at(0.4).at(gamma_r)(0, 0).real()) &&
                std::isfinite(tetra.at(0.4).at(gamma_r)(0, 0).imag()),
            "tetra q->R diagnostic produced a nonfinite Gamma-R value");
    const auto nonzero_iter = std::find_if(
        pbc.Rlist.cbegin(), pbc.Rlist.cend(), [](const auto& r) { return r != Vector3_Order<int>{0, 0, 0}; });
    require(nonzero_iter != pbc.Rlist.cend(), "tetra diagnostic needs a nonzero R point");
    const auto& nonzero_r = *nonzero_iter;
    require(std::abs(tetra.at(0.4).at(nonzero_r)(0, 0) - uniform.at(0.4).at(nonzero_r)(0, 0)) >
                1.0e-8,
            "tetra q->R diagnostic did not change the nonzero-R quadrature");

    // A metallic static Gamma sample is a Gamma-cell average, not a nodal value.
    // With all other q samples zero, a corrected transform must keep the average as
    // a single Gamma-cell contribution instead of spreading it through adjacent tetrahedra.
    WcFrequency gamma_cell_average;
    for (const auto& q : pbc.klist_full)
    {
        Matz matrix(1, 1, ROW);
        matrix(0, 0) = q == Vector3_Order<double>{0.0, 0.0, 0.0} ? 1.0 : 0.0;
        gamma_cell_average[0.0].emplace(q, std::move(matrix));
    }
    global::dev_opts.tetra_gamma_cell_average = false;
    const auto naive_gamma = thermal_Wc_freq_q_to_tau_R(comm, gamma_cell_average, pbc, transform);
    global::dev_opts.tetra_gamma_cell_average = true;
    const auto corrected_gamma =
        thermal_Wc_freq_q_to_tau_R(comm, gamma_cell_average, pbc, transform);
    close(corrected_gamma.at(0.4).at(nonzero_r)(0, 0),
          Complex(gamma_cell_fourier_moment(pbc, nonzero_r) /
                      static_cast<double>(pbc.klist_full.size()) /
                      transform.get_beta_ha_inv(),
                  0.0));
    require(std::abs(naive_gamma.at(0.4).at(nonzero_r)(0, 0) -
                    corrected_gamma.at(0.4).at(nonzero_r)(0, 0)) >
                1.0e-8,
            "Gamma-cell average was still treated as an ordinary tetrahedron vertex");

    global::dev_opts.tetra_gamma_cell_average = false;
    auto streamed_input = wc;
    std::map<Vector3_Order<int>, Matz> streamed;
    thermal_Wc_freq_q_to_tau_R_stream(
        comm, streamed_input, pbc, transform,
        [&](std::size_t index, double time, std::map<Vector3_Order<int>, Matz>&& value)
        {
            require(index == 0 && time == 0.4, "tetra stream callback metadata changed");
            streamed = std::move(value);
        });
    close(streamed.at(nonzero_r)(0, 0), tetra.at(0.4).at(nonzero_r)(0, 0));
    require(streamed_input.empty(), "tetra stream did not consume q-space samples");
    global::dev_opts.tetra_q2r_diag = false;
    global::dev_opts.tetra_gamma_cell_average = false;
}

void check_tetra_q2r_matches_high_order_reference(const MpiCommHandler& comm)
{
    auto pbc = make_pbc(2, 2, 2);
    for (const auto& q : pbc.klist_full) pbc.kfrac_list_full.push_back(pbc.latvec * q);
    const auto transform = ThermalGWTransform::from_quadrature(2.0, {0.4}, {1.0}, {0}, {0});
    WcFrequency wc;
    std::vector<Complex> nodal_values;
    nodal_values.reserve(pbc.klist_full.size());
    for (const auto& q : pbc.klist_full)
    {
        const auto qfrac = pbc.latvec * q;
        const Complex value{0.7 + 0.31 * qfrac.x * qfrac.x + 0.17 * qfrac.y * qfrac.z,
                            -0.23 + 0.29 * qfrac.x - 0.11 * qfrac.y * qfrac.z};
        nodal_values.push_back(value);
        Matz matrix(1, 1, ROW);
        matrix(0, 0) = value;
        wc[0.0].emplace(q, std::move(matrix));
    }
    const auto expected = high_order_tetra_q_to_r_reference(pbc, nodal_values);

    global::dev_opts.tetra_q2r_diag = true;
    global::dev_opts.tetra_gamma_cell_average = false;
    const auto tetra = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);
    for (const auto& r : pbc.Rlist)
        close(tetra.at(0.4).at(r)(0, 0), expected.at(r) / transform.get_beta_ha_inv());
    global::dev_opts.tetra_q2r_diag = false;
}

void check_batch_boundaries(const MpiCommHandler& comm, MAJOR major, bool empty_owner = false)
{
    auto pbc = make_pbc(5, 13, 1);
    // Permute q and R independently, crossing the 64-R tile with a one-R tail.
    std::rotate(pbc.klist_full.begin(), pbc.klist_full.begin() + 7, pbc.klist_full.end());
    std::rotate(pbc.Rlist.begin(), pbc.Rlist.begin() + 19, pbc.Rlist.end());
    // With 65 q, 5 B modes and 3 times, an 8 MiB/64-R slab holds 811 entries.
    // 17*97 = 1649 covers two complete element batches and a 27-entry tail.
    const std::vector<std::size_t> elements{0, 1, 810, 811, 812, 1621, 1622, 1623, 1647, 1648};
    const bool empty = empty_owner && comm.myid == comm.nprocs - 1;
    const int rows = empty && major == ROW ? 0 : 17;
    const int cols = empty && major == COL ? 0 : 97;
    check_success(comm, major, rows, cols, pbc, false, elements);
}

using Mutation = std::function<void(WcFrequency&, PeriodicBoundaryData&)>;

void check_rejection(const MpiCommHandler& comm, const Mutation& mutate, bool empty_rank = false)
{
    auto pbc = make_pbc();
    const auto transform = make_transform();
    const bool bad_rank = comm.myid == comm.nprocs - 1;
    auto wc = make_samples(pbc, transform, comm.myid, bad_rank && empty_rank ? 0 : 2, 3, COL);
    if (bad_rank) mutate(wc, pbc);
    bool rejected = false;
    try
    {
        thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    int count = rejected ? 1 : 0;
    comm.allreduce(MPI_IN_PLACE, &count, 1, MPI_SUM);
    require(count == comm.nprocs, "malformed rank-local input was not rejected on EVERY rank");
}

void check_overflow(const MpiCommHandler& comm, bool spatial, bool empty_rank = false)
{
    auto pbc = make_pbc(!spatial);
    ComplexMatrix b(1, 1), f(1, 1);
    b(0, 0) = spatial ? 1.0 : std::numeric_limits<double>::max();
    const ThermalGWTransform transform(2.0, {1.0}, {0}, {0}, b, f);
    const bool empty = empty_rank && comm.myid == comm.nprocs - 1;
    auto wc = make_samples(pbc, transform, comm.myid, empty ? 0 : 1, 1, ROW);
    for (auto& [frequency, qmap] : wc)
        for (auto& [q, matrix] : qmap)
            if (matrix.size()) matrix(0, 0) = comm.myid == comm.nprocs - 1 ? 2.0 : 0.0;
    if (spatial && comm.myid == comm.nprocs - 1)
    {
        pbc.latvec.e11 = std::numeric_limits<double>::max();
        auto node = wc.begin()->second.extract(pbc.klist_full.front());
        pbc.klist_full.front().x = std::numeric_limits<double>::max();
        node.key() = pbc.klist_full.front();
        wc.begin()->second.insert(std::move(node));
    }
    const auto before = snapshot(wc);
    bool rejected = false;
    try
    {
        thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);
    }
    catch (const std::exception&)
    {
        rejected = true;
    }
    int count = rejected ? 1 : 0;
    comm.allreduce(MPI_IN_PLACE, &count, 1, MPI_SUM);
    require(count == comm.nprocs, "rank-local nonfinite arithmetic not rejected collectively");
    unchanged(wc, before);
}
}  // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    const MpiCommHandler comm(MPI_COMM_WORLD, true);
    using Test = std::pair<std::string, std::function<void()>>;
    std::vector<Test> tests{
        {"independent rectangular B full complex sum ROW", [&] { check_success(comm, ROW); }},
        {"independent rectangular B full complex sum COL", [&] { check_success(comm, COL); }},
        {"different local shapes with common storage order",
         [&] { check_success(comm, COL, 2 + comm.myid, 3); }},
        {"singleton Gamma still applies B and owns storage",
         [&] { check_success(comm, COL, 3, 3, make_pbc(true)); }},
        {"quadrature beta normalization and signed phases",
         [&] { check_success(comm, ROW, 2, 3, make_pbc(), true); }},
        {"multiple bounded element batches", [&] { check_success(comm, COL, 65, 129); }},
        {"exactly 64 R with full-element scalar oracle",
         [&] { check_success(comm, ROW, 2, 3, make_pbc(4, 4, 4)); }},
        {"non-Hermitian square matrices across R tiles",
         [&] { check_success(comm, COL, 3, 3, make_pbc(5, 13, 1)); }},
        {"65 R and multiple element tails ROW", [&] { check_batch_boundaries(comm, ROW); }},
        {"65 R and multiple element tails COL", [&] { check_batch_boundaries(comm, COL); }},
        {"tiled transform with zero-row owner", [&] { check_batch_boundaries(comm, ROW, true); }},
        {"tiled transform with zero-column owner",
         [&] { check_batch_boundaries(comm, COL, true); }},
        {"zero local rows retain keys",
         [&] { check_success(comm, ROW, comm.myid == comm.nprocs - 1 ? 0 : 2, 3); }},
        {"zero local columns retain keys",
         [&] { check_success(comm, COL, 2, comm.myid == comm.nprocs - 1 ? 0 : 3); }},
        {"all ranks zero local size", [&] { check_success(comm, COL, 0, 0); }},
        {"streaming time transform matches resident transform",
         [&] { check_stream_matches_full(comm); }},
        {"grouped streaming even-folding and asymmetric fallback",
         [&] { check_grouped_stream_even_and_asymmetric(comm); }},
        {"unfolded R-list preserves BvK Wc values",
         [&] { check_unfolded_rlist_preserves_bvk_values(comm); }},
        {"periodic tetra q-to-R diagnostic",
         [&] { check_tetra_q2r_diagnostic(comm); }},
        {"tetra q-to-R matches independent high-order reference",
         [&] { check_tetra_q2r_matches_high_order_reference(comm); }},
        {"default zero matrix needs no backing storage",
         [&]
         {
             const auto pbc = make_pbc();
             const auto transform = make_transform();
             auto wc = make_samples(pbc, transform, comm.myid, 0, 0, ROW);
             for (auto& [frequency, qmap] : wc)
                 for (auto& [q, matrix] : qmap) matrix = Matz();
             const auto before = snapshot(wc);
             const auto output = thermal_Wc_freq_q_to_tau_R(comm, wc, pbc, transform);
             check_sum(output, wc, pbc, transform, 0, 0, ROW);
             unchanged(wc, before);
         }},
        {"collective rejection of rank-dependent storage order",
         [&]
         {
             if (comm.nprocs > 1)
                 check_rejection(comm,
                                 [](auto& wc, auto&)
                                 {
                                     for (auto& [frequency, qmap] : wc)
                                         for (auto& [q, matrix] : qmap) matrix = Matz(2, 3, ROW);
                                 });
         }},
        {"empty rank participates in collective storage order check",
         [&]
         {
             if (comm.nprocs > 1)
                 check_rejection(
                     comm,
                     [](auto& wc, auto&)
                     {
                         for (auto& [frequency, qmap] : wc)
                             for (auto& [q, matrix] : qmap) matrix = Matz(0, 3, ROW);
                     },
                     true);
         }},
        {"rank-local time arithmetic overflow", [&] { check_overflow(comm, false); }},
        {"rank-local spatial arithmetic overflow", [&] { check_overflow(comm, true); }},
        {"empty owner still rejects spatial arithmetic overflow",
         [&] { check_overflow(comm, true, true); }}};

    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::pair<std::string, Mutation>> invalid{
        {"empty frequency map", [](auto& wc, auto&) { wc.clear(); }},
        {"missing negative frequency", [](auto& wc, auto&) { wc.erase(wc.begin()); }},
        {"extra frequency", [](auto& wc, auto&) { wc.emplace(123.0, wc.begin()->second); }},
        {"inexact physical frequency",
         [](auto& wc, auto&)
         {
             auto node = wc.extract(wc.begin());
             node.key() = std::nextafter(node.key(), 0.0);
             wc.insert(std::move(node));
         }},
        {"nonfinite frequency",
         [=](auto& wc, auto&)
         {
             auto node = wc.extract(wc.begin());
             node.key() = inf;
             wc.insert(std::move(node));
         }},
        {"missing full q",
         [](auto& wc, auto&) { wc.begin()->second.erase(wc.begin()->second.begin()); }},
        {"empty q map", [](auto& wc, auto&) { wc.begin()->second.clear(); }},
        {"extra q",
         [](auto& wc, auto&) {
             wc.begin()->second.emplace(Vector3_Order<double>{4.0, 5.0, 6.0}, Matz(2, 3, COL));
         }},
        {"wrong q with unchanged count",
         [](auto& wc, auto&)
         {
             auto node = wc.begin()->second.extract(wc.begin()->second.begin());
             node.key().x += 0.123;
             wc.begin()->second.insert(std::move(node));
         }},
        {"nonfinite q key",
         [=](auto& wc, auto&)
         {
             auto node = wc.begin()->second.extract(wc.begin()->second.begin());
             node.key().x = inf;
             wc.begin()->second.insert(std::move(node));
         }},
        {"shape mismatch",
         [](auto& wc, auto&) { wc.begin()->second.begin()->second = Matz(3, 2, COL); }},
        {"major mismatch",
         [](auto& wc, auto&) { wc.begin()->second.begin()->second = Matz(2, 3, ROW); }},
        {"invalid AUTO storage order",
         [](auto& wc, auto&) { wc.begin()->second.begin()->second = Matz(2, 3, AUTO); }},
        {"null nonempty storage", [](auto& wc, auto&)
         { wc.begin()->second.begin()->second = Matz(2, 3, Matz::container_t{}, COL); }},
        {"short backing storage",
         [](auto& wc, auto&) { wc.begin()->second.begin()->second.sptr()->resize(5); }},
        {"oversized backing storage",
         [](auto& wc, auto&) { wc.begin()->second.begin()->second.sptr()->resize(7); }},
        {"nonfinite real matrix value",
         [=](auto& wc, auto&) { wc.begin()->second.begin()->second(1, 2) = Complex(nan, 0.0); }},
        {"nonfinite imaginary matrix value",
         [=](auto& wc, auto&) { wc.begin()->second.begin()->second(1, 0) = Complex(0.0, inf); }},
        {"nonfinite lattice", [=](auto&, auto& pbc) { pbc.latvec.e23 = nan; }},
        {"empty full q metadata", [](auto&, auto& pbc) { pbc.klist_full.clear(); }},
        {"incomplete full q metadata", [](auto&, auto& pbc) { pbc.klist_full.pop_back(); }},
        {"duplicate full q metadata",
         [](auto&, auto& pbc) { pbc.klist_full[0] = pbc.klist_full[1]; }},
        {"nonfinite full q metadata", [=](auto&, auto& pbc) { pbc.klist_full[0].z = nan; }},
        {"empty R metadata", [](auto&, auto& pbc) { pbc.Rlist.clear(); }},
        {"incomplete R metadata", [](auto&, auto& pbc) { pbc.Rlist.pop_back(); }},
        {"duplicate R metadata", [](auto&, auto& pbc) { pbc.Rlist[0] = pbc.Rlist[1]; }},
        {"out of grid R", [](auto&, auto& pbc) { pbc.Rlist[0].x += pbc.period.x; }},
        {"invalid period", [](auto&, auto& pbc) { pbc.period.x = 0; }},
        {"overflowing period product", [](auto&, auto& pbc) {
             pbc.period = {std::numeric_limits<int>::max(), 2, 2};
         }}};
    for (const auto& item : invalid)
    {
        const auto& name = item.first;
        const auto mutate = item.second;
        tests.emplace_back("collective rejection: " + name,
                           [&, mutate] { check_rejection(comm, mutate); });
    }
    tests.emplace_back("zero-local-size rank still rejects missing q",
                       [&]
                       {
                           check_rejection(
                               comm, [](auto& wc, auto&) { wc.begin()->second.clear(); }, true);
                       });
    tests.emplace_back("zero-local-size rank still rejects missing frequency",
                       [&]
                       {
                           check_rejection(
                               comm, [](auto& wc, auto&) { wc.erase(wc.begin()); }, true);
                       });

    int failures = 0;
    for (const auto& [name, test] : tests)
    {
        int failed = 0;
        try
        {
            test();
        }
        catch (const std::exception& error)
        {
            failed = 1;
            std::cerr << "rank " << comm.myid << " FAIL " << name << ": " << error.what() << '\n';
        }
        comm.allreduce(MPI_IN_PLACE, &failed, 1, MPI_MAX);
        failures += failed;
        if (!failed && comm.is_root()) std::cout << "PASS " << name << '\n';
    }
    if (comm.is_root())
        std::cout << tests.size() - failures << '/' << tests.size() << " groups passed on "
                  << comm.nprocs << " rank(s)\n";
    MPI_Finalize();
    return failures == 0 ? 0 : 1;
}

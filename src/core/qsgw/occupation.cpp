#include "occupation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../thermal_occupation.h"

namespace librpa_int
{
namespace qsgw
{

namespace
{

struct State
{
    double energy;
    double capacity;
    int spin;
    int kpoint;
    int band;
};

void validate_same_layout(const MeanField& live, const MeanField& reference)
{
    if (!live.initialized() || !reference.initialized())
    {
        throw std::invalid_argument("QSGW occupation mean fields must be initialized");
    }
    if (live.get_n_spins() != reference.get_n_spins() ||
        live.get_n_kpoints() != reference.get_n_kpoints() ||
        live.get_n_bands() != reference.get_n_bands() ||
        live.get_n_spinor() != reference.get_n_spinor())
    {
        throw std::invalid_argument("QSGW live and reference mean-field layouts differ");
    }
}

double state_capacity_factor(const MeanField& meanfield)
{
    return 2.0 /
           static_cast<double>(meanfield.get_n_spins() * meanfield.get_n_spinor());
}

void validate_kpoint_weights(const MeanField& meanfield,
                             const std::vector<double>& kpoint_weights,
                             const double tolerance)
{
    if (!meanfield.initialized())
    {
        throw std::invalid_argument("QSGW occupation mean field must be initialized");
    }
    if (!std::isfinite(tolerance) || !(tolerance > 0.0))
    {
        throw std::invalid_argument("QSGW occupation tolerance must be finite and positive");
    }
    if (kpoint_weights.size() !=
        static_cast<std::size_t>(meanfield.get_n_kpoints()))
    {
        throw std::invalid_argument("QSGW k-point weight count does not match mean field");
    }

    long double weight_sum = 0.0L;
    for (const double weight: kpoint_weights)
    {
        if (!std::isfinite(weight) || weight < 0.0)
        {
            throw std::invalid_argument(
                "QSGW k-point weights must be finite and nonnegative");
        }
        weight_sum += weight;
    }
    if (!std::isfinite(weight_sum) ||
        std::abs(weight_sum - 1.0) > tolerance)
    {
        throw std::invalid_argument("QSGW k-point weights must sum to one");
    }
}

} // namespace

void update_qsgw_band_occupations(MeanField& band, const MeanField& mesh)
{
    band.get_efermi() = mesh.get_efermi();
    const auto& fd = mesh.get_fermi_dirac_reference();
    if (!fd.enabled) return;
    band.set_fermi_dirac_reference(fd);
    for (int spin = 0; spin < band.get_n_spins(); ++spin)
        for (int k = 0; k < band.get_n_kpoints(); ++k)
            for (int b = 0; b < band.get_n_bands(); ++b)
                band.get_weight()[spin](k, b) = normalized_fermi_dirac_band_weight(
                    band.get_eigenvals()[spin](k, b), fd, band.get_n_kpoints());
}

double physical_electron_count(
    const MeanField& meanfield,
    const std::vector<double>& kpoint_weights,
    const double tolerance)
{
    validate_kpoint_weights(meanfield, kpoint_weights, tolerance);
    const double capacity_factor = state_capacity_factor(meanfield);

    long double result = 0.0L;
    for (int spin = 0; spin < meanfield.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < meanfield.get_n_kpoints(); ++kpoint)
        {
            const double state_capacity =
                capacity_factor * kpoint_weights[kpoint];
            for (int band = 0; band < meanfield.get_n_bands(); ++band)
            {
                const double stored_weight =
                    meanfield.get_weight()[spin](kpoint, band);
                if (!std::isfinite(stored_weight) ||
                    stored_weight < -tolerance ||
                    stored_weight > state_capacity + tolerance)
                {
                    throw std::invalid_argument(
                        "QSGW occupation exceeds the MeanField k-weighted state capacity");
                }
                result += stored_weight;
            }
        }
    }
    if (!std::isfinite(result))
    {
        throw std::invalid_argument("QSGW physical electron count is not finite");
    }
    return static_cast<double>(result);
}

OccupationResult analyze_qsgw_occupations(
    const MeanField& meanfield,
    const std::vector<double>& kpoint_weights,
    const double total_electrons,
    const OccupationSettings& settings)
{
    MeanField probe = meanfield;
    return update_qsgw_occupations(
        probe, meanfield, kpoint_weights, total_electrons, settings);
}

OccupationResult update_qsgw_occupations(
    MeanField& live_meanfield,
    const MeanField& reference_meanfield,
    const std::vector<double>& kpoint_weights,
    const double total_electrons,
    const OccupationSettings& settings)
{
    validate_same_layout(live_meanfield, reference_meanfield);
    if (&live_meanfield == &reference_meanfield)
    {
        throw std::invalid_argument(
            "QSGW live and immutable reference mean fields must not alias");
    }
    if (!std::isfinite(settings.temperature_kelvin) || settings.temperature_kelvin < 0.0 ||
        !std::isfinite(settings.kbt_ha) || settings.kbt_ha < 0.0)
    {
        throw std::invalid_argument(
            "QSGW occupation temperature and kbt_ha must be finite and nonnegative");
    }
    if (settings.temperature_kelvin > 0.0 && settings.kbt_ha > 0.0)
    {
        throw std::invalid_argument(
            "QSGW occupation settings must not specify both temperature_kelvin and kbt_ha");
    }
    constexpr double kBoltzmannHaPerKelvin = 3.166811563455607e-6;
    double kbt_ha = settings.kbt_ha > 0.0
                        ? settings.kbt_ha
                        : (settings.temperature_kelvin > 0.0
                               ? settings.temperature_kelvin * kBoltzmannHaPerKelvin
                               : 0.0);
    // Both replicated and k-owner Hartree trials inherit the same temperature.
    const auto& fd = reference_meanfield.get_fermi_dirac_reference();
    if (fd.enabled)
    {
        if (!std::isfinite(fd.kbt_ha) || fd.kbt_ha <= 0.0 ||
            (kbt_ha > 0.0 && std::abs(kbt_ha - fd.kbt_ha) > 1.0e-12 * fd.kbt_ha))
            throw std::invalid_argument("QSGW occupation temperature differs from FD reference");
        if (fd.max_occupation_per_band > 0.0 &&
            fd.max_occupation_per_band != state_capacity_factor(reference_meanfield))
            throw std::invalid_argument("QSGW FD state capacity differs from the spin layout");
        kbt_ha = fd.kbt_ha;
    }
    if (!std::isfinite(settings.degeneracy_tolerance_ha) ||
        !std::isfinite(settings.electron_tolerance) ||
        !(settings.degeneracy_tolerance_ha > 0.0) ||
        !(settings.electron_tolerance > 0.0))
    {
        throw std::invalid_argument("QSGW occupation tolerances must be finite and positive");
    }
    validate_kpoint_weights(
        live_meanfield, kpoint_weights, settings.electron_tolerance);

    const double capacity_factor = state_capacity_factor(reference_meanfield);
    const double reference_electrons = physical_electron_count(
        reference_meanfield, kpoint_weights, settings.electron_tolerance);
    long double total_capacity = 0.0L;
    std::vector<State> states;
    states.reserve(static_cast<std::size_t>(live_meanfield.get_n_spins()) *
                   live_meanfield.get_n_kpoints() * live_meanfield.get_n_bands());

    for (int spin = 0; spin < live_meanfield.get_n_spins(); ++spin)
    {
        for (int kpoint = 0; kpoint < live_meanfield.get_n_kpoints(); ++kpoint)
        {
            const double state_capacity =
                capacity_factor * kpoint_weights[kpoint];
            for (int band = 0; band < live_meanfield.get_n_bands(); ++band)
            {
                const double energy =
                    live_meanfield.get_eigenvals()[spin](kpoint, band);
                if (!std::isfinite(energy))
                {
                    throw std::invalid_argument(
                        "QSGW eigenvalues must be finite before occupation filling");
                }
                total_capacity += state_capacity;
                states.push_back(
                    {energy, state_capacity, spin, kpoint, band});
            }
        }
    }

    if (!std::isfinite(total_electrons) || total_electrons < 0.0 ||
        total_electrons > total_capacity + settings.electron_tolerance)
    {
        throw std::invalid_argument("QSGW target electron count is outside state capacity");
    }
    if (!std::isfinite(reference_electrons) || !std::isfinite(total_capacity))
    {
        throw std::invalid_argument(
            "QSGW reference electron count or state capacity is not finite");
    }
    if (std::abs(reference_electrons - total_electrons) > settings.electron_tolerance)
    {
        throw std::invalid_argument(
            "QSGW target electron count differs from immutable reference occupations");
    }

    std::sort(states.begin(), states.end(), [](const State& lhs, const State& rhs) {
        if (lhs.energy != rhs.energy)
        {
            return lhs.energy < rhs.energy;
        }
        if (lhs.spin != rhs.spin)
        {
            return lhs.spin < rhs.spin;
        }
        if (lhs.kpoint != rhs.kpoint)
        {
            return lhs.kpoint < rhs.kpoint;
        }
        return lhs.band < rhs.band;
    });

    auto updated_weights = live_meanfield.get_weight();
    for (auto& spin_weights: updated_weights)
    {
        spin_weights.zero_out();
    }

    OccupationResult result;
    if (kbt_ha > 0.0)
    {
        const auto electron_sum = [&](const double mu) -> long double {
            long double sum = 0.0L;
            for (const State& state : states)
            {
                if (state.capacity <= 0.0) continue;
                sum += static_cast<long double>(state.capacity) *
                       static_cast<long double>(fermi_dirac_occupation(state.energy - mu, kbt_ha));
            }
            return sum;
        };

        double mu = 0.0;
        if (total_electrons <= settings.electron_tolerance)
        {
            mu = states.front().energy - 50.0 * kbt_ha;
        }
        else if (static_cast<long double>(total_electrons) >=
                 total_capacity - static_cast<long double>(settings.electron_tolerance))
        {
            mu = states.back().energy + 50.0 * kbt_ha;
        }
        else
        {
            double lo = states.front().energy - 50.0 * kbt_ha;
            double hi = states.back().energy + 50.0 * kbt_ha;
            double span = std::max(1.0, hi - lo);
            for (int expand = 0; expand < 60 && electron_sum(lo) > total_electrons; ++expand)
            {
                lo -= span;
                span *= 2.0;
            }
            span = std::max(1.0, hi - lo);
            for (int expand = 0; expand < 60 && electron_sum(hi) < total_electrons; ++expand)
            {
                hi += span;
                span *= 2.0;
            }
            if (electron_sum(lo) > total_electrons + settings.electron_tolerance ||
                electron_sum(hi) < total_electrons - settings.electron_tolerance)
            {
                throw std::runtime_error(
                    "QSGW finite-temperature occupation solver failed to bracket chemical potential");
            }
            const long double target = static_cast<long double>(total_electrons);
            const long double tol =
                1.0e-14L * std::max(1.0L, std::abs(target));
            for (int iter = 0; iter < 200; ++iter)
            {
                mu = 0.5 * (lo + hi);
                const long double current = electron_sum(mu);
                if (std::abs(current - target) <= tol ||
                    (hi - lo) <= 4.0 * std::numeric_limits<double>::epsilon() *
                                     std::max({1.0, std::abs(lo), std::abs(hi)}))
                {
                    break;
                }
                if (current < target)
                {
                    lo = mu;
                }
                else
                {
                    hi = mu;
                }
            }
            mu = 0.5 * (lo + hi);
        }

        long double filled_electrons = 0.0L;
        double vbm = -std::numeric_limits<double>::infinity();
        double cbm = std::numeric_limits<double>::infinity();
        constexpr double kPartialTol = 1.0e-4;
        for (const State& state : states)
        {
            const double occ_frac =
                state.capacity > 0.0 ? fermi_dirac_occupation(state.energy - mu, kbt_ha) : 0.0;
            const double occupation = occ_frac * state.capacity;
            updated_weights[state.spin](state.kpoint, state.band) = occupation;
            filled_electrons += static_cast<long double>(occupation);
            if (state.capacity <= settings.electron_tolerance) continue;
            if (occ_frac >= 0.5)
            {
                vbm = std::max(vbm, state.energy);
            }
            else
            {
                cbm = std::min(cbm, state.energy);
            }
            if (occ_frac > kPartialTol && occ_frac < 1.0 - kPartialTol)
            {
                result.metallic = true;
            }
        }

        if (!std::isfinite(vbm)) vbm = states.front().energy;
        if (!std::isfinite(cbm)) cbm = states.back().energy;
        result.chemical_potential = mu;
        result.vbm = vbm;
        result.cbm = cbm;
        const double manifold_gap = cbm - vbm;
        if (manifold_gap <= settings.degeneracy_tolerance_ha)
        {
            result.metallic = true;
        }
        result.gap = result.metallic ? 0.0 : manifold_gap;
        result.electron_count = static_cast<double>(filled_electrons);
        const double charge_tol =
            std::max(settings.electron_tolerance, 1.0e-12 * std::max(1.0, std::abs(total_electrons)));
        if (std::abs(result.electron_count - total_electrons) > charge_tol)
        {
            throw std::runtime_error("QSGW updated finite-temperature occupations do not conserve charge");
        }
    }
    else
    {
        // On dense meshes the same charge is accumulated in two different orders.
        // Keep the filling ledger in extended precision, rather than weakening the
        // absolute charge tolerance to accommodate order-dependent roundoff.
        long double remaining = total_electrons;
        for (std::size_t begin = 0; begin < states.size();)
        {
            std::size_t end = begin + 1;
            while (end < states.size() &&
                   std::abs(states[end].energy - states[begin].energy) <=
                       settings.degeneracy_tolerance_ha)
            {
                ++end;
            }

            long double group_capacity = 0.0L;
            for (std::size_t index = begin; index < end; ++index)
            {
                group_capacity += states[index].capacity;
            }
            const double fraction =
                group_capacity > 0.0L
                    ? static_cast<double>(std::clamp(remaining / group_capacity, 0.0L, 1.0L))
                    : 0.0;
            for (std::size_t index = begin; index < end; ++index)
            {
                const State& state = states[index];
                updated_weights[state.spin](state.kpoint, state.band) =
                    fraction * state.capacity;
            }
            remaining -= fraction * group_capacity;
            if (remaining < settings.electron_tolerance)
            {
                remaining = 0.0;
            }
            begin = end;
        }
        if (remaining > settings.electron_tolerance)
        {
            throw std::runtime_error("QSGW global occupation filling did not conserve charge");
        }

        long double filled_electrons = 0.0L;
        double filling_vbm = -std::numeric_limits<double>::infinity();
        double filling_cbm = std::numeric_limits<double>::infinity();
        double lowest_active_energy = std::numeric_limits<double>::infinity();
        double highest_active_energy = -std::numeric_limits<double>::infinity();
        for (const State& state: states)
        {
            const double occupation =
                updated_weights[state.spin](state.kpoint, state.band);
            filled_electrons += occupation;
            if (state.capacity <= settings.electron_tolerance)
            {
                continue;
            }
            lowest_active_energy = std::min(lowest_active_energy, state.energy);
            highest_active_energy = std::max(highest_active_energy, state.energy);
            if (occupation > settings.electron_tolerance)
            {
                filling_vbm = std::max(filling_vbm, state.energy);
            }
            if (occupation < state.capacity - settings.electron_tolerance)
            {
                filling_cbm = std::min(filling_cbm, state.energy);
            }
            if (occupation > settings.electron_tolerance &&
                occupation < state.capacity - settings.electron_tolerance)
            {
                result.metallic = true;
            }
        }

        if (!std::isfinite(filling_vbm))
        {
            filling_vbm = std::isfinite(lowest_active_energy)
                               ? lowest_active_energy
                               : states.front().energy;
        }
        if (!std::isfinite(filling_cbm))
        {
            filling_cbm = std::isfinite(highest_active_energy)
                               ? highest_active_energy
                               : states.back().energy;
        }
        result.chemical_potential =
            0.5 * (filling_vbm + filling_cbm);

        result.vbm = -std::numeric_limits<double>::infinity();
        result.cbm = std::numeric_limits<double>::infinity();
        for (const State& state: states)
        {
            const double reference_occupation =
                reference_meanfield.get_weight()[state.spin](
                    state.kpoint, state.band);
            if (reference_occupation > settings.electron_tolerance)
            {
                result.vbm = std::max(result.vbm, state.energy);
            }
            if (reference_occupation <
                state.capacity - settings.electron_tolerance)
            {
                result.cbm = std::min(result.cbm, state.energy);
            }
            if (reference_occupation > settings.electron_tolerance &&
                reference_occupation <
                    state.capacity - settings.electron_tolerance)
            {
                result.metallic = true;
            }
        }
        if (!std::isfinite(result.vbm)) result.vbm = filling_vbm;
        if (!std::isfinite(result.cbm)) result.cbm = filling_cbm;
        const double manifold_gap = result.cbm - result.vbm;
        if (manifold_gap <= settings.degeneracy_tolerance_ha)
        {
            result.metallic = true;
        }
        result.gap = result.metallic ? 0.0 : manifold_gap;

        result.electron_count = static_cast<double>(filled_electrons);
        if (std::abs(result.electron_count - total_electrons) >
            settings.electron_tolerance)
        {
            throw std::runtime_error("QSGW updated occupations do not conserve charge");
        }
    }

    live_meanfield.get_weight() = std::move(updated_weights);
    live_meanfield.get_efermi() = result.chemical_potential;
    if (fd.enabled)
    {
        auto fd_ref = fd;
        fd_ref.chemical_potential_ha = result.chemical_potential;
        live_meanfield.set_fermi_dirac_reference(fd_ref);
    }
    return result;
}

} // namespace qsgw
} // namespace librpa_int

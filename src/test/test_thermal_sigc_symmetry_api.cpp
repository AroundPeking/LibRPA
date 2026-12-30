#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include "../utils/dev_options.h"
#include "../api/dataset_helper.h"
#include "../api/instance_manager.h"
#include "../core/meanfield_mpi.h"
#include "librpa.hpp"

namespace
{
using namespace librpa_int;
using Z = std::complex<double>;

struct ScopedDevOption
{
    bool &field;
    bool prev;
    ScopedDevOption(bool &f, const bool value) : field(f), prev(f) { field = value; }
    ~ScopedDevOption() { field = prev; }
};

std::vector<Z> run(bool device, int symmetry_flags, int nk, bool ibz_input = false,
                  bool irreducible_outputs = false,
                  LibrpaParallelRouting routing = LIBRPA_ROUTING_LIBRI,
                  bool break_tr_complex = false)
{
    librpa::Handler h(MPI_COMM_WORLD);
    const auto ds = api::get_dataset_instance(h);
    const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
    const double pi = std::acos(-1.0);
    const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
    h.set_latvec_and_G(lattice, reciprocal);
    h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
    h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
    h.set_ao_basis_aux({1, 1}, {{0}, {0}});
    h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                           LIBRPA_RSH_COEFF_1_M);
    const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
    const double translations[]{0, 0, 0, 1, 0, 0};
    h.set_symmetry_operations(2, 1, rotations, translations);
    std::vector<int> loaded_full_indices;
    if (ibz_input)
    {
        if (nk != 3)
            throw std::runtime_error("IBZ thermal GW test requires the three-point mesh");
        loaded_full_indices = {0, 1};
    }
    else
    {
        for (int ik = 0; ik < nk; ++ik) loaded_full_indices.push_back(ik);
    }
    const int n_loaded_kpoints = static_cast<int>(loaded_full_indices.size());
    std::vector<double> kpoints, energies, occupations, kweights;
    constexpr double BETA = 8, MU = 0.1;
    for (const int ik_full : loaded_full_indices)
    {
        kpoints.insert(kpoints.end(), {2 * pi * ik_full / (4 * nk), 0, 0});
        const double weight = 1.0 / nk;
        kweights.push_back(ibz_input && ik_full == 1 ? 2 * weight : weight);
        // librpa_set_wg_ekb_efermi divides wg by nkpts; for IBZ supply N_IBZ * weight_k * f_i.
        const double occ_scale = ibz_input ? n_loaded_kpoints * kweights.back() : 1.0;
        for (double e : {-0.2, 0.4})
        {
            energies.push_back(e + 0.03 * std::cos(2 * pi * ik_full / nk));
            occupations.push_back(occ_scale * 2.0 / (1 + std::exp(BETA * (energies.back() - MU))));
        }
    }
    if (ibz_input)
        h.set_kgrids_kvec(nk, 1, 1, kpoints, kweights);
    else
        h.set_kgrids_kvec(nk, 1, 1, kpoints);
    if (ibz_input && (ds->pbc.klist.size() != 2 || ds->pbc.klist_full.size() != 3))
        throw std::runtime_error("IBZ k-grid input did not retain the complete BvK mesh");
    h.set_scf_dimension(1, n_loaded_kpoints, 2, 2);
    h.set_wg_ekb_efermi(1, n_loaded_kpoints, 2, occupations.data(), energies.data(), MU);
    h.set_fermi_dirac_reference(1 / BETA, MU, 2, 1e-12);
    const double a = 1 / std::sqrt(2.0);
    const Z orbitals_real[]{a, a, -a, a};
    const Z phase = std::polar(1.0, 0.43);
    const Z orbitals_cplx[]{a, a * phase, -a * std::conj(phase), a};
    for (int ik = 0; ik < n_loaded_kpoints; ++ik)
        h.set_wfc_packed(0, ik, 2, 2, break_tr_complex ? orbitals_cplx : orbitals_real);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
    {
        const int r[]{0, 0, 0};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
            {
                const double c = i == j ? 0.2 : 0.035;
                h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                if (j < i) continue;
                const Z full = i == j ? 0.7 : 0.08;
                const Z cut = i == j ? 0.5 : 0.04;
                for (int ik = 0; ik < n_loaded_kpoints; ++ik)
                {
                    const double scale =
                        1 + 0.2 * std::cos(2 * pi * loaded_full_indices[ik] / nk);
                    const Z v = full * scale, vc = cut * scale;
                    h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                    h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                }
            }
    }
    const std::vector<double> times{1, 3, 5, 7}, weights(4, 2);
    const std::vector<int> bosons{0, 1, -1, 2, -2}, fermions{0, -1, 1, -2, 2, -3, 3, -4};
    const auto transform =
        ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
    const auto b = transform.copy_bosonic_frequency_to_time();
    const auto f = transform.copy_fermionic_time_to_frequency();
    std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
    for (int i = 0; i < b.size; ++i)
    {
        br[i] = b.c[i].real();
        bi[i] = b.c[i].imag();
    }
    for (int i = 0; i < f.size; ++i)
    {
        fr[i] = f.c[i].real();
        fi[i] = f.c[i].imag();
    }
    h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10, 4, 5, 8, times.data(), bosons.data(),
                                   fermions.data(), br.data(), bi.data(), fr.data(), fi.data());
    librpa::Options opts;
    opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.parallel_routing = routing;
    opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
    opts.nfreq = 3;
    opts.ntau = 4;
    opts.use_symmetry_exx = symmetry_flags & 1 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_rpa = symmetry_flags & 2 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_gw = symmetry_flags & 4 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
    opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
    opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
    opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
    opts.libri_exx_threshold_C = opts.libri_exx_threshold_D = opts.libri_exx_threshold_V = 0;
    h.build_g0w0_sigma(opts);
    if (nk == 3 && (symmetry_flags & 2) && ds->p_chi0->qpoint_view().representatives.size() != 2)
        throw std::runtime_error("q symmetry test did not reduce three q points to two");
    ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
    std::vector<int> iks;
    if (irreducible_outputs && nk == 3)
        iks = {0, 1};
    else
        for (int ik = 0; ik < n_loaded_kpoints; ++ik) iks.push_back(ik);
    std::vector<Z> result;
    if (rank == 0)
        for (const int ik : iks)
            for (const auto &[frequency, diagonal] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                result.insert(result.end(), diagonal.begin(), diagonal.end());
    opts.n_params_anacon = 4;
    opts.option_qpe_solver = 2;
    const auto exx = h.get_exx_pot_kgrid(opts, 1, iks, 0, 2);
    const auto qp = h.get_g0w0_qpe_kgrid(
        opts, 1, iks, 0, 2, std::vector<double>(2 * iks.size(), 0), exx);
    if (rank == 0)
    {
        for (double energy : exx) result.push_back(energy);
        for (double energy : qp.eqp) result.push_back(energy);
    }
    return result;
}

#ifdef LIBRPA_USE_LIBGDLA
std::vector<double> run_qsgw(bool device, int symmetry_flags, bool ibz_input,
                             LibrpaParallelRouting routing)
{
    librpa::Handler h(MPI_COMM_WORLD);
    const auto ds = api::get_dataset_instance(h);
    const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
    const double pi = std::acos(-1.0);
    const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
    h.set_latvec_and_G(lattice, reciprocal);
    h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
    h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
    h.set_ao_basis_aux({1, 1}, {{0}, {0}});
    h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                           LIBRPA_RSH_COEFF_1_M);
    const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
    const double translations[]{0, 0, 0, 1, 0, 0};
    h.set_symmetry_operations(2, 1, rotations, translations);
    constexpr int nk = 3;
    const std::vector<int> loaded_full_indices = ibz_input ? std::vector<int>{0, 1}
                                                           : std::vector<int>{0, 1, 2};
    const int n_loaded_kpoints = static_cast<int>(loaded_full_indices.size());
    std::vector<double> kpoints, energies, occupations, kweights;
    constexpr double BETA = 8, MU = 0.1;
    for (const int ik_full : loaded_full_indices)
    {
        kpoints.insert(kpoints.end(), {2 * pi * ik_full / (4 * nk), 0, 0});
        const double weight = 1.0 / nk;
        kweights.push_back(ibz_input && ik_full == 1 ? 2 * weight : weight);
        const double occ_scale = ibz_input ? n_loaded_kpoints * kweights.back() : 1.0;
        for (double e : {-0.2, 0.4})
        {
            energies.push_back(e + 0.03 * std::cos(2 * pi * ik_full / nk));
            occupations.push_back(occ_scale * 2.0 / (1 + std::exp(BETA * (energies.back() - MU))));
        }
    }
    if (ibz_input)
        h.set_kgrids_kvec(nk, 1, 1, kpoints, kweights);
    else
        h.set_kgrids_kvec(nk, 1, 1, kpoints);
    h.set_scf_dimension(1, n_loaded_kpoints, 2, 2);
    h.set_wg_ekb_efermi(1, n_loaded_kpoints, 2, occupations.data(), energies.data(), MU);
    h.set_fermi_dirac_reference(1 / BETA, MU, 2, 1e-12);
    const double a = 1 / std::sqrt(2.0);
    const Z orbitals[]{a, a, -a, a};
    for (int ik = 0; ik < n_loaded_kpoints; ++ik) h.set_wfc_packed(0, ik, 2, 2, orbitals);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
    {
        const int r[]{0, 0, 0};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
            {
                const double c = i == j ? 0.2 : 0.035;
                h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                if (j < i) continue;
                const Z full = i == j ? 0.7 : 0.08;
                const Z cut = i == j ? 0.5 : 0.04;
                for (int ik = 0; ik < n_loaded_kpoints; ++ik)
                {
                    const double scale =
                        1 + 0.2 * std::cos(2 * pi * loaded_full_indices[ik] / nk);
                    const Z v = full * scale, vc = cut * scale;
                    h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                    h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                }
            }
    }
    const std::vector<double> times{1, 3, 5, 7}, weights(4, 2);
    const std::vector<int> bosons{0, 1, -1, 2, -2}, fermions{0, -1, 1, -2, 2, -3, 3, -4};
    const auto transform =
        ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
    const auto b = transform.copy_bosonic_frequency_to_time();
    const auto f = transform.copy_fermionic_time_to_frequency();
    std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
    for (int i = 0; i < b.size; ++i)
    {
        br[i] = b.c[i].real();
        bi[i] = b.c[i].imag();
    }
    for (int i = 0; i < f.size; ++i)
    {
        fr[i] = f.c[i].real();
        fi[i] = f.c[i].imag();
    }
    h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10, 4, 5, 8, times.data(), bosons.data(),
                                   fermions.data(), br.data(), bi.data(), fr.data(), fi.data());
    librpa::Options opts;
    opts.set_output_dir(".");
    opts.output_gw_sigc_mat_kf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rt = LIBRPA_SWITCH_OFF;
    opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.parallel_routing = routing;
    opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
    opts.nfreq = 3;
    opts.ntau = 4;
    opts.use_symmetry_exx = symmetry_flags & 1 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_rpa = symmetry_flags & 2 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_gw = symmetry_flags & 4 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
    opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
    opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
    opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
    opts.libri_exx_threshold_C = opts.libri_exx_threshold_D = opts.libri_exx_threshold_V = 0;
    opts.n_params_anacon = 4;
    opts.option_qpe_solver = 2;

    LibrpaQsgwControls controls;
    librpa_init_qsgw_controls(&controls);
    controls.min_iterations = 2;
    controls.max_iterations = 2;
    controls.mixer = "none";
    controls.velocity_mode = "reference";
    controls.restart_file = "none";
    controls.checkpoint_file = "none";
    controls.output_matrices = 0;
    controls.output_qp = 0;
    controls.export_hamiltonian = 0;
    controls.expand_ibz = 0;
    controls.update_hartree = 0;
    controls.hartree_inner = 0;

    auto task = h.create_qsgw_task(opts, controls);
    librpa_prepare_qsgw_task(task.get());
    const std::vector<double> zero_vxc(8, 0.0);
    std::vector<LibrpaQsgwMatrix> vxc_mats;
    vxc_mats.reserve(static_cast<std::size_t>(n_loaded_kpoints));
    for (int ik = 0; ik < n_loaded_kpoints; ++ik)
        vxc_mats.push_back({0, ik, 2, 1, zero_vxc.data()});
    LibrpaQsgwInput qin{};
    qin.n_vxc = static_cast<int>(vxc_mats.size());
    qin.vxc = vxc_mats.data();
    librpa_set_qsgw_input(task.get(), &qin);
    librpa_run_qsgw_task(task.get());

    std::vector<double> state;
    if (rank == 0)
    {
        const auto &ekb = ds->mf.get_eigenvals().at(0);
        for (int ik = 0; ik < ekb.nr; ++ik)
            for (int ib = 0; ib < ekb.nc; ++ib) state.push_back(ekb(ik, ib));
        state.push_back(ds->mf.get_efermi());
    }
    return state;
}
#endif

// Genuine complex spin-mixing SOC crystal (n_spins=1, n_spinor=2, 2 s-atoms, nk=3):
//   H(k) = e0(k) I_4 + t(k) tau_x (x) I_2 + s(k) tau_z (x) (n_hat . sigma)
// Verifies full-vs-reduced spinor real-space symmetry restore, IBZ k-star restore,
// LibGDLA routing, bosonic KMS folding (with and without TRS), and identity-sinvS shrink.
std::vector<Z> run_soc_g0w0(bool device, int symmetry_flags, bool ibz_input = false,
                            bool irreducible_outputs = false,
                            LibrpaParallelRouting routing = LIBRPA_ROUTING_LIBRI,
                            bool break_trs_magnetic = false,
                            bool identity_shrink = false)
{
    librpa::Handler h(MPI_COMM_WORLD);
    const auto ds = api::get_dataset_instance(h);
    const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
    const double pi = std::acos(-1.0);
    const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
    h.set_latvec_and_G(lattice, reciprocal);
    h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
    h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
    h.set_ao_basis_aux({1, 1}, {{0}, {0}});
    h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                           LIBRPA_RSH_COEFF_1_M);
    if (!break_trs_magnetic)
    {
        const int rotations[]{
            1, 0, 0, 0, 1, 0, 0, 0, 1,
           -1, 0, 0, 0,-1, 0, 0, 0,-1};
        const double translations[]{0, 0, 0, 1, 0, 0};
        h.set_symmetry_spin_operations(2, 1, rotations, translations, nullptr, nullptr, 2, 1);
    }

    constexpr int nk = 3;
    const std::vector<int> loaded_full_indices =
        ibz_input ? std::vector<int>{0, 1} : std::vector<int>{0, 1, 2};
    const int n_loaded_kpoints = static_cast<int>(loaded_full_indices.size());
    std::vector<double> kpoints, energies, occupations, kweights;
    constexpr double BETA = 8, MU = 0.1;
    const double theta = 0.9, phi = 0.7;
    const double ct = std::cos(0.5 * theta), st = std::sin(0.5 * theta);
    const Z eip = std::polar(1.0, phi), eim = std::conj(eip);

    std::vector<std::array<Z, 8>> wfc_ups(n_loaded_kpoints), wfc_dns(n_loaded_kpoints);
    for (int idx = 0; idx < n_loaded_kpoints; ++idx)
    {
        const int ik_full = loaded_full_indices[idx];
        const double kf = static_cast<double>(ik_full) / nk;
        kpoints.insert(kpoints.end(), {2 * pi * kf / 4.0, 0, 0});
        const double weight = 1.0 / nk;
        kweights.push_back(ibz_input && ik_full == 1 ? 2 * weight : weight);
        const double occ_scale = ibz_input ? n_loaded_kpoints * kweights.back() : 1.0;

        const double e0 = 0.1 + 0.03 * std::cos(2 * pi * kf);
        const double t = -0.30 - 0.04 * std::cos(2 * pi * kf);
        const double s = 0.14 * std::sin(2 * pi * kf);
        const double r = std::hypot(t, s);
        const double gp = std::atan2(t, s), gm = std::atan2(t, -s);
        const double bz = break_trs_magnetic ? (0.09 + 0.02 * std::sin(2 * pi * kf)) : 0.0;
        const double evals[4]{e0 - r + bz, e0 - r - bz, e0 + r + bz, e0 + r - bz};
        for (double e : evals)
        {
            energies.push_back(e);
            occupations.push_back(occ_scale * 1.0 / (1.0 + std::exp(BETA * (e - MU))));
        }
        const double orb[4][2]{
            {-std::sin(0.5 * gp), std::cos(0.5 * gp)},
            {-std::sin(0.5 * gm), std::cos(0.5 * gm)},
            {std::cos(0.5 * gp), std::sin(0.5 * gp)},
            {std::cos(0.5 * gm), std::sin(0.5 * gm)}};
        const Z sp_up[4]{ct, -eim * st, ct, -eim * st};
        const Z sp_dn[4]{eip * st, ct, eip * st, ct};
        for (int b = 0; b < 4; ++b)
            for (int ao = 0; ao < 2; ++ao)
            {
                wfc_ups[idx][b * 2 + ao] = orb[b][ao] * sp_up[b];
                wfc_dns[idx][b * 2 + ao] = orb[b][ao] * sp_dn[b];
            }
    }
    if (ibz_input)
        h.set_kgrids_kvec(nk, 1, 1, kpoints, kweights);
    else
        h.set_kgrids_kvec(nk, 1, 1, kpoints);
    h.set_scf_dimension(1, n_loaded_kpoints, 4, 2, 2);
    h.set_wg_ekb_efermi(1, n_loaded_kpoints, 4, occupations.data(), energies.data(), MU);
    h.set_fermi_dirac_reference(1 / BETA, MU, 1.0, 1e-12);
    for (int ik = 0; ik < n_loaded_kpoints; ++ik)
        h.set_wfc_spinor_packed(ik, 4, 2, wfc_ups[ik].data(), wfc_dns[ik].data());

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
    {
        const int r[]{0, 0, 0};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
            {
                const double c = i == j ? 0.2 : 0.035;
                h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                if (j < i) continue;
                const Z full = i == j ? 0.7 : 0.08;
                const Z cut = i == j ? 0.5 : 0.04;
                for (int ik = 0; ik < n_loaded_kpoints; ++ik)
                {
                    const double scale =
                        1 + 0.2 * std::cos(2 * pi * loaded_full_indices[ik] / nk);
                    const Z v = full * scale, vc = cut * scale;
                    h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                    h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                }
            }
    }
    const std::vector<double> times{1, 3, 5, 7}, weights(4, 2);
    const std::vector<int> bosons{0, 1, -1, 2, -2}, fermions{0, -1, 1, -2, 2, -3, 3, -4};
    const auto transform =
        ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
    const auto b = transform.copy_bosonic_frequency_to_time();
    const auto f = transform.copy_fermionic_time_to_frequency();
    std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
    for (int i = 0; i < b.size; ++i)
    {
        br[i] = b.c[i].real();
        bi[i] = b.c[i].imag();
    }
    for (int i = 0; i < f.size; ++i)
    {
        fr[i] = f.c[i].real();
        fi[i] = f.c[i].imag();
    }
    h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10, 4, 5, 8, times.data(), bosons.data(),
                                   fermions.data(), br.data(), bi.data(), fr.data(), fi.data());
    librpa::Options opts;
    opts.set_output_dir(".");
    opts.output_gw_sigc_mat_kf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rf = LIBRPA_SWITCH_OFF;
    opts.output_gw_sigc_mat_rt = LIBRPA_SWITCH_OFF;
    opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.parallel_routing = routing;
    opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
    opts.nfreq = 3;
    opts.ntau = 4;
    opts.use_symmetry_exx = symmetry_flags & 1 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_rpa = symmetry_flags & 2 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_symmetry_gw = symmetry_flags & 4 ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
    opts.use_shrink_abfs = opts.use_shrink_chi =
        identity_shrink ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
    if (identity_shrink)
    {
        h.set_ao_basis_aux_shrink({1, 1}, {{0}, {0}});
        ds->cs_data_shrink = ds->cs_data;
        for (const auto &q : ds->pbc.klist_full)
        {
            ComplexMatrix eye(2, 2);
            eye.zero_out();
            eye(0, 0) = Z(1.0, 0.0);
            eye(1, 1) = Z(1.0, 0.0);
            ds->sinvS[q] = eye;
        }
    }
    opts.replace_w_head = LIBRPA_SWITCH_OFF;
    opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
    opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
    opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
    opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G = opts.libri_g0w0_threshold_Wc = 0;
    opts.libri_exx_threshold_C = opts.libri_exx_threshold_D = opts.libri_exx_threshold_V = 0;
    h.build_g0w0_sigma(opts);
    ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
    const std::vector<int> iks = irreducible_outputs ? std::vector<int>{0, 1}
                                                     : std::vector<int>{0, 1, 2};
    std::vector<Z> result;
    if (rank == 0)
    {
        double max_sig = 0.0;
        for (const int ik : iks)
            for (const auto &[frequency, diagonal] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
            {
                for (const Z val : diagonal) max_sig = std::max(max_sig, std::abs(val));
                result.insert(result.end(), diagonal.begin(), diagonal.end());
            }
        if (max_sig < 1e-8)
            throw std::runtime_error("SOC symmetry test returned zero thermal self-energy");
    }
    opts.n_params_anacon = 4;
    opts.option_qpe_solver = 2;
    const auto exx = h.get_exx_pot_kgrid(opts, 1, iks, 0, 4);
    const auto qp =
        h.get_g0w0_qpe_kgrid(opts, 1, iks, 0, 4, std::vector<double>(4 * iks.size(), 0), exx);
    if (rank == 0)
    {
        for (double energy : exx) result.push_back(energy);
        for (double energy : qp.eqp) result.push_back(energy);
    }
    return result;
}
}  // namespace

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    int rank, status = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    bool device = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--device") device = true;
    try
    {
        for (int nk : {1, 3})
        {
            const auto full = run(device, 0, nk);
            for (int flags : {1, 2, 4, 3, 7})
            {
                const auto reduced = run(device, flags, nk);
                double error = 0, qp_error = 0, exx_error = 0, magnitude = 0;
                if (rank == 0)
                {
                    if (full.size() != 12 * nk || reduced.size() != full.size()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < full.size(); ++i)
                        {
                            if (!std::isfinite(reduced[i].real()) ||
                                !std::isfinite(reduced[i].imag()))
                                status = 1;
                            if (i < 8 * nk)
                            {
                                error = std::max(error, std::abs(full[i] - reduced[i]));
                                magnitude = std::max(magnitude, std::abs(full[i]));
                            }
                            else if (i < 10 * nk)
                                exx_error = std::max(exx_error, std::abs(full[i] - reduced[i]));
                            else
                                qp_error = std::max(qp_error, std::abs(full[i] - reduced[i]));
                        }
                    if (error > 2e-12 || exx_error > 2e-12 || qp_error > 1e-10 || magnitude < 1e-8)
                        status = 1;
                    std::cout << "THERMAL_SIGC_SYMMETRY_API nk=" << nk << " flags=" << flags
                              << " max_sigma_error=" << error << " max_exx_error=" << exx_error
                              << " max_qp_error=" << qp_error << " max_sigma=" << magnitude << '\n';
                }
            }
        }
        const auto full = run(device, 0, 3, false, true);
        const auto ibz = run(device, 7, 3, true, true);
        double sigma_error = 0, exx_error = 0, qp_error = 0;
        if (rank == 0)
        {
            if (full.size() != 24 || ibz.size() != full.size()) status = 1;
            if (!status)
                for (std::size_t i = 0; i < full.size(); ++i)
                {
                    if (!std::isfinite(ibz[i].real()) || !std::isfinite(ibz[i].imag()))
                        status = 1;
                    if (i < 16)
                        sigma_error = std::max(sigma_error, std::abs(full[i] - ibz[i]));
                    else if (i < 20)
                        exx_error = std::max(exx_error, std::abs(full[i] - ibz[i]));
                    else
                        qp_error = std::max(qp_error, std::abs(full[i] - ibz[i]));
                }
            if (sigma_error > 2e-12 || exx_error > 2e-12 || qp_error > 1e-10) status = 1;
            std::cout << "THERMAL_SIGC_IBZ_API max_sigma_error=" << sigma_error
                      << " max_exx_error=" << exx_error << " max_qp_error=" << qp_error << '\n';
            if (status)
                for (std::size_t i = 16; i < full.size(); ++i)
                    std::cout << "THERMAL_SIGC_IBZ_VALUE i=" << i << " full=" << full[i]
                              << " ibz=" << ibz[i] << '\n';
        }
        // Differential parity: real/KMS fast paths vs explicit complex/unfolded baseline
        // on both real TR-symmetric and broken-TR complex wavefunctions.
        for (bool broken_tr : {false, true})
        {
            const int flags = broken_tr ? 0 : 7;
            const auto opt_res =
                run(device, flags, 3, false, false, LIBRPA_ROUTING_LIBRI, broken_tr);
            std::vector<Z> ref_res;
            {
                ScopedDevOption g1(global::dev_opts.thermal_real_tensor, false);
                ScopedDevOption g2(global::dev_opts.thermal_kms_fold, false);
                ref_res = run(device, flags, 3, false, false, LIBRPA_ROUTING_LIBRI, broken_tr);
            }
            if (rank == 0)
            {
                double diff = 0.0;
                if (opt_res.size() != ref_res.size() || opt_res.empty()) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < opt_res.size(); ++i)
                        diff = std::max(diff, std::abs(opt_res[i] - ref_res[i]));
                if (diff > 1e-10) status = 1;
                std::cout << "THERMAL_OPT_PARITY broken_tr=" << broken_tr
                          << " device=" << device << " max_diff=" << diff << '\n';
            }
        }
        // Three-orbital Gamma-point unitary-Fourier complex scalar Hamiltonian:
        // endpoint/midpoint probes see tiny Im G while tau=1 has large Im G.
        // Exact spectral-projector certification must reject real tensors and match
        // explicit complex/unfolded evaluation to machine precision.
        {
            auto run_three_orbital = [&](bool force_complex_unfolded, bool *certified_real_out)
            {
                std::optional<ScopedDevOption> g1, g2;
                if (force_complex_unfolded)
                {
                    g1.emplace(global::dev_opts.thermal_real_tensor, false);
                    g2.emplace(global::dev_opts.thermal_kms_fold, false);
                }
                librpa::Handler h(MPI_COMM_WORLD);
                const auto ds = api::get_dataset_instance(h);
                const double lattice[]{5, 0, 0, 0, 6, 0, 0, 0, 7};
                const double pi = std::acos(-1.0);
                const double reciprocal[]{2 * pi / 5, 0, 0, 0, 2 * pi / 6, 0, 0, 0, 2 * pi / 7};
                h.set_latvec_and_G(lattice, reciprocal);
                h.set_atoms({0}, {0, 0, 0});
                h.set_ao_basis_wfc({3}, {{0, 0, 0}});
                h.set_ao_basis_aux({3}, {{0, 0, 0}});
                h.set_kgrids_kvec(1, 1, 1, {0, 0, 0});
                constexpr double BETA = 100.0, MU = 0.0;
                const double energies[]{-0.2, 1.0, 2.0};
                double occupations[3];
                for (int i = 0; i < 3; ++i)
                    occupations[i] = 2.0 / (1.0 + std::exp(BETA * (energies[i] - MU)));
                h.set_scf_dimension(1, 1, 3, 3);
                h.set_wg_ekb_efermi(1, 1, 3, occupations, energies, MU);
                h.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
                const double inv_s3 = 1.0 / std::sqrt(3.0);
                Z wfc[9];
                for (int b = 0; b < 3; ++b)
                    for (int a = 0; a < 3; ++a)
                        wfc[b * 3 + a] = inv_s3 * std::polar(1.0, 2.0 * pi * a * b / 3.0);
                h.set_wfc_packed(0, 0, 3, 3, wfc);
                if (rank == 0)
                {
                    const int r[]{0, 0, 0};
                    double cs[27]{};
                    for (int mu = 0; mu < 3; ++mu)
                        for (int i = 0; i < 3; ++i)
                            for (int j = 0; j < 3; ++j)
                                cs[(mu * 3 + i) * 3 + j] =
                                    (mu == i && i == j)
                                        ? 0.35
                                        : (i == j ? 0.04 : 0.07 * (1 + ((mu + i + j) % 2)));
                    h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, 0, 0, 3, 3, 3, r, cs);
                    Z vfull[9]{}, vcut[9]{};
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b)
                        {
                            vfull[a * 3 + b] = a == b ? 0.8 : 0.06;
                            vcut[a * 3 + b] = a == b ? 0.55 : 0.03;
                        }
                    h.set_aux_bare_coulomb_k_atom_pair_packed(0, 0, 0, 3, 3, vfull, 0);
                    h.set_aux_cut_coulomb_k_atom_pair_packed(0, 0, 0, 3, 3, vcut, 0);
                }
                const std::vector<double> times{1.0e-12, 1.0, 50.0, 99.0, 100.0 - 1.0e-12};
                const std::vector<double> weights{0.5, 25.0, 49.0, 25.0, 0.5};
                const std::vector<int> bosons{0, 1, -1, 2, -2};
                const std::vector<int> fermions{0, -1, 1, -2, 2, -3};
                const auto transform =
                    ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
                if (certified_real_out)
                {
                    std::vector<double> all_taus;
                    for (double t : times)
                    {
                        all_taus.push_back(t);
                        all_taus.push_back(-t);
                    }
                    *certified_real_out = thermal_gf_all_times_are_real(
                        ds->comm_h, ds->mf, ds->pbc, ds->symmetry_context, false,
                        ds->basis_wfc, ds->pbc.kfrac_list, all_taus);
                }
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(BETA, 3.0, 4.0, 7.0, 1e-10, 5, 5, 6, times.data(),
                                               bosons.data(), fermions.data(), br.data(), bi.data(),
                                               fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 3;
                opts.ntau = 5;
                opts.use_symmetry_exx = opts.use_symmetry_rpa = opts.use_symmetry_gw =
                    LIBRPA_SWITCH_OFF;
                opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
                opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
                opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
                opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G =
                    opts.libri_g0w0_threshold_Wc = 0;
                h.build_g0w0_sigma(opts);
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
                std::vector<Z> out;
                if (rank == 0)
                    for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(0))
                        out.insert(out.end(), diag.begin(), diag.end());
                return out;
            };
            bool certified_real = true;
            const auto opt_res = run_three_orbital(false, &certified_real);
            const auto ref_res = run_three_orbital(true, nullptr);
            if (certified_real) status = 1;
            if (rank == 0)
            {
                double diff = 0.0;
                if (opt_res.size() != ref_res.size() || opt_res.empty()) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < opt_res.size(); ++i)
                        diff = std::max(diff, std::abs(opt_res[i] - ref_res[i]));
                if (diff > 1e-11) status = 1;
                std::cout << "THERMAL_THREE_ORBITAL_FOURIER_COUNTEREXAMPLE device=" << device
                          << " certified_real=" << certified_real << " max_diff=" << diff << '\n';
            }
        }
        // Custom response RPA grid + GW grid KMS parity, covering a near-midpoint symmetric pair,
        // an asymmetric grid, and an energy-scaled shifted mirror pair.
        {
            auto run_custom_times = [&](double beta, double mu, const std::vector<double> &band_e,
                                        const std::vector<double> &times,
                                        const std::vector<double> &weights, bool kms_on)
            {
                ScopedDevOption g1(global::dev_opts.thermal_real_tensor, false);
                ScopedDevOption g2(global::dev_opts.thermal_kms_fold, kms_on);
                librpa::Handler h(MPI_COMM_WORLD);
                const auto ds = api::get_dataset_instance(h);
                const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
                const double pi = std::acos(-1.0);
                const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
                h.set_latvec_and_G(lattice, reciprocal);
                h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
                h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
                h.set_ao_basis_aux({1, 1}, {{0}, {0}});
                constexpr int nk = 3;
                std::vector<double> kpoints, energies, occupations;
                for (int ik = 0; ik < nk; ++ik)
                {
                    kpoints.insert(kpoints.end(), {2 * pi * ik / (4 * nk), 0, 0});
                    for (double e : band_e)
                    {
                        energies.push_back(e + 0.03 * std::cos(2 * pi * ik / nk));
                        const double x = beta * (energies.back() - mu);
                        occupations.push_back(x > 500.0 ? 0.0
                                              : (x < -500.0 ? 2.0 : 2.0 / (1.0 + std::exp(x))));
                    }
                }
                h.set_kgrids_kvec(nk, 1, 1, kpoints);
                h.set_scf_dimension(1, nk, 2, 2);
                h.set_wg_ekb_efermi(1, nk, 2, occupations.data(), energies.data(), mu);
                h.set_fermi_dirac_reference(1.0 / beta, mu, 2.0, 1e-12);
                const double a = 1.0 / std::sqrt(2.0);
                const Z phase = std::polar(1.0, 0.43);
                const Z orbitals[]{a, a * phase, -a * std::conj(phase), a};
                for (int ik = 0; ik < nk; ++ik) h.set_wfc_packed(0, ik, 2, 2, orbitals);
                if (rank == 0)
                {
                    const int r[]{0, 0, 0};
                    for (int i = 0; i < 2; ++i)
                        for (int j = 0; j < 2; ++j)
                        {
                            const double c = i == j ? 0.2 : 0.035;
                            h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                            if (j < i) continue;
                            for (int ik = 0; ik < nk; ++ik)
                            {
                                const double scale = 1.0 + 0.2 * std::cos(2 * pi * ik / nk);
                                const Z v = (i == j ? 0.7 : 0.08) * scale;
                                const Z vc = (i == j ? 0.5 : 0.04) * scale;
                                h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                                h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                            }
                        }
                }
                const std::vector<int> rpa_fidx{0, 1};
                const std::vector<double> rpa_cw{0.5 / beta, 1.0 / beta};
                const int ntau_i = static_cast<int>(times.size());
                std::vector<double> rpa_tr(2 * times.size(), 0.0), rpa_ti(2 * times.size(), 0.0);
                double wsum = 0.0;
                for (double w : weights) wsum += w;
                const double wscale = beta / wsum;
                Z mean1{0.0, 0.0};
                std::vector<Z> row1(times.size());
                for (std::size_t it = 0; it < times.size(); ++it)
                {
                    rpa_tr[it] = weights[it] * wscale;
                    rpa_ti[it] = 0.0;
                    const double ang = 2.0 * pi * times[it] / beta;
                    row1[it] = (weights[it] * wscale) * Z(std::cos(ang), std::sin(ang));
                    mean1 += row1[it];
                }
                mean1 /= static_cast<double>(times.size());
                for (std::size_t it = 0; it < times.size(); ++it)
                {
                    const Z v = row1[it] - mean1;
                    rpa_tr[times.size() + it] = v.real();
                    rpa_ti[times.size() + it] = v.imag();
                }
                const double wmax_g = std::max(2.0, 12.0 * std::abs(band_e.back()));
                h.set_external_thermal_rpa_grid(beta, wmax_g, wmax_g, 1e-10, 2, ntau_i,
                                                times.data(), rpa_fidx.data(), rpa_cw.data(),
                                                rpa_tr.data(), rpa_ti.data());

                const std::vector<int> bosons{0, 1, -1}, fermions{0, -1, 1, -2};
                const auto transform =
                    ThermalGWTransform::from_quadrature(beta, times, weights, bosons, fermions);
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(beta, wmax_g, wmax_g, 2.0 * wmax_g, 1e-10, ntau_i, 3,
                                               4, times.data(), bosons.data(), fermions.data(),
                                               br.data(), bi.data(), fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 2;
                opts.ntau = ntau_i;
                opts.use_symmetry_exx = opts.use_symmetry_rpa = opts.use_symmetry_gw =
                    LIBRPA_SWITCH_OFF;
                opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
                opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
                opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
                opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G =
                    opts.libri_g0w0_threshold_Wc = 0;
                h.build_g0w0_sigma(opts);
                const auto &actual_times = ds->tfg.get_time_nodes();
                if (actual_times.size() != times.size())
                    throw std::runtime_error("custom thermal RPA grid node count was ignored");
                for (std::size_t it = 0; it < times.size(); ++it)
                    if (std::abs(actual_times[it] - times[it]) > 1e-15 * std::max(1.0, beta))
                        throw std::runtime_error("custom thermal RPA grid nodes were not installed");
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
                std::vector<Z> out;
                if (rank == 0)
                    for (int ik = 0; ik < nk; ++ik)
                        for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                            out.insert(out.end(), diag.begin(), diag.end());
                return out;
            };
            struct CustomGridCase
            {
                double beta;
                double mu;
                std::vector<double> band_e;
                std::vector<double> times;
                std::vector<double> weights;
            };
            const std::vector<CustomGridCase> cases{
                {8.0, 0.1, {-0.2, 0.4}, {1.0, 4.0 - 1.0e-12, 4.0 + 1.0e-12, 7.0}, {2.0, 2.0, 2.0, 2.0}},
                {8.0, 0.1, {-0.2, 0.4}, {0.5, 2.0, 5.5}, {2.0, 3.0, 3.0}},
                {1000.0, 0.0, {-10.0, 10.0}, {0.01, 999.99 + 5.0e-10}, {500.0, 500.0}}};
            for (std::size_t ig = 0; ig < cases.size(); ++ig)
            {
                const auto &c = cases[ig];
                const auto on_res = run_custom_times(c.beta, c.mu, c.band_e, c.times, c.weights, true);
                const auto off_res = run_custom_times(c.beta, c.mu, c.band_e, c.times, c.weights, false);
                if (rank == 0)
                {
                    double diff = 0.0;
                    if (on_res.size() != off_res.size() || on_res.empty()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < on_res.size(); ++i)
                            diff = std::max(diff, std::abs(on_res[i] - off_res[i]));
                    if (diff > 1e-12) status = 1;
                    std::cout << "THERMAL_KMS_EDGE_GRID_PARITY case=" << ig
                              << " device=" << device << " max_diff=" << diff << '\n';
                }
            }
        }
        // Real-tensor certification guards: (i) distorted reciprocal lattice in IBZ k-star
        // restore must not certify real; (ii) tau == 0.0 must not certify real while exact
        // non-zero Gamma times certify real.
        {
            librpa::Handler h(MPI_COMM_WORLD);
            const auto ds = api::get_dataset_instance(h);
            const double pi = std::acos(-1.0);
            const double lattice[]{4.0, 0, 0, 0, 5.0, 0, 0, 0, 6.0};
            const double g_scale = 1.0 + 1.0e-9;
            const double reciprocal[]{g_scale * 2.0 * pi / 4.0, 0, 0, 0, 2.0 * pi / 5.0, 0, 0, 0,
                                      2.0 * pi / 6.0};
            h.set_latvec_and_G(lattice, reciprocal);
            h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
            h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
            h.set_ao_basis_aux({1, 1}, {{0}, {0}});
            h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                   LIBRPA_RSH_COEFF_1_M);
            const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
            const double translations[]{0, 0, 0, 1, 0, 0};
            h.set_symmetry_operations(2, 1, rotations, translations);
            constexpr int nk_full = 4, nk_ibz = 3;
            constexpr double BETA = 8.0, MU = 0.0;
            std::vector<double> kpoints_ibz, kweights_ibz, energies, occupations;
            const int ibz_idx[nk_ibz]{0, 1, 2};
            const double ibz_w[nk_ibz]{0.25, 0.5, 0.25};
            for (int ii = 0; ii < nk_ibz; ++ii)
            {
                const int ik = ibz_idx[ii];
                kpoints_ibz.insert(kpoints_ibz.end(),
                                   {g_scale * 2.0 * pi * ik / (4.0 * nk_full), 0, 0});
                kweights_ibz.push_back(ibz_w[ii]);
                const double occ_scale = nk_ibz * ibz_w[ii];
                for (double e : {-0.2, 0.4})
                {
                    energies.push_back(e);
                    occupations.push_back(occ_scale * 2.0 / (1.0 + std::exp(BETA * (e - MU))));
                }
            }
            h.set_kgrids_kvec(nk_full, 1, 1, kpoints_ibz, kweights_ibz);
            h.set_scf_dimension(1, nk_ibz, 2, 2);
            h.set_wg_ekb_efermi(1, nk_ibz, 2, occupations.data(), energies.data(), MU);
            h.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
            const double a = 1.0 / std::sqrt(2.0);
            const Z orbitals[]{a, a, -a, a};
            for (int ii = 0; ii < nk_ibz; ++ii) h.set_wfc_packed(0, ii, 2, 2, orbitals);
            initialize_symmetry_context(*ds, true);
            const bool cert_distorted = thermal_gf_all_times_are_real(
                ds->comm_h, ds->mf, ds->pbc, ds->symmetry_context, true, ds->basis_wfc,
                ds->pbc.kfrac_list, {1.0, -1.0});
            if (cert_distorted) status = 1;

            librpa::Handler h0(MPI_COMM_WORLD);
            const auto ds0 = api::get_dataset_instance(h0);
            const double rec0[]{2.0 * pi / 4.0, 0, 0, 0, 2.0 * pi / 5.0, 0, 0, 0, 2.0 * pi / 6.0};
            h0.set_latvec_and_G(lattice, rec0);
            h0.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
            h0.set_ao_basis_wfc({1, 1}, {{0}, {0}});
            h0.set_ao_basis_aux({1, 1}, {{0}, {0}});
            h0.set_kgrids_kvec(1, 1, 1, {0, 0, 0});
            const double e0[]{-0.2, 0.4};
            const double o0[]{2.0 / (1.0 + std::exp(BETA * (e0[0] - MU))),
                              2.0 / (1.0 + std::exp(BETA * (e0[1] - MU)))};
            h0.set_scf_dimension(1, 1, 2, 2);
            h0.set_wg_ekb_efermi(1, 1, 2, o0, e0, MU);
            h0.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
            h0.set_wfc_packed(0, 0, 2, 2, orbitals);
            const bool cert_gamma_nonzero = thermal_gf_all_times_are_real(
                ds0->comm_h, ds0->mf, ds0->pbc, ds0->symmetry_context, false, ds0->basis_wfc,
                ds0->pbc.kfrac_list, {1.0, -1.0});
            const bool cert_zero_tau = thermal_gf_all_times_are_real(
                ds0->comm_h, ds0->mf, ds0->pbc, ds0->symmetry_context, false, ds0->basis_wfc,
                ds0->pbc.kfrac_list, {0.0});
            if (!cert_gamma_nonzero || cert_zero_tau) status = 1;
            auto check_nao_ibz_doublet = [&](double split_ha)
            {
                librpa::Handler hn(MPI_COMM_WORLD);
                const auto dsn = api::get_dataset_instance(hn);
                hn.set_latvec_and_G(lattice, rec0);
                hn.set_atoms({0}, {0, 0, 0});
                hn.set_ao_basis_wfc({4}, {{0, 0, 0, 0}});
                hn.set_ao_basis_aux({4}, {{0, 0, 0, 0}});
                hn.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                        LIBRPA_RSH_COEFF_1_M);
                hn.set_symmetry_operations(1, 1, rotations);
                constexpr double BETA_NAO = 1000.0;
                std::vector<double> kp_n, kw_n, en_n, oc_n;
                for (int ii = 0; ii < nk_ibz; ++ii)
                {
                    const int ik = ibz_idx[ii];
                    kp_n.insert(kp_n.end(), {2.0 * pi * ik / (4.0 * nk_full), 0, 0});
                    kw_n.push_back(ibz_w[ii]);
                    const double occ_scale = nk_ibz * ibz_w[ii];
                    for (double e : {-0.2, 0.2, 6.0, 6.0 + split_ha})
                    {
                        en_n.push_back(e);
                        const double x = BETA_NAO * (e - MU);
                        oc_n.push_back(x > 500.0 ? 0.0
                                       : (x < -500.0 ? occ_scale * 2.0
                                                     : occ_scale * 2.0 / (1.0 + std::exp(x))));
                    }
                }
                hn.set_kgrids_kvec(nk_full, 1, 1, kp_n, kw_n);
                hn.set_scf_dimension(1, nk_ibz, 4, 4);
                hn.set_wg_ekb_efermi(1, nk_ibz, 4, oc_n.data(), en_n.data(), MU);
                hn.set_fermi_dirac_reference(1.0 / BETA_NAO, MU, 2.0, 1e-12);
                const double d_amp = 50.0 / std::sqrt(2.0);
                const Z nao_orbs[]{
                    Z{1.0, 0.0},   Z{0.0, 1.0e-12},    Z{0.0, 0.0},        Z{0.0, 0.0},
                    Z{0.0, 0.0},   Z{1.0, 0.0},        Z{0.0, 0.0},        Z{0.0, 0.0},
                    Z{0.0, 0.0},   Z{0.0, 0.0},        Z{d_amp, -0.5e-12}, Z{0.0, d_amp},
                    Z{0.0, 0.0},   Z{0.0, 0.0},        Z{d_amp, -0.5e-12}, Z{0.0, -d_amp},
                };
                for (int ii = 0; ii < nk_ibz; ++ii) hn.set_wfc_packed(0, ii, 4, 4, nao_orbs);
                initialize_symmetry_context(*dsn, true);
                return thermal_gf_all_times_are_real(
                    dsn->comm_h, dsn->mf, dsn->pbc, dsn->symmetry_context, true, dsn->basis_wfc,
                    dsn->pbc.kfrac_list, {1.0e-3, -1.0e-3, 1.0, -1.0});
            };
            const bool cert_nao_ibz = check_nao_ibz_doublet(2.0e-11);
            const bool cert_nao_broken_tr = check_nao_ibz_doublet(0.5);
            if (!cert_nao_ibz || cert_nao_broken_tr) status = 1;
            if (rank == 0)
                std::cout << "THERMAL_IBZ_DISTORTED_AND_ZERO_TAU cert_distorted="
                          << cert_distorted << " cert_gamma_nonzero=" << cert_gamma_nonzero
                          << " cert_zero_tau=" << cert_zero_tau
                          << " cert_nao_ibz=" << cert_nao_ibz
                          << " cert_nao_broken_tr=" << cert_nao_broken_tr << '\n';
        }
        // Rank-skewed tetra_source_g must fail collectively without hanging.
        int nprocs = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
        if (nprocs > 1)
        {
            std::optional<ScopedDevOption> skew_env;
            if (rank == 0) skew_env.emplace(global::dev_opts.tetra_source_g, true);
            else skew_env.emplace(global::dev_opts.tetra_source_g, false);
            MpiCommHandler world_h(MPI_COMM_WORLD, true);
            int caught = 0;
            try
            {
                (void)collective_tetrahedron_source_g_requested(world_h);
            }
            catch (const std::invalid_argument &)
            {
                caught = 1;
            }
            MPI_Allreduce(MPI_IN_PLACE, &caught, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            if (caught != nprocs) status = 1;
            if (rank == 0)
                std::cout << "THERMAL_RANK_SKEWED_TETRA_REJECTED caught=" << caught << "/"
                          << nprocs << '\n';
        }
        // Full-grid k-star restore with paired {tau0, tau1}: broken star energy symmetry
        // invisible at tau0=1.0 must be detected at tau1=99.0 and fall back to direct full-k.
        {
            auto run_paired_restore = [&](bool use_sym, LibrpaParallelRouting routing)
            {
                ScopedDevOption g1(global::dev_opts.thermal_real_tensor, false);
                librpa::Handler h(MPI_COMM_WORLD);
                const auto ds = api::get_dataset_instance(h);
                const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
                const double pi = std::acos(-1.0);
                const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
                h.set_latvec_and_G(lattice, reciprocal);
                h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
                h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
                h.set_ao_basis_aux({1, 1}, {{0}, {0}});
                h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                       LIBRPA_RSH_COEFF_1_M);
                if (use_sym)
                {
                    const int rotations[]{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1};
                    const double translations[]{0, 0, 0, 1, 0, 0};
                    h.set_symmetry_operations(2, 1, rotations, translations);
                }
                constexpr int nk = 3;
                constexpr double BETA = 100.0, MU = 0.0;
                const double e_k[nk][2]{{-1.0, 1.0}, {-1.0, 1.0}, {-1.1, 1.0}};
                std::vector<double> kpoints, energies, occupations;
                for (int ik = 0; ik < nk; ++ik)
                {
                    kpoints.insert(kpoints.end(), {2 * pi * ik / (4 * nk), 0, 0});
                    for (int ib = 0; ib < 2; ++ib)
                    {
                        energies.push_back(e_k[ik][ib]);
                        const double x = BETA * (e_k[ik][ib] - MU);
                        occupations.push_back(x > 500.0 ? 0.0
                                              : (x < -500.0 ? 2.0 : 2.0 / (1.0 + std::exp(x))));
                    }
                }
                h.set_kgrids_kvec(nk, 1, 1, kpoints);
                h.set_scf_dimension(1, nk, 2, 2);
                h.set_wg_ekb_efermi(1, nk, 2, occupations.data(), energies.data(), MU);
                h.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
                const double a = 1.0 / std::sqrt(2.0);
                const Z orbitals[]{a, a, -a, a};
                for (int ik = 0; ik < nk; ++ik) h.set_wfc_packed(0, ik, 2, 2, orbitals);
                if (rank == 0)
                {
                    const int r[]{0, 0, 0};
                    for (int i = 0; i < 2; ++i)
                        for (int j = 0; j < 2; ++j)
                        {
                            const double c = i == j ? 0.2 : 0.035;
                            h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                            if (j < i) continue;
                            for (int ik = 0; ik < nk; ++ik)
                            {
                                const Z v = i == j ? 0.7 : 0.08;
                                const Z vc = i == j ? 0.5 : 0.04;
                                h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                                h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                            }
                        }
                }
                const std::vector<double> times{1.0, 99.0}, weights{50.0, 50.0};
                const std::vector<int> bosons{0, 1, -1}, fermions{0, -1, 1, -2};
                const auto transform =
                    ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(BETA, 2.0, 2.0, 4.0, 1e-10, 2, 3, 4, times.data(),
                                               bosons.data(), fermions.data(), br.data(), bi.data(),
                                               fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = routing;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 2;
                opts.ntau = 2;
                opts.use_symmetry_exx = opts.use_symmetry_rpa = LIBRPA_SWITCH_OFF;
                opts.use_symmetry_gw = use_sym ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
                opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
                opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
                opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G =
                    opts.libri_g0w0_threshold_Wc = 0;
                h.build_g0w0_sigma(opts);
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
                std::vector<Z> out;
                if (rank == 0)
                    for (int ik = 0; ik < nk; ++ik)
                        for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                            out.insert(out.end(), diag.begin(), diag.end());
                return out;
            };
#ifdef LIBRPA_USE_LIBGDLA
            const auto paired_routing = LIBRPA_ROUTING_LIBGDLA;
#else
            const auto paired_routing = LIBRPA_ROUTING_LIBRI;
#endif
            const auto paired_sym = run_paired_restore(true, paired_routing);
            const auto paired_ref = run_paired_restore(false, LIBRPA_ROUTING_LIBRI);
            if (rank == 0)
            {
                double diff = 0.0;
                if (paired_sym.size() != paired_ref.size() || paired_sym.empty()) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < paired_sym.size(); ++i)
                        diff = std::max(diff, std::abs(paired_sym[i] - paired_ref[i]));
                if (diff > 1e-10) status = 1;
                std::cout << "THERMAL_PAIRED_FULLGRID_RESTORE device=" << device
                          << " max_diff=" << diff << '\n';
            }
        }
        // Differential parity: fast SigC KS projection (diag + full distributed KS matrices),
        // auto Wc q-pool, and auto chi0_q_batch vs ScaLAPACK / world-BLACS reference paths.
        {
            for (bool broken_tr : {false, true})
            {
                const int flags = broken_tr ? 0 : 7;
                const bool ibz_mode = !broken_tr;
                std::vector<Z> ref_res, fast_res;
                {
                    ScopedDevOption e1(global::dev_opts.sigc_ks_fast, false);
                    ScopedDevOption e2(global::dev_opts.wc_q_pool, false);
                    ScopedDevOption e3(global::dev_opts.chi0_q_batch_auto, false);
                    ref_res = run(device, flags, 3, ibz_mode, ibz_mode,
                                  LIBRPA_ROUTING_LIBRI, broken_tr);
                }
                {
                    ScopedDevOption e1(global::dev_opts.sigc_ks_fast, true);
                    ScopedDevOption e2(global::dev_opts.wc_q_pool, true);
                    ScopedDevOption e3(global::dev_opts.chi0_q_batch_auto, true);
                    fast_res = run(device, flags, 3, ibz_mode, ibz_mode,
                                   LIBRPA_ROUTING_LIBRI, broken_tr);
                }
                if (rank == 0)
                {
                    double diff = 0.0;
                    if (ref_res.size() != fast_res.size() || ref_res.empty()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < ref_res.size(); ++i)
                            diff = std::max(diff, std::abs(ref_res[i] - fast_res[i]));
                    if (diff > 1e-11) status = 1;
                    std::cout << "FAST_PATH_PARITY broken_tr=" << broken_tr
                              << " device=" << device << " max_diff=" << diff << '\n';
                }
            }
            // Verify full distributed KS matrix storage (output_sigc_ks_mat_kf=true) matches
            // ScaLAPACK on every MPI rank for both diagonal and off-diagonal KS matrix elements.
            auto run_full_ks = [&](bool fast_val)
            {
                ScopedDevOption e1(global::dev_opts.sigc_ks_fast, fast_val);
                librpa::Handler h(MPI_COMM_WORLD);
                const auto ds = api::get_dataset_instance(h);
                const double lattice[]{4, 0, 0, 0, 5, 0, 0, 0, 6};
                const double pi = std::acos(-1.0);
                const double reciprocal[]{2 * pi / 4, 0, 0, 0, 2 * pi / 5, 0, 0, 0, 2 * pi / 6};
                h.set_latvec_and_G(lattice, reciprocal);
                h.set_atoms({0, 0}, {1, 0, 0, 3, 0, 0});
                h.set_ao_basis_wfc({1, 1}, {{0}, {0}});
                h.set_ao_basis_aux({1, 1}, {{0}, {0}});
                h.set_basis_convention(-1, 0, LIBRPA_ANGULAR_ORDER_NATURAL, LIBRPA_RSH_COEFF_1_M,
                                       LIBRPA_RSH_COEFF_1_M);
                constexpr int nk = 3;
                constexpr double BETA = 8.0, MU = 0.1;
                std::vector<double> kpoints, energies, occupations;
                for (int ik = 0; ik < nk; ++ik)
                {
                    kpoints.insert(kpoints.end(), {2 * pi * ik / (4 * nk), 0, 0});
                    for (double e : {-0.2, 0.4})
                    {
                        energies.push_back(e + 0.03 * std::cos(2 * pi * ik / nk));
                        occupations.push_back(2.0 / (1.0 + std::exp(BETA * (energies.back() - MU))));
                    }
                }
                h.set_kgrids_kvec(nk, 1, 1, kpoints);
                h.set_scf_dimension(1, nk, 2, 2);
                h.set_wg_ekb_efermi(1, nk, 2, occupations.data(), energies.data(), MU);
                h.set_fermi_dirac_reference(1.0 / BETA, MU, 2.0, 1e-12);
                const double a = 1.0 / std::sqrt(2.0);
                const Z ph = std::polar(1.0, 0.37);
                const Z orbs[]{a, a * ph, -a * std::conj(ph), a};
                for (int ik = 0; ik < nk; ++ik) h.set_wfc_packed(0, ik, 2, 2, orbs);
                if (rank == 0)
                {
                    const int r[]{0, 0, 0};
                    for (int i = 0; i < 2; ++i)
                        for (int j = 0; j < 2; ++j)
                        {
                            const double c = i == j ? 0.2 : 0.035;
                            h.set_lri_coeff(LIBRPA_ROUTING_LIBRI, i, j, 1, 1, 1, r, &c);
                            if (j < i) continue;
                            for (int ik = 0; ik < nk; ++ik)
                            {
                                const double sc = 1.0 + 0.2 * std::cos(2 * pi * ik / nk);
                                const Z v = (i == j ? 0.7 : 0.08) * sc;
                                const Z vc = (i == j ? 0.5 : 0.04) * sc;
                                h.set_aux_bare_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &v, 0);
                                h.set_aux_cut_coulomb_k_atom_pair_packed(ik, i, j, 1, 1, &vc, 0);
                            }
                        }
                }
                const std::vector<double> times{1, 3, 5, 7}, weights(4, 2);
                const std::vector<int> bosons{0, 1, -1, 2, -2}, fermions{0, -1, 1, -2, 2, -3, 3, -4};
                const auto transform =
                    ThermalGWTransform::from_quadrature(BETA, times, weights, bosons, fermions);
                const auto b = transform.copy_bosonic_frequency_to_time();
                const auto f = transform.copy_fermionic_time_to_frequency();
                std::vector<double> br(b.size), bi(b.size), fr(f.size), fi(f.size);
                for (int i = 0; i < b.size; ++i) { br[i] = b.c[i].real(); bi[i] = b.c[i].imag(); }
                for (int i = 0; i < f.size; ++i) { fr[i] = f.c[i].real(); fi[i] = f.c[i].imag(); }
                h.set_external_thermal_gw_grid(BETA, 1, 2, 3, 1e-10, 4, 5, 8, times.data(),
                                               bosons.data(), fermions.data(), br.data(), bi.data(),
                                               fr.data(), fi.data());
                librpa::Options opts;
                opts.use_gpu = device ? LIBRPA_SWITCH_ON : LIBRPA_SWITCH_OFF;
                opts.parallel_routing = LIBRPA_ROUTING_LIBRI;
                opts.tfgrids_type = LIBRPA_TFGRID_FD_MATSUBARA;
                opts.nfreq = 3;
                opts.ntau = 4;
                opts.use_symmetry_exx = opts.use_symmetry_rpa = opts.use_symmetry_gw = LIBRPA_SWITCH_OFF;
                opts.use_kpara_scf_eigvec = LIBRPA_SWITCH_OFF;
                opts.use_shrink_abfs = opts.use_shrink_chi = LIBRPA_SWITCH_OFF;
                opts.replace_w_head = LIBRPA_SWITCH_OFF;
                opts.use_fullcoul_eps = LIBRPA_SWITCH_ON;
                opts.use_fullcoul_wc = opts.use_fullcoul_exx = LIBRPA_SWITCH_OFF;
                opts.set_output_dir(".");
                opts.output_gw_sigc_mat_kf = LIBRPA_SWITCH_OFF;
                opts.libri_chi0_threshold_C = opts.libri_chi0_threshold_G = 0;
                opts.libri_g0w0_threshold_C = opts.libri_g0w0_threshold_G =
                    opts.libri_g0w0_threshold_Wc = 0;
                h.build_g0w0_sigma(opts);
                ds->p_g0w0->output_sigc_ks_mat_kf = true;
                ds->p_g0w0->build_sigc_matrix_KS_kgrid_blacs(ds->blacs_h, device);
                std::vector<Z> local_vals;
                for (int ik = 0; ik < nk; ++ik)
                    for (const auto &[freq, mat] : ds->p_g0w0->sigc_is_ik_f_KS.at(0).at(ik))
                        local_vals.insert(local_vals.end(), mat.ptr(), mat.ptr() + mat.size());
                if (rank == 0)
                    for (int ik = 0; ik < nk; ++ik)
                        for (const auto &[freq, diag] : ds->p_g0w0->sigc_diag_is_ik_f_KS.at(0).at(ik))
                            local_vals.insert(local_vals.end(), diag.begin(), diag.end());
                return local_vals;
            };
            const auto ks_ref = run_full_ks(false);
            const auto ks_fast = run_full_ks(true);
            double local_diff = 0.0;
            int local_bad = (ks_ref.size() != ks_fast.size()) ? 1 : 0;
            if (!local_bad)
                for (std::size_t i = 0; i < ks_ref.size(); ++i)
                    local_diff = std::max(local_diff, std::abs(ks_ref[i] - ks_fast[i]));
            if (local_diff > 1e-12) local_bad = 1;
            double global_diff = 0.0;
            int global_bad = 0;
            MPI_Allreduce(&local_diff, &global_diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(&local_bad, &global_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if (global_bad) status = 1;
            if (rank == 0)
                std::cout << "SIGC_KS_FULLMAT_PARITY device=" << device
                          << " max_diff=" << global_diff << '\n';
        }
#ifdef LIBRPA_USE_LIBGDLA
        // Parity between LibGDLA and LibRI thermal GW and QSGW (real + complex + IBZ + symmetry).
        {
            for (bool broken_tr : {false, true})
            {
                const int flags = broken_tr ? 0 : 7;
                const bool ibz_mode = !broken_tr;
                const auto libri_res = run(device, flags, 3, ibz_mode, ibz_mode,
                                           LIBRPA_ROUTING_LIBRI, broken_tr);
                const auto gdla_res = run(device, flags, 3, ibz_mode, ibz_mode,
                                          LIBRPA_ROUTING_LIBGDLA, broken_tr);
                if (rank == 0)
                {
                    double diff = 0.0;
                    if (libri_res.size() != gdla_res.size() || libri_res.empty()) status = 1;
                    if (!status)
                        for (std::size_t i = 0; i < libri_res.size(); ++i)
                            diff = std::max(diff, std::abs(libri_res[i] - gdla_res[i]));
                    if (diff > 1e-10) status = 1;
                    std::cout << "THERMAL_GDLA_GW_PARITY broken_tr=" << broken_tr
                              << " device=" << device << " max_diff=" << diff << '\n';
                }
            }
            const auto qsgw_libri = run_qsgw(device, 7, true, LIBRPA_ROUTING_LIBRI);
            const auto qsgw_gdla = run_qsgw(device, 7, true, LIBRPA_ROUTING_LIBGDLA);
            if (rank == 0)
            {
                double diff = 0.0;
                if (qsgw_libri.size() != qsgw_gdla.size() || qsgw_libri.size() < 5) status = 1;
                if (!status)
                    for (std::size_t i = 0; i < qsgw_libri.size(); ++i)
                        diff = std::max(diff, std::abs(qsgw_libri[i] - qsgw_gdla[i]));
                if (diff > 1e-10) status = 1;
                std::cout << "THERMAL_GDLA_QSGW_PARITY device=" << device
                          << " n_state=" << qsgw_libri.size()
                          << " max_state_diff=" << diff << '\n';
            }
        }
#endif
        // SOC (n_spins=1, n_spinor=2) magnetic-group symmetry, IBZ k-star restore,
        // LibGDLA routing, bosonic KMS folding (grey & broken-TRS), and identity-sinvS shrink.
        {
            const auto soc_full = run_soc_g0w0(device, 0, false, false);
            for (int flags : {1, 2, 4, 7})
            {
                const auto soc_red = run_soc_g0w0(device, flags, false, false);
                if (rank == 0)
                {
                    double sig_err = 0.0, exx_err = 0.0, qp_err = 0.0;
                    const bool ok = (soc_full.size() == 72 && soc_red.size() == 72);
                    if (!ok) status = 1;
                    else
                        for (std::size_t i = 0; i < soc_full.size(); ++i)
                        {
                            if (!std::isfinite(soc_red[i].real()) ||
                                !std::isfinite(soc_red[i].imag()))
                                status = 1;
                            if (i < 48)
                                sig_err = std::max(sig_err, std::abs(soc_full[i] - soc_red[i]));
                            else if (i < 60)
                                exx_err = std::max(exx_err, std::abs(soc_full[i] - soc_red[i]));
                            else
                                qp_err = std::max(qp_err, std::abs(soc_full[i] - soc_red[i]));
                        }
                    if (sig_err > 2e-12 || exx_err > 2e-12 || qp_err > 1e-10) status = 1;
                    std::cout << "THERMAL_SOC_SIGC_SYMMETRY_API device=" << device
                              << " flags=" << flags << " max_sigma_error=" << sig_err
                              << " max_exx_error=" << exx_err << " max_qp_error=" << qp_err << '\n';
                }
            }
            const auto soc_full_ibz = run_soc_g0w0(device, 0, false, true);
            const auto soc_ibz = run_soc_g0w0(device, 7, true, true);
            if (rank == 0)
            {
                double sig_err = 0.0, exx_err = 0.0, qp_err = 0.0;
                const bool ok = (soc_full_ibz.size() == 48 && soc_ibz.size() == 48);
                if (!ok) status = 1;
                else
                    for (std::size_t i = 0; i < soc_full_ibz.size(); ++i)
                    {
                        if (!std::isfinite(soc_ibz[i].real()) || !std::isfinite(soc_ibz[i].imag()))
                            status = 1;
                        if (i < 32)
                            sig_err = std::max(sig_err, std::abs(soc_full_ibz[i] - soc_ibz[i]));
                        else if (i < 40)
                            exx_err = std::max(exx_err, std::abs(soc_full_ibz[i] - soc_ibz[i]));
                        else
                            qp_err = std::max(qp_err, std::abs(soc_full_ibz[i] - soc_ibz[i]));
                    }
                if (sig_err > 2e-12 || exx_err > 2e-12 || qp_err > 1e-10) status = 1;
                std::cout << "THERMAL_SOC_SIGC_IBZ_API device=" << device
                          << " max_sigma_error=" << sig_err << " max_exx_error=" << exx_err
                          << " max_qp_error=" << qp_err << '\n';
            }
#ifdef LIBRPA_USE_LIBGDLA
            const auto soc_ibz_gdla = run_soc_g0w0(device, 7, true, true, LIBRPA_ROUTING_LIBGDLA);
            if (rank == 0)
            {
                double sig_err = 0.0, exx_err = 0.0, qp_err = 0.0;
                const bool ok = (soc_ibz_gdla.size() == soc_ibz.size() && !soc_ibz.empty());
                if (!ok) status = 1;
                else
                    for (std::size_t i = 0; i < soc_ibz.size(); ++i)
                    {
                        if (!std::isfinite(soc_ibz_gdla[i].real()) ||
                            !std::isfinite(soc_ibz_gdla[i].imag()))
                            status = 1;
                        if (i < 32)
                            sig_err = std::max(sig_err, std::abs(soc_ibz_gdla[i] - soc_ibz[i]));
                        else if (i < 40)
                            exx_err = std::max(exx_err, std::abs(soc_ibz_gdla[i] - soc_ibz[i]));
                        else
                            qp_err = std::max(qp_err, std::abs(soc_ibz_gdla[i] - soc_ibz[i]));
                    }
                if (sig_err > 2e-12 || exx_err > 2e-12 || qp_err > 1e-10) status = 1;
                std::cout << "THERMAL_SOC_SIGC_IBZ_LIBGDLA device=" << device
                          << " max_sigma_error=" << sig_err << " max_exx_error=" << exx_err
                          << " max_qp_error=" << qp_err << '\n';
            }
#endif
            for (bool broken_trs : {false, true})
            {
                const int flags = broken_trs ? 0 : 7;
                const bool ibz_mode = !broken_trs;
                const auto soc_kms_on = run_soc_g0w0(device, flags, ibz_mode, ibz_mode,
                                                     LIBRPA_ROUTING_LIBRI, broken_trs, false);
                std::vector<Z> soc_kms_off;
                {
                    ScopedDevOption g_kms(global::dev_opts.thermal_kms_fold, false);
                    soc_kms_off = run_soc_g0w0(device, flags, ibz_mode, ibz_mode,
                                               LIBRPA_ROUTING_LIBRI, broken_trs, false);
                }
                if (rank == 0)
                {
                    double diff = 0.0;
                    const bool ok = (soc_kms_on.size() == soc_kms_off.size() && !soc_kms_on.empty());
                    if (!ok) status = 1;
                    else
                        for (std::size_t i = 0; i < soc_kms_on.size(); ++i)
                            diff = std::max(diff, std::abs(soc_kms_on[i] - soc_kms_off[i]));
                    if (diff > 1e-10) status = 1;
                    std::cout << "THERMAL_SOC_KMS_FOLD_PARITY broken_trs=" << broken_trs
                              << " device=" << device << " max_diff=" << diff << '\n';
                }
            }
            {
                const auto soc_id_shrink = run_soc_g0w0(device, 0, false, false,
                                                        LIBRPA_ROUTING_LIBRI, false, true);
                if (rank == 0)
                {
                    double sig_err = 0.0, exx_err = 0.0, qp_err = 0.0;
                    const bool ok = (soc_id_shrink.size() == soc_full.size() && !soc_id_shrink.empty());
                    if (!ok) status = 1;
                    else
                        for (std::size_t i = 0; i < soc_full.size(); ++i)
                        {
                            const double d = std::abs(soc_id_shrink[i] - soc_full[i]);
                            if (i < 48) sig_err = std::max(sig_err, d);
                            else if (i < 60) exx_err = std::max(exx_err, d);
                            else qp_err = std::max(qp_err, d);
                        }
                    if (sig_err > 1e-12 || exx_err > 1e-12 || qp_err > 1e-10) status = 1;
                    std::cout << "THERMAL_SOC_IDENTITY_SHRINK_PARITY device=" << device
                              << " max_sigma_error=" << sig_err << " max_exx_error=" << exx_err
                              << " max_qp_error=" << qp_err << '\n';
                }
            }
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    return status;
}

#pragma once
#include <array>
#include <cstddef>
#include <complex>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../math/matrix3.h"
#include "../math/matrix_m.h"
#include "../mpi/base_blacs.h"
#include "../mpi/kpoint_blacs_parallel_context.h"
#include "atomic_basis.h"
#include "symmetry_context.h"
#include "meanfield.h"
#include "pbc.h"
#include "ri.h"
#include "sternheimer_rpa.h"

namespace librpa_int
{

/** Solve epsilon*X=B in the caller's memory space; return true for Cholesky.
 *
 * Gamma head or head/wing corrections can make the dielectric matrix indefinite.
 * Only those callers may set allow_lu_fallback, supplying a non-aliasing local
 * backup with the same layout/backend. POTRF is destructive: after collective
 * positive INFO, restore that original matrix before standard GETRF/GETRS.
 * Negative INFO is an argument error and does not permit retry. The RHS is
 * untouched until factorization succeeds; an unsuccessful solve is reported.
 * Ordinary-q Cholesky failures are reported without LU retry or a backup.
 */
bool solve_dielectric_system(std::complex<double>* epsilon, std::complex<double>* rhs,
    const ArrayDesc& desc, const ArrayDesc& rhs_desc,
    bool allow_lu_fallback, std::complex<double>* backup = nullptr);

bool solve_dielectric_system(double* epsilon, double* rhs, const ArrayDesc& desc,
    bool allow_lu_fallback = false, double* backup = nullptr);

//! A complex macroscopic head can make the dielectric non-Hermitian.
void solve_general_dielectric_system(std::complex<double>* epsilon, std::complex<double>* rhs,
                                     const ArrayDesc& desc);

//! double-dispersion Havriliak-Negami model
struct DoubleHavriliakNegami
{
    static const int d_npar;
    static const std::function<double(double, const std::vector<double> &)> func_imfreq;
    static const std::function<void(std::vector<double> &, double, const std::vector<double> &)>
        grad_imfreq;
};

std::vector<double> interpolate_dielec_func(int option, const std::vector<double> &frequencies_in,
                                            const std::vector<double> &df_in,
                                            const std::vector<double> &frequencies_target);
std::string strict_2d_omega0_diagnostic_directory(const char *value);
struct Strict2dOmega0OverrideDirectories
{
    std::string coulomb_basis;
    std::string auxiliary_basis;
};
Strict2dOmega0OverrideDirectories strict_2d_omega0_override_directories(
    const char *coulomb_basis, const char *auxiliary_basis);
std::vector<std::complex<double>> read_strict_2d_omega0_override_binary(
    const std::string &path, int expected_dimension);

struct RpaHeadwingSettings
{
    bool enabled = false;
    int option_dielect_func = 0;
    bool use_2d_dielectric = false;
    bool use_soc = false;
    std::string rpa_headwing_mode = "qavg";
    std::string eigensolver_method = "scalapack";
    std::string linear_algorithm = "scalapack";
    bool use_gpu_eigensolver = false;
    double sqrt_coulomb_threshold = 0.0;
};

//! Velocity/momentum matrix, indexed as [spin][k][cartesian].
using velocity_matrix_t = std::vector<std::vector<std::vector<ComplexMatrix>>>;
//! Original-KS endpoint probabilities [spin][k][band], without changing occupations.
using HeadwingBandSelection = std::vector<std::vector<std::vector<double>>>;

void initialize_velocity_matrix(velocity_matrix_t &velocity, int n_spins, int n_kpoints,
                                int n_states);

std::vector<int> map_kpoints_by_coordinates(
    const std::vector<Vector3_Order<double>> &target_kpoints,
    const std::vector<Vector3_Order<double>> &source_kpoints, double tolerance = 1.0e-5);
std::vector<std::vector<int>> map_symmetry_kstar_members_to_source_kpoints(
    const SymmetryContext &ctx, const std::vector<Vector3_Order<double>> &ibz_kpoints,
    const std::vector<Vector3_Order<double>> &source_kpoints, double tolerance = 1.0e-5);

double headwing_transition_weight(double occupied_weight, double unoccupied_weight, int n_spin,
                                  bool spin_orbit_coupled);
double headwing_spin_prefactor(int n_spin, bool spin_orbit_coupled);
std::array<std::array<std::complex<double>, 3>, 3> compute_wing_cartesian_gram(
    const ComplexMatrix &wing);
void accumulate_wing_mu_for_pair(const std::vector<double> &omega,
                                 const std::array<std::complex<double>, 3> &velocity_unocc_occ,
                                 const std::complex<double> &c_mn, double egap, double factor1,
                                 double factor2, std::complex<double> *wing_mu_for_mu,
                                 std::complex<double> *wing_mu_iomega0_for_mu = nullptr);
void accumulate_dynamic_intraband_wing_for_state(
    const std::vector<double> &omega,
    const std::array<std::complex<double>, 3> &diagonal_velocity,
    std::complex<double> diagonal_auxiliary_vertex, double minus_fermi_dirac_derivative,
    double kpoint_weight, std::complex<double> *wing_mu_for_mu);
void accumulate_static_intraband_auxiliary_response(
    const std::vector<std::complex<double>> &density_vertices,
    double minus_fermi_dirac_derivative, double kpoint_weight,
    ComplexMatrix &static_response);
double metallic_static_3d_head_only_rpa_radial_integral(double screening_wavevector_squared,
                                                         double qmax);
double metallic_static_3d_head_only_wc_radial_integral(double screening_wavevector_squared,
                                                        double qmax);
double metallic_static_3d_head_only_rpa_cell_average(
    double screening_wavevector_squared, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, double gamma_cell_volume);
double metallic_static_3d_head_only_wc_cell_average(
    double screening_wavevector_squared, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, double gamma_cell_volume);
double metallic_static_3d_physical_q(double internal_q);
double metallic_static_3d_physical_gamma_cell_volume(double internal_volume);
struct MetallicStatic3dInverseWeights
{
    std::complex<double> inverse_q2 = 0.0;
    std::array<std::complex<double>, 3> inverse_q1{};
    matrix_m<std::complex<double>> inverse_regular{3, 3, MAJOR::COL};
    double bare_qminus2 = 0.0;
    double volume = 0.0;
};
MetallicStatic3dInverseWeights compute_metallic_static_3d_inverse_weights(
    const matrix_m<std::complex<double>> &regular_schur, std::complex<double> schur_qminus2,
    const std::array<std::complex<double>, 3> &schur_qminus1, const std::vector<double> &qx,
    const std::vector<double> &qy, const std::vector<double> &qz,
    const std::vector<double> &angular_weights, const std::vector<double> &qmax,
    double gamma_cell_volume, int radial_order = 48);
std::complex<double> compute_metallic_static_3d_rpa_trace_log_average(
    const matrix_m<std::complex<double>> &regular_chi0v_head,
    const matrix_m<std::complex<double>> &regular_schur,
    std::complex<double> trace_body, std::complex<double> logdet_body,
    double screening_wavevector_squared, std::complex<double> schur_qminus2,
    const std::array<std::complex<double>, 3> &schur_qminus1,
    const std::vector<double> &qx, const std::vector<double> &qy,
    const std::vector<double> &qz, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, double gamma_cell_volume, int radial_order = 48);
struct MetallicStatic2dInverseWeights
{
    std::complex<double> inverse_q1 = 0.0;
    std::array<std::complex<double>, 3> inverse_q2{};
    matrix_m<std::complex<double>> inverse_q3{3, 3, MAJOR::COL};
    double bare_qminus1 = 0.0;
    double volume = 0.0;
};
MetallicStatic2dInverseWeights compute_metallic_static_2d_inverse_weights(
    const matrix_m<std::complex<double>> &regular_schur, std::complex<double> schur_qminus1,
    std::complex<double> schur_q0_constant,
    const std::array<std::complex<double>, 3> &schur_q0, const std::vector<double> &qx,
    const std::vector<double> &qy, const std::vector<double> &angular_weights,
    const std::vector<double> &qmax, double gamma_cell_area, int radial_order = 48);
matrix_m<std::complex<double>> metallic_static_2d_wc_blocks_at_q(
    const matrix_m<std::complex<double>> &body_inv,
    const matrix_m<std::complex<double>> &static_intraband_wing,
    const matrix_m<std::complex<double>> &bw_cart,
    const matrix_m<std::complex<double>> &wb_cart,
    const matrix_m<std::complex<double>> &regular_schur,
    std::complex<double> kappa1_lambda, double qhat_x, double qhat_y, double q_physical);
std::complex<double> compute_metallic_static_2d_rpa_trace_log_average(
    const matrix_m<std::complex<double>> &regular_chi0v_head,
    const matrix_m<std::complex<double>> &regular_schur, std::complex<double> trace_body,
    std::complex<double> logdet_body, double screening_coefficient,
    std::complex<double> schur_qminus1, std::complex<double> schur_q0_constant,
    const std::array<std::complex<double>, 3> &schur_q0,
    const std::vector<double> &qx, const std::vector<double> &qy,
    const std::vector<double> &angular_weights, const std::vector<double> &qmax,
    double gamma_cell_area, int radial_order = 48);
std::vector<int> headwing_local_kpoints(int n_kpoints,
                                        const KPointBlacsParallelContext *kblacs_ctxt);
ComplexMatrix rotate_headwing_wfc_to_kstar_member(
    const SymmetryContext &ctx,
    const SymmetryKStarMember &member,
    const std::vector<SpeciesBasisLayout> &wfc_layouts,
    const std::map<atom_t, size_t> &atom_nw,
    const Vector3_Order<double> &k_ibz,
    const ComplexMatrix &wfc_ibz,
    const Vector3_Order<double> *k_bz_target = nullptr);
//! Restore both SOC components in one common KS gauge; rows are bands.
std::array<ComplexMatrix, 2> rotate_headwing_spinor_wfc_to_kstar_member(
    const SymmetryContext &ctx, const SymmetryKStarMember &member,
    const std::vector<SpeciesBasisLayout> &wfc_layouts, const std::map<atom_t, size_t> &atom_nw,
    const Vector3_Order<double> &k_ibz, const std::array<ComplexMatrix, 2> &wfc_ibz,
    const Vector3_Order<double> *k_bz_target = nullptr);
std::array<ComplexMatrix, 3> rotate_headwing_velocity_to_kstar_member(
    const SymmetryContext &ctx,
    const SymmetryKStarMember &member,
    const std::array<ComplexMatrix, 3> &velocity_ibz,
    int n_bands,
    bool use_time_reversal);
std::array<ComplexMatrix, 3> direct_full_bz_velocity_for_kstar_member(
    const velocity_matrix_t &velocity_full,
    const std::vector<std::vector<int>> &member_source_ik,
    int ispin,
    int ik_ibz,
    std::size_t imember);
const ComplexMatrix &direct_full_bz_wfc_for_kstar_member(
    const MeanField &wfc_full,
    const std::vector<std::vector<int>> &member_source_ik,
    int ispin,
    int ispinor,
    int ik_ibz,
    std::size_t imember);
ComplexMatrix localize_direct_full_bz_wfc(const ComplexMatrix &wfc_full,
                                          const ArrayDesc &desc_wfc);

using HeadwingIJKAtomKey = std::size_t;
using HeadwingIJKKey = std::pair<HeadwingIJKAtomKey, int>;
using HeadwingCsIJKMap =
    std::map<HeadwingIJKAtomKey,
             std::map<HeadwingIJKKey, RI::Tensor<std::complex<double>>>>;
using HeadwingCsIJKRequests =
    std::pair<std::set<HeadwingIJKAtomKey>, std::set<HeadwingIJKKey>>;

struct HeadwingFourierTarget
{
    int target_id = -1;
    int owner_ik = -1;
    Vector3_Order<double> kfrac{0.0, 0.0, 0.0};
};

struct HeadwingSymmetryFourierTargets
{
    std::vector<HeadwingFourierTarget> targets;
    std::vector<std::vector<int>> target_ids_by_ibz_member;
};

std::vector<HeadwingFourierTarget> build_headwing_full_bz_fourier_targets(
    const std::vector<Vector3_Order<double>> &kfrac_list);
HeadwingSymmetryFourierTargets build_headwing_symmetry_fourier_targets(
    const SymmetryContext &ctx, const PeriodicBoundaryData &pbc,
    const std::vector<Vector3_Order<double>> &kfrac_ibz);
HeadwingCsIJKMap fourier_headwing_cs_to_ijk(
    const Cs_LRI &Cs_data, const AtomicBasis &atomic_basis_wfc,
    const AtomicBasis &atomic_basis_abf,
    const std::vector<HeadwingFourierTarget> &targets);
HeadwingCsIJKRequests build_headwing_cs_ijk_requests(
    const AtomicBasis &atomic_basis_wfc,
    const std::vector<HeadwingFourierTarget> &targets,
    const std::vector<int> &owner_iks_local, const ArrayDesc &desc_nao_nao);
HeadwingCsIJKMap redistribute_headwing_cs_ijk(
    const Cs_LRI &Cs_data, const AtomicBasis &atomic_basis_wfc,
    const AtomicBasis &atomic_basis_abf,
    const std::vector<HeadwingFourierTarget> &targets,
    const std::vector<int> &owner_iks_local, const ArrayDesc &desc_nao_nao,
    const MpiCommHandler &comm_h);

void invert_headwing_body_with_identity_solve(
    matrix_m<std::complex<double>> &body, ArrayDesc &desc_body,
    const BlacsCtxtHandler &blacs_h, bool use_device);

// Rewrite E=I-sqrt(V)*chi0*sqrt(V) in place using caller-owned raw buffers.
// complement is Y=[head direction | filtered Coulomb columns], n x m;
// weighted_wing is sqrt(V)*wing_mu, n x 3. Their descriptors and all numerical
// pointers use the caller-selected backend. head is a replicated host 3x3
// column-major tensor. The only host transfer inside is the 3x3 angular data.
// factor/scratch each hold max(storage(desc), storage(desc_wing)) elements;
// small holds max(storage(desc_small), storage(desc_cart)). Storage is at least
// max(1,LLD*local_columns), including empty owners. Buffers do not alias.
// Callers allocate/upload all inputs; the kernel never initializes handles.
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
    const std::vector<double> &qz, const std::vector<double> &rho);

class diele_func
{
private:
    // ( omega, alpha * beta  )
    std::vector<matrix_m<std::complex<double>>> head;
    // ( omega, mu:n_abfs * alpha )
    std::vector<matrix_m<std::complex<double>>> wing_mu;
    // ( omega, lambda:n_lambda * alpha)
    std::vector<matrix_m<std::complex<double>>> wing;
    // std::vector<std::vector<std::vector<std::complex<double>>>> wing;

    // ( i:n_lambda, j:n_lambda )
    matrix_m<std::complex<double>> body_inv;
    // ( i:3, j:3 )
    matrix_m<std::complex<double>> Lind;
    std::vector<matrix_m<std::complex<double>>> strict_2d_lind_by_freq;
    // The static metallic 2D Gamma route is also used to build a finite-q
    // diagnostic reference.  Keep its regular blocks in the same Coulomb
    // eigenbasis and distribution as the production Gamma calculation.
    int strict_2d_metallic_static_ifreq_ = -1;
    matrix_m<std::complex<double>> strict_2d_metallic_static_body_inv_;
    matrix_m<std::complex<double>> strict_2d_metallic_static_bw_;
    matrix_m<std::complex<double>> strict_2d_metallic_static_wb_;
    matrix_m<std::complex<double>> strict_2d_metallic_static_regular_coulomb_basis_;
    // ( i:n_lambda, j:3 )
    matrix_m<std::complex<double>> bw;
    // ( i:3, j:n_lambda )
    matrix_m<std::complex<double>> wb;
    // ( i:n_lambda, j:n_lambda )
    matrix_m<std::complex<double>> chi0;
    // ( lambda: n_nonsingular-1, mu: n_abfs)
    // std::vector<std::vector<std::complex<double>>> Coul_vector;
    // ( lambda: n_nonsingular-1 )
    // std::vector<std::complex<double>> Coul_value;
    // ( mu: n_abfs, m: n_bands, n: n_bands, k )
    // std::vector<std::vector<std::vector<std::map<Vector3_Order<double>, std::complex<double>>>>>
    //    Ctri_mn;
    // ( mu: n_abfs@I, i: i atom basis, j: j atom basis, k, I atom, J atom, q cell  )
    // Ctri_ij.data_libri[I][{J, k_array}](mu, i, j)
    // Cs_LRI_clx Ctri_ij;
    // ( mu: n_abfs@I, i: i atom basis, j: j atom basis, k, I atom, J atom, R cell  )
    // Ctri_ij.data_libri[I][{J, R}](mu, i, j)
    // used for reduce all mpi Cs_data to Cs_IJR
    // Cs_LRI Cs_IJR;

    MeanField meanfield_df;
    std::vector<double> omega;
    std::vector<Vector3_Order<double>> kfrac_band;
    int n_basis, n_states, n_spin, n_abf, nk;
    const PeriodicBoundaryData &pbc_;
    const AtomicBasis &atomic_basis_wfc_;
    const AtomicBasis &atomic_basis_abf_;
    const velocity_matrix_t &velocity_;
    velocity_matrix_t direct_full_bz_velocity_;
    MeanField direct_full_bz_wfc_;
    std::vector<std::vector<int>> direct_full_bz_velocity_member_source_ik_;
    const MpiCommHandler &comm_h;
    const BlacsCtxtHandler &blacs_h;
    const SymmetryContext *symmetry_context_;
    const KPointBlacsParallelContext *kblacs_ctxt_;
    const ArrayDesc *desc_wfc_kblacs_;
    bool use_kpara_eigvec_;
    HeadwingBandSelection excluded_band_pairs_;
    double retained_band_pair_weight(int spin, int k, int n, int m) const;
    size_t n_nonsingular;
    // Lebedev-Laikov angular grid; qw has absorbed 4Pi.
    std::vector<double> qx_leb, qy_leb, qz_leb, qw_leb;
    // gamma reciprocal lattice vector, (27-1)*3
    std::vector<Vector3_Order<double>> g_enclosing_gamma;
    std::vector<double> q_gamma;
    double vol_gamma = 0.0;
    double static_intraband_screening_wavevector_squared_ = 0.0;
    std::vector<std::complex<double>> static_intraband_chi0v_wing_mu_;
    std::vector<std::complex<double>> static_intraband_chi0v_wing_;
    // Explicit f' body constructed only for the opt-in 2D static-response audit.
    // The production path continues to use the GG body without modification.
    std::vector<std::complex<double>> static_intraband_chi0_mu_body_audit_;
    std::vector<std::complex<double>> static_intraband_chi0v_body_audit_;
    double strict_2d_pw_to_auxiliary_scale_ = 0.0;
    matrix_m<std::complex<double>> last_strict_2d_lind_;

public:
    bool use_2d_dielectric = false;
    bool use_soc = false;
    bool debug = false;
    //! Normalize only the angular Gamma-cell average, preserving its vacuum limit.
    bool normalize_gamma_cell_weights = false;
    //! Set before init/cal_head: omit pairs whose two original KS endpoints are selected.
    void set_excluded_band_pairs(const HeadwingBandSelection &selection);

    void configure_strict_2d_coulomb_head(bool enabled);
    void configure_strict_2d_coulomb_head(bool enabled,
                                          double auxiliary_monopole_norm_squared);
    bool strict_2d_coulomb_head_configured() const noexcept;
    double get_strict_2d_pw_to_auxiliary_scale() const;
    double get_strict_2d_sheet_to_raw_scale() const;
    double get_strict_2d_bare_coulomb_gamma_average() const;
    double get_static_intraband_screening_wavevector_squared() const
    {
        return static_intraband_screening_wavevector_squared_;
    }
    const std::vector<std::complex<double>> &get_static_intraband_chi0v_wing_mu() const
    {
        return static_intraband_chi0v_wing_mu_;
    }
    const std::vector<std::complex<double>> &get_static_intraband_chi0v_wing() const
    {
        return static_intraband_chi0v_wing_;
    }

    // Symmetry-aware head/wing switches. When use_symmetry is true and the
    // input symmetry context can restore the BZ from the IBZ k-grid, cal_head
    // and cal_wing sum over k-star members instead of the bare IBZ grid.
    bool use_symmetry = false;
    //! Input IBZ occupations carry the k-star multiplicity (2*|star|/N_k per point).
    //! Native ABACUS band_out and occupations set through librpa_set_wg_ekb_efermi
    //! carry it. Uniform-weight inputs (PyATB bundle, FHI-aims) leave it false:
    //! they store f_i/n_iz, and the active-grid rescaling n_k/n_BZ supplies the
    //! per-point weight.
    bool ibz_occupations_star_weighted = false;
    std::map<atom_t, size_t> atom_nw;
    std::map<atom_t, std::array<double, 3>> coord_frac;
    void set_symmetry_context(const SymmetryContext &ctx) { symmetry_context_ = &ctx; }
    void set_direct_full_bz_headwing_inputs(
        velocity_matrix_t velocity_full,
        MeanField wfc_full,
        std::vector<std::vector<int>> member_source_ik)
    {
        direct_full_bz_velocity_ = std::move(velocity_full);
        direct_full_bz_wfc_ = std::move(wfc_full);
        direct_full_bz_velocity_member_source_ik_ = std::move(member_source_ik);
    }
    bool has_direct_full_bz_headwing_inputs() const
    {
        return !direct_full_bz_velocity_.empty() && direct_full_bz_wfc_.initialized();
    }

    // Public access to the head/wing mean-field copy for driver-side validation
    // of producer eigenvector coverage. The driver must not expand or broadcast
    // eigenvectors here; k-parallel consumers use their kBLACS owner groups.
    MeanField &get_meanfield_df() { return meanfield_df; }
    // Main IBZ occupations carry geometric star weights. Convert this owned
    // copy to the head/wing f/N_IBZ convention; PyATB snapshots already use it.
    void normalize_ibz_star_weighted_occupations();

public:
    diele_func(const MeanField &mf, const velocity_matrix_t &velocity,
               const std::vector<Vector3_Order<double>> &kfrac,
               const AtomicBasis &atomic_basis_wfc,
               const AtomicBasis &atomic_basis_abf,
               const std::vector<double> &frequencies_target, const int nbasis, const int nstates,
               const int nspin, const int nabf, const PeriodicBoundaryData &pbc,
               const MpiCommHandler &comm_h_in,
               const BlacsCtxtHandler &blacs_h_in,
               bool use_kpara_eigvec = false,
               const KPointBlacsParallelContext *kblacs_ctxt_in = nullptr,
               const ArrayDesc *desc_wfc_kblacs_in = nullptr)
        : meanfield_df(mf),
          omega(frequencies_target),
          kfrac_band(kfrac),
          n_basis(nbasis),
          n_states(nstates),
          n_spin(nspin),
          n_abf(nabf),
          nk(0),
          pbc_(pbc),
          atomic_basis_wfc_(atomic_basis_wfc),
          atomic_basis_abf_(atomic_basis_abf),
          velocity_(velocity),
          comm_h(comm_h_in),
          blacs_h(blacs_h_in),
          symmetry_context_(nullptr),
          kblacs_ctxt_(nullptr),
          desc_wfc_kblacs_(desc_wfc_kblacs_in),
          use_kpara_eigvec_(use_kpara_eigvec),
          n_nonsingular(0)
    {
        if (kblacs_ctxt_in && kblacs_ctxt_in->is_initialized())
        {
            if (kblacs_ctxt_in->n_kpoints() != static_cast<int>(kfrac.size()))
            {
                throw std::runtime_error(
                    "head/wing k-point list is inconsistent with the SCF k-point parallel "
                    "context");
            }
            kblacs_ctxt_ = kblacs_ctxt_in;
        }
        if (use_kpara_eigvec_)
        {
            if (kblacs_ctxt_ == nullptr || desc_wfc_kblacs_ == nullptr ||
                !desc_wfc_kblacs_->is_initialized())
            {
                throw std::runtime_error(
                    "k-parallel head/wing requires an initialized k-BLACS context and "
                    "wave-function descriptor");
            }
            if (desc_wfc_kblacs_->m() != n_basis || desc_wfc_kblacs_->n() != n_states ||
                desc_wfc_kblacs_->ictxt() != kblacs_ctxt_->blacs_h.ictxt)
            {
                throw std::runtime_error(
                    "k-parallel head/wing wave-function descriptor is inconsistent");
            }
        }
    };
    ~diele_func(){};
    void init(double coulomb_eigen_threshold, const atpair_k_cplx_mat_t &Vq);
    void init_wing(double coulomb_eigen_threshold, const atpair_k_cplx_mat_t &Vq);

    void cal_head();

private:
    // Full-BZ head summation (the historical path, now also used as the fallback
    // when symmetry restoration is unavailable). Expects wg indexed as wg(ik, ib).
    void cal_head_full_bz();
    // Symmetry-aware head: IBZ outer loop + k-star member inner loop. Full-BZ
    // PyATB velocity is selected directly when available; otherwise velocities
    // are restored in the same transported KS frame as the paired IBZ WFC.
    void cal_head_symmetric();

public:
    double cal_factor(std::string name);
    void test_head();
    std::vector<double> get_head_vec();
    bool has_wing() const { return !wing.empty() || !wing_mu.empty(); }
    const std::vector<double> &get_frequency_nodes() const { return omega; }
    const std::vector<Matz> &get_head_tensors() const { return head; }
    const std::vector<Matz> &get_wing_auxiliary() const { return wing_mu; }

    void cal_wing(const Cs_LRI &Cs_data, double coulomb_eigen_threshold,
                  const atpair_k_cplx_mat_t &Vq);  // atpair_k_cplx_mat_t &Vq, Cs_LRI &Cs_data

private:
    // Symmetry-aware wing: each kBLACS owner group loops over its local IBZ
    // k-points and contributes each k-star member to wing_mu. Full-BZ PyATB
    // velocity/WFC are selected directly when available. Otherwise one current
    // representative's spinor pair generates each member in a common KS gauge.
    void cal_wing_symmetric(const Cs_LRI &Cs_data, double coulomb_eigen_threshold,
                            const atpair_k_cplx_mat_t &Vq);
    // The historical full-BZ wing summation, also used as the fallback when
    // symmetry restoration is unavailable.
    void cal_wing_full_bz(const Cs_LRI &Cs_data, double coulomb_eigen_threshold,
                          const atpair_k_cplx_mat_t &Vq);

public:
    // tranform Cs_ij(R) to Cs_ij(k)
    // void FT_R2k(const librpa_int::Cs_LRI &Cs_data);
    // void Cs_ij2mn();
    // diagonalize Vq(q=0)
    void get_Xv(double coulomb_eigen_threshold,
                const librpa_int::atpair_k_cplx_mat_t &Vq);  // diagonalize Vq(q=0)
    std::complex<double> compute_wing(const int alpha, const int iomega, const int mu, const int ik,
                                      const int ispin, const ArrayDesc &desc_nband_nband,
                                      const matrix_m<complex<double>> &C_nband_nband);
    // std::complex<double> compute_Cs_ij2mn(int mu, int m, int n, int ik);
    // std::complex<double> compute_Cijk(const librpa_int::Cs_LRI &Cs_data, int mu, int I, int i,
    // int J, int j, int ik); transform wing from ABF to Coulomb representation
    void wing_mu_to_lambda(matrix_m<std::complex<double>> &sqrtveig_blacs,
                           const ArrayDesc &desc_nabf_nabf_opt,
                           std::size_t n_nonsingular_in, const BlacsCtxtHandler *execution_grid = nullptr);
    // tranform Cs_ij(R) to Cs_ij(k)
    // diagonalize real Vq_cut(q=0)
    // void get_Xv_real(double vq_threshold, const librpa_int::atpair_k_cplx_mat_t &Vq);
    // diagonalize complex Vq_cut(q=0)
    void get_Xv_cpl(double coulomb_eigen_threshold, const atpair_k_cplx_mat_t &Vq);
    std::pair<ArrayDesc, matrix_m<complex<double>>> transform_Cs2mnk(
        const int ik, const int mu,
        std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> &Cs_IJ,
        int spin_filter = -1);
    std::pair<ArrayDesc, matrix_m<complex<double>>> transform_Cs2mnk_kblacs(
        int ik, int mu,
        std::map<int, std::map<libri_types<int, int>::TAC, RI::Tensor<double>>> &Cs_IJ,
        const BlacsCtxtHandler &wing_blacs_h, const Vector3_Order<double> &kfrac,
        const std::vector<std::vector<const ComplexMatrix *>> *wfc_override = nullptr,
        int spin_filter = -1);
    std::pair<ArrayDesc, matrix_m<complex<double>>> transform_Cs2mnk_kblacs(
        int source_ik, int target_id, int mu, const HeadwingCsIJKMap &Cs_IJ_k,
        const BlacsCtxtHandler &wing_blacs_h,
        const std::vector<std::vector<const ComplexMatrix *>> *wfc_override = nullptr,
        int spin_filter = -1);
    // void FT_R2k();
    // std::complex<double> compute_Cijk(Cs_LRI &Cs_in, int mu, int I, int i, int J, int j, int
    // ik); void Cs_ij2mn(); std::complex<double> compute_Cs_ij2mn(int mu, int m, int n, int
    // ik);
    //  diagonalize real Vq_cut(q=0)
    //  void get_Xv_real();
    //  diagonalize complex Vq_cut(q=0)
    void test_wing();
    // set wing=0 for debug
    void set_0_wing();

    matrix_m<std::complex<double>> get_rpa_chi0v_head(const int ifreq) const;
    matrix_m<std::complex<double>> get_rpa_chi0v_wing(const int ifreq) const;
    SternheimerRpaHeadwingInput get_sternheimer_rpa_headwing_input(
        int ifreq, const RpaHeadwingSettings &settings) const;

    ArrayDesc get_body_inv(matrix_m<std::complex<double>> &chi0_block,
                           ArrayDesc &desc_nabf_nabf_opt, const BlacsCtxtHandler *execution_grid = nullptr);
    void construct_L(const int ifreq, ArrayDesc &desc_body, const BlacsCtxtHandler *execution_grid = nullptr);
    void construct_rpa_trace_log_schur(const int ifreq, ArrayDesc &desc_body,
                                       int wing_row_offset = 0);

    // Lebedev-Laikov quadrature
    void get_Leb_points();
    void get_g_enclosing_gamma();
    void get_g_enclosing_gamma_2d();
    void calculate_q_gamma();
    void calculate_q_gamma_2d();
    // Apply this object's head tensor and Gamma-cell quadrature to the raw
    // pointer kernel. The caller supplies Y, weighted wing, layout and storage.
    void rewrite_eps_abf_space(
        std::complex<double> *epsilon, std::complex<double> *factor,
        std::complex<double> *scratch, std::complex<double> *small,
        const std::complex<double> *complement,
        const std::complex<double> *weighted_wing, const int ifreq,
        const ArrayDesc &desc, const ArrayDesc &desc_y,
        const ArrayDesc &desc_wing, const ArrayDesc &desc_small,
        const ArrayDesc &desc_cart);
    void cal_strict_2d_wc(const int ifreq, ArrayDesc &desc_nabf_nabf_opt, ArrayDesc &desc_body,
                          const matrix_m<std::complex<double>> &regular_coulomb_basis, const BlacsCtxtHandler *execution_grid = nullptr);
    void assign_chi0(matrix_m<std::complex<double>> &chi0_block,
                     ArrayDesc &desc_nabf_nabf_opt, const BlacsCtxtHandler *execution_grid = nullptr);
    void rewrite_strict_2d_wc(matrix_m<std::complex<double>> &chi0_block, const int ifreq,
                              ArrayDesc &desc_nabf_nabf_opt,
                              const matrix_m<std::complex<double>> &regular_coulomb_basis, const BlacsCtxtHandler *execution_grid = nullptr);
    void apply_strict_2d_multilayer_wc_correction(
        matrix_m<std::complex<double>> &wc_abf_block, const int ifreq,
        const matrix_m<std::complex<double>> &coul_eigen_block,
        const ArrayDesc &desc_nabf_nabf_opt);
    matrix_m<std::complex<double>> compute_rpa_chi0v_wing_full(
        const int ifreq, const matrix_m<std::complex<double>> &sqrtveig_blacs,
        const ArrayDesc &desc_nabf_nabf_opt, const ArrayDesc &desc_wing_full) const;
    std::complex<double> compute_rpa_trace_log_average(
        matrix_m<std::complex<double>> &response_block, const int ifreq, ArrayDesc &desc_response,
        const RpaHeadwingSettings &settings);
    std::complex<double> compute_rpa_trace_log_average_projected(
        matrix_m<std::complex<double>> &response_block,
        const matrix_m<std::complex<double>> &wing_full,
        const std::vector<std::complex<double>> &head_direction, const int ifreq,
        ArrayDesc &desc_response, const ArrayDesc &desc_wing_full,
        const RpaHeadwingSettings &settings);
    bool is_metallic_static_frequency(int ifreq) const;
    bool is_metallic_static_2d_frequency(int ifreq) const;
    void rewrite_metallic_static_wc(
        matrix_m<std::complex<double>> &epsilon_block, int ifreq,
        ArrayDesc &desc_nabf_nabf_opt,
        const matrix_m<std::complex<double>> &projected_coulomb_sqrt);
    void rewrite_metallic_static_3d_wc(
        matrix_m<std::complex<double>> &epsilon_block, int ifreq, ArrayDesc &desc_nabf_nabf_opt,
        const matrix_m<std::complex<double>> &projected_coulomb_sqrt);
    void rewrite_metallic_static_2d_wc(
        matrix_m<std::complex<double>> &epsilon_block, int ifreq,
        ArrayDesc &desc_nabf_nabf_opt,
        const matrix_m<std::complex<double>> &regular_coulomb_basis);
    void rewrite_metallic_static_2d_wc_at_q(
        matrix_m<std::complex<double>> &wc_coulomb_basis, int ifreq,
        ArrayDesc &desc_nabf_nabf_opt, double qhat_x, double qhat_y,
        double q_physical) const;
    void rewrite_rpa_response(matrix_m<std::complex<double>> &eps_minus_identity_block,
                              const int ifreq, ArrayDesc &desc_nabf_nabf_opt);

private:
    std::pair<ArrayDesc, matrix_m<complex<double>>> rotate_Cs_nao2mnk_kblacs(
        int source_ik, int mu, matrix_m<complex<double>> &C_nao_nao,
        const ArrayDesc &desc_nao_nao, const BlacsCtxtHandler &wing_blacs_h,
        const ArrayDesc &desc_wfc_src,
        const std::vector<std::vector<const ComplexMatrix *>> *wfc_override,
        int spin_filter);
};

bool use_strict_2d_rpa_trace_log_average(const RpaHeadwingSettings &settings);

double rpa_headwing_reciprocal_cell_volume(const PeriodicBoundaryData &pbc, bool use_2d_dielectric);
double rpa_headwing_gamma_cell_volume(const PeriodicBoundaryData &pbc, bool use_2d_dielectric);

double strict_2d_head_prefactor(double inplane_cell_area);
double strict_2d_wing_prefactor(double inplane_cell_area);
double strict_2d_physical_q(double internal_q);
double strict_2d_physical_gamma_cell_area(double internal_gamma_cell_area);
std::complex<double> strict_2d_radial_i0(const std::complex<double> &a, double qmax);
std::complex<double> strict_2d_radial_i1(const std::complex<double> &a, double qmax);
std::complex<double> strict_2d_radial_log_integral(const std::complex<double> &a, double qmax);
std::complex<double> strict_2d_schur_coefficient(const matrix_m<std::complex<double>> &lind,
                                                 double qx, double qy);
void validate_strict_2d_screening_denominator(const std::complex<double> &a, double qmax);
void validate_strict_2d_gw_coulomb_choices(bool strict_2d_headwing_active, bool use_fullcoul_eps,
                                           bool use_fullcoul_wc);
matrix_m<std::complex<double>> strict_2d_wc_blocks_at_q(
    const matrix_m<std::complex<double>> &body_inv,
    const matrix_m<std::complex<double>> &bw_direction,
    const matrix_m<std::complex<double>> &wb_direction, const std::complex<double> &schur_a,
    const matrix_m<std::complex<double>> &regular_body_sqrt, double q);
matrix_m<std::complex<double>> strict_2d_average_wc_coulomb_basis(
    const matrix_m<std::complex<double>> &body_inv, const matrix_m<std::complex<double>> &bw_cart,
    const matrix_m<std::complex<double>> &wb_cart, const matrix_m<std::complex<double>> &lind,
    const matrix_m<std::complex<double>> &regular_body_sqrt, const std::vector<double> &qx,
    const std::vector<double> &qy, const std::vector<double> &weights,
    const std::vector<double> &qmax, double gamma_area);
double strict_2d_bare_coulomb_gamma_average(const std::vector<double> &weights,
                                            const std::vector<double> &qmax,
                                            double gamma_area);
struct Strict2dCoulombHeadNormalization
{
    double inplane_area_bohr2 = 0.0;
    double auxiliary_monopole_norm_squared = 0.0;
    double auxiliary_head_coefficient = 0.0;
    double pw_to_auxiliary_scale = 0.0;
};

double strict_2d_inplane_cell_area(const PeriodicBoundaryData &pbc);
Strict2dCoulombHeadNormalization strict_2d_coulomb_head_normalization(
    const PeriodicBoundaryData &pbc, double auxiliary_monopole_norm_squared);
matrix_m<std::complex<double>> strict_2d_transform_pw_wc_to_auxiliary_basis(
    const matrix_m<std::complex<double>> &pw_wc, double pw_to_auxiliary_scale);

ArrayDesc make_rpa_chi0v_wing_desc(const ArrayDesc &desc_body, const int wing_row_offset,
                                   const int wing_rows_loc, const int wing_cols_loc);

// Factor A=I-body once, solve three wing RHS with the same LU factors, and
// return log(det(A)) plus the replicated Schur matrix I-head-W^H A^-1 W.
// A is overwritten by LU; wing/head remain unchanged. No inverse is formed.
std::complex<double> compute_rpa_body_schur(
    Matz& identity_minus_body, const ArrayDesc& body_desc,
    const Matz& wing, const ArrayDesc& wing_desc, const Matz& head, Matz& schur);

bool rpa_headwing_matrix_matches_descriptor(const matrix_m<std::complex<double>> &matrix,
                                              const ArrayDesc &descriptor,
                                              const ArrayDesc &expected_descriptor);

std::complex<double> compute_rpa_chi0v_headwing_trace_log_average(
    const matrix_m<std::complex<double>> &head, const matrix_m<std::complex<double>> &schur_l,
    const std::complex<double> &trace_body, const std::complex<double> &logdet_body,
    const std::vector<double> &qx, const std::vector<double> &qy, const std::vector<double> &qz,
    const std::vector<double> &weights, double *weight_sum_out = nullptr,
    std::complex<double> *averaged_body_out = nullptr,
    std::complex<double> *averaged_head_out = nullptr,
    std::complex<double> *averaged_schur_log_out = nullptr);

std::complex<double> compute_strict_2d_rpa_chi0v_trace_log_average(
    const matrix_m<std::complex<double>> &head, const matrix_m<std::complex<double>> &schur_l,
    const std::complex<double> &trace_body, const std::complex<double> &logdet_body,
    const std::vector<double> &qx, const std::vector<double> &qy,
    const std::vector<double> &angular_weights, const std::vector<double> &qmax_physical,
    double gamma_area_physical, double *weight_sum_out = nullptr,
    std::complex<double> *averaged_body_out = nullptr,
    std::complex<double> *averaged_head_out = nullptr,
    std::complex<double> *averaged_schur_log_out = nullptr);

void replace_rpa_response_headwing(matrix_m<std::complex<double>> &response_block,
                                   const matrix_m<std::complex<double>> &head,
                                   const matrix_m<std::complex<double>> &wing,
                                   const ArrayDesc &desc_response);
void replace_rpa_response_head_only(matrix_m<std::complex<double>> &response_block,
                                    const matrix_m<std::complex<double>> &head,
                                    const ArrayDesc &desc_response);
void replace_rpa_response_head_only_projected(
    matrix_m<std::complex<double>> &response_block, const matrix_m<std::complex<double>> &head,
    const std::vector<std::complex<double>> &head_direction, const ArrayDesc &desc_response);

}  // namespace librpa_int

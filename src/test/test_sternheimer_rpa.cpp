#include <cassert>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "../api/sternheimer_chi0_inject.h"
#include "../core/dielecmodel.h"
#include "../core/sternheimer_rpa.h"
#include "../utils/constants.h"

namespace
{

void require_close(const std::complex<double> &actual, const std::complex<double> &expected,
                   const double tolerance)
{
    if (std::abs(actual - expected) >= tolerance)
    {
        std::cerr << "actual=" << actual << " expected=" << expected
                  << " diff=" << std::abs(actual - expected) << std::endl;
        std::abort();
    }
}

void test_sternheimer_pi_and_trace_log_match_diagonal_reference()
{
    librpa_int::ComplexMatrix coulomb(2, 2);
    coulomb(0, 0) = {4.0, 0.0};
    coulomb(1, 1) = {9.0, 0.0};

    librpa_int::ComplexMatrix response_m(2, 2);
    response_m(0, 0) = {-0.8, 0.0};
    response_m(1, 1) = {-0.9, 0.0};

    const auto pi = librpa_int::compute_sternheimer_pi_from_m(coulomb, response_m, 1e-12);
    require_close(pi(0, 0), {-0.2, 0.0}, 1e-12);
    require_close(pi(1, 1), {-0.1, 0.0}, 1e-12);
    require_close(pi(0, 1), {0.0, 0.0}, 1e-12);
    require_close(pi(1, 0), {0.0, 0.0}, 1e-12);

    const std::complex<double> expected_integrand = std::log(std::complex<double>(1.2, 0.0)) - 0.2 +
                                                    std::log(std::complex<double>(1.1, 0.0)) - 0.1;
    require_close(librpa_int::compute_rpa_trace_log_integrand(pi), expected_integrand, 1e-12);

    const auto result = librpa_int::compute_sternheimer_rpa_frequency(coulomb, response_m, 3, 0.5,
                                                                      0.25, 1.0, 1e-12);
    require_close(result.integrand, expected_integrand, 1e-12);
    require_close(result.energy, expected_integrand * 0.25 / librpa_int::TWO_PI, 1e-12);
}

void test_sternheimer_trace_log_stays_finite_for_large_diagonal_response()
{
    constexpr int size = 1024;
    librpa_int::ComplexMatrix pi(size, size);
    for (int index = 0; index != size; ++index)
    {
        pi(index, index) = {-1.0, 0.0};
    }

    const auto actual = librpa_int::compute_rpa_trace_log_integrand(pi);
    const auto expected = std::complex<double>(size * (std::log(2.0) - 1.0), 0.0);
    assert(std::isfinite(actual.real()));
    assert(std::isfinite(actual.imag()));
    require_close(actual, expected, 1.0e-10);

    librpa_int::ComplexMatrix pivoted_pi(2, 2);
    pivoted_pi(0, 0) = {1.0, 0.0};
    pivoted_pi(0, 1) = {-1.0, 0.0};
    pivoted_pi(1, 0) = {-1.0, 0.0};
    pivoted_pi(1, 1) = {-1.0, 0.0};
    require_close(librpa_int::compute_rpa_trace_log_integrand(pivoted_pi),
                  {0.0, librpa_int::PI}, 1.0e-12);
}

void test_sternheimer_headwing_frequency_uses_one_based_response_labels()
{
    assert(librpa_int::sternheimer_headwing_frequency_index(1, 12) == 0);
    assert(librpa_int::sternheimer_headwing_frequency_index(12, 12) == 11);
    for (const int invalid : {0, 13})
    {
        bool threw = false;
        try
        {
            (void)librpa_int::sternheimer_headwing_frequency_index(invalid, 12);
        }
        catch (const std::out_of_range &)
        {
            threw = true;
        }
        assert(threw);
    }
}

void test_sternheimer_headwing_uses_response_frequency_grid()
{
    const std::vector<std::pair<int, double>> metadata{
        {1, 0.01939223117160}, {2, 0.06206988944744}, {1, 0.01939223117160}, {2, 0.06206988944744}};
    const auto frequencies = librpa_int::sternheimer_frequency_grid_from_metadata(metadata, 2);
    assert(frequencies.size() == 2);
    assert(frequencies[0] == metadata[0].second);
    assert(frequencies[1] == metadata[1].second);

    for (const auto &invalid :
         {std::vector<std::pair<int, double>>{{1, 0.01}, {2, 0.02}, {2, 0.03}},
          std::vector<std::pair<int, double>>{{1, 0.01}},
          std::vector<std::pair<int, double>>{{1, 0.02}, {2, 0.01}}})
    {
        bool threw = false;
        try
        {
            (void)librpa_int::sternheimer_frequency_grid_from_metadata(invalid, 2);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        assert(threw);
    }
}

void test_sternheimer_headwing_accepts_recomputed_frequency_roundoff()
{
    const std::vector<std::pair<int, double>> metadata{
        {1, 0.6787171755480910}, {2, 77.73973043128609},
        {1, 0.6787171755493192}, {2, 77.73973043142676}};
    const auto frequencies = librpa_int::sternheimer_frequency_grid_from_metadata(metadata, 2);
    assert(frequencies.size() == 2);
}

void test_sternheimer_head_only_replaces_gamma_head()
{
    librpa_int::ComplexMatrix coulomb(2, 2);
    coulomb(0, 0) = {9.0, 0.0};
    coulomb(1, 1) = {4.0, 0.0};

    librpa_int::ComplexMatrix response_m(2, 2);
    response_m(0, 0) = {-3.6, 0.0};
    response_m(1, 1) = {-0.8, 0.0};

    librpa_int::SternheimerRpaHeadwingInput headwing;
    headwing.mode = "head_only";
    headwing.head = librpa_int::ComplexMatrix(3, 3);
    headwing.head(0, 0) = {-0.1, 0.0};
    headwing.head(1, 1) = {-0.1, 0.0};
    headwing.head(2, 2) = {-0.1, 0.0};

    const auto result = librpa_int::compute_sternheimer_rpa_frequency_headwing(
        coulomb, response_m, headwing, 1, 0.5, 0.25, 1.0, 1e-12);
    const auto expected = std::log(std::complex<double>(1.1, 0.0)) - 0.1 +
                          std::log(std::complex<double>(1.2, 0.0)) - 0.2;
    require_close(result.integrand, expected, 1e-12);
}

void test_sternheimer_headwing_dense_projection_matches_direct_reference()
{
    librpa_int::ComplexMatrix coulomb(3, 3);
    coulomb(0, 0) = {9.0, 0.0};
    coulomb(1, 1) = {4.0, 0.0};
    coulomb(2, 2) = {1.0, 0.0};

    librpa_int::ComplexMatrix response_m(3, 3);
    response_m(0, 0) = {-2.7, 0.0};
    response_m(1, 1) = {-0.8, 0.0};
    response_m(2, 2) = {-0.1, 0.0};
    response_m(0, 1) = {0.12, 0.03};
    response_m(1, 0) = std::conj(response_m(0, 1));
    response_m(0, 2) = {0.03, -0.06};
    response_m(2, 0) = std::conj(response_m(0, 2));
    response_m(1, 2) = {0.04, 0.02};
    response_m(2, 1) = std::conj(response_m(1, 2));

    librpa_int::SternheimerRpaHeadwingInput headwing;
    headwing.mode = "head_only";
    headwing.head = librpa_int::ComplexMatrix(3, 3);
    headwing.head(0, 0) = {-0.03, 0.0};
    headwing.head(1, 1) = {-0.05, 0.0};
    headwing.head(2, 2) = {-0.07, 0.0};

    const auto result = librpa_int::compute_sternheimer_rpa_frequency_headwing(
        coulomb, response_m, headwing, 1, 0.5, 0.25, 1.0, 1e-12);

    librpa_int::ComplexMatrix expected_pi(3, 3);
    const double eigenvalues[] = {9.0, 4.0, 1.0};
    for (int i = 0; i != 3; ++i)
    {
        for (int j = 0; j != 3; ++j)
        {
            expected_pi(i, j) = response_m(i, j) / std::sqrt(eigenvalues[i] * eigenvalues[j]);
        }
    }
    expected_pi(0, 0) = {-0.05, 0.0};
    require_close(result.integrand, librpa_int::compute_rpa_trace_log_integrand(expected_pi),
                  1e-12);
}

void test_sternheimer_qavg_uses_analytic_head_and_wing()
{
    librpa_int::ComplexMatrix coulomb(2, 2);
    coulomb(0, 0) = {9.0, 0.0};
    coulomb(1, 1) = {4.0, 0.0};

    librpa_int::ComplexMatrix response_m(2, 2);
    response_m(0, 0) = {-3.6, 0.0};
    response_m(1, 1) = {-0.8, 0.0};

    librpa_int::SternheimerRpaHeadwingInput headwing;
    headwing.mode = "qavg";
    headwing.head = librpa_int::ComplexMatrix(3, 3);
    headwing.head(0, 0) = {-0.1, 0.0};
    headwing.head(1, 1) = {-0.1, 0.0};
    headwing.head(2, 2) = {-0.1, 0.0};
    headwing.wing_mu = librpa_int::ComplexMatrix(2, 3);
    headwing.wing_mu(1, 0) = {0.025, 0.0};
    headwing.directions = {{{1.0, 0.0, 0.0}, 1.0}};

    const auto result = librpa_int::compute_sternheimer_rpa_frequency_headwing(
        coulomb, response_m, headwing, 1, 0.5, 0.25, 1.0, 1e-12);
    const double schur = 1.1 - 0.05 * 0.05 / 1.2;
    const auto expected = std::complex<double>(-0.3, 0.0) +
                          std::log(std::complex<double>(1.2, 0.0)) +
                          std::log(std::complex<double>(schur, 0.0));
    require_close(result.integrand, expected, 1e-12);
}

void test_sternheimer_qavg_matches_standard_rpa_headwing_average()
{
    librpa_int::ComplexMatrix coulomb(2, 2);
    coulomb(0, 0) = {9.0, 0.0};
    coulomb(1, 1) = {4.0, 0.0};

    librpa_int::ComplexMatrix response_m(2, 2);
    response_m(0, 0) = {-3.6, 0.0};
    response_m(1, 1) = {-0.8, 0.0};

    librpa_int::SternheimerRpaHeadwingInput headwing;
    headwing.mode = "qavg";
    headwing.head = librpa_int::ComplexMatrix(3, 3);
    headwing.head(0, 0) = {-0.1, 0.0};
    headwing.head(1, 1) = {-0.2, 0.0};
    headwing.head(2, 2) = {-0.3, 0.0};
    headwing.wing_mu = librpa_int::ComplexMatrix(2, 3);
    headwing.wing_mu(1, 0) = {0.025, 0.010};
    headwing.wing_mu(1, 1) = {-0.015, 0.005};
    headwing.directions = {{{1.0, 0.0, 0.0}, 0.25}, {{0.0, 1.0, 0.0}, 0.75}};

    const auto sternheimer = librpa_int::compute_sternheimer_rpa_frequency_headwing(
        coulomb, response_m, headwing, 1, 0.5, 0.25, 1.0, 1e-12);

    const std::complex<double> body{-0.2, 0.0};
    const std::complex<double> body_inverse = 1.0 / (1.0 - body);
    const std::array<std::complex<double>, 3> wing{
        2.0 * headwing.wing_mu(1, 0), 2.0 * headwing.wing_mu(1, 1), 2.0 * headwing.wing_mu(1, 2)};
    librpa_int::matrix_m<std::complex<double>> standard_head(
        std::vector<std::vector<std::complex<double>>>{
            {headwing.head(0, 0), headwing.head(0, 1), headwing.head(0, 2)},
            {headwing.head(1, 0), headwing.head(1, 1), headwing.head(1, 2)},
            {headwing.head(2, 0), headwing.head(2, 1), headwing.head(2, 2)}},
        librpa_int::MAJOR::COL);
    librpa_int::matrix_m<std::complex<double>> standard_schur(3, 3, librpa_int::MAJOR::COL);
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        for (int beta = 0; beta != 3; ++beta)
        {
            standard_schur(alpha, beta) = (alpha == beta ? 1.0 : 0.0) - headwing.head(alpha, beta) -
                                          std::conj(wing[alpha]) * body_inverse * wing[beta];
        }
    }
    const std::vector<double> qx{1.0, 0.0};
    const std::vector<double> qy{0.0, 1.0};
    const std::vector<double> qz{0.0, 0.0};
    const std::vector<double> weights{0.25, 0.75};
    const auto standard = librpa_int::compute_rpa_chi0v_headwing_trace_log_average(
        standard_head, standard_schur, body, std::log(1.0 - body), qx, qy, qz, weights);

    require_close(sternheimer.integrand, standard, 1e-12);
}

void test_sternheimer_strict_2d_qavg_integrates_radial_dependence()
{
    librpa_int::ComplexMatrix coulomb(2, 2);
    coulomb(0, 0) = {9.0, 0.0};
    coulomb(1, 1) = {4.0, 0.0};

    librpa_int::ComplexMatrix response_m(2, 2);
    response_m(0, 0) = {-3.6, 0.0};
    response_m(1, 1) = {-0.8, 0.0};

    constexpr double qmax = 0.2;
    librpa_int::SternheimerRpaHeadwingInput headwing;
    headwing.mode = "qavg";
    headwing.strict_2d_radial = true;
    headwing.gamma_area = librpa_int::PI * qmax * qmax;
    headwing.head = librpa_int::ComplexMatrix(3, 3);
    headwing.head(0, 0) = {-0.1, 0.0};
    headwing.head(1, 1) = {-0.1, 0.0};
    headwing.head(2, 2) = {-0.1, 0.0};
    headwing.wing_mu = librpa_int::ComplexMatrix(2, 3);
    headwing.wing_mu(1, 0) = {0.025, 0.0};
    headwing.directions = {{{1.0, 0.0, 0.0}, librpa_int::TWO_PI, qmax}};

    const auto result = librpa_int::compute_sternheimer_rpa_frequency_headwing(
        coulomb, response_m, headwing, 1, 0.5, 0.25, 1.0, 1e-12);

    const std::complex<double> trace_body{-0.2, 0.0};
    const auto logdet_body = std::log(std::complex<double>(1.2, 0.0));
    const std::complex<double> schur = 1.1 - 0.05 * 0.05 / 1.2;
    const auto schur_a = schur - 1.0;
    const auto expected =
        trace_body + logdet_body - 0.1 * (2.0 * qmax / 3.0) +
        librpa_int::TWO_PI * librpa_int::strict_2d_radial_log_integral(schur_a, qmax) /
            headwing.gamma_area;
    require_close(result.integrand, expected, 1e-12);
}

void test_sternheimer_option53_non_leading_head_direction_matches_basis_rotation()
{
    // 4x4 diagonal Coulomb with 3 active modes (9, 4, 1) and 1 filtered mode (-0.1).
    librpa_int::ComplexMatrix coulomb(4, 4);
    coulomb(0, 0) = {9.0, 0.0};
    coulomb(1, 1) = {4.0, 0.0};
    coulomb(2, 2) = {1.0, 0.0};
    coulomb(3, 3) = {-0.1, 0.0};

    // Non-diagonal Hermitian response M = V * chi0 * V in the active 3x3 subspace.
    // Choose pi_act directly, then set M_ij = sqrt(lambda_i * lambda_j) * pi_act(i, j).
    const double ev[3] = {9.0, 4.0, 1.0};
    const std::complex<double> pi_act[3][3] = {
        {{-0.35, 0.0}, {0.05, 0.02}, {-0.03, 0.01}},
        {{0.05, -0.02}, {-0.22, 0.0}, {0.04, -0.015}},
        {{-0.03, -0.01}, {0.04, 0.015}, {-0.12, 0.0}}};
    librpa_int::ComplexMatrix response_m(4, 4);
    for (int i = 0; i != 3; ++i)
        for (int j = 0; j != 3; ++j)
            response_m(i, j) = std::sqrt(ev[i] * ev[j]) * pi_act[i][j];
    // Add nonzero entries in filtered mode 3 to confirm filtering removes them.
    response_m(3, 3) = {-0.5, 0.0};

    // Tilted raw s-head direction NOT aligned with leading mode 0, with a component
    // in the filtered mode 3: u_raw = [0.6, 0.8, 0.0, 0.5].
    // After projecting out filtered mode 3 and normalizing: c_hat = [0.6, 0.8, 0.0].
    // Explicit orthonormal basis of the 3D active space:
    //   b0 = c_hat = [0.6, 0.8, 0.0]
    //   b1 = [-0.8, 0.6, 0.0]
    //   b2 = [0.0, 0.0, 1.0]
    const double B[3][3] = {
        {0.6, -0.8, 0.0},
        {0.8, 0.6, 0.0},
        {0.0, 0.0, 1.0}};

    librpa_int::SternheimerRpaHeadwingInput headwing;
    headwing.mode = "qavg";
    headwing.head_direction = {0.6, 0.8, 0.0, 0.5};
    headwing.head = librpa_int::ComplexMatrix(3, 3);
    headwing.head(0, 0) = {-0.11, 0.0};
    headwing.head(1, 1) = {-0.17, 0.0};
    headwing.head(2, 2) = {-0.23, 0.0};
    headwing.wing_mu = librpa_int::ComplexMatrix(4, 3);
    headwing.wing_mu(0, 0) = {0.02, 0.005};
    headwing.wing_mu(1, 0) = {-0.03, 0.01};
    headwing.wing_mu(2, 0) = {0.015, -0.004};
    headwing.wing_mu(0, 1) = {-0.01, 0.003};
    headwing.wing_mu(1, 1) = {0.025, -0.008};
    headwing.wing_mu(2, 1) = {-0.02, 0.006};
    headwing.wing_mu(3, 0) = {0.9, 0.0};  // filtered mode must not affect result
    headwing.directions = {{{1.0, 0.0, 0.0}, 0.4}, {{0.0, 1.0, 0.0}, 0.6}};

    // Build explicit 2x2 body (in {b1, b2}) and 2x3 wing reference.
    librpa_int::ComplexMatrix pi_rot(3, 3);
    for (int p = 0; p != 3; ++p)
        for (int q = 0; q != 3; ++q)
            for (int i = 0; i != 3; ++i)
                for (int j = 0; j != 3; ++j)
                    pi_rot(p, q) += B[i][p] * pi_act[i][j] * B[j][q];

    librpa_int::ComplexMatrix body_2x2(2, 2);
    for (int p = 0; p != 2; ++p)
        for (int q = 0; q != 2; ++q)
            body_2x2(p, q) = pi_rot(p + 1, q + 1);

    const auto body_int = librpa_int::compute_rpa_trace_log_integrand(body_2x2);
    const auto trace_body = body_2x2(0, 0) + body_2x2(1, 1);
    const auto logdet_body = body_int - trace_body;

    // Explicit 2x2 inverse of (I - body_2x2)
    const auto a00 = std::complex<double>(1.0, 0.0) - body_2x2(0, 0);
    const auto a01 = -body_2x2(0, 1);
    const auto a10 = -body_2x2(1, 0);
    const auto a11 = std::complex<double>(1.0, 0.0) - body_2x2(1, 1);
    const auto det = a00 * a11 - a01 * a10;
    const std::complex<double> binv[2][2] = {{a11 / det, -a01 / det}, {-a10 / det, a00 / det}};

    std::complex<double> wing_2x3[2][3];
    for (int p = 0; p != 2; ++p)
    {
        for (int alpha = 0; alpha != 3; ++alpha)
        {
            std::complex<double> val = 0.0;
            for (int i = 0; i != 3; ++i)
                val += B[i][p + 1] * std::sqrt(ev[i]) * headwing.wing_mu(i, alpha);
            wing_2x3[p][alpha] = val;
        }
    }

    librpa_int::matrix_m<std::complex<double>> ref_head(3, 3, librpa_int::MAJOR::COL);
    librpa_int::matrix_m<std::complex<double>> ref_schur(3, 3, librpa_int::MAJOR::COL);
    for (int alpha = 0; alpha != 3; ++alpha)
    {
        for (int beta = 0; beta != 3; ++beta)
        {
            ref_head(alpha, beta) = headwing.head(alpha, beta);
            std::complex<double> corr = 0.0;
            for (int p = 0; p != 2; ++p)
                for (int q = 0; q != 2; ++q)
                    corr += std::conj(wing_2x3[p][alpha]) * binv[p][q] * wing_2x3[q][beta];
            ref_schur(alpha, beta) =
                (alpha == beta ? 1.0 : 0.0) - headwing.head(alpha, beta) - corr;
        }
    }

    // 1) Verify 3D qavg with option-53 head_direction
    const auto res_3d = librpa_int::compute_sternheimer_rpa_frequency_headwing(
        coulomb, response_m, headwing, 1, 0.5, 0.25, 1.0, 1e-12);
    const auto exp_3d = librpa_int::compute_rpa_chi0v_headwing_trace_log_average(
        ref_head, ref_schur, trace_body, logdet_body, {1.0, 0.0}, {0.0, 1.0}, {0.0, 0.0},
        {0.4, 0.6});
    require_close(res_3d.integrand, exp_3d, 1e-12);

    // 2) Verify strict-2D qavg with option-53 head_direction
    constexpr double qmax = 0.2;
    headwing.strict_2d_radial = true;
    headwing.gamma_area = librpa_int::PI * qmax * qmax;
    headwing.directions = {{{1.0, 0.0, 0.0}, 0.4 * librpa_int::TWO_PI, qmax},
                           {{0.0, 1.0, 0.0}, 0.6 * librpa_int::TWO_PI, qmax}};
    const auto res_2d = librpa_int::compute_sternheimer_rpa_frequency_headwing(
        coulomb, response_m, headwing, 1, 0.5, 0.25, 1.0, 1e-12);
    const auto exp_2d = librpa_int::compute_strict_2d_rpa_chi0v_trace_log_average(
        ref_head, ref_schur, trace_body, logdet_body, {1.0, 0.0}, {0.0, 1.0},
        {0.4 * librpa_int::TWO_PI, 0.6 * librpa_int::TWO_PI}, {qmax, qmax}, headwing.gamma_area);
    require_close(res_2d.integrand, exp_2d, 1e-12);

    // 3) Verify head_only with option-53 head_direction
    headwing.mode = "head_only";
    headwing.strict_2d_radial = false;
    const auto res_ho = librpa_int::compute_sternheimer_rpa_frequency_headwing(
        coulomb, response_m, headwing, 1, 0.5, 0.25, 1.0, 1e-12);
    auto pi_rot_ho = pi_rot;
    pi_rot_ho(0, 0) = (headwing.head(0, 0) + headwing.head(1, 1) + headwing.head(2, 2)) / 3.0;
    require_close(res_ho.integrand, librpa_int::compute_rpa_trace_log_integrand(pi_rot_ho), 1e-12);
}

void test_sternheimer_deweight_recovers_chi0_and_filters_small_modes()
{
    librpa_int::ComplexMatrix v(3, 3);
    v(0, 0) = {5.0, 0.0};
    v(1, 1) = {3.0, 0.0};
    v(2, 2) = {1.0e-6, 0.0};
    v(0, 1) = {0.4, 0.2};
    v(1, 0) = std::conj(v(0, 1));

    librpa_int::ComplexMatrix chi0_ref(3, 3);
    chi0_ref(0, 0) = {-0.25, 0.0};
    chi0_ref(1, 1) = {-0.40, 0.0};
    chi0_ref(0, 1) = {0.05, -0.03};
    chi0_ref(1, 0) = std::conj(chi0_ref(0, 1));
    chi0_ref(2, 2) = {-0.75, 0.0};

    const auto m = v * chi0_ref * v;
    int retained = 0;
    const auto chi0_out = librpa_int::deweight_sternheimer_response(v, m, 1.0e-4, &retained);
    assert(retained == 2);
    require_close(chi0_out(0, 0), chi0_ref(0, 0), 1.0e-12);
    require_close(chi0_out(1, 1), chi0_ref(1, 1), 1.0e-12);
    require_close(chi0_out(0, 1), chi0_ref(0, 1), 1.0e-12);
    require_close(chi0_out(1, 0), chi0_ref(1, 0), 1.0e-12);
    require_close(chi0_out(2, 2), {0.0, 0.0}, 1.0e-12);
    require_close(chi0_out(0, 2), {0.0, 0.0}, 1.0e-12);
}
}  // namespace

int main()
{
    test_sternheimer_pi_and_trace_log_match_diagonal_reference();
    test_sternheimer_trace_log_stays_finite_for_large_diagonal_response();
    test_sternheimer_headwing_frequency_uses_one_based_response_labels();
    test_sternheimer_headwing_uses_response_frequency_grid();
    test_sternheimer_headwing_accepts_recomputed_frequency_roundoff();
    test_sternheimer_head_only_replaces_gamma_head();
    test_sternheimer_headwing_dense_projection_matches_direct_reference();
    test_sternheimer_qavg_uses_analytic_head_and_wing();
    test_sternheimer_qavg_matches_standard_rpa_headwing_average();
    test_sternheimer_strict_2d_qavg_integrates_radial_dependence();
    test_sternheimer_option53_non_leading_head_direction_matches_basis_rotation();
    test_sternheimer_deweight_recovers_chi0_and_filters_small_modes();
    return 0;
}

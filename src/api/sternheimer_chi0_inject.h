#pragma once

#include "librpa_options.h"
#include "../math/complexmatrix.h"

namespace librpa_int
{

class Dataset;

//! Compute the filtered inverse of a Hermitian matrix, retaining eigenmodes
//! with eigenvalue strictly greater than `threshold`.
ComplexMatrix compute_filtered_inverse_hermitian(const ComplexMatrix &coulomb,
                                                 double threshold,
                                                 int *n_retained = nullptr);

//! De-weight a Sternheimer response matrix from the Coulomb-weighted convention
//! M(q, iw) = V(q) chi0(q, iw) V(q) back to chi0(q, iw) = V^{-1} M V^{-1} using
//! filtered Hermitian inversion with eigenvalue cutoff `threshold`.
ComplexMatrix deweight_sternheimer_response(const ComplexMatrix &coulomb,
                                            const ComplexMatrix &response_m,
                                            double threshold,
                                            int *n_retained = nullptr);

//! Fill the response-function container of the dataset from external
//! Sternheimer chi0 v1 response files, replacing the internal space-time
//! build in the G0W0 path.
//!
//! Requires opts.use_sternheimer_chi0 and a populated opts.sternheimer_chi0_dir
//! holding response files `v1_sternheimer_chi0_iq_<iq>_ifreq_<if>_rank0.dat`
//! and the q-point manifest `v1_sternheimer_qpoints.dat`. Each manifest q is
//! matched to a dataset k-point modulo reciprocal-lattice integers, and each
//! response file frequency must match the generated imaginary-frequency grid;
//! mismatches raise runtime errors instead of silently proceeding.
//! When opts.use_sternheimer_chi0_deweight is enabled, each loaded matrix is
//! transformed from M = V chi0 V to chi0 = V^{-1} M V^{-1} using the dataset
//! bare Coulomb matrix `ds.vq` and `opts.sternheimer_chi0_deweight_threshold`.
void inject_sternheimer_chi0(Dataset &ds, const LibrpaOptions &opts);

}

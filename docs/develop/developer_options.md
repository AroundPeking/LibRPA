# Developer options

These internal options are read from the standalone driver's input and stored
in the C++ `DevOptions` structure (`src/utils/dev_options.h`). They are intended
for development and prototype comparisons rather than the public C/Fortran
options interface.

## Real FP64 Gamma screening

For scalar, non-SOC calculations on a single Gamma k point and q point
with one BvK cell, Wc screening uses real FP64 under the real orbital and
auxiliary-basis input convention. Selection uses this mesh and spinor metadata;
it does not scan matrix values or apply an imaginary-part tolerance. Arbitrary
complex auxiliary-basis representations are outside this real-path contract.

The caller must supply real-valued scalar orbitals and a real-valued auxiliary
basis in the representation actually used for screening. This condition must
remain true after any auxiliary-basis compression or transformation. Complex
storage of real-valued data is allowed, but an arbitrary complex rephasing or
basis transformation is not covered. A single Gamma point and the absence of
SOC alone do not establish this input condition. The implementation assumes
this contract; it neither verifies it by scanning matrix entries nor provides
an automatic complex fallback for inputs that violate it.

This includes no head correction and real head-only corrections (ordinary or
s-projected). Imaginary-frequency scalar dielectric heads use real storage
throughout the internal interface, matching the existing public input.
Dense GW keeps these tiles real through
the cosine transform. Full head/wing, spinor and symmetry-restored chi0
calculations use complex FP64. On a multi-k mesh every q uses complex FP64,
including Gamma, for the Coulomb powers, dielectric solve and Wc products.

## Gamma optical correction inputs

When a head correction is supplied at Gamma, options `5` and `53` construct
the head direction from the s-only submatrix of the bare Coulomb matrix used
in the dielectric. This submatrix must have a real symmetric representation
in the active auxiliary basis, including after compression or transformation.
Complex storage of real-valued entries is allowed. Auxiliary l-shell metadata
must describe that basis, with at least one s shell and a positive s-head mode.
For option `5`, the supplied real imaginary-frequency dielectric heads must
match the calculation's frequency grid.

These s-head conditions also apply to Gamma on a multi-k mesh, where the Wc
calculation uses complex arithmetic. They are separate from the single-Gamma
real-Wc conditions above. Full head/wing options `3` and `53` retain complex
screening; option `3` does not use the s-only head construction.

The s-head implementation extracts real components and uses a real symmetric
eigensolver. It does not test imaginary components against a tolerance or
switch to a complex s-head construction. Inputs with a nonzero imaginary
s-only Coulomb block are outside this contract, including arbitrary complex
rephasings of s functions that produce such a block. Removing the old
imaginary-part diagnostic does not extend the supported input representation.

## `use_mixed_type_ddla`

- Default: `false`.
- Prerequisites: a `LIBRPA_USE_DDLA=ON` build and `linear_algorithm = ddla`.
- Enable with `use_mixed_type_ddla = true` in the driver input.

The option selects mixed real/complex FP64 products in eligible cRPA
pair-density contractions. The CPU-handle path keeps the real coefficients
in native storage. Wc selects its scalar type independently.

## Prototype and diagnostic options

The switches below are read from the standalone driver's input and stored in
`DevOptions`. They are not environment variables. Diagnostic and A-B
comparison paths default to off; production acceleration paths default to on.
Every rank parses the same input file, and the collective tetrahedron/Wc paths
additionally check that all ranks agree before MPI communication.

| Option | Default | Effect |
| --- | --- | --- |
| `tetra_full_gw` | `false` | Unfolded tetrahedron real-space grid for finite-temperature GW. |
| `tetra_source_g` | `false` | Tetrahedron source-G transform; implied by `tetra_full_gw`. |
| `tetra_q2r_diag` | `false` | Tetrahedron q-to-R quadrature; implied by `tetra_full_gw`. |
| `tetra_gamma_cell_average` | `false` | Gamma-cell average instead of a nodal vertex (requires `tetra_q2r_diag`). |
| `tetra_image_factor` | `3` | Positive odd image factor of the unfolded k grid; invalid values are rejected at input parsing. |
| `thermal_real_tensor` | `true` | Certification and use of a strictly real finite-temperature G(R, tau). |
| `thermal_kms_fold` | `true` | KMS time-mirror folding and the real-tensor chi0 fast path. |
| `rpa_lambda` | `1.0` | Prototype coupling constant of finite-temperature AC-RPA; must be finite and in [0, 1]. |
| `wing_gpu` | `true` | Batched device contraction for head/wing paths. |
| `headwing_fast_full_bz` | `true` | Fast exact full-BZ head/wing contraction. |
| `exx_gpu` | `true` | Device execution of the LibGDLA EXX contraction. |
| `sigc_ks_fast` | `true` | Frequency-distributed dense BLAS R-to-k Fourier transform and OpenMP AO-to-KS projection for serial-eigenvector `Sigma_c` (`n_aos <= 1024`, `n_bands <= 1024`). |
| `chi0_q_batch_auto` | `true` | Automatic batched dense-panel R-to-q Fourier transform and ABF shrink/unfold for scalar `chi0` and `Wc`. |
| `chi0_q_batch_auto_gpu` | `true` | Device execution of automatic `chi0_q_batch_auto` projection products when `use_gpu` is active. |
| `wc_q_pool` | `true` | Automatic 1x1 per-rank q-group pool parallelism in `compute_Wc_freq_q` when multiple non-Gamma q-points fit on a single rank (`n_abf <= 1024`). |
| `direct_chi0_bandpair_diag` | `false` | Direct band-pair chi0 diagnostic. |
| `direct_chi0_bandpair_vertex_export` | `false` | Export the direct band-pair vertex. |
| `direct_chi0_bandpair_tetra_diag` | `false` | Tetrahedron quadrature inside the direct band-pair diagnostic. |
| `direct_chi0_bandpair_tetra_reference` | `false` | Replace chi0 with the independent tetrahedron band-pair reference. |
| `direct_compressed_sigc_diag` | `false` | Contract Sigma_c in compressed ABFs (requires `use_shrink_abfs`). |
| `disable_sigc_rspace_symmetry_diag` | `false` | Disable real-space Sigma_c symmetry for A-B comparison. |
| `strict2d_qmember_diag` | `false` | Single-q-member A-B comparison for strict 2D Sigma_c. |
| `metal_2d_static_body_audit` | `false` | Static 2D body vertex audit (requires finite-temperature occupations). |
| `use_gamma_shrink_transform_diag` | `false` | Gamma shrink-transform A-B comparison. |

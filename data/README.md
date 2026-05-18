# Pantheon+ data

This directory is `.gitignored` except for this README. The two files
below must be downloaded once and placed here for any script to run.

## Files

1. **Supernova catalog** (~600 kB, 1701 SNe Ia, 47 columns):

       data/PantheonData.txt

   Download `Pantheon+SH0ES.dat` from the [PantheonPlusSH0ES DataRelease](
   https://github.com/PantheonPlusSH0ES/DataRelease/tree/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR)
   and save it here as `PantheonData.txt` — the filename the loader in
   `src/cosmo_sbi/data.py` expects. Whitespace-delimited, header row
   starts the file.

   Key columns we use:
   - `zHD` — Hubble-diagram redshift (peculiar-velocity-corrected)
   - `MU_SH0ES` — observed distance modulus
   - `MU_SH0ES_ERR_DIAG` — diagonal error (NOT used for the
     likelihood; we use the full covariance below — this column is
     only used for plotting error bars on the Hubble diagram)

2. **Full stat+sys covariance matrix** (~23 MB):

       data/Pantheon+SH0ES_STAT+SYS.cov

   Same source folder. Format: first line is the matrix dimension N
   (= 1701), followed by N*N entries, one float per line, row-major.
   The loader in `src/cosmo_sbi/data.py` parses this and returns a
   torch tensor of shape (N, N).

   The off-diagonal entries encode correlated systematic
   uncertainties (calibration, peculiar-velocity, intrinsic-scatter
   modelling, ...). Using only the diagonal of this matrix instead
   of the full covariance is the most common methodological error
   in beginner cosmology fits. We do not make it.

## Reference

Brout et al. 2022, ApJ 938, 110. The Pantheon+ Analysis: Cosmological
Constraints.

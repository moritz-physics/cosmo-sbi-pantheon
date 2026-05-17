# cosmo-sbi-pantheon

Simulation-based inference for cosmological parameters from Pantheon+
supernovae. A conditional normalizing flow learns the amortized posterior
p(theta | x) for the LCDM and wCDM models, validated against an emcee
MCMC reference and capped with a Bayes-factor model comparison via
nested sampling.

**Status:** scaffolded, implementation in progress. README will be
filled in with findings as the project completes.

## Quick start

```sh
git clone <repo-url> cosmo-sbi-pantheon
cd cosmo-sbi-pantheon
uv sync
```

Download Pantheon+ data and covariance (see `data/README.md`), then:

```sh
uv run python scripts/00_data_check.py
```

## Findings

_To be filled in._

## Methodology

_To be filled in._

## Repository layout

See `CLAUDE.md` for the full module map and conventions.

## What I learned

_To be filled in._

## References

See `CLAUDE.md` for the references list.

## License

MIT. Moritz Heidtmann, 2026.

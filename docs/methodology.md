# Methodology

Company selection is frozen in `configs/universe.yaml`; index definitions come from
`configs/feature_families.yaml`. Each observation represents an earnings event and every source
window ends before its cutoff. SEC facts retain earliest filing lineage and discrete-quarter rules.
Repository ownership is time varying. Training-fold scalers never see test rows.

Evaluation includes persistence, financial, market, equal-weight OSS, regularized linear and tree
models; company/time fixed effects use company-clustered errors. Placebos include future activity,
random mappings, permuted targets, irrelevant repositories and shifted dates. Confirmatory
p-values use Benjamini–Hochberg adjustment. See `docs/data_dictionary.md` for metric definitions.


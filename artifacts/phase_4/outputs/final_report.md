# Final research report

Generated automatically from stored artifacts. The bundled results use deterministic synthetic
fixtures and do not establish real-world predictive value.

## Did open-source data improve prediction?

In the fixture expanding-window evaluation, the financial-and-market MAE was 0.036573 and
the full model MAE was 0.031798, a relative change of 13.05%. This is pipeline evidence,
not an empirical investment finding. Final holdout MAE was 0.041079.

## Which families mattered?

The machine-readable ablation table contains 8 identical-fold removals. No family is
described causally.

## Which hypotheses failed?

BH-adjusted failed hypotheses: H1, H2, H3, H4, H5.
All raw and adjusted p-values remain available; exploratory claims are not promoted to confirmed.

## Robustness and generalization

The pipeline ran 10 real/placebo/robustness variants, an unseen-company holdout, and a
hashed final period. Synthetic real inputs beat mandatory nonsense controls, but that says nothing
about future performance on observed data.

## Major limitations

- Public demo data is synthetic.
- Company-project attribution and employee identity can be uncertain.
- Package downloads include bots, CI and mirrors.
- Historical analyst consensus is unavailable.
- Association is not causation; public activity may already be priced in.

## What would improve the research?

Run live point-in-time collectors over a longer archived history, obtain historical consensus,
manually validate semantic labels, and repeat the locked evaluation without altering hypotheses.

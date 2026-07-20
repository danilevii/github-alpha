# Pipeline

```text
immutable raw fixtures/live cache
        | SEC / GitHub / npm normalization
        v
point-in-time company-event panel
        | training-only transforms
        +--> fixed-effects inference
        +--> expanding-window + company holdout
        +--> placebo / ablation / heterogeneity
        v
hashed final-test predictions --> API --> evidence-first website/report
```


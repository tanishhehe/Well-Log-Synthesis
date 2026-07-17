# Synthetic Shear Sonic (DTS) Log Generation — FORCE 2020 Well Log Dataset

A domain-first petrophysical workflow for generating a missing shear sonic (DTS) log from
commonly-available well logs, validated against real field data and deliberately tested against
(and found not to need) more complex machine learning.

## The problem

Shear sonic logging is often skipped due to cost and time, particularly on older wells or wells
logged under time pressure, despite DTS being essential for geomechanics and seismic tie work.
This project builds a validated method to generate a synthetic DTS curve for wells that never had
one run, using the compressional sonic (DTC) log and, where tested, additional standard logs.

## Dataset

FORCE 2020 (Norwegian Continental Shelf well logs), 21 wells. 13 wells have real, usable DTS
(used for training and honest leave-one-well-out validation); 8 wells have zero DTS at all and
serve as the actual deployment targets — synthetic curves were generated for these using the
validated method, with no ground truth available to check them, which is the real, honest
deployment scenario this project is built for.

## Methodology

1. **Fixed, literature-standard baseline**: Castagna's mudrock line (Vs = 0.862·Vp − 1.172),
   applied directly with its originally published coefficients. Result: 27.08 us/ft mean absolute
   error, pooled across wells, but wildly inconsistent well to well.
2. **Diagnosed the inconsistency properly, rejecting two plausible-but-wrong theories first.**
   Lithology mismatch (Castagna's known weakness in carbonates) was tested using the dataset's own
   lithology labels and did not explain the pattern. Borehole washout (CALI vs. bit size) was
   tested and also ruled out. The actual explanation: R-squared is a misleading metric on wells
   with naturally low DTS variance, where even a small absolute error produces a poor R-squared —
   MAE told the real story, correctly identifying two entirely different wells as the actual worst
   performers.
3. **Recalibrated the same two-parameter relationship to this specific field**, using strict
   leave-one-well-out validation (each well predicted using coefficients fit only from the other
   12). Result: 17.36 us/ft mean absolute error, a 36% improvement, directly confirming the issue
   was Castagna's coefficients being calibrated for a different basin's rock, not a flaw in the
   linear relationship itself.
4. **Tested whether additional logs (GR, RHOB, NPHI, PEF, CALI, resistivity) could improve on
   this**, via a standardized multivariate regression. Result: 17.05 us/ft — a 1.8% improvement,
   with standardized coefficients showing Vp dominating by 5-8x over every other feature. This is
   reported as a genuine negative result: added complexity was tested in good faith and did not
   earn its place, confirming the Vp-Vs relationship is fundamentally a two-variable elastic-
   property relationship at this field.
5. **Generated synthetic DTS for all 8 deployment wells** using the final recalibrated two-
   parameter model, trained on all 13 labeled wells.

## Final result

| Method | Mean Absolute Error (us/ft) |
|---|---|
| Fixed Castagna (literature coefficients) | 27.08 |
| **Recalibrated Castagna (final model)** | **17.36** |
| Multivariate (7 additional logs) | 17.05 (rejected — complexity not justified) |

## Key finding

A properly recalibrated, two-parameter, physics-grounded relationship outperformed a naive
application of a published equation by 36%, and matched a much more complex multivariate model to
within 2%. The project's core lesson mirrors the companion production-allocation project: domain
knowledge, correctly calibrated to the specific field, can match or beat added model complexity —
and the honest, evidence-based path to that conclusion (including two rejected diagnostic
hypotheses and one rejected modeling approach) is more defensible than reaching for a complex
model by default.

## Files

- `combine_wells.py`, `check_data_quality.py` — data assembly and target/feature selection
- `prepare_dts_data.py`, `check_missing_well.py` — clean train/deployment split
- `castagna_baseline.py` — fixed literature baseline
- `check_lithology_vs_fit.py`, `check_washout.py`, `check_target_variance.py` — diagnostic
  investigation, including two rejected hypotheses
- `recalibrate_castagna.py` — the final, validated model
- `multivariate_baseline.py` — the rejected added-complexity test
- `generate_synthetic_dts.py` — deployment-well synthetic log generation
- `generate_final_comparison.py` — final comparison visuals

## Tech stack

Python, pandas, scikit-learn, matplotlib
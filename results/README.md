# Experimental Results

This directory contains privacy-safe aggregate results from the final evaluation.
It does not contain utterance identifiers, RIR/noise paths, generated audio, raw
datasets, or model checkpoints.

## Evaluation Protocol

- Four acoustic conditions: RIR Mild, RIR Severe, Both Mild, and Both Severe.
- Each condition contains 3,000 paired test mixtures.
- The four-condition mean is the arithmetic mean of the four condition means.
- SI-SDRi is reported in dB; higher is better.
- STOI and PESQ-WB are also higher-is-better metrics.
- SI-SDRi, STOI, and PESQ-WB use PIT-aligned output/target pairs.
- The PESQ-WB reference is the full reverberant single-speaker target.

## Main Results

| Method | RIR Mild | RIR Severe | Both Mild | Both Severe | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained | 9.226 | 2.452 | 8.665 | 2.338 | 5.670 |
| MultiCond | 10.136 | 5.692 | 9.274 | 5.574 | 7.669 |
| MultiCond-no-early | 10.272 | 5.994 | 9.318 | 5.749 | 7.834 |
| MaskV4 | 10.240 | 5.877 | 9.360 | 5.709 | 7.796 |
| NewSev | 10.141 | 6.014 | 9.193 | 5.805 | 7.788 |
| CABR | 10.240 | 6.014 | 9.360 | 5.805 | 7.855 |

The table reports SI-SDRi. Four-condition fine-tuning accounts for most of the
gain over the public pretrained checkpoint. CABR adds a smaller,
condition-dependent improvement by retaining MaskV4 for mild conditions and
using NewSev for severe conditions. The no-early control is a strong baseline:
CABR exceeds it by only about 0.021 dB on the four-condition mean, and does not
win in every condition.

![SI-SDRi across final systems](figures/all_method_sisdri_bar.png)

## Files

| File | Contents |
| --- | --- |
| `main_metrics.csv` | SI-SDRi, STOI, and PESQ-WB by method and condition |
| `ablation_sisdri.csv` | SI-SDRi method progression, including negative/intermediate ablations |
| `paired_statistics_sisdri_stoi.csv` | paired CABR comparisons with bootstrap intervals and tests |
| `paired_statistics_pesq.csv` | selected paired PESQ-WB comparisons |
| `rir_acoustic_descriptors.csv` | aggregate TER, RT60, C50, D50, Ts, DRR, and EDT statistics |
| `rir_rt60_statistical_tests.csv` | RT60 mild/severe statistical checks |
| `gate_activation_summary.csv` | aggregate MaskV4/NewSev gate diagnostics |
| `model_parameter_counts.csv` | stored and active parameter counts |
| `figures/` | aggregate quantitative plots used for result inspection |

## Statistical Interpretation

The paired tests use the same utterance list and synthesis realization for both
methods. Small p-values should not be interpreted as large perceptual effects:
with 3,000 paired samples per condition, small stable differences can be highly
significant. Mean/median deltas, positive ratios, and confidence intervals are
therefore provided alongside p-values.

The per-utterance evaluation CSV files are intentionally excluded because they
contain source identifiers and local RIR/noise paths. The aggregate tables here
are sufficient to reproduce the reported summary claims without exposing local
filesystem or dataset metadata.


# Noisy-Reverberant Two-Talker Speech Separation

Research code for condition-aware fine-tuning and branch selection for
single-channel, two-talker speech separation under noisy and reverberant
conditions.

The implementation uses a public Conv-TasNet checkpoint as the common
initialization and evaluates four acoustic conditions:

| Condition | Reverberation | Additive noise |
| --- | --- | --- |
| RIR Mild | mild TER bucket | no |
| RIR Severe | severe TER bucket | no |
| Both Mild | mild TER bucket | WHAM! noise |
| Both Severe | severe TER bucket | WHAM! noise |

The repository intentionally excludes datasets, generated audio, model
checkpoints, experiment outputs, thesis documents, and personal information.

## Methods

- **Pretrained**: public Conv-TasNet baseline.
- **MultiCond**: four-condition fine-tuning without residual remasking.
- **MaskV4**: bounded residual redistribution intended to preserve mild-condition
  performance.
- **NewSev**: severe-focused branch initialized from the MultiCond checkpoint.
- **CABR**: condition-aware branch selection. It uses MaskV4 for mild conditions
  and NewSev for severe conditions.

The default public model identifier is:

```text
JorisCos/ConvTasNet_Libri2Mix_sepnoisy_16k
```

It is a public Hugging Face model. No Hugging Face access token is stored or
required by this repository.

## Repository Layout

```text
src/                                      training, inference, and analysis code
scripts/run_v15_multicond4_nomask_pipeline.sh
scripts/run_v15_multicond4_maskv4_pipeline.sh
scripts/run_newsev_pipeline.sh
oracle_expert_selection.py                post-hoc analysis only
requirements.txt                          direct dependencies
requirements-lock.txt                     original environment snapshot
results/                                  aggregate metrics and quantitative plots
```

## Results

The repository includes privacy-safe aggregate results for 3,000 paired test
mixtures per condition. Detailed CSV tables, paired statistics, RIR acoustic
summaries, parameter counts, and quantitative plots are under
[`results/`](results/README.md).

| Method | Mean SI-SDRi (dB) | Mean STOI | Mean PESQ-WB |
| --- | ---: | ---: | ---: |
| Pretrained | 5.670 | 0.708 | 1.364 |
| MultiCond | 7.669 | 0.761 | 1.511 |
| MultiCond-no-early | 7.834 | 0.765 | not evaluated |
| MaskV4 | 7.796 | 0.764 | 1.516 |
| NewSev | 7.788 | 0.765 | 1.530 |
| CABR | 7.855 | 0.766 | 1.528 |

These values are four-condition means. Condition-level results should be used
when assessing the mild/severe trade-off.

## Data

Obtain the datasets from their official sources:

- LibriSpeech/LibriMix speech and mixture manifests
- WHAM! noise
- OpenSLR SLR26 simulated room impulse responses

The shell scripts use relative defaults under `data/`, but every important path
can be overridden through an environment variable. Expected defaults are:

```text
data/LibriSpeech/
data/LibriSpeech_flat/
data/LibriMix2/
data/WHAM_noise/
data/RIR_bucket2_small/mild/
data/RIR_bucket2_small/severe/
```

Raw data must not be committed to Git.

## Environment

Python 3.10 was used for the original experiments. Create a virtual environment
and install the direct dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements-lock.txt` records the original workstation environment, including
CUDA-specific packages. It is provided for reference and is not guaranteed to
install unchanged on every platform.

## RIR Bucketing

The mild/severe RIR split is based on the tail-energy ratio after a 50 ms
early/late boundary:

```bash
python -m src.make_rir_buckets \
  --rir_dir /path/to/simulated_rirs_16k/smallroom \
  --out_dir data/RIR_bucket2_small
```

RT60/T60 analysis scripts are included as an independent sanity check. The
`pyroomacoustics` implementation is optional and can be installed separately.

## Training and Evaluation

Run the MultiCond baseline:

```bash
bash scripts/run_v15_multicond4_nomask_pipeline.sh
```

Run MaskV4 after the MultiCond checkpoint is available:

```bash
bash scripts/run_v15_multicond4_maskv4_pipeline.sh
```

Run the severe-focused NewSev branch:

```bash
bash scripts/run_newsev_pipeline.sh
```

Paths and run settings can be overridden without editing source code:

```bash
TRAIN_MANIFEST=/data/train.csv \
DEV_MANIFEST=/data/dev.csv \
TEST_MANIFEST=/data/test.csv \
SPEECH_ROOT=/data/LibriSpeech \
SPEECH_FLAT_ROOT=/data/LibriSpeech_flat \
NOISE_DIR=/data/wham_noise \
RIR_MILD_DIR=/data/rir/mild \
RIR_SEVERE_DIR=/data/rir/severe \
DEVICE=cuda \
bash scripts/run_v15_multicond4_nomask_pipeline.sh
```

## Evaluation Notes

- Evaluation is offline and uses a fixed manifest for paired comparisons.
- PIT alignment is applied before computing separation metrics.
- SI-SDRi and STOI are computed by the evaluation scripts.
- PESQ-WB is computed separately with `src/pesq_subset_async.py`.
- Oracle expert selection is a reference-based post-hoc upper-bound analysis,
  not a deployable inference method.

## Privacy and Secrets

Do not commit API tokens or local credentials. The project does not require a
Hugging Face token for its default public checkpoint. Store any future secrets
in environment variables or an ignored `.env` file.


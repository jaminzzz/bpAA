# bpAA

RNA model attention analysis: clustering, screening, intervention, shaping, and base-pairing Attention Agreement (bpAA).

## Install

Python 3.11+; Python 3.12 and PyTorch 2.6/CUDA 12.6 were used for validation.

```bash
python -m pip install -e .
python -m pip install -e '.[models]'  # public model interfaces
python -m pip install -e '.[test]'    # regression tests
```

Evo2 additionally uses `.[evo2]`, Transformer Engine 2.1, and FlashAttention 2.7.1. LIMBER uses `mamba-ssm==2.2.6.post3` and `causal-conv1d==1.5.3.post1`; install kernels compatible with the local PyTorch/CUDA build. These backends require a CUDA GPU. Install EVA's dependencies from its upstream repository. Model imports are lazy.

## Data and weights

Extract the two archives from the repository root:

```bash
tar --zstd -xf bpaa-data.tar.zst
tar -xzf in_house-weights.tar.gz
```

- `data/datasets/`: VL40, TS70, ArchiveII, and RNAbpFlow.
- `data/splits/`: fixed identifiers and ArchiveII families.
- `data/msa/`: actual VL40/TS70 and ArchiveII homolog contexts.
- `data/training/`: original in_house train and validation CSVs, compressed with gzip.
- `data/reference/`, `data/features/`, `data/results/`: frozen clustering parameters, compact descriptors, and numerical results.
- `weights/in_house/<variant>/`: final `model.safetensors` and `config.json`.

Dataset sources are in `data/SOURCES.csv`. in_house training data derive from [multimolecule/rnacentral.512](https://huggingface.co/datasets/multimolecule/rnacentral.512); training validation uses RNAStrAlign. The fixed training CSVs retain their original `id,tokens` columns. Each token is `base_structure`; sequence-only input uses its base component. No raw attention caches are distributed.

The 23 public checkpoints are downloaded from their original sources in [MODEL_SOURCES.csv](MODEL_SOURCES.csv). Default local weight and source paths are listed in the same file; native source trees belong under `external/`. Hugging Face interfaces use recorded snapshot revisions. RiNALMo additionally requires its original giga checkpoint to restore the nucleotide decoder. RESM uses only `RESM-650M-KDNY`; RNAverse uses Figshare file `70070067`.

ProtRNA's original H5 can be converted without TensorFlow:

```bash
python -m pip install -e '.[protrna]'
python -m bpaa.models.convert_protrna --input weights/public/protrna/ProtRNA_pretrained.h5
```

The converter verifies the original H5 and every tensor. Source and checkpoint layouts for other public models follow `MODEL_SOURCES.csv`. All paths are relative to the repository; CLI path arguments and `BPAA_ROOT` support another location.

## Run

Each entry point accepts `--model`, `--device`, `--model-config`, `--data`, and `--out`; see `--help`. Model names are listed in `MODEL_SOURCES.csv`, or `in_house/<variant>`. The ten variants are `baseline`, `absolute`, `one_head`, `recurrence_only`, `prior_recurrence`, `single_recurrent_channel`, `lower_window`, `upper_window`, `ddl`, and `attnres_block2`.

### Screening

```bash
python scripts/screening/run.py calibrate --model in_house/baseline --data data/datasets/vl40.jsonl --out results/baseline/calibration
python scripts/screening/run.py evaluate --model in_house/baseline --calibration results/baseline/calibration/val_allheads.csv --out results/baseline/ts70
python scripts/screening/run.py lofo --model in_house/baseline --data data/datasets/archiveii.jsonl.gz --out results/baseline/lofo
```

RNAbpFlow uses `evaluate --data data/datasets/rnabpflow.jsonl.gz --channel 0` (repeat for channels 1 and 2). Thresholds and head selection remain frozen on VL40. RNA-MSM requires `--msa data/msa/vlts.jsonl.gz`, or the ArchiveII context file for ArchiveII; missing contexts raise an error.

### Clustering

```bash
python scripts/clustering/run.py extract --model in_house/baseline --data data/datasets/vl40.jsonl --out results/baseline/vl40_features.npz
python scripts/clustering/run.py project --features results/baseline/vl40_features.npz --out results/baseline/vl40_clusters.csv
```

`project` defaults to the frozen K10 reference; K12 is available via `--reference`. `fit` accepts one feature NPZ per model and uses equal model weights. `compare` accepts two assignment CSVs and exports cohort retention and ARI. Distributed descriptors in `data/features/` allow projection without model inference.

### Intervention

```bash
python scripts/intervention/run.py plan --calibration results/baseline/calibration/val_allheads.csv --out results/baseline/intervention_plan.json
python scripts/intervention/run.py calibrate --model in_house/baseline --data data/datasets/vl40.jsonl --plan results/baseline/intervention_plan.json --out results/baseline/readout_calibration
python scripts/intervention/run.py run --model in_house/baseline --plan results/baseline/intervention_plan.json --readout-calibration results/baseline/readout_calibration/calibration.json --out results/baseline/intervention_ts70_pixel
```

The calibration task uses only intact-model VL40 mutation maps. For each model and REDIAL/JAC/NDA readout, it maximizes pooled pixel F1 on thresholds 0–1 in steps of 0.001, choosing the smallest maximizer. The resulting threshold is frozen for every intervention and for TS70. Attention and FixedAttention retain the designated head’s original VL40 threshold, including when the surviving readout head changes. Pixel scoring allows multiple partners without greedy matching or canonical-pair filtering.

Reuse the same plan and readout calibration for VL40. Structural heads use VL40 pooled F1 >=0.1. Doses remove ranked head outputs at the input to W_O; small head sets also use three same-layer/count matched controls. Attention readout uses the highest-ranked surviving head; FixedAttention keeps the original predictor identity. REDIAL, JAC, and NDA use native model outputs. RNAElectra has no nucleotide MLM head, so JAC/NDA are unavailable. One-head in_house has no same-layer control heads.

Use existing **bpAA** raw-map caches without loading a model:

```bash
python scripts/intervention/run.py calibrate --cache-only --map-cache results/baseline/intervention_vl40 --data data/datasets/vl40.jsonl --plan results/baseline/intervention_plan.json --out results/baseline/readout_calibration
python scripts/intervention/run.py run --cache-only --map-cache results/baseline/intervention_ts70 --plan results/baseline/intervention_plan.json --readout-calibration results/baseline/readout_calibration/calibration.json --out results/baseline/intervention_ts70_pixel
```

The map-cache directory must contain the original `identity.json` and `maps/<condition>/<sequence_sha256>.npz` files. Model-state and intervention-design mismatches raise errors. Archives without raw maps require inference. Thresholds are not refitted from test labels or ablated maps. Use a new output directory for the migrated results; old unversioned CSVs are not silently overwritten. `calibration.json`, `calibration.csv`, and `calibration_curves.npz` record calibration provenance and curves. The long-format `per_rna.csv` records `pixel_f1`, precision, recall, TP/FP/FN, actual threshold, AP and AUROC for each condition/readout. `evaluation.json` binds the model, plan, frozen calibration and evaluated references.

`run --decoder greedy` explicitly reproduces historical fixed-0.5 greedy metrics; its separate fixed-0.5 pixel diagnostic is named `fixed_05_pixel_f1`. These legacy outputs are not the publication pixel endpoint.

### Shaping

```bash
python scripts/shaping/run.py --model in_house/recurrence_only --calibration data/results/screening/in_house/recurrence_only/val_allheads.csv --mechanisms intact carry_off --out results/recurrence_only/shaping
```

Final endpoints support `prior_off`, `carry_off`, or `ddl_off` where applicable. Outputs include per-RNA prediction metrics, normalized attention entropy, and adjacent-layer JSD. `--masked-stride` optionally evaluates native masked-base log probabilities. Only final checkpoints are used.

### Agreement

```bash
python scripts/agreement/run.py select --calibration results/baseline/calibration/val_allheads.csv --out results/baseline/heads.json
python scripts/agreement/run.py evaluate --model in_house/baseline --selection results/baseline/heads.json --out results/baseline/agreement_ts70
```

Agreement evaluation and statistics default to the VL40-frozen `pixel_f1` endpoint. Use a fresh output directory when migrating archived results; the recorded selection, references and decoder prevent mixing incompatible outputs. Use `--data data/datasets/archiveii.jsonl.gz` for ArchiveII; the same frozen prediction head and threshold also apply to Rfam and RNAbpFlow. `statistics --table <per_rna.csv>` exports pixel-F1 reliability statistics and risk-coverage values. Historical fixed-0.5 greedy reproduction requires `evaluate --decoder greedy` and `statistics --metric greedy_f1` explicitly. bpAA uses up to three VL40-qualified heads and requires at least two; unsupported models receive an explicit N/A result.

## Conventions

Inputs are JSONL, optionally gzip-compressed: `id`, `sequence`, `pairs`, and optional `observed_indices` or `family`. Coordinates are zero-based; pairs index the observed matrix when `observed_indices` is supplied. RNAbpFlow supplies three `channels` of pairs. APC is computed on the full sequence before restricting observed residues; eligible evaluation pairs have observed-index separation >=4.

Screening uses `sigmoid(APC(A+A.T))`, pooled-F1 calibration on the 0.001 threshold grid, and frozen per-head thresholds. Intervention uses intact-VL40-calibrated pixel thresholds frozen across conditions and test cohorts. Attention scores are `sigmoid(APC(A+A.T))`; mutation maps use arithmetic symmetrization, with no second APC for already-corrected REDIAL/JAC maps and full-input APC for NDA. Continuous AP/AUROC retain their original scoring path. Pixel F1 uses the same count-based epsilon convention as screening (`1e-6`). bpAA is the mean pairwise Pearson correlation of full-sequence long-range `APC(A+A.T)` vectors; it does not use structure labels. Constant head vectors make bpAA undefined. Causal models retain native next-token semantics and use causal support in clustering. TF32 is disabled for analysis; gLM2, OmniBioTE, Evo2, and EVA use native BF16 computation.

Previously distributed numeric archives remain historical snapshots: regenerate affected intervention and agreement results under the recorded new protocol rather than relabeling old greedy or fixed-0.5 pixel values. This change concerns attention and mutation readouts; it does not replace supervised SS predictors’ native decoders.

## Tests

```bash
python -m pytest tests -q
```

Tests cover pooled-versus-RNA-mean calibration, threshold ties and freezing, multiple pairing partners, observed-coordinate correction, continuous-metric parity, model/cache binding, and CPU/cache-only CLI runs after relocation.

Code: [MIT](LICENSE), with [third-party notices](THIRD_PARTY_NOTICES.md). in_house weights: [CC BY 4.0](WEIGHTS_LICENSE). Datasets retain their upstream terms.

# RillAlign 0.1.0

RillAlign aligns a family of protein sequences on the CPU. Give it an input FASTA, an output path and a positive thread count. Build once in the deployment directory. Both commands also work from a different current directory.

```sh
align/build.sh
align/run.sh input.fasta output.afa 8
```

The build compiles the C++17 sources with g++ and OpenMP, converts the bundled context parameters, and decompresses the quantized language model. Build and alignment work offline. The submission is approximately 565 MiB, including frozen numeric parameters. The run maps the model read-only and writes a FASTA with the original full headers. Tracebacks refer to positions in the original sequences, including ambiguous residues. Exact duplicate sequences share their alignment and retain their individual names. The only generated files inside the installation are `rill`, `context.dat` and `encoder.dat`.

## Alignment algorithm

1. **Estimate pair difficulty.** A 4,000-state log-linear context model predicts an amino-acid distribution for each 13-residue window. Pair emissions combine BLOSUM62 in natural-log units, the mean of the two directional substitution log odds, and the log overlap of the two predicted distributions relative to amino-acid background. A forward/backward pass yields posterior probabilities of residue matches. Its expected identity, coverage and confidence determine which pairs need additional evidence.
2. **Represent divergent proteins.** If any pair falls below 50% posterior identity, 70% coverage or 0.80 confidence, a 33-layer ESM-2 encoder processes the backbone sequences. A learned mixture of its layers projects each site to 384 dimensions. Within the family, the program centers those vectors by chain and amino-acid identity, rescales coordinates by their variance, and quantizes the vectors for cosine scoring. The amino-acid prediction head supplies a second substitution prior. The observed amino acid receives a logit correction to reduce the bias from reading an unmasked sequence. High-confidence pair alignments can reuse the initial posterior. Nearly identical chains can share encoder features through a monotone residue map.
3. **Use predicted backbone geometry.** The structure-module-only readout takes the single-site features and directed self-attention probabilities. Eight invariant point attention updates predict backbone frames, refined site vectors and site confidence. Match scores use the local environment in these frames, including spatial neighbor density and direction. For smaller families, seven-residue diagonal fragments seed independent quaternion superpositions. Under each transform, a spatial grid and a maximum-weight increasing chain identify pairs with consistent positions, orientations and sequence scores. Up to five distinct fits contribute separately to the posterior. Longer or more numerous sequences use local superpositions around the initial posterior matches. Language inference uses overlapping windows of at most 992 residues, or 640 with frames. For large backbone workloads the projected language features can be used alone.
4. **Model indels and local homology.** The pair partition function has a match state and separate short and long affine gap states in each direction. The extended model uses short-gap open/extend costs of 7.8/0.58, long-gap costs of 12/0.10, terminal costs of 2.6/0.15 and temperature 1.05. The initial context model uses 4.5/0.38, 7.2/0.055, 1.1/0.075 and temperature 0.68. The forward pass stores scaled match weights. The reverse pass computes marginals and retains sparse entries. Ordinary dense divergent pairs mix in 15% of the initial context posterior. A separate bidirectional local alignment recurrence discounts past support by 0.84 per step and normalizes by row and column. Its 34% contribution lets alternative local matches survive global ambiguity.
5. **Construct and refine the MSA.** Guide distances combine mean directional posterior confidence with the square root of posterior identity. Each cluster merge updates distances by 82% size-weighted average linkage and 18% nearest linkage. Two rounds of sparse probabilistic consistency transfer residue matches through up to 24 intermediate sequences, or 12 above 32 sequences. Bridge weights account for similarity to both endpoints and sequence redundancy. Profile merges maximize weighted posterior agreement with affine, occupancy-dependent gap costs. On smaller divergent families a column-level forward/backward pass also scores residue frequencies, context priors and mean site vectors. A refinement pass splits the current alignment along guide-tree edges, removes columns empty within each part, and realigns the parts within a cell budget.
6. **Bound large jobs.** Above 54 distinct chains, 22,000 total distinct residues, or a chain length of 3,200, reduced-alphabet 4-mer overlap selects a central sequence and a diverse backbone. The final backbone alignment supplies coordinates for independent placement of the other sequences. Each placement uses up to six neighbors, a pooled column profile, and the relative support for alternative matches. Insertions are expanded jointly on output. Pair problems above four million cells and profile merges above 6.5 million cells use corridors around increasing word matches or posterior anchors. The sparse library limits entries per row and column to 16 for more than 28 backbone sequences.

OpenMP uses the requested number of CPU threads. The encoder uses signed 8-bit weights, dynamically quantized activations, and 32-bit dot products. Dense kernels select AVX-512 VNNI, 256-bit VNNI, AVX2, or portable scalar code at build time. The scalar build restricts neural inference to small families. Probability calculations use floating point, with double precision and row rescaling in the pair partition function. All kernels run on the CPU.

## Development measurements

Each row below covers the same eight supplied families and 832 reference core columns. TC and SP are official means over families. Wall time is the sum of eight separate eight-thread invocations after compilation. RSS is the largest child process on Linux and includes resident model pages. The model and input files could already be in the OS page cache.

| Configuration | Mean TC | Mean SP | Wall seconds | Peak RSS, MiB |
|---|---:|---:|---:|---:|
| Context substitution model and consistency | 0.5418 | 0.7311 | 0.410 | 40 |
| Early 35M language model | 0.5283 | 0.7524 | 3.087 | 134 |
| Early 650M language model and contact evidence | 0.6011 | 0.8033 | 24.743 | 810 |
| 650M with initial backbone frame scoring | 0.6046 | 0.8005 | 36.300 | 1,045 |
| 3B model with frame scoring | 0.5949 | 0.7921 | 113.119 | 3,350 |
| Later 650M scoring with four-bit coefficients | 0.5929 | 0.7973 | 36.701 | 1,055 |
| Same trial with six-bit coefficients | 0.6062 | 0.8084 | 36.484 | 1,056 |
| Eight-bit model with mapped weights and tiled attention storage | 0.6073 | 0.8068 | 29.485 | 988 |
| Sequence-weighted geometric fits and revised profile gap costs | 0.6087 | 0.8160 | 31.164 | 1,007 |
| **Submitted configuration, fresh build** | **0.6087** | **0.8160** | **30.474** | **968** |

These were successive implementations. The coefficient-precision trials used the same inference kernels after unpacking the weights. Several other comparisons changed both feature extraction and downstream scoring. Weighting geometric correspondences by sequence support and revising profile gap costs increased mean SP from 0.8068 to 0.8160. Releasing encoder scratch memory before computing pair geometry brought peak RSS from 1,031,664 KiB to 990,868 KiB. The two versions produced byte-identical FASTAs on all eight families. The final wall time was 0.99 seconds longer than the earlier tiled eight-bit version. Timings are individual runs on this host.

| Family | TC | SP | Wall seconds |
|---|---:|---:|---:|
| BB11001 | 1.0000 | 1.0000 | 0.430 |
| BB11002 | 0.0000 | 0.6113 | 0.991 |
| BB11003 | 0.7530 | 0.8475 | 3.645 |
| BB11004 | 0.8370 | 0.9076 | 3.237 |
| BB11005 | 0.4091 | 0.7411 | 10.150 |
| BB11006 | 0.4583 | 0.7366 | 2.947 |
| BB11007 | 0.7183 | 0.9153 | 6.818 |
| BB11008 | 0.6939 | 0.7687 | 2.254 |

The clean build took 13.29 seconds on the development host. A repeat eight-family run took 31.339 seconds, peaked at 988,556 KiB and produced the same alignments. The eight-family set served both for choosing parameters and for the measurements. BB11002 illustrates the remaining difficulty with alignment register across a full family. Its output preserved over 61% of the reference residue pairs and recovered zero complete core columns. The hidden families and the reference tools' times and accuracies are evaluated by the benchmark harness.

### Input integrity and scaling

A pool of the 55 original development records (17,218 residues) passed full sequence and width checks in 31.538 seconds at eight threads, with a peak of 1,022 MiB. A second pool contained 142 distinct sequences (43,445 residues), comprising the same inputs plus versions with three N-terminal or seven C-terminal residues removed. It passed full-header and residue checks in 30.194 seconds, with a peak of 1,025 MiB. These mixed-family inputs exercise size limits and placement. Their deliberately related clipped copies make the workloads different, and they have no reference MSA.

A separate run forced a three-chain backbone and 10,000-cell corridor thresholds on the eight development families. All outputs passed integrity. Mean TC fell to 0.3259 and SP to 0.6070 as the algorithm had to place many divergent sequences onto a very small backbone. The production limit is 54 chains. Singleton and duplicate inputs preserved their headers and residues. A five-record input containing both a chain and its terminally clipped copy produced identical rows at one and eight threads.

## Parameter and method references

- The bundled context data come from the published discriminative model of Angermüller, Biegert and Söding. The original text parameters are included gzip-compressed under their upstream GPL terms in `licenses/ContextModel.txt`. [Paper](https://academic.oup.com/bioinformatics/article/28/24/3240/247865) · [K4000 parameters](https://github.com/cangermueller/csblast/blob/master/data/K4000.crf)
- The language and structure features use public numerical coefficients from Lin et al. The encoder archive is a per-output-channel int8 conversion of ESM-2 650M. The remaining three data files contain projected weights from the corresponding ESMFold structure-module-only ablation and its confidence head. Upstream attribution and MIT terms are in `licenses/Meta-ESM.txt`. All inference kernels, superposition search, dynamic programming, consistency, progressive alignment and placement in this package were implemented for RillAlign. [Paper](https://doi.org/10.1126/science.ade2574) · [Exact ESM-2 checkpoint revision](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) · [Structure ablation model list](https://github.com/facebookresearch/esm#available-models) · [650M ablation checkpoint](https://dl.fbaipublicfiles.com/fair-esm/models/esmfold_structure_module_only_650M.pt)
- The substitution matrix is BLOSUM62 from Henikoff and Henikoff. The posterior transport and expected-accuracy approach draws on the probabilistic consistency formulation of Do et al. [BLOSUM paper](https://doi.org/10.1073/pnas.89.22.10915) · [Probabilistic consistency paper](https://doi.org/10.1101/gr.2821705)

## Commands

Commands below were run from the writable work directory. The first group used temporary development scripts to prepare and compare candidate numerical data. The submitted build consumes the bundled parameters directly.

```sh
python fetch_esm650.py
python pack_esm.py esm2_t33_650M_UR50D.safetensors esm2_t33_650M_UR50D.q8
python pack_probe.py 650M
python pack_frames.py 650M
OPENBLAS_NUM_THREADS=1 python pack_confidence.py
python pack_context.py
./devbuild.sh
python calibration.py > calibration.log
python terminal_grid.py > terminal_grid.log
RILL_EXE=proto-src/run.sh python alt_grid.py > alt_grid.log
python kernel_check.py adaptive panel panel adaptive
```

The shipped `export_parameters.py` reproduces the unpacked coefficient files from the two upstream checkpoints. I ran the following comparisons on the development host. Each pair had the same bytes. The exporter is independent of the offline build.

```sh
OPENBLAS_NUM_THREADS=1 python align/export_parameters.py esm2_t33_650M_UR50D.safetensors fold-650M.pt exported-check
cmp exported-check/probe.dat align/probe.dat
cmp exported-check/frame.dat align/frame.dat
cmp exported-check/confidence.dat align/confidence.dat
cmp exported-check/encoder.dat package-check/align/encoder.dat
```

The final clean-copy build and timed development checks used these commands. The temporary `check.py` ran each family in sorted order with eight threads, timed each subprocess with `time.perf_counter`, and called the official scorer. The pooled check combined the supplied input records with distinct headers, then checked all names, ungapped residues and row lengths.

```sh
python - <<'PY'
from pathlib import Path
from shutil import copy2, copytree

for name in ("neural.h", "features.h", "encoder.h"):
    copy2(Path("kernel-lanes") / name, Path("align") / name)
copytree(Path("align"), Path("package-check/align"))
PY
/usr/bin/time -f 'build wall %e s, peak RSS %M KiB' -o package-build.log package-check/align/build.sh
RILL_EXE=package-check/align/run.sh python check.py dev-output | tee package.log
python resource_check.py package-check/align/run.sh | tee package-resources.log
python validate_layout.py package-check/align/run.sh | tee package-layout.log
RILL_BACKBONE=3 RILL_RESIDUES=1000 RILL_PAIR_CELLS=10000 RILL_PROFILE_CELLS=10000 RILL_EXE=package-check/align/run.sh python check.py dev-corridor-final | tee package-corridor.log
```

The following commands reproduce the collection check using only the submitted tool, the supplied inputs and the official scorer.

```sh
align/build.sh
for input in ../dev/mini/*/in.fasta; do
    family=$(basename "$(dirname "$input")")
    mkdir -p "dev-output/$family"
    align/run.sh "$input" "dev-output/$family/out.afa" 8
done
python - <<'PY'
import runpy
from pathlib import Path

score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(score_run(dev, Path("dev-output"), dev, None))
PY
```

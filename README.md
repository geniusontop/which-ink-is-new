# Which Ink Is New? Recovering a Missing Stroke from Two Ink Snapshots

Bilal Abid Butt and Muhammad Umair Ali  
National Centre for Physics, Islamabad, Pakistan  
Both authors contributed equally to this work.

Bilal Abid Butt conceived and designed the study, wrote the software and performed the statistical analysis. Muhammad Umair Ali prepared the figures and tables and wrote the first draft. Together they developed the algorithm and derived the mathematical results. Both authors recorded and annotated the whiteboard examples, conducted the experiments and validated the results. They also reviewed and edited the manuscript.

[Adaptive](camera_fit.py) estimates a missing segment of one continuous pen stroke. It takes two binary ink images and three observed tip positions on either side of the gap. It returns an ordered 2D path on the CPU, with no training. The same function handles ordinary views, missing ink and changes in which parts of a page are visible.

This repository includes the public tablet experiments and [four whiteboard examples](audit/board). The tablet experiments render ink from recorded pen movements. The whiteboard examples use the same masks, tip annotations and replay scripts as Online Resource 2. The repository excludes the original videos and camera frames.

The original source code is available under the [MIT License](LICENSE). Public handwriting datasets, third-party software and model weights retain their respective terms.

## Quick check without downloading recordings

The reference environment was Linux x86-64, Python 3.10, GNU Make and a C++17 compiler. The Python dependencies are pinned in [requirements.txt](requirements.txt). On Debian or Ubuntu the relevant system packages include `build-essential`, `python3-venv` and `gzip`.

Run all commands from the directory containing this README. Package installation can use an existing local wheel cache or the network. Once dependencies are installed, `make check` works offline.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip check
make check
~~~

The check builds three native libraries, runs the synthetic tests and replays the whiteboard experiments. It reruns Adaptive on 40 observations from the bundled UJI sample, verifies paired record identities, and recomputes summary statistics from the saved predictions. It also checks the individual stages, including the original footprint fit on 44,330 familiar-writer views and the second-fit control on 12,411 paired records. Use the regeneration commands below to repeat inference on full datasets.

## Replay the whiteboard examples offline

After installing the dependencies, run `make check-whiteboard` to build the libraries and replay just the [infinity sign](audit/board/infinity), [star](audit/board/star), [triangle](audit/board/triangle) and [figure eight](audit/board/eight). This check also runs as part of `make check`.

Each folder contains 128 × 128 binary ink masks, crop and frame information in `clip.json`, two sets of tip annotations in `tip.csv` and `alt.csv`, and the expected results in `scores.csv`. The infinity folder includes an extra set of masks that exclude the same region in both frames. Replay starts from these derived observations. Only the original extraction and camera stability checks require the private videos.

The command compares seven paths for each interval. The printed scores follow the column order in `scores.csv` — line, cubic, local, global_fit, base (Fit), repair (Route) and camera (Adaptive). Lower error means closer agreement with the annotated path. The check compares scores to within 0.000001 normalized pixels and verifies the graph diagnostics.

Two visible intervals per symbol have reference tracks. In each, the estimator receives only the masks and three tip positions on either side of the gap. A third interval covers the time when the hand hid the tip. Dashes indicate that no reference track exists for that interval. The four recordings come from one writer and informed development of Adaptive.

The check also replays 32 simulated obstructions on each of the eight scored intervals and verifies all [256 placements](audit/results/anchor/placements.csv) and their [summary](audit/results/anchor/placement_summary.csv).

To save the inputs and recovered paths for one recording, run this example after the build.

~~~bash
python3 -m audit.board.evaluate star --export output/star
~~~

Each interval folder contains `input.npz` and `paths.json`. The two scored intervals also include `reference.csv`. Replace `star` with `infinity`, `triangle` or `eight` to export another recording.

## Reproduce a small benchmark offline

Run `make build` and `python3 -m audit.mini` in this folder. The command estimates a gap in one letter from each of 20 UJI test writers. It checks both conditions against [the full Adaptive run](audit/results/adaptive_transfer_raw.csv) using the collection, writer, recording and condition as the key. It also replays the base footprint scores and curvature diagnostics separately.

| View | Records | Adaptive mean ordered error (px) | Errors over 5 px |
|---|---:|---:|---:|
| Clean | 20 | 0.3526 | 0 |
| Mixed | 20 | 0.9441 | 1 |

The [sample](audit/sample.json) is derived from F. Prat, M. Castro, D. Llorens, A. Marzal and J. Vilar, [UJI Pen Characters (Version 2)](https://doi.org/10.24432/C5FG8S), UCI Machine Learning Repository (2008). This sample retains the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/). We selected one letter per test writer by writer number, rotated and scaled a stroke, extracted a gap, rendered the observations, and added controlled disturbances to the mixed view. It includes the ordered reference for scoring. Run `python3 -m audit.mini --build` to reconstruct it from the UCI archive. The sample checks reproducibility. The full test set in scope has 2,480 records.

## Use the estimator

After `make build`, run this small example.

~~~python
from examples import uniform
from camera_fit import predict
from test_recover import fixture

inputs, target = fixture()
path = predict(*inputs)
print(path.shape, uniform(path, 101)[[0, -1]])
~~~

The [estimator](camera_fit.py) checks for ink at both endpoints. With complete endpoint evidence it runs [route repair](bridge_fit.py) directly. When the start is hidden, a newly visible tail behind the pen can resemble fresh ink. Adaptive tests the direction of the incoming track and retains components close to either endpoint. It uses a geometric continuation when too little evidence survives. Other cases use route repair on the retained ink. The solver receives no corruption label, hand mask, hidden positions or reference length.

For your own input use `predict(before, after, left, right)`. The two Boolean masks have shape (128, 128), with true for ink. Both context arrays have shape (3, 2) with chronological (x, y) positions in the coordinate system of the later mask. The path begins at `left[-1]` and ends at `right[0]`. The method estimates geometry and traversal order, without estimating velocity. It assumes a single continuous stroke. Exact retracing and reversed closed excursions can leave indistinguishable images.

## Reproduce the Adaptive results

The five Adaptive evaluation modules run `camera_fit.predict(before, after, left, right)` directly. Identical views within one recording can share a prediction. For the simulated moving foreground study, `camera_fit.variants` returns the same final path alongside the two component ablations. Reported means are ordered errors in pixels. Lower values indicate closer agreement with the recorded path.

| Paired evaluation | Module | Results |
|---|---|---|
| 65 familiar DigiLeTs writers, 44,330 views | `audit.adaptive_familiar` | [Summary](audit/results/adaptive_familiar.csv) and [records](audit/results/adaptive_familiar_raw.csv) |
| UJI, Pendigits, screened DigiLeTs and 40 additional UJI writers, 54,559 views | `audit.adaptive_transfer` | [Summary](audit/results/adaptive_transfer.csv) and [records](audit/results/adaptive_transfer_raw.csv) |
| Fixed calibration, paired and fixed spacing, alternative renderer and boundary cases | `audit.adaptive_fixed` | [Summary](audit/results/adaptive_fixed.csv) and [records](audit/results/adaptive_fixed_raw.csv) |
| Image geometry, gap length and tracking noise | `audit.adaptive_stress` | [Summary](audit/results/adaptive_stress.csv) and [records](audit/results/adaptive_stress_raw.csv) |
| Changing visibility at the endpoints, 2,720 simulated views | `audit.anchor_stress` | [Summary](audit/results/anchor/summary.csv) and [records](audit/results/anchor/raw.csv) |
| Pixel attribution, endpoint visibility and a separate group of Pendigits writers | `audit.visibility_audit` | [Summary](audit/results/visibility/summary.csv), [records](audit/results/visibility/raw.csv) and [file digests](audit/results/visibility/versions.json) |
| Independent check of changes on 9,920 fixed-mask UJI views | `audit.static_visibility` | [Eight changes](audit/results/static_changes.csv) |
| Paired single-thread CPU timing, 5,168 inputs in two orders | `audit.adaptive_time` | [Summary](audit/results/adaptive_time.csv) and [measurements](audit/results/adaptive_time_raw.csv) |

The fixed-calibration table reports `frame` pixels and `common` pixels after conversion to a 99-pixel span. The `native` design fixes context spacing at 1.25 frame pixels. The `paired` design preserves context sample locations. The `renderer` control made with OpenCV repeats the native clean inputs. It checks agreement across implementations. Boundary strata overlap, so do not add their counts. In this table `points_gain` is matched points minus Adaptive, with a paired 95% whole-writer interval in `points_lo` and `points_hi` on full panels.

### Changing visibility

A simulated marker and palm can cover different parts of the writing surface at the two endpoints. The same samples also have three controls with no obstruction, only the earlier view obscured or only the later view obscured. Each writer contributes 20 recordings. The sampled writers were used in earlier evaluations. The whiteboard recordings motivated this experiment and informed the design of Adaptive.

| Moving obstruction | Records | Global graph | Adaptive | Errors over 5 px, Global / Adaptive | Global minus Adaptive, 95% writer interval |
|---|---:|---:|---:|---:|---:|
| UJI | 400 | 4.267 | 1.850 | 88 / 38 | 2.417 [1.711, 3.177] |
| Pendigits | 280 | 9.652 | 1.784 | 121 / 27 | 7.868 [6.582, 9.337] |

The moving-foreground files call Adaptive `camera`. The primary component comparison disables both visibility mechanisms in the same solver. It is reported under component studies. The comparison to Global is descriptive.

### Which pixels did the filter remove?

The [visibility study](audit/visibility_audit.py) replays the original 680 moving-obstruction gaps and counts pixels at three stages. The first consists of marks visible only in the later snapshot. The second is the set of candidate additions after registration and reconciliation (N). The third is the set retained after the visibility test (K). For scoring, the clean earlier mask tells us whether a visible mark was already present. Ink written directly over an earlier mark adds no new pixel. A lower path error alone cannot tell us whether the filter discarded genuine additions.

In the [per-gap file](audit/results/visibility/raw.csv), the prefixes `raw_`, `n_` and `k_` identify those stages. For each stage, `tp` counts genuine additions, `fp` counts pixels already present in the clean earlier mask, and `old` counts the subset revealed by the moving obstruction. For example, `n_old - k_old` counts revealed pixels the filter removed and `n_tp - k_tp` counts genuine additions lost in that step. To reproduce precision and recall, sum counts across the same collection and condition before dividing. Precision is `tp / (tp + fp)` and recall is `tp / fresh`. The summary reports the fraction of `n_old` removed as `filter_rejection` and the fraction of `n_tp` removed as `filter_loss`.

In the [summary](audit/results/visibility/summary.csv), a positive gain means Adaptive (`camera`) has lower mean path error. The `repair_records_wins` and `repair_writers_wins` columns count wins **for Adaptive over Route** on individual records and on each writer’s average, respectively. The `global_fit_` columns use Global as the comparator. An absolute difference of at most `1e-7` pixels counts as a tie. The 95% intervals use 4,000 paired resamples of whole writers.

Two controls reuse each gap and obstruction. In `start_visible` we protect pixels within three pixels of the rounded starting position in the earlier snapshot. In `both_visible` we also protect the same neighborhood of the end in the later snapshot. Protection restores the clean mask within the disk, so a blank pixel stays blank. Check `start_ink` and `end_ink` for actual ink at the rounded endpoints. If both are on ink, Adaptive skips its visibility tests and returns Route. The `changed` flag indicates that K differs from N. The `fallback` flag indicates that Adaptive used interpolation. Keep the three views of a gap paired.

The `pendigits_train` rows use the original moving obstruction on all 7,494 recordings from the 30 writers in the official training split. We used this split only for evaluation, with the same solver and thresholds. Writer IDs restart in each split, so group by collection and writer together. The comparison tests transfer to other writers under the same simulation. Performance during genuine camera occlusions remains unmeasured.

On the original 680 gaps the filter removed 59.55% of the revealed earlier pixels that remained after reconciliation on UJI and 77.38% on Pendigits. It also removed 1.49% and 0.63% of genuine remaining additions, respectively. With the start protected, it removed no pixels on either collection. On the 7,494 additional recordings with the original moving obstruction, mean ordered error fell from 8.573 pixels with Route to 1.773 with Adaptive. All 30 writers had lower mean error, although Route was more accurate on 2,106 individual recordings.

To check the stored results offline, run `python3 -m audit.visibility_audit --check`. This also runs during `make check`. To recompute predictions, run `make build`, install GNU gzip and place the original UCI archives in `data/uji2.zip` and `data/digits.zip`. The first command below fetches missing archives and verifies their digests. You can omit it when both are already cached. Choose a fresh output directory.

~~~bash
python3 -c 'from audit.transfer_check import uji; from audit.pendigits import digits; list(uji()); list(digits())'
python3 -m audit.visibility_audit --out reproduced/visibility --workers 2
python3 -m audit.visibility_audit --check --out reproduced/visibility
~~~

### Fixed obstructions

| Collection and condition | Global graph | Adaptive | Errors over 5 px, Global / Adaptive |
|---|---:|---:|---:|
| UJI occlusion | 1.770 | 0.704 | 264 / 83 |
| UJI mixed | 2.040 | 1.186 | 283 / 124 |
| Pendigits occlusion | 1.803 | 0.583 | 341 / 84 |
| Pendigits mixed | 2.016 | 0.937 | 362 / 134 |
| Screened DigiLeTs occlusion | 1.507 | 0.565 | 104 / 30 |
| Screened DigiLeTs combined | 2.181 | 1.424 | 137 / 84 |
| Additional UJI writers, disk | 1.446 | 0.528 | 386 / 86 |
| Additional UJI writers, ellipse | 2.192 | 0.882 | 675 / 223 |

Adaptive has lower mean error and fewer errors above five pixels than the Global graph control across all 21 [paired conditions](audit/results/adaptive_transfer.csv). Views of the same gap share both the reference and writer. The experiments reuse previously evaluated records. The comparisons establish performance on these inputs only.

## Component studies

The paper calls the initial footprint fit **Fit** and the ablation without visibility handling **Route**. The latter appears as `repair` or `bridge` in the files. On moving obstructions, Route minus Adaptive is 2.252 pixels [1.544, 3.028] on UJI and 7.023 [5.588, 8.536] on Pendigits. The `trim` and `motion` columns isolate component filtering and geometric completion. These correspond to `filter` and `prior` in the fixed calibration files.

With mixed disturbances the visibility test sometimes discards valid evidence. Enabling it increases mean error from 1.021 to 1.186 on UJI and from 0.846 to 0.937 on Pendigits. On screened DigiLeTs under combined stress the mean rises from 1.078 to 1.424. The independent fixed-mask replay checks the two disk and six ellipse scores that changed on the 40 additional UJI writers.

The [base fit](method.py) selects the traversal and refines the stroke footprint. The [route repair stage](bridge_fit.py) proposes temporary links and tests shortcuts across repeated sections. The links guide initialization. The continuous fits use measured ink. The shortcut test preserves support for visible additions before smoothing and refitting. The final Adaptive estimate can differ from both stages.

The [paired ablations](audit/results/bridge.csv) isolate the original route, temporary links and shortcuts. The [additional UJI comparison](audit/results/bridge_fresh.csv) tests this stage on a smaller disk and a rotated ellipse. The [earlier timing study](audit/results/bridge_time.csv) measures the Route ablation. Use [Adaptive timings](audit/results/adaptive_time.csv) for the full method. Compare CPU times only within a paired run.

~~~bash
python3 -m audit.bridge_eval --check
python3 -m audit.bridge_fresh --check
python3 -m audit.bridge_time --check
~~~

## Verify and regenerate

The longer targets retrieve public data when missing. They use one thread per fit. The original evaluation can run multiple worker processes. Python assertions must remain enabled for the numerical checks.

~~~bash
make verify
~~~

This checks saved comparisons, paired identities and source fingerprints, rebuilds statistical summaries in memory and replays selected predictions. Several diagnostics recompute whole datasets, so this takes considerably longer than the offline check. It uses stored SLDvec scores. It does not require the optional neural model.

To repeat measurements in a fresh working copy, use the following target. It **replaces the scored CSV files**. Retain a separate copy to compare results. With one worker this can take a long time on a laptop.

~~~bash
make regenerate WORKERS=1
make verify
~~~

For just the Adaptive analyses, start from a copy with the supplied control scores. After the public datasets have been cached, these commands rerun the models. The foreground study requires a fresh output directory and validates its own new files. The last timing command compares repeated predictions with the retained benchmark and foreground scores. Use `make regenerate` to update those reference scores in dependency order.

~~~bash
python3 -m audit.adaptive_familiar --workers 1
python3 -m audit.static_visibility
python3 -m audit.adaptive_transfer --workers 1
python3 -m audit.adaptive_fixed
python3 -m audit.adaptive_stress
python3 -m audit.adaptive_controls
new_results=$(mktemp -d)
python3 -m audit.anchor_stress --workers 1 --out "$new_results"
python3 -m audit.anchor_stress --check --out "$new_results"
python3 -m audit.visibility_audit --workers 1 --out "$new_results/visibility"
python3 -m audit.visibility_audit --check --out "$new_results/visibility"
python3 -m audit.adaptive_time
~~~

`audit.adaptive_controls` reads the archived scores and prints comparisons for familiar and screened writers. In `NIELS` and `SLD` the first fields are condition, sample size and fallback count. Each following triple gives the two means (comparator, Adaptive) and Adaptive's win count, first for all records and then for completed traversals. In `METRICS` each pair lists the original point reference and Adaptive, in order of mean, median and P90. The last two intervals cover mean and P90 gains. In `COUNTS` the pairs give errors above one and five pixels, followed by writer wins and losses, the adjusted sign-test p-value and the accuracy and tail decisions. These checks omit runtime. The original footprint comparison also tests runtime.

The [Makefile](Makefile) lists individual commands in dependency order. For a single module, use the environment below. The example rechecks the matched update experiment. Omitting `--check` reruns its predictions and timing measurements.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python3 -m audit.budget --check
~~~

Recorded CPU times depend on load, compiler and hardware. Some consistency checks compare serialized numerical outputs exactly. If they differ, check the dependency versions and inspect paired errors before interpreting a change. The original evaluation can resume an interrupted run from its own partial CSV. Start from a fresh copy for a complete independent rerun.

## Reproduce the decision, outline and timing tables

After building the native libraries, run these checks offline. They are also part of `make check`.

~~~bash
python3 -m audit.decision --check
python3 -m audit.outline --check
python3 -m audit.graph_time --check
~~~

- The [original decision test](audit/results/decision.csv) uses the saved reference scores. The full criterion passes five familiar conditions and all seven screened conditions. Holm-adjusted sign tests are reported separately. The full criterion applies only to this reference.
- The [outline ablation](audit/results/outline.csv) compares five objectives on [3,759 paired views](audit/results/outline_raw.csv) at fixed scale and spacing. All five start from the same selected route and radius. The raster control compiles a temporary copy of the C++ solver with a squared pixel loss and runs an analytic one-step test. Positive differences favor the full fit.
- The [graph timing comparison](audit/results/graph_time.csv) measures two pipelines on [2,448 paired views](audit/results/graph_time_raw.csv). Each pair has two measurements in opposite orders. Verification checks the sample, saved prediction errors, global search status and timing summaries. Absolute times depend on the machine.

Omit `--check` to rewrite each table. The outline and timing commands then run the estimators on the corresponding public data and replace their raw measurements. The decision command reads the saved original results. The fixed-spacing ablation uses the screened DigiLeTs records. Timing uses 12 recordings from each UJI and Pendigits test writer.

## Data and evaluation design

- [DigiLeTs](https://github.com/CognitiveModeling/DigiLeTs) supplies the tablet records. [The reader](stress/data.py) verifies the processed recordings. The 65 familiar writers were seen during development. They contribute 20,150 standard recordings, including 4,030 with additional paired views. The [screening script](stress/external.py) independently selects 1,253 recordings from 21 other eligible writers in the incomplete partition. This group comes from the same source and has different quality filters.
- [UJI Pen Characters (Version 2)](https://doi.org/10.24432/C5FG8S) supplies both repetitions of each of the 62 ASCII letters and digits from the 20 designated test writers. This selection covers 62 of the 97 symbols in the archive. The [reader](audit/transfer_check.py) checks the archive and uses a separate rotation and gap seed block. We chose this within-alphabet follow-up after exploratory analyses.
- [Pen-Based Recognition of Handwritten Digits](https://doi.org/10.24432/C5MG6K) provides [3,498 test recordings](audit/pendigits.py) from 14 writers and [7,494 training recordings](audit/unused_digits.py) from 30 other writers. Both readers use gzip to decompress the original UNIPEN streams. Both UCI data collections are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- To reuse existing public downloads, copy validated `data/digilets.zip`, `data/additional.zip`, `data/uji2.zip` and `data/digits.zip` from another run. The first two are locally constructed caches. Alternatively, supply a complete upstream archive at the pinned revision with `python3 -c "from stress.data import prepare; prepare('source.zip')"` and `python3 -c "from stress.external import fetch; fetch('source.zip')"`. The latter two are the original UCI archives. The package excludes the source archives and third-party weights.
- The [original design](stress/protocol.md) and [implementation hashes](stress/lock.json) describe the familiar-writer replication. A separate digest identifies the screened protocol. These local fingerprints document consistency. Follow-up analyses are exploratory. The seven DigiLeTs views and the six views in each UCI collection reuse recordings. Do not pool views as independent samples.

## Reading the results

The primary error is mean Euclidean distance over 101 corresponding fractions of predicted and recorded arc length. Fixed calibration uses frame pixels. Normalized views scale the entire recorded stroke to a 99-pixel span before rendering. Lower is better. In the stage diagnostics, `points` uses the same alignment, initialization and traversal search as `proposed`, which adds the final finite-radius footprint fit. The earlier `cloud_order` comparator lacks registration. Its shift results include that disadvantage. The two UCI comparisons use six conditions each. All conditions for one writer remain paired when computing uncertainty.

| Analysis | Reproduction module | Saved results |
|---|---|---|
| Original replication and screened effects | `stress.stats`, `stress.external` | [Original](stress/results/effects.csv), [screened](stress/results/additional_effects.csv) |
| Matched timings, shifts, rotations and raster changes | `audit.geometry`, `audit.summary` | [Summary](audit/results/summary.csv) |
| Second point fit with the same seven-update cap as the footprint | `audit.budget` | [Gains and time](audit/results/budget.csv) |
| Alternative fixed page normalization | `audit.scale` | [Fixed scale](audit/results/scale.csv) |
| Registration, mask quality and failure descriptors | `audit.masks`, `audit.masks_risk` | [Registration](audit/results/masks_registration.csv), [pixel scores](audit/results/masks_pixel.csv), [failures](audit/results/masks_severe.csv) |
| Observable rejection rule and retained error | `audit.selective` | [Selective results](audit/results/selective.csv) |
| Reversal bounds, disjoint excursions and one-sided support | `audit.bound`, `audit.certificates` | [Bounds](audit/results/bound.csv), [multiple excursions](audit/results/disjoint.csv), [support](audit/results/certificates.csv) |
| Component removals and one-at-a-time sensitivity | `audit.ablate`, `audit.ablate_alignment` | [Effects](audit/results/ablate_effects.csv), [all ambiguous alignments](audit/results/ablate_alignment.csv) |
| Alternative controls and path metrics | `audit.controls` | [Control scores](audit/results/controls.csv) |

The original study and the later diagnostics use different scopes. In the refinement control both branches resample the same selected point path. The additional point fit reuses the point cloud. The footprint branch builds contour constraints. Iteration caps match and time per update varies. Positive gain in this comparison favors the footprint. The component ablations compare each variant against the corresponding unmodified stage. Confidence intervals are pointwise whole-writer resamples. The source contains fixed seeds and the relevant sample selection rules.

## Additional controlled experiments

Run `make verify-journal` with the DigiLeTs caches available to check the additional experiments separately. This uses recorded outputs where indicated below. To recompute a complete experiment, run `python3 -m audit.calibration`, substituting the relevant module name. The new draws and comparisons are exploratory and use the same recordings as the corresponding earlier analyses.

| Module | Question and scope | Measurements |
|---|---|---|
| `audit.calibration` | Six fits share the same endpoint information at fixed scale. The paired design retains the earlier sample spacing. The native design uses 1.25 frame pixels between adjacent observations. | [Effects](audit/results/calibration.csv) and [paired errors](audit/results/calibration_raw.csv) |
| `audit.sensitivity` | Vary gap length and perturb only the six context positions. Estimate uncertainty in severe error rates by resampling writers. | [Rates and intervals](audit/results/sensitivity.csv) and [trials](audit/results/sensitivity_raw.csv) |
| `audit.ranking` | Rank severe errors by overlap before fitting, then compare with length, turning and other scores after fitting. | [Summary](audit/results/ranking.csv), [scores](audit/results/ranking_raw.csv) and [curves](audit/results/ranking_curves.csv) |
| `audit.witness` | Search for two equal-length paths that exactly render the same later mask using only the supplied inputs. These constructions allow sharp retracing. | [Verified examples](audit/results/witness.csv) |

The calibration check replays the paired clean predictions and selected extreme cases. The witness search, sensitivity runs and ranking calculations include fresh computations. These diagnostics leave the main estimator and original comparisons unchanged. Frame pixel errors use the render resolution. Common-scale errors convert them after inference to the 99-pixel reference span.

## Optional SLDvec comparison

The supplied adapter runs [SLDvec](https://github.com/tanguymagne/SLD-Vectorization) on a separate static tracing task adapted to the provided endpoints. It uses selected recordings from 65 familiar and 21 screened writers. Its [main](stress/results/sld_summary.csv) and [screened](audit/results/sld_summary.csv) results are descriptive comparisons. The ordinary targets use saved outputs for this optional model.

For a fresh comparator run use a separate environment with the base dependencies, CPU-capable torch 2.12.0, networkx, pybind11, requests, packaging and PyYAML. Also install Git, CMake, Python development headers and curl. The [helper](comparison/run_sld.sh) retrieves the upstream source into a separate working folder, checks its revision, installs additional dependencies there and verifies the model digest. It needs network access. Each run replaces the respective model scores.

~~~bash
export SLD_WORK="$(mktemp -d)"
bash comparison/run_sld.sh
bash comparison/run_sld.sh --screened
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0
export PYTHONPATH="$SLD_WORK/lib:$SLD_WORK/sld/src:$PWD"
python3 -m stress.replay --sld
python3 -m audit.sld --replay
~~~

Consult each upstream project for its own data, code and model terms. This distribution includes the comparison adapters, independent implementations, measurements and scientific checks. Typesetting and journal files are excluded.


## Diagnostics for the initial fit

These additional checks evaluate the initial fit before route correction and visibility handling. The graph comparison and renderer use the same screened writers. The ambiguity groups use recorded paths retrospectively. The UCI evaluations transfer fixed development cutoffs to two separate collections. The datasets supply handwriting trajectories. We define the two-image recovery task, rendering and scoring. We chose the Latin-letter and digit scope after exploratory tests across scripts.

| Module | Experiment and saved results |
|---|---|
| `audit.renderer` | [Swept elliptical nib and displaced sensor crops](audit/results/renderer.csv) on fixed-spacing gaps. |
| `audit.traversal` | [Local and global searches](audit/results/traversal.csv) on a common graph. The global search has an independent cost, inspired by the recovery problem in [Qiao et al.](https://doi.org/10.1109/TPAMI.2006.216). |
| `audit.recall` | [Conditional per-image bounds](audit/results/recall.csv) on clean and shift-only views with the true shift admitted. |
| `audit.linkage` | [Observed errors by detected loop reversal](audit/results/linkage.csv) on all 20,150 familiar standard views. |
| `audit.transfer_check` | [Calibration scores](audit/results/cutoffs.csv) on 744 development views and [fixed thresholds](audit/results/uji.csv) on UJI. Each view uses all 2,480 ASCII letters and digits from the designated test writers. |
| `audit.uji_evaluation` | [Six matched comparisons](audit/results/uji_compare.csv) across 14,880 UJI views. |
| `audit.pendigits` | [Six matched comparisons and fixed cutoffs](audit/results/pendigits.csv) across 20,988 Pendigits views. |

Run `python3 -m audit.transfer_check` to repeat calibration and evaluation. The module verifies the public UJI archive and the original DigiLeTs cache. The review thresholds use the lower empirical 90th percentile of each fitted score on the development set. An estimate at or above a threshold is flagged. The full scores and measured reference curvature are in [uji_raw.csv](audit/results/uji_raw.csv). A low score does not ensure that the path is correct.

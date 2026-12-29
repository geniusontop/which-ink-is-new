# Fresh gap replication on DigiLeTs

This is a test of new gap draws on familiar writers, without external registration. After inspecting initial stress scores on the first five writers, we used the first 12 complete writers in numeric order for development and evaluated an intermediate estimator on 65 writers. It reduced mean, median and P90 error in all conditions but missed one tail criterion on clean gaps (15 versus 14 errors above five pixels). That evaluation and its errors informed the current design. These writers cannot count as unseen for the revised solver.

Before fresh scoring, freeze the change to connected-component support and a point stage on all routes. Redraw rotations, hidden intervals, thickness, noise and corruption placement with the next offset block, 8000 in place of 7000 and perturbation seed prefix 761030 in place of 761029. Keep participants, symbol repetitions, measurement definitions and decision criteria fixed. Use one fresh draw. Retain every outcome including any losses. Earlier-gap scores are development checks only. No further tuning on this draw.

## Phase 1

Start from 77 complete writers at CognitiveModeling/DigiLeTs revision 477ca92bac3325eae420f54a8b3b1a2284a6484f. Use the authors' preprocessed text files. Each pen-down marker starts a stroke. Each writer contributes 62 symbols with five instances each. Use the original confirmation procedure and seeds with writer offset 8000. Hide 35–70% of the longest stroke in each of 20,150 evaluation recordings, preserving eight pixels of context, rendering at three times the 128-pixel output resolution. Supply three quarter-pixel positions on each side. Apply the original perturbations with probability 0.25, independently per recording. Neither pressure nor writer or character metadata reaches inference.

## Phase 3

Pick one repetition uniformly per symbol per writer with generator [779262, writer]. On the same 4,030 evaluation recordings use exactly the same gap, angle and target in all six conditions. Standard observations may coincide with clean or noisy observations. Never pool conditions as independent trials.

- Clean uses the original constant nominal thickness, 6, 8 or 10 fine pixels.
- Pressure adds twice the nearest integer to five times (clipped tablet pressure minus 0.45) to that thickness, clamped to [4,14]. Clip pressure to [0,1]. Vary thickness in two-unit steps along segments. This simulates varying pen widths.
- Noise applies the original perturbation to every clean case. Gaussian blur has standard deviation 0.9, intensity noise 0.09 and context noise 0.4 pixels.
- Shift translates only the earlier mask by two pixels along a uniformly selected cardinal direction with zero padding. Both position tracks stay in the later mask's frame.
- Occlusion blanks an eight-pixel-radius disk in both masks centered on one uniformly selected newly visible clean pixel, defaulting to image center if none exists. No occluder mask is provided.
- Combined applies pressure, shift, noise and occlusion in that order, with the same sampled parameters. These are simulations with recorded human motion.

## Decision rules

Use the original primary ordered point fit on every case. Recompute that reference independently from its original graph and one-pixel reconciliation. Report the independent Niels ideal-path adaptation and a point-only control sharing the revised method’s alignment, initialization, traversal decisions and fast solver as secondary comparisons. This control isolates the final geometry. For disconnected masks try two-sided graph completion before resorting to cubic interpolation. For SLDvec use one uniformly selected matched record per writer (seed [987123, writer]) with all seven rendered views and the original adapter, holding the classifier seed fixed within each recording. This small CPU sample is descriptive. For published adapters include their recorded straight-line fallbacks and also report successful pairs alone. Rerun SLDvec on the new inputs for the same 65 recording IDs per condition.

Measure mean Euclidean error over 101 arc-length fractions, aggregated per condition. Use 4,000 paired whole-writer bootstrap draws with seed 20261228 and pointwise 95% intervals. Test writer mean signs against the primary comparator with two-sided exact tests and Holm adjustment over seven conditions. Require lower mean, median and P90 with positive lower bounds for both mean and P90 gains for an accuracy win. A full win further requires fewer errors above 1 px, no more above 5 px and lower median time. Alternate timed fits, charging each implementation its own graph cost, and treat concurrent CPU times as descriptive. Report increases from matched clean results separately. A sweep requires all conditions to pass.

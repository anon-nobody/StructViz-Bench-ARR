# Protocol of the audit of two published benchmarks (summary)

This is a summary of the written protocol under which the audit in the appendix "Audit of two
published benchmarks" was run. Hypothesis, deciding quantity and thresholds were pre-specified,
and the audit labels were frozen before per-item outputs were read. The summary keeps the content
of the protocol; it leaves out working notes, timestamps and file hashes.

Qualifications:

- Aggregate accuracies from the benchmarks' own papers and releases had been seen before the
  protocol was written (for IsoBench-Eval, text against image accuracy of the released runs; for
  RobustCQA, the annotated against unannotated lift reported in its paper).
- The protocol and the frozen label files were hashed locally. They were not deposited with a
  third party.
- For IsoBench, the detector was revised on images and adjacency data only, before the freeze.
  Implementation decisions taken between writing the protocol and freezing the labels are listed
  under "Decisions before the freeze".
- The released code differs from the code hashed at the freeze in comments and paths, and in one
  respect of substance: the RobustCQA scorer is now loaded from a local clone of the benchmark's
  repository instead of being copied into `analyze.py`. On the 6,384 evaluated outputs the loaded
  scorer and the copy agree on every raw and every normalised prediction (12,768 comparisons).

## Hypothesis

Pairs whose image does not determine the answer account for at least half of the benchmark's own
format gap.

## Benchmark selection

A benchmark is eligible if the same question is posed over at least two representations of the
same data, the underlying data are stored beside each image, and it is publicly downloadable; and
if either per-item predictions are released or its tasks are feasible zero-shot. Two benchmarks
were audited: the IsoBench graph subset (released predictions) and RobustCQA (zero-shot feasible).

## Audit rules

Written from data, images and rendering code only. Labels: V printed or visible; R recoverable
from geometry; D degraded (the information is in the pixels but needs precision or discrimination
beyond a stated threshold); A certified absent; C constant or ill-posed; U unmapped or
unauditable.

### IsoBench graph subset (connectivity, maximum flow, isomorphism; 128 items each)

No rendering code is released, so the audit works from pixels and adjacency matrices.

1. Detector. Detect node discs, and for each pair of discs decide whether a straight drawn
   segment joins them. The detector is accepted for a task only if, on at least 90% of items, the
   detected graph equals the true graph or differs only by a flagged ambiguity. Otherwise the task
   is labelled U throughout.
2. Ambiguity rules, fired from geometry only: a segment passing through a third node disc (one
   long edge or two short ones); overlapping collinear segments; for maximum flow, colliding or
   hidden capacity labels; query, source or sink nodes that are not uniquely identifiable by
   their fill.
3. Label. A if some alternative reading permitted by a fired rule changes the gold answer, or if
   the query, source or sink nodes are not uniquely identifiable; V otherwise; U if the detector
   fails on the image in a way no rule explains. U items are excluded and reported.

### RobustCQA

Unit: a published (question, perturbation) pair.

1. Question-to-cell mapping, from the table and the gold label only. A gold value of 0 gives C
   (the benchmark's scorer always returns False for a zero target). Single cell: a numeric cell
   equals the gold value exactly or after rounding to its number of decimals. Two cells: the gold
   value equals a+b, a-b, b-a, |a-b|, a/b or (a+b)/2 for two numeric cells. Anything else is U.
2. Per mapped pair, using a re-render of the perturbation script:
   - V: the script prints values, the printed text of each needed cell is within the 5% tolerance,
     and its text box does not overlap another annotation.
   - A, any of: (A1) logarithmic scale and a needed cell at or below 0; (A2) twin certificate:
     moving one needed cell so that the answer leaves the 5% tolerance, up and down, leaves both
     re-renders pixel-identical at native resolution; (A3) the needed series is drawn with
     attributes identical to another series and has no text label; (A4) the needed category has
     no tick or series label and cannot be identified by position.
   - D, if not V or A and any of: (D1) the tolerance half-width is below a quarter of the labelled
     major tick spacing on the reading axis; (D2) the twin shift is below one pixel at 448 pixels
     on the longer side; (D3) the needed series differs from another only by marker shape, marker
     size, hatch, or a colour difference with CIEDE2000 below 10; (D4) the needed category's tick
     label overlaps another, or the y ticks are removed and values are not printed.
   - R otherwise.

Primary split: present = V, R, D; absent = A. Secondary split: present = V, R; absent = A, D.
C and U are excluded and reported.

## Deciding quantities

Scorers. IsoBench: the released `is_correct`. RobustCQA: the repository's own scorer (5% relative
tolerance; substring match for non-numeric answers and for questions containing "year") is
primary, because it defines the benchmark's gap; ChartQA relaxed accuracy is secondary.

IsoBench, per task and model and pooled over the three tasks (models gpt-5-nano,
gemini-2.5-flash, gemini-2.5-flash-lite; primary: gpt-5-nano pooled):

- G_all = accuracy of the text arm (adjacency matrix) minus accuracy of the image arm, on the
  auditable items.
- G_present = the same on items labelled present.
- share = 1 - G_present / G_all.
- For absent items, image accuracy against the majority-class prior and against text accuracy.

RobustCQA, Qwen2.5-VL-7B zero-shot:

- Primary contrast, annotated against unannotated. Anchor: perturbation 7dv (annotated bar chart;
  every question has it). For a question q, U(q) is its sampled renderings that print no values.
  A contrast pair is acc(q, 7dv) - acc(q, p) for p in U(q). G_all is the mean over questions of
  the mean over p; G_present is the same over contrast pairs in which the answer is present in
  both renderings.
- Secondary contrast, best against worst perturbation family among families with at least 60
  sampled pairs.
- All quantities on the mapped set, with G_all on the full set reported beside.
- For absent pairs, accuracy against a question-only prior (the same model without the image).

Inference: bootstrap over questions or items, B = 5000, seed 0, percentile 95% intervals; the
interval of the share comes from the bootstrap distribution of the ratio.

## Decision thresholds (primary contrast, primary split)

- G_all below 3 points, or its interval includes 0: no gap to decompose.
- Supported: share at least 0.5 and the interval's lower bound above 0.25.
- Rejected: share at most 0.2 and the interval's upper bound below 0.4.
- Otherwise undecided.

## Zero-shot run plan (RobustCQA)

For each of the 399 questions, the 7dv pair plus 14 other published perturbations sampled without
replacement (seed 0; all if fewer), plus a question-only arm of 399 items. Qwen2.5-VL-7B-Instruct,
greedy decoding, at most 64 new tokens, native resolution, prompt "Answer the question using a
single word or number." followed by the question.

## Decisions before the freeze

Taken after the protocol was written and before the labels were frozen; no per-item prediction
outcome had been read.

1. IsoBench pass-through. An alternative reading is formed only when the drawn segment a-b passes
   through disc c and the straight sub-segments a-c and c-b are both covered by ink. This is
   stricter (fewer A labels) than the protocol's "distance below the disc radius".
2. IsoBench detector. Node discs from distance-transform cores of three masks; the first candidate
   whose set of readings contains a graph isomorphic to the true graph is used, otherwise U.
   Share of items not labelled U: connectivity 121/128, isomorphism 124/128, maximum flow 123/128;
   all above 90%, so the programmatic audit was accepted for all three tasks.
3. IsoBench connectivity: the query nodes are the non-white discs; if there are not exactly two,
   the two discs whose fill differs most from the median fill; otherwise A.
4. IsoBench maximum flow: node identities by digit template matching inside the disc; capacity
   labels are assigned to the nearest true edge; an edge without a label is hidden; two edges whose
   labels are equidistant within a factor 1.5, or whose padded label boxes overlap, are ambiguous.
5. RobustCQA: 9,388 unique published pairs after removing 12 duplicate records. Two perturbation
   families need a plotting package that was not installed and are labelled U (161 pairs).
   Deterministic scripts reproduce the released image pixel for pixel in 97.6% of a 251-pair
   check.
6. Zero-shot runner: the vLLM backend was used instead of the planned Hugging Face backend
   (about 6 s per item), with batches of 8, greedy decoding and at most 64 new tokens.

Label distributions at the freeze:

- RobustCQA (9,388 pairs): U 4,022 (unmapped 3,861; not re-rendered 161), C 22, V 447, R 2,206,
  D 2,682, A 9 (A2: 3; A3: 6).
- IsoBench: connectivity V 104, A 17, U 7; isomorphism V 70, A 54, U 4; maximum flow V 118, A 5,
  U 5.

## Amendment before RobustCQA outputs were read

1. A bug in `analyze.py` was fixed: the question-only prior had been computed with the
   benchmark's scorer and reused for the ChartQA scorer; it is computed per scorer.
2. Added as a sensitivity analysis, not primary: predictions normalised by stripping a trailing
   "%", leading currency symbols and trailing unit words, scored with both scorers.
3. Added as exploratory: the secondary split restricted to single-cell questions.
4. Output integrity check: 6,384 unique pair ids, no empty outputs.

Primary quantities, splits and thresholds were not changed.

## Not covered by this protocol

Analyses in the appendix that are marked post hoc (accuracy by how the needed value can be read)
were not pre-specified. A further exploratory analysis, specified after the outputs had been
scored, is not reported in the paper and is not part of this release.

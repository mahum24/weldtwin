# WeldTwin

Weld inspection decided by evidence rather than habit: a vision model that
judges a weld from a photograph, an IFC model read into a map of every joint in
the structure, and a planner that says which joints to inspect when there is not
time to inspect them all.

Built on two public sources, on a 2018 Intel laptop with no GPU, in one sitting.
Every number below is produced by the code in this repository and written into
`reports/`; the README is generated from those files by
`scripts/make_readme.py`, so the prose cannot drift away from the results.

## The sources

| Source | Publisher | Licence | Where |
|---|---|---|---|
| weld_images | rikkarth on Hugging Face, mirroring sukmaadhiwijaya on Kaggle | CC0 1.0 Public Domain | [link](https://huggingface.co/datasets/rikkarth/welding-defect-object-detection) |
| ifc_models | buildingSMART International | Published by buildingSMART as reference sample files | [link](https://github.com/buildingSMART/Sample-Test-Files) |

Nothing is committed here. `weldtwin fetch` downloads 2,028 weld photographs
with 5,597 bounding boxes, of which 2,021 images carry
a box big enough to use, drawn from 1,311 distinct
originals with the rest augmented copies — plus the two buildingSMART reference
models. Everything else is derived from them.

The publisher's own train/valid/test split was checked before anything was
trained: of 1,311 original photographs,
1 appears on both sides, and it is
moved into training so the held-out set stays clean.

## What it found

**1. The ImageNet backbone bought nothing.**
Five ways of judging a weld crop were compared under five-fold cross-validation
grouped by source photograph, so no photograph was ever on both sides of a fold.
`resnet18_gbm` led on average precision (0.821), but a paired bootstrap
over photographs could not separate it from 2 other methods. Among
those, `handmade_gbm` needs no deep-learning runtime and no downloaded weights, so
that is what ships. On the held-out split it was not a compromise: average
precision 0.946 against 0.940 for the
leader, Brier 0.097 against 0.111 — better on
both — at 8x less compute.
A 39-number vector of intensity, colour, gradient, local-binary-pattern and box-shape
statistics matched a pretrained convolutional network on this problem.

**2. The held-out numbers are less precise than they look.**
The held-out split is 209 crops. Average
precision is 0.946 with a 95% interval of
[0.913, 0.972] over 2,000 resamples. Any comparison smaller than
about three points is noise, and the report says so rather than quoting the
point estimate alone.

**3. Isotonic calibration made the probabilities worse, so it is not used.**
Brier moved from 0.097 raw to
0.127 calibrated. With this much data the calibrator
overfits, and the raw probabilities are shipped
(`isotonic_calibration_helped: false`).

**4. Catching nine reworks in ten costs a second look at
47.8% of welds.**
At the operating point chosen for 90% recall,
precision is 84.0% and false alarms run at
7.7 per hundred welds. That is the
trade the shop floor actually argues about, so it is reported as a pair rather
than as an accuracy figure.

**5. Most of what the twin buys comes from weld length, not from criticality.**
The two reference models yield 40 weld joints across
23 members, 446 m of weld in
total. Inspecting 25% of joints
in risk order retires 36.4% of the total risk, against
24.7% in the order the model happens to list them —
but 34.8% if you simply start with the longest weld.
The full machinery is worth 11.7% over doing nothing
clever and only 1.7% over a rule a
foreman could apply with a tape measure. That is the honest result, and it is
the one worth taking to a first KTP steering meeting.

## The structure side

Neither reference model states its connections — `IfcRelConnectsElements` is
empty in both — so joints are inferred geometrically: two weldable members whose
solids come within 50 mm are treated as joined, and the weld is taken to run
round the rectangle where they meet. The `evidence` column records which joints
rest on geometry alone, so the share is visible rather than buried:
{"geometry": 40}.

| Members joined | Joints |
|---|---|
| IfcBeam + IfcBeam | 20 |
| IfcBeam + IfcColumn | 5 |
| IfcColumn + IfcMember | 8 |
| IfcMember + IfcMember | 7 |

Criticality is a stated ranking by IFC class, raised where both members carry
many joints. It is not a structural analysis and the report says so; a company
deployment would take it from the design engineer.

## The one number public data cannot supply

No open dataset links weld photographs to IFC elements, so how often a joint
carries a defect has to be assumed. It is a single named parameter,
`JointRisk.rate_per_m`, with `calibrate(observed_rate, mean_length_m)` to fit it
to a shop's own first-article records. Varied twenty-fold:

| Defects per metre | Present | Found by the plan | Top ten joints |
|---|---|---|---|
| 0.005 | 3.1 | 1.0 | unchanged |
| 0.01 | 5.9 | 1.9 | unchanged |
| 0.02 | 10.8 | 3.4 | unchanged |
| 0.05 | 21.3 | 6.2 | changed |
| 0.1 | 30.5 | 8.0 | changed |

The shortlist holds up to 0.02 defects per metre and starts to move above it.
Which joints to inspect is therefore robust in the range a fabricator would
actually be in; how many defects there are to find is not, and scales with the
assumption.

![Method comparison](reports/method_comparison.png)

![Risk retired against inspection capacity](reports/coverage.png)

![Sensitivity to the assumed defect rate](reports/sensitivity.png)

## Method comparison

| Method | Average precision | ROC AUC | Brier | Five-fold cost |
|---|---|---|---|---|
| resnet18_gbm | 0.821 | 0.888 | 0.139 | 47.6 s |
| handmade_gbm | 0.810 | 0.880 | 0.138 | 5.7 s |
| mobilenet_logreg | 0.803 | 0.874 | 0.157 | 1.8 s |
| resnet18_logreg | 0.776 | 0.856 | 0.167 | 0.8 s |
| handmade_logreg | 0.662 | 0.778 | 0.193 | 0.2 s |

Selection rule: everything statistically tied with the leader under a paired
bootstrap over source photographs is a candidate; among candidates the one that
is cheapest to deploy wins, ties broken on calibration. A fixed 0.01 margin —
the kind of number usually picked by eye — would have chosen
`resnet18_gbm` instead. Both answers are in
`reports/vision.json`.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ".[deep]" to include the torch comparison
weldtwin fetch                   # ~90 MB of images and two IFC models
weldtwin report                  # writes reports/*.json and exports/*.csv
python scripts/make_charts.py
python scripts/make_readme.py
```

`weldtwin twin` prints the joints found in the IFC models on their own, and
`weldtwin vision` runs only the method comparison.

Without the `deep` extra the two frozen-backbone methods are skipped and the
comparison runs on the hand-made features alone. That is deliberate: the
shipped model does not need PyTorch, and the repository should still be able to
prove it.

## Tests

`pytest` — 35 tests covering the augmentation-grouping rule, the feature
vector, the selection rule and its paired bootstrap, the geometric joint
inference, and the risk model including the property that a plan can never find
more defects than are present.

## Limits

- The weld photographs and the IFC models come from different worlds. The
  vision model measures what a photograph can tell you; the twin measures what
  the structure contains; the planner joins them through a stated defect rate
  rather than through a fitted link, because no public data supports one.
- 40 joints is a reference model, not a fabrication shop. The two
  public models that carry weldable steel are small, and the number that matters
  is the one the extractor produces on a company model. What is demonstrated here
  is that it reads real IFC and produces a usable joint schedule, not that 446 m
  of weld is a representative workload.
- `Bad Weld` and `Good Weld` are the publisher's labels. They are a visual
  judgement, not a radiographic one, and nothing here should be read as a claim
  about conformity to a welding standard.

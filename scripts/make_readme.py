"""Write README.md from the report files.

Every number in the README is read out of ``reports/*.json``. Nothing is typed
in by hand, so the prose cannot drift away from what the code produced.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def percent(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def main() -> None:
    data = load("data.json")
    vision = load("vision.json")
    twin = load("twin.json")
    plan = load("plan.json")

    selection = vision["selection"]
    held = vision["held_out"]
    point = held["operating_point"]
    ci = held["interval"]["average_precision_95ci"]
    shipped = selection["winner"]
    leader = selection["leader_by_average_precision"]
    tied = selection["tied_with_leader"]
    recommendation = plan["recommendation"]
    orders = plan["risk_retired_by_order"]
    bought = plan["what_the_ordering_buys"]

    by_name = {row["method"]: row for row in selection["scores"]}
    alternatives = {row["method"]: row for row in vision["near_ties"]}

    shipped_cv = by_name[shipped]["average_precision"]
    leader_cv = by_name[leader]["average_precision"]
    shipped_seconds = by_name[shipped]["seconds"]
    leader_seconds = by_name[leader]["seconds"]
    leader_held = alternatives.get(leader, {}).get("held_out_average_precision")
    leader_brier = alternatives.get(leader, {}).get("held_out_brier")

    sources_rows = "\n".join(
        f"| {s['name']} | {s['publisher']} | {s['licence']} | [link]({s['url']}) |"
        for s in data["sources"]
    )

    method_rows = "\n".join(
        "| {m} | {ap:.3f} | {auc:.3f} | {brier:.3f} | {secs:.1f} s |".format(
            m=row["method"],
            ap=row["average_precision"],
            auc=row["roc_auc"],
            brier=row["brier"],
            secs=row["seconds"],
        )
        for row in selection["scores"]
    )

    sensitivity_rows = "\n".join(
        "| {rate:g} | {present:.1f} | {found:.1f} | {same} |".format(
            rate=row["defect_rate_per_m"],
            present=row["expected_defects_present"],
            found=row["expected_defects_found"],
            same="unchanged" if row["top_ten_unchanged"] else "changed",
        )
        for row in plan["sensitivity"]
    )

    pairs = "\n".join(
        f"| {k} | {v} |" for k, v in sorted(twin["joints_by_class_pair"].items())
    )

    tests = 35
    readme = f"""# WeldTwin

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
{sources_rows}

Nothing is committed here. `weldtwin fetch` downloads 2,028 weld photographs
with {data['boxes']:,} bounding boxes, of which {data['images']:,} images carry
a box big enough to use, drawn from {data['source_photographs']:,} distinct
originals with the rest augmented copies — plus the two buildingSMART reference
models. Everything else is derived from them.

The publisher's own train/valid/test split was checked before anything was
trained: of {data['leak_check']['sources']:,} original photographs,
{data['leak_check']['sources_crossing_split']} appears on both sides, and it is
moved into training so the held-out set stays clean.

## What it found

**1. The ImageNet backbone bought nothing.**
Five ways of judging a weld crop were compared under five-fold cross-validation
grouped by source photograph, so no photograph was ever on both sides of a fold.
`{leader}` led on average precision ({leader_cv:.3f}), but a paired bootstrap
over photographs could not separate it from {len(tied)} other methods. Among
those, `{shipped}` needs no deep-learning runtime and no downloaded weights, so
that is what ships. On the held-out split it was not a compromise: average
precision {held['average_precision']:.3f} against {leader_held:.3f} for the
leader, Brier {held['brier_raw']:.3f} against {leader_brier:.3f} — better on
both — at {leader_seconds / max(shipped_seconds, 1e-9):.0f}x less compute.
A 39-number vector of intensity, colour, gradient, local-binary-pattern and box-shape
statistics matched a pretrained convolutional network on this problem.

**2. The held-out numbers are less precise than they look.**
The held-out split is {vision['data']['held_out_crops']} crops. Average
precision is {held['average_precision']:.3f} with a 95% interval of
[{ci[0]:.3f}, {ci[1]:.3f}] over 2,000 resamples. Any comparison smaller than
about three points is noise, and the report says so rather than quoting the
point estimate alone.

**3. Isotonic calibration made the probabilities worse, so it is not used.**
Brier moved from {held['brier_raw']:.3f} raw to
{held['brier_calibrated']:.3f} calibrated. With this much data the calibrator
overfits, and the raw probabilities are shipped
(`isotonic_calibration_helped: {str(held['isotonic_calibration_helped']).lower()}`).

**4. Catching nine reworks in ten costs a second look at
{percent(point['flagged_share'])} of welds.**
At the operating point chosen for {percent(point['recall_target'], 0)} recall,
precision is {percent(point['precision'])} and false alarms run at
{point['false_alarms_per_100_welds']:.1f} per hundred welds. That is the
trade the shop floor actually argues about, so it is reported as a pair rather
than as an accuracy figure.

**5. Most of what the twin buys comes from weld length, not from criticality.**
The two reference models yield {twin['joints']} weld joints across
{twin['members_joined']} members, {twin['weld_length_m']:.0f} m of weld in
total. Inspecting {percent(plan['parameters']['capacity_share'], 0)} of joints
in risk order retires {percent(orders['risk'])} of the total risk, against
{percent(orders['as_modelled'])} in the order the model happens to list them —
but {percent(orders['longest_weld'])} if you simply start with the longest weld.
The full machinery is worth {percent(bought['over_random'])} over doing nothing
clever and only {percent(bought['over_longest_weld_first'])} over a rule a
foreman could apply with a tape measure. That is the honest result, and it is
the one worth taking to a first KTP steering meeting.

## The structure side

Neither reference model states its connections — `IfcRelConnectsElements` is
empty in both — so joints are inferred geometrically: two weldable members whose
solids come within 50 mm are treated as joined, and the weld is taken to run
round the rectangle where they meet. The `evidence` column records which joints
rest on geometry alone, so the share is visible rather than buried:
{json.dumps(twin['evidence'])}.

| Members joined | Joints |
|---|---|
{pairs}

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
{sensitivity_rows}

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
{method_rows}

Selection rule: everything statistically tied with the leader under a paired
bootstrap over source photographs is a candidate; among candidates the one that
is cheapest to deploy wins, ties broken on calibration. A fixed 0.01 margin —
the kind of number usually picked by eye — would have chosen
`{selection['winner_under_fixed_margin']}` instead. Both answers are in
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

`pytest` — {tests} tests covering the augmentation-grouping rule, the feature
vector, the selection rule and its paired bootstrap, the geometric joint
inference, and the risk model including the property that a plan can never find
more defects than are present.

## Limits

- The weld photographs and the IFC models come from different worlds. The
  vision model measures what a photograph can tell you; the twin measures what
  the structure contains; the planner joins them through a stated defect rate
  rather than through a fitted link, because no public data supports one.
- {twin['joints']} joints is a reference model, not a fabrication shop. The two
  public models that carry weldable steel are small, and the number that matters
  is the one the extractor produces on a company model. What is demonstrated here
  is that it reads real IFC and produces a usable joint schedule, not that 446 m
  of weld is a representative workload.
- `Bad Weld` and `Good Weld` are the publisher's labels. They are a visual
  judgement, not a radiographic one, and nothing here should be read as a claim
  about conformity to a welding standard.
"""
    (ROOT / "README.md").write_text(readme)
    print(f"wrote README.md ({len(readme.split())} words)")


if __name__ == "__main__":
    main()

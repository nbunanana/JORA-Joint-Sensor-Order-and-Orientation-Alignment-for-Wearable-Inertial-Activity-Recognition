"""Recompute paper tables and figure data from the archived experiment records."""
from argparse import ArgumentParser
from csv import reader, writer
import json
from math import hypot
from pathlib import Path
from statistics import fmean, median

import numpy as np

from replay import CONDITIONS, DATA, DATASETS

ROTATED = CONDITIONS[1:]
ANGLES = ("Permutation only", "45°", "60°", "90°", "180°")
METHODS = {"TENT": "f1_tent_sig", "SHOT-IM": "f1_shotim_sig", "Affine": "f1_znall", "JORA": "f1_cont"}
NAME = {f"xd_{name}_multi": name for name in DATASETS}


def read_json(path):
    return json.loads((DATA / path).read_text(encoding="utf-8"))


def read_csv(path):
    with (DATA / path).open(encoding="utf-8-sig", newline="") as file:
        return list(reader(file))


def table(number, rows, out):
    reference = read_csv(f"tables/Table{number}.csv")
    assert len(rows) == len(reference), (number, len(rows), len(reference))
    rebuilt = []
    for line, (actual, expected) in enumerate(zip(rows, reference, strict=True), 1):
        assert len(actual) == len(expected), (number, line, actual, expected)
        formatted = []
        for column, (a, e) in enumerate(zip(actual, expected, strict=True), 1):
            if isinstance(a, (int, float)):
                digits = len(e.partition(".")[2])
                tolerance = 0.5 * 10 ** -digits + 1e-9
                prefix = "+" if e.startswith("+") else ""
                display = f"{a:{prefix}.{digits}f}"
                assert abs(a - float(e)) <= tolerance, (number, line, column, a, e)
                formatted.append(display)
            else:
                assert a == e, (number, line, column, a, e)
                formatted.append(a)
        rebuilt.append(formatted)
    with (out / f"Table{number}.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer(file).writerows(rebuilt)


def synthetic_tables(cells, out):
    assert len({(r["ds"], r["fold"], r["arch"]) for r in cells}) == len(cells) == 180
    by_dataset = {name: [r for r in cells if NAME[r["ds"]] == name] for name in DATASETS}
    groups = [*by_dataset.values(), cells]

    def scores(label, key, conditions=CONDITIONS, minus=None):
        return [label, *(100 * fmean(r[key] - (r[minus] if minus else 0)
                                    for r in group if r["arch"] in conditions) for group in groups)]

    table(2, [["Configuration or perturbation", *DATASETS, "Overall"],
              scores("Unperturbed reference", "f1_clean"),
              scores("Perturbed, no correction (mean)", "f1_identity"),
              scores("Order recovery only (mean)", "f1_sigma"),
              scores("JORA (mean)", "f1_cont"),
              *(scores(f"JORA, {angle.lower()}", "f1_cont", (condition,))
                for angle, condition in zip(ANGLES, CONDITIONS, strict=True))], out)
    ablation = [scores(label, key, ROTATED) for label, key in (
        ("No correction", "f1_identity"), ("True order only", "f1_ordtrue"),
        ("True rotation correction only", "f1_rot_true"),
        ("True order with continuous correction", "f1_contT"), ("Unperturbed reference", "f1_clean"))]
    table(3, [["Configuration", *DATASETS, "Overall"], *ablation], out)
    radar = read_csv("figures/Fig5_radar.csv")
    assert radar[0][-5:] == list(DATASETS)
    np.testing.assert_allclose([[float(x) for x in r[-5:]] for r in radar[1:]],
                               [[x / 100 for x in r[1:-1]] for r in ablation], rtol=0, atol=5.000001e-5)
    with (out / "Fig5_radar.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer(file).writerows([radar[0], *[[*row[:2], *(x / 100 for x in values[1:-1])]
                                          for row, values in zip(radar[1:], ablation, strict=True)]])
    table(4, [["Comparison", *DATASETS, "Overall"],
              scores("Remove order recovery", "f1_rot_true", ROTATED, "f1_cont"),
              scores("Remove orientation correction", "f1_sigma", ROTATED, "f1_cont"),
              scores("Continuous refinement minus discrete correction", "f1_cont_z", ("S45", "S60"), "f1_pick_znorm"),
              scores("Random minus positive-control localization", "f1_cont_rnd", ROTATED, "f1_cont"),
              scores("Ground-truth minus positive-control localization", "f1_cont_orc", ROTATED, "f1_cont")], out)

    def comparison(group, conditions=CONDITIONS):
        return [100 * fmean(r[key] for r in group if r["arch"] in conditions) for key in METHODS.values()]

    comparison_rows = []
    for n in range(0, len(DATASETS), 2):
        names = DATASETS[n:n+2]
        start = [names[0]] if len(names) == 1 else [names[0], "", names[1]]
        comparison_rows.append(["Perturbation", *start])
        comparison_rows.append(["", *METHODS] if len(names) == 1 else ["", *METHODS, "", *METHODS])
        for label, condition in zip((*ANGLES, "Mean"), (*CONDITIONS, None), strict=True):
            values = [comparison(by_dataset[name], (condition,) if condition else CONDITIONS) for name in names]
            comparison_rows.append([label, *values[0]] if len(names) == 1 else [label, *values[0], "", *values[1]])
        if len(names) == 2:
            comparison_rows.append([""])
    table(5, [*comparison_rows, ["Overall", *comparison(cells)]], out)
    angles = read_json("results/orientation_uncertainty.json")
    combined = [hypot(angles[c]["u_a_deg"], angles[c]["u_b3_deg"]) for c in ROTATED]
    summary = [[name, *(median(r["theta_contT_deg"] for r in group if r["arch"] == c) for c in ROTATED)]
               for name, group in zip((*DATASETS, "Overall median residual angle"), groups, strict=True)]
    table(6, [["Dataset or statistic", *ANGLES[1:]], *summary,
              ["Overall combined standard uncertainty", *combined],
              ["Overall expanded uncertainty", *(2 * x for x in combined)]], out)


def real_table(records, out):
    arms = ("none", "znall", "all")
    setups = {"ideal": "Ideal", "self": "Self-placement (self)",
              **{f"mutual{i}": f"{word} displaced sensors (mutual{i})"
                 for i, word in enumerate(("Four", "Five", "Six", "Seven"), 4)}}
    assert len(records) == len({(r["subject"], r["setup"], r["arm"]) for r in records}) == 126
    rows = []
    for setup, title in setups.items():
        groups = [[r for r in records if r["setup"] == setup and r["arm"] == a] for a in arms]
        assert len({len(g) for g in groups}) == 1
        acc = [100 * fmean(r["acc"] for r in g) for g in groups]
        change = round(acc[-1], 1) - round(acc[0], 1)
        rows.append([title, len(groups[0]), *acc, change])
    table(7, [["Wearing condition", "Records", "No correction", "Affine",
               "Continuous orientation correction", "Change from no correction"], *rows], out)


def confusion(truth, pred, size, start=0):
    y, p = truth - start, pred - start
    assert y.shape == p.shape and y.ndim == 1
    assert np.all((0 <= y) & (y < size)) and np.all((0 <= p) & (p < size))
    return np.bincount(y * size + p, minlength=size ** 2).reshape(size, size)


def f1_score(counts, present_only=False):
    support = counts.sum(1)
    total = support + counts.sum(0)
    f1 = np.divide(2 * counts.diagonal(), total, out=np.zeros(len(counts)), where=total > 0)
    return f1[support > 0].mean() if present_only else f1.mean()


def matrix_record(counts, reference):
    assert np.all(counts.sum(1) > 0)
    percentages = counts * 100 / counts.sum(1, keepdims=True)
    np.testing.assert_array_equal(counts, reference["counts"])
    np.testing.assert_allclose(percentages, reference["percent"], rtol=0, atol=1e-10)
    assert int(counts.sum()) == reference["n"]
    return {**reference, "counts": counts.tolist(), "percent": percentages.tolist()}


def matrices(cells, real, comparison, out):
    expected = read_json("figures/Fig4_matrices.json")
    accuracies = {(r["dataset"], r["fold"], r["setting"]): r for r in comparison if r["method"] == "JORA"}
    combined = []
    for ref in expected:
        n = len(ref["ids"])
        pooled = np.zeros((n, n), dtype=np.int64)
        for r in cells:
            if NAME[r["ds"]] != ref["name"]:
                continue
            key = (r["ds"], r["fold"], r["arch"])
            file = DATA / "results/predictions_synthetic" / "{}_f{}_{}.npz".format(*key)
            with np.load(file, allow_pickle=False) as saved:
                counts = confusion(saved["y_true"], saved["y_pred"], n)
                assert len(saved["window_index"]) == r["nEx"]
            np.testing.assert_array_equal(counts.sum(1), r["yte_support"])
            np.testing.assert_allclose(f1_score(counts), r["f1_cont"], rtol=0, atol=1e-9)
            if r["arch"] in ROTATED:
                row = accuracies[key]
                assert (counts.trace(), counts.sum()) == (row["correct"], row["total"])
            pooled += counts
        combined.append(matrix_record(pooled, ref))
    write_json(out / "Fig4_matrices.json", combined)

    ref = read_json("figures/Fig7_matrix.json")
    pooled = np.zeros((33, 33), dtype=np.int64)
    real_ref = {(r["subject"], r["arm"]): r for r in real if r["setup"] == "self"}
    for subject in ref["subjects"]:
        file = DATA / f"results/predictions_realdisp_self/subject{subject:02}_self.npz"
        with np.load(file, allow_pickle=False) as saved:
            for arm, name in (("none", "y_uncorrected"), ("all", "y_pred")):
                counts = confusion(saved["y_true"], saved[name], 33, start=1)
                row = real_ref[subject, arm]
                assert counts.sum() == row["n"]
                np.testing.assert_allclose([counts.trace() / counts.sum(), f1_score(counts, present_only=True)],
                                           [row["acc"], row["macro_f1"]], rtol=0, atol=1e-12)
                if arm == "all":
                    pooled += counts
    write_json(out / "Fig7_matrix.json", matrix_record(pooled, ref))


def comparison_figure(cells, records, real, out):
    f1 = {(r["ds"], r["fold"], r["arch"]): r for r in cells}
    assert len({(r["dataset"], r["fold"], r["setting"], r["method"]) for r in records}) == len(records) == 576
    for r in records:
        expected = f1[r["dataset"], r["fold"], r["setting"]][METHODS[r["method"]]]
        assert abs(expected - r["macro_f1"]) < 1e-9 and 0 <= r["correct"] <= r["total"]
    reference = read_csv("figures/Fig6_comparison.csv")
    out_rows = [reference[0]]
    for dataset, method, condition, acc, score in reference[1:]:
        if dataset == "REALDISP":
            arm = {"Uncorrected": "none", "Affine": "znall", "JORA": "all"}[method]
            groups = [r for r in real if r["setup"] == "self" and r["arm"] == arm]
            assert len(groups) == 15
            a, f = fmean(r["acc"] for r in groups), fmean(r["macro_f1"] for r in groups)
        else:
            groups = [r for r in records if NAME[r["dataset"]] == dataset and r["method"] == method]
            assert len(groups) == (16 if dataset == "Opportunity" else 32)
            a, f = fmean(r["correct"] / r["total"] for r in groups), fmean(r["macro_f1"] for r in groups)
        np.testing.assert_allclose([a, f], [float(acc), float(score)], rtol=0, atol=5.00001e-7)
        out_rows.append([dataset, method, condition, a, f])
    assert len(out_rows) == 24
    with (out / "Fig6_comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer(file).writerows(out_rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for verified outputs")
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    cells = read_json("results/synthetic_cells.json")
    comparison = read_json("results/synthetic_comparison_accuracy.json")
    real = read_json("results/realdisp_recording_metrics.json")
    synthetic_tables(cells, out)
    real_table(real, out)
    matrices(cells, real, comparison, out)
    comparison_figure(cells, comparison, real, out)
    order = read_json("results/block_order.json")
    extended = read_json("results/extended_rotation.json")
    narrative = {
        "joint_block_accuracy": fmean(r["joint_order"] for r in order),
        "alternating_block_accuracy": fmean(r["alternating_order"] for r in order),
        "exact_orders": sum(r["joint_exact"] for r in order),
        "order_trials": len(order),
        "discrete_rotation_worse_than_order_only": sum(r["f1_oracle"] < r["f1_ordtrue"] - 1e-12 for r in extended),
        "extended_rotation_trials": len(extended),
        "general_axis_45_discrete_change_percent_points": 100 * fmean(
            r["f1_oracle"] - r["f1_ordtrue"] for r in extended if r["arch"] == "A45u1"),
        "true_order_continuous_gain_points": {
            c: 100 * fmean(r["f1_contT"] - r["f1_oracle"] for r in cells if r["arch"] == c)
            for c in ROTATED
        },
    }
    assert (narrative["exact_orders"], len(order)) == (35, 36)
    assert (narrative["discrete_rotation_worse_than_order_only"], len(extended)) == (71, 324)
    assert round(narrative["general_axis_45_discrete_change_percent_points"], 2) == -7.03
    assert [round(x, 2) for x in narrative["true_order_continuous_gain_points"].values()] == [8.07, 6.66, 0.74, 0.40]
    write_json(out / "text_results.json", narrative)
    print("Recomputed Tables 2–7, Figures 4–7 and the archived order and discrete-rotation counts.")


if __name__ == "__main__":
    main()

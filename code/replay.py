"""Replay the manuscript experiments from packaged inputs."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import sys
import zlib

CODE = Path(__file__).resolve().parent
DATA = CODE.parent / "data"
DATASETS = ("DSADS", "PAMAP2", "Opportunity", "RealWorld", "HARTH")
CONDITIONS = ("T0", "S45", "S60", "S90", "S180")


def configure(output):
    har = CODE / "engine" / "har"
    experiments = CODE / "engine" / "experiments"
    os.environ.update(
        JORA_HAR_CODE=str(har), JORA_EXPERIMENT_CODE=str(experiments),
        JORA_STORES=str(DATA / "inputs/stores"), JORA_DATA=str(DATA),
        JORA_REALDISP_WINDOWS=str(DATA / "inputs/realdisp/windows"),
        JORA_OUTPUT=str(output), CUDA_VISIBLE_DEVICES="",
    )
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    sys.path[:0] = [str(experiments), str(har), *(str(p) for p in sorted(har.iterdir()) if p.is_dir())]


def read(name):
    return json.loads((DATA / "results" / name).read_text(encoding="utf-8"))


def synthetic(dataset, fold, conditions, comparisons, ablations):
    import numpy as np
    import torch
    import _e2e_p0 as engine
    from fair_lib import _std
    import xdom_lib as xl

    torch.set_num_threads(1)
    if xl.DET:
        xl._det()
    ds = f"xd_{dataset}_multi"
    reference = {r["arch"]: r for r in read("synthetic_cells.json")
                 if r["ds"] == ds and r["fold"] == fold}
    saved = torch.load(DATA / f"inputs/checkpoints/{ds}_f{fold}_linux.pt",
                       map_location="cpu", weights_only=False)
    model, n_labels = saved["model"], int(saved["K"])
    model.eval()
    mt, st = engine.MT, engine.ST
    st.NPERSEG = 32
    cell, clean, blocks, mean, sd, *_ = mt.cell_setup(ds, fold, "T0")
    store = engine.X2.in_domain_data(ds, fold, 0, int(mt.D5.n_folds_for(ds)))[0]
    y = engine.PAR.y_of(store)[cell["ite"]]
    estimate, evaluate, _ = engine.split_idx(cell, ds, y)
    truth = y[evaluate]
    kinds = mt.kinds_of("fq")
    models = mt.fit_models(mt.build_Fs(st.measures(cell["Xref_raw"], blocks), blocks, kinds))
    control = np.asarray(reference["T0"]["mabs"], dtype=float)
    control = np.maximum(control, max(0.1 * float(np.median(control)), 1e-3))
    snapshot = copy.deepcopy(model.state_dict()) if comparisons else None
    rows = []
    archived_acc = {(r["setting"], r["method"]): r["correct"] / r["total"]
                    for r in read("synthetic_comparison_accuracy.json")
                    if r["dataset"] == ds and r["fold"] == fold}

    def predict(x):
        return xl.predict_logits(model, _std(x[evaluate], mean, sd)).argmax(1)

    def reset():
        model.load_state_dict(snapshot)
        model.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        model.eval()

    for condition in conditions:
        ref = reference[condition]
        distorted = clean if condition == "T0" else engine.rot_block(
            clean, ref["moved"], engine.rot_y(float(condition[1:])))
        observed = engine.perm_obs(distorted, ref["perm"])
        costs = engine.MJ.cost(cell["Xref_raw"], observed[estimate], blocks)
        order = np.asarray(engine.XG.solve_order(costs[:, :, engine.PROPER].min(axis=2)), dtype=np.int64)
        aligned = engine.reorder(observed, order, blocks)
        scores, _ = engine.block_scores(aligned, estimate, evaluate, models, kinds, blocks)
        picked = int(np.argmax(scores / control))
        features = mt.build_Fs(st.measures(aligned[estimate], blocks), blocks, kinds)

        def initial(source, sensor):
            return mt.SP48[engine.PROPER[np.argmin(costs[source, sensor, engine.PROPER])]]

        def select_block(sensor):
            return int(np.flatnonzero(order == sensor)[0])

        def rotated(data, sensor, rotation):
            return engine.rot_block(data, sensor, rotation.T)

        def refine(features, source, sensor):
            return engine.GC.refine(models[sensor], features[sensor], initial(source, sensor), kinds, mt.NB)

        first = initial(select_block(picked), picked)
        rotation = refine(features, select_block(picked), picked)
        corrected = rotated(aligned, picked, rotation)
        pred = predict(corrected)
        with np.load(DATA / f"results/predictions_synthetic/{ds}_f{fold}_{condition}.npz") as archived:
            np.testing.assert_array_equal(truth, archived["y_true"])
            np.testing.assert_array_equal(np.asarray(cell["ite"])[evaluate], archived["window_index"])
            changed = int(np.count_nonzero(pred != archived["y_pred"]))
        predictions = {"JORA": (pred, "f1_cont")}
        if ablations:
            predictions.update({
                "Unperturbed": (predict(clean), "f1_clean"),
                "Uncorrected": (predict(observed), "f1_identity"),
                "Estimated order only": (predict(aligned), "f1_sigma"),
            })
            if condition != "T0":
                moved = ref["moved"]
                source = ref["perm"].index(moved)
                imposed = engine.rot_y(float(condition[1:]))
                true_order = engine.reorder(observed, ref["perm"], blocks)
                true_features = mt.build_Fs(st.measures(true_order[estimate], blocks), blocks, kinds)
                true_rotation = refine(true_features, source, moved)
                random = ref["rnd_idx"]
                predictions.update({
                    "True order only": (predict(true_order), "f1_ordtrue"),
                    "True rotation only": (predict(rotated(observed, source, imposed)), "f1_rot_true"),
                    "True order with discrete correction": (
                        predict(rotated(true_order, moved, initial(source, moved))), "f1_oracle"),
                    "True order with continuous correction": (
                        predict(rotated(true_order, moved, true_rotation)), "f1_contT"),
                    "Random localization": (
                        predict(rotated(aligned, random, refine(features, select_block(random), random))), "f1_cont_rnd"),
                    "Ground-truth localization": (
                        predict(rotated(aligned, moved, refine(features, source, moved))), "f1_cont_orc"),
                })
                if condition in ("S45", "S60"):
                    part = slice(3 * picked, 3 * picked + 3)
                    source_data = np.asarray(cell["Xref_raw"][:, part, :], dtype=np.float64)
                    source_mean = source_data.mean(axis=(0, 2), keepdims=True)

                    def scale(block):
                        sd = block.std(axis=(0, 2), keepdims=True)
                        return np.maximum(sd, max(1e-3 * float(sd.max()), 1e-6))

                    for data, name, key in (
                        (corrected, "Continuous correction with affine alignment", "f1_cont_z"),
                        (rotated(aligned, picked, first), "Discrete correction with affine alignment", "f1_pick_znorm"),
                    ):
                        data = data.copy()
                        block = np.asarray(data[:, part, :], dtype=np.float64)
                        observed_block = block[estimate]
                        observed_mean = observed_block.mean(axis=(0, 2), keepdims=True)
                        data[:, part, :] = ((block - observed_mean) / scale(observed_block)
                                            * scale(source_data) + source_mean)
                        predictions[name] = (predict(data), key)
        if comparisons:
            import rd_tent_shot as baseline

            def seed(arm):
                return zlib.crc32(f"{ds}|{fold}|{condition}|{arm}".encode()) % 1000003

            # The comparison arms follow the archived shared order recovery.
            aligned = engine.reorder(observed, ref["sig"], blocks)
            aligned_std = baseline.std_of(cell, aligned)
            reset()
            predictions["Affine"] = (predict(baseline.znall(aligned, cell["Xref_raw"], estimate)), "f1_znall")
            reset()
            baseline.tent_eval(model, aligned_std[estimate], seed=seed("tent"), lr=ref["tent_lr"])
            predictions["TENT"] = (predict(aligned), "f1_tent_sig")
            reset()
            baseline.shotim_eval(model, aligned_std[estimate], seed=seed("shot"),
                                 lr=ref["shot_lr"], n_epoch=ref["shot_epochs"])
            predictions["SHOT-IM"] = (predict(aligned), "f1_shotim_sig")
            reset()
        for method, (p, field) in predictions.items():
            f1 = float(xl.macro_f1_n(truth, p, n_labels))
            row = dict(dataset=dataset, fold=fold, condition=condition, method=method,
                       accuracy=float(np.mean(truth == p)), macro_f1=f1,
                       archived_macro_f1=ref[field], macro_f1_delta=f1 - ref[field])
            if (condition, method) in archived_acc:
                archived = archived_acc[condition, method]
                row.update(archived_accuracy=archived, accuracy_delta=row["accuracy"] - archived)
            if method == "JORA":
                row.update(changed_predictions=changed, order_matches=order.tolist() == ref["sig"],
                           sensor_matches=picked == ref["pick"])
            rows.append(row)
        print(f"{dataset} fold {fold}, {condition}: {len(predictions)} method(s)", flush=True)
    return rows


def realdisp(subjects, setups):
    import numpy as np
    from joblib import parallel_config
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    import merge_tca as mt
    import rd_joint2 as rj
    from rd_real_loc import balanced_split, block_S
    import spec_tca as st

    st.NPERSEG = 80
    kinds, bins = mt.kinds_of("fq"), mt.NB
    base = DATA / "inputs/realdisp"
    with (base / "recordings.csv").open(encoding="utf-8", newline="") as file:
        manifest = list(csv.DictReader(file))

    def windows(row):
        filename = Path(row["original_filename"]).with_suffix(".npz")
        with np.load(base / "windows" / filename) as saved:
            return saved["X"], saved["y"], saved["run_id"]

    selected = [r for r in manifest if r["evaluated"] == "1" and
                (not subjects or int(r["subject"]) in subjects) and (not setups or r["setup"] in setups)]
    if not selected:
        raise ValueError("No evaluated REALDISP recordings match the selection.")
    source = {}
    for row in manifest:
        if row["source_training"] != "1":
            continue
        x, y, _ = windows(row)
        if len(x) > 900:
            index = np.unique(np.linspace(0, len(x) - 1, 900).astype(int))
            x, y = x[index], y[index]
        source[int(row["subject"])] = (rj.feats(x), y)
    reference = {(r["subject"], r["setup"], r["arm"]): r for r in read("realdisp_recording_metrics.json")}
    results = []
    for subject in sorted({int(r["subject"]) for r in selected}):
        training = [source[v] for v in sorted(source) if v != subject]
        features = [np.concatenate(blocks) for blocks in zip(*(x[0] for x in training), strict=True)]
        labels = np.concatenate([x[1] for x in training])
        models = mt.fit_models(features)
        mean = [x.mean(0) for x in features]
        sd = [x.std(0) + 1e-8 for x in features]
        flat = np.concatenate(features, axis=1)
        center, scale = flat.mean(0), flat.std(0) + 1e-8
        with parallel_config(backend="threading"):
            model = LogisticRegression(max_iter=300, n_jobs=4).fit((flat - center) / scale, labels)
        for row in selected:
            if int(row["subject"]) != subject:
                continue
            setup = row["setup"]
            x, y, runs = windows(row)
            estimate, evaluate = balanced_split(runs)
            fm, fx = rj.feats(x[estimate]), rj.feats(x[evaluate])
            truth = y[evaluate]
            rotations = [block_S(m, f)[1] for m, f in zip(models, fm, strict=True)]
            corrected = [st.tr_feat(f, r, kinds, bins) for f, r in zip(fx, rotations, strict=True)]
            affine = [(b - a.mean(0)) / (a.std(0) + 1e-8) * s + m
                      for a, b, m, s in zip(fm, fx, mean, sd, strict=True)]
            for arm, blocks in (("none", fx), ("all", corrected), ("znall", affine)):
                pred = model.predict((np.concatenate(blocks, axis=1) - center) / scale)
                ref = reference[subject, setup, arm]
                if len(truth) != ref["n"]:
                    raise ValueError(f"Recording {subject} {setup}: evaluation count differs from archive.")
                accuracy = float(np.mean(pred == truth))
                item = dict(subject=subject, setup=setup, arm=arm, n=len(truth),
                            accuracy=accuracy, archived_accuracy=ref["acc"],
                            accuracy_delta=accuracy-ref["acc"])
                if setup == "self":
                    f1 = float(f1_score(truth, pred, labels=np.unique(truth), average="macro", zero_division=0))
                    item.update(macro_f1=f1, archived_macro_f1=ref["macro_f1"], macro_f1_delta=f1-ref["macro_f1"])
                results.append(item)
            print(f"REALDISP subject {subject}, {setup}: three methods", flush=True)
    return results


def order_recovery():
    import mt_joint as engine

    engine.ST.NPERSEG = 32
    labels = {}
    results = []
    for ref in read("block_order.json"):
        ds, fold = ref["ds"], ref["fold"]
        if ds not in labels:
            labels[ds] = engine.MT.PAR.y_of(engine.MT.XL.load(ds))
        trial = engine.run_cell(ds, fold, "P0", labels[ds])
        row = dict(dataset=ds, fold=fold, joint_order=trial["joint"]["order"],
                   alternating_order=trial["alt"]["order"], joint_exact=trial["joint"]["exact"])
        for field in ("joint_order", "alternating_order", "joint_exact"):
            row[f"{field}_delta"] = row[field] - ref[field]
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file")
    commands = parser.add_subparsers(dest="command", required=True)
    sim = commands.add_parser("synthetic")
    sim.add_argument("--dataset", choices=DATASETS, default="DSADS")
    sim.add_argument("--fold", nargs="+", type=int, default=None, help="Zero-based folds; default: all")
    sim.add_argument("--condition", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    sim.add_argument("--comparisons", action="store_true")
    sim.add_argument("--ablations", action="store_true")
    rd = commands.add_parser("realdisp")
    rd.add_argument("--subject", nargs="+", type=int)
    rd.add_argument("--setup", nargs="+", choices=("ideal", "self", "mutual4", "mutual5", "mutual6", "mutual7"))
    commands.add_parser("order", help="Run the separate 36-fold sensor-order comparison")
    args = parser.parse_args()
    output = args.output.resolve()
    configure(output.parent)
    if args.command == "synthetic":
        count = 4 if args.dataset == "Opportunity" else 8
        folds = sorted(set(args.fold)) if args.fold is not None else list(range(count))
        if any(fold < 0 or fold >= count for fold in folds):
            parser.error(f"{args.dataset} has folds 0 through {count-1}.")
        rows = [row for fold in folds
                for row in synthetic(args.dataset, fold, args.condition, args.comparisons, args.ablations)]
    elif args.command == "realdisp":
        rows = realdisp(args.subject, args.setup)
    else:
        rows = order_recovery()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    deltas = [abs(v) for row in rows for key, v in row.items() if key.endswith("_delta")]
    print(f"{len(rows)} results. Largest absolute difference from archive: {max(deltas):.8f}")


if __name__ == "__main__":
    main()

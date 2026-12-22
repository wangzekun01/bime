"""Read-only checks for the ranking examples in the BiME manuscript."""
import csv
from paths import INPUTS, RANKINGS as HERE

import numpy as np


OPEN, TOM, MAP = "OpenField-BD", "tomatOD", "TomatoMAP-Seg"



def rows(inputs, name):
    with (inputs / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prefix_stats(trace, n_ref, grade_code):
    """Count the specified neighbor in the full S list and at 50% detection recall."""
    if n_ref <= 0 or not np.all(np.diff(trace[:, 2]) <= 0):
        raise ValueError("Invalid reference count or ranking")
    hit = np.cumsum(trace[:, 1] == 1)
    neighbor = np.cumsum(trace[:, 1] == grade_code)
    precision = hit / np.arange(1, len(trace) + 1)
    start = np.searchsorted(hit / n_ref, np.linspace(0, 1, 101))
    if start[50] == len(trace):
        raise ValueError("50% detection recall is unattainable")
    # Shortest eligible prefix attaining interpolated precision at each recall.
    best = np.array([i + np.argmax(precision[i:]) for i in start if i < len(trace)])
    loss = (100 / 101) * np.sum(neighbor[best] / (best + 1))
    k = best[50]
    return neighbor[-1], k + 1, neighbor[k], loss


def table5(inputs):
    """Track the original dominant neighbor when removing the opposite cue."""
    if inputs:
        reference = {(r["dataset"], r["arm"]): r
                     for r in rows(inputs, "component_attribution.csv")}
    # G in the input tables denotes the unripe grade U.
    for dataset, removed, label, code in ((TOM, "no_u", "F", 2),
                                          (MAP, "no_v", "U", 0),
                                          (OPEN, "no_u", "F", 2)):
        arms = ("BiME", removed)
        fits = []
        for fold in range(5):
            with np.load(HERE / f"trace{fold}.npz", allow_pickle=False) as data:
                for part in range(3):
                    key = f"{dataset}_{part}_"
                    n_ref = int(data[key + "counts"][:, 1].sum())
                    pair = [prefix_stats(data[key + arm], n_ref, code) for arm in arms]
                    if dataset in (TOM, OPEN) and pair[0][0] != pair[1][0]:
                        raise ValueError(f"F counts differ in {key}fold {fold}")
                    fits.append(pair)
        totals = np.asarray(fits)
        stats = np.mean(totals, axis=0)
        # Equation (10) uses the fraction within each fit at this recall.
        shares = 100.0 * (totals[:, :, 2] / totals[:, :, 1]).mean(axis=0)
        if inputs:
            col = "F" if code == 2 else "G"
            expected = [float(reference[dataset, a][col]) for a in arms]
            np.testing.assert_allclose(stats[:, 3], expected, atol=1e-6, rtol=0)
        print(f"Table 5 and Section 3.3 | {dataset} | {label}, {len(fits)} fits")
        for arm, (total, length, count, loss) in zip(arms, stats):
            print(f"  {arm:5s}  {label} total {total:.1f}  prefix length {length:.1f}"
                  f"  {label} in prefix {count:.1f}  L_{label} {loss:.4f}")
        print(f"  Mean {label} share at 50% detection recall {shares[0]:.2f}% to {shares[1]:.2f}%")
        print(f"  Change in L_{label} ({removed} minus BiME) {stats[1, 3]-stats[0, 3]:+.2f}")


def contrasts(inputs):
    """Reconstruct the two signed contrasts from unrounded Table 4 and 5 inputs."""
    attrib = {(r["dataset"], r["arm"]): r for r in rows(inputs, "component_attribution.csv")}
    paired = {r["collection"]: r for r in rows(inputs, "paired_cues.csv")}
    prefix = rows(inputs, "prefix.csv")
    for ds in (TOM, MAP, OPEN):
        base = attrib[ds, "BiME"]
        residual = float(base["F"]) - float(base["G"])
        drops = [float(base["half50"]) - float(attrib[ds, a]["half50"])
                 for a in ("no_u", "no_v")]
        reliance = drops[1] - drops[0]
        values = [residual, *drops, reliance]
        for name, val in zip(("F_minus_G", "drop_u", "drop_v", "drop_v_minus_drop_u"), values):
            if f"{val:.2f}" != paired[ds][name].split()[0]:
                raise ValueError(f"Mismatch in {ds}, {name}")
        means = {}
        for arm in ("BiME", "no_u", "no_v"):
            fits = [r for r in prefix if r["dataset"] == ds and r["arm"] == arm]
            if len(fits) != 15 or len({(r["fold"], r["part"]) for r in fits}) != 15:
                raise ValueError(f"Incomplete set of fits in {ds}, {arm}")
            means[arm] = np.mean([[float(r[key]) for key in
                                   ("AP_original", "AP_equal", "loss_G_equal", "loss_F_equal")]
                                  for r in fits], axis=0)
            if abs(means[arm][0] - means[arm][1]) >= 0.006:
                raise ValueError(f"Count-matched AP change in {ds}, {arm}")
        matched = [means["BiME"][3] - means["BiME"][2], means["no_u"][1] - means["no_v"][1]]
        np.testing.assert_array_equal(np.sign(matched), np.sign([residual, reliance]))
        print(f"Fig. 4 | {ds} | R_loss {residual:+.2f}  D_cue {reliance:+.2f}  "
              f"equal counts {matched[0]:+.2f} {matched[1]:+.2f}")


def fig5(inputs):
    """Check each close-up in Figure 5 against the first scoring fit of fold one."""
    examples = rows(inputs, "examples.csv")
    if len(examples) != 12:
        raise ValueError("Expected three fruit per panel in Figure 5")
    with np.load(HERE / "trace0.npz", allow_pickle=False) as data:
        for panel, dataset in zip("abcd", (OPEN, OPEN, MAP, MAP)):
            trio = [r for r in examples if r["panel"] == panel]
            if ([r["grade"] for r in trio] != list("USF")
                    or {r["dataset"] for r in trio} != {dataset}
                    or len({r["image_idx"] for r in trio}) != 1):
                raise ValueError(f"Unexpected fruit in Figure 5{panel}")
            matched = data[f"{dataset}_0_xy"]
            scores = []
            for grade, r in enumerate(trio):
                x = matched[int(r["matched_row"])]
                np.testing.assert_array_equal(
                    x[[0, 1, 12]], [int(r["image_idx"]), grade, int(r["reference_index"])]
                )
                q, u, v = x[8:11]
                values = [q*u*v, q*u, q*v]
                np.testing.assert_allclose(values, x[[4, 6, 5]], rtol=0, atol=1e-11)
                if [f"{value:.3f}" for value in values] != [r[k] for k in ("quv", "qu", "qv")]:
                    raise ValueError(f"Score mismatch in Figure 5{panel} for grade {r['grade']}")
                scores.append(values)
            first = ["USF"[i] for i in np.argmax(scores, axis=0)]
            print(f"Fig. 5{panel} | {dataset} | highest quv, qu, qv: " + ", ".join(first))


def other_contrasts(inputs):
    fixed = [r for r in rows(inputs, "fusion_paired.csv") if r["method"] == "fixed_q"]
    if len(fixed) != 3 or {r["dataset"] for r in fixed} != {OPEN, TOM, MAP}:
        raise ValueError("Expected one fixed-q comparison per collection")
    print("Table 3 | BiME minus normalized fusion, AP50 points (U, S, F)")
    gains = []
    for r in fixed:
        gain = [float(r[k]) for k in ("green50", "half50", "full50")]
        gains.append(gain)
        print(" ", r["dataset"], *(f"{x:+.2f}" for x in gain))
    print("  Mean", *(f"{x:+.2f}" for x in np.mean(gains, axis=0)))


if __name__ == "__main__":
    table5(INPUTS)
    contrasts(INPUTS)
    fig5(INPUTS)
    other_contrasts(INPUTS)

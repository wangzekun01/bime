"""Export per-collection, macro and loss-change estimates in AP50 points."""
import numpy as np
import pandas as pd
from paths import INPUTS, RESULTS
from replay import DS

def read(name):
    return pd.read_csv(INPUTS / (name + ".csv"))

components = read("component_results")
intact = components[components.arm == "BiME"]
metrics = ["green50", "half50", "full50", "mAP50"]
assert (intact.groupby("dataset").size() == 15).all()
scores = intact.groupby("dataset")[metrics].mean().loc[DS]
panel = read("external_scores")
np.testing.assert_allclose(scores, panel[panel.id == "BiME"].set_index("dataset").loc[DS, metrics], atol=1e-6, rtol=0)
scores.columns = ["AP50_U", "AP50_S", "AP50_F", "mAP50"]
scores.loc["Mean"] = scores.mean()
scores.to_csv(RESULTS / "grades.csv")
print(scores.round(2).to_string())

loss = read("component_attribution").set_index(["dataset", "arm"])
bilateral = read("component_bilateral")
entry = bilateral[(bilateral.arm == "BiME") & (bilateral.recall == 80)].set_index("dataset")
contrasts, changes = [], []
for ds in DS:
    base = loss.loc[(ds, "BiME")]
    residual = base.F - base.G
    drops = {}
    for arm in ("no_u", "no_v"):
        change = loss.loc[(ds, arm)] - base
        other = change[["dup", "loc", "bg", "unreached"]].sum()
        drops[arm] = -change.half50
        np.testing.assert_allclose(change.G + change.F + other, drops[arm], rtol=0, atol=1e-6)
        changes.append([ds, arm, change.G, change.F, other, drops[arm]])
    reliance = drops["no_v"] - drops["no_u"]
    e80 = entry.loc[ds, "exclude_G"] - entry.loc[ds, "exclude_F"]
    contrasts.append([ds, e80, residual, reliance, residual * reliance < 0])
df = pd.DataFrame(contrasts, columns=["dataset", "E80", "R_loss", "D_cue", "opposite_signs"])
print(df.round(2).to_string(index=False))
df.to_csv(RESULTS / "contrasts.csv", index=False)
pd.DataFrame(changes, columns=["dataset", "arm", "delta_U", "delta_F", "delta_other", "drop_S"]).to_csv(
    RESULTS / "loss_changes.csv", index=False)

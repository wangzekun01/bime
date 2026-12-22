"""Compare recomputed results with the reference records, allowing roundoff."""
import pandas as pd
from paths import INPUTS, RESULTS

FILES = ["paired_cues", "groups_checked", "recall_grid", "entry80_check",
         "group_comparison", "transfer", "prefix"]
for name in FILES:
    computed = pd.read_csv(RESULTS / (name + ".csv"))
    reference = pd.read_csv(INPUTS / (name + ".csv"))
    pd.testing.assert_frame_equal(computed, reference, check_dtype=False,
                                  check_exact=False, atol=1e-6, rtol=0)
print("All seven recalculated result tables agree with the reference records.")

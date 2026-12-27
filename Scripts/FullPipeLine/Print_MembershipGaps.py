# Prints the output of set_followup() (C_IRR_Core.py) and the MEMBERSHIP sanity checks of the
# pipeline (checks 1b to 1e of C_IRR_Checks.py), nothing else. No PDFs are written.
# Keep it in the same directory as the C_ files and run it; INPUT_FILE comes from USER SETTINGS.
import pandas as pd
import C_IRR_Core as core
from C_IRR_Checks import _check_joining_logic, _check_membership_gap_logic
from C_ChangeInIRRByExposre import INPUT_FILE

# --- Load only the columns these checks need (much faster than the full run) ---
columns = (["patient id", "birth date", core.MEMBERSHIP_START_COL, core.MEMBERSHIP_END_COL,
            core.MEMBERSHIP_PERIODS_COL]
           + [f"{o}_start date" for o in core.ALL_OUTCOMES])
df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", low_memory=False, usecols=lambda c: c in columns)
frame = core.build_frame(df)[0]   # the pipeline's own fu_start / fu_end
if core.MEMBERSHIP_PERIODS_COL not in df.columns:
    frame = frame.drop(columns=core.MEMBERSHIP_PERIODS_COL)   # so set_followup() prints its WARNING

print(f"\nPatients loaded: {len(frame):,}")
print("\n--- set_followup() output ---")
core.set_followup(frame)

# --- Sanity checks ---
results = []


def check(name, condition, detail=""):
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    results.append(bool(condition))


def info(name, detail):
    print(f"  [INFO] {name}: {detail}")


print("\n--- 1b. End of follow-up (membership end) ---")
info("fu_end before STUDY_END (left Clalit or died)", f"{int((frame['fu_end'] < core.STUDY_END).sum()):,}")
check("fu_end never later than STUDY_END", bool((frame["fu_end"] <= core.STUDY_END).all()))
entry = core.first_of(frame, core.TRAUMA_EXPOSURE_OUTCOMES).dropna()
info(f"{core.TRAUMA_EXPOSURE_LABEL} patients diagnosed AFTER membership end (contribute 0 days)",
     f"{int((entry > frame.loc[entry.index, 'fu_end']).sum()):,} of {len(entry):,}")

print("\n--- 1c. Membership gaps (left Clalit and came back) ---")
gaps = core._membership_gaps
info("patients with a membership gap (gap days are not person-time)", f"{gaps.index.nunique():,}")
all_days = (frame["fu_end"] - frame["fu_start"]).dt.days.clip(lower=0)
kept_days = core.member_days(frame["fu_start"], frame["fu_end"]).clip(lower=0)
info("follow-up person-years removed as membership gaps",
     f"{(all_days.sum() - kept_days.sum()) / 365.25:,.0f} of {all_days.sum() / 365.25:,.0f}")
check("member person-time never exceeds calendar follow-up", bool((kept_days <= all_days).all()))
if len(gaps):
    dates = pd.concat({o: frame[f"first_{o}"] for o in core.ALL_OUTCOMES}, axis=1).reindex(gaps.index)
    in_gap = dates.gt(gaps["gap_start"], axis=0) & dates.lt(gaps["gap_end"], axis=0)
    info("first-ever diagnoses dated inside a membership gap (still counted as events)",
         f"{int(in_gap.values.sum()):,}")

print("\n--- 1d. Separate re-calculation of the member days ---")
_check_membership_gap_logic(frame, gaps, all_days, kept_days, check)

print("\n--- 1e. Joining date (no follow-up before joining Clalit) ---")
_check_joining_logic(frame, check, info)

print(f"\n{sum(results)}/{len(results)} membership checks passed")

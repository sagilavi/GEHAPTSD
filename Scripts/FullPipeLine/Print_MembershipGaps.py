# Prints ONLY the output of set_followup() (C_IRR_Core.py): how many gaps between membership
# periods are left out of person-time. Keep it in the same directory as the C_ files and run it.
# It calls the pipeline's own function on the pipeline's own INPUT_FILE; no PDFs are written.
import pandas as pd
import C_IRR_Core as core
from C_ChangeInIRRByExposre import INPUT_FILE

# only the membership-periods column is read, so it is much faster than the full run
frame = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", low_memory=False,
                    usecols=lambda c: c == core.MEMBERSHIP_PERIODS_COL)
frame["fu_end"] = core.STUDY_END   # set_followup() stores this column; it does not affect the printout

core.set_followup(frame)

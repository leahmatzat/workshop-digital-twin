# Catch & Respond

**Question:** did something go wrong in this run, what was it, and when? And what should the robot do next?
**Hand in:** `<team>_runs.csv` (`run,fault,detail,alarm_s,action`) for test_A to test_D, plus the live round.

## What success looks like

| Bar | What it means | How we check it |
|---|---|---|
| **Pass** | Names most of the faults correctly and **never raises an alarm on a normal run** | Every train run gets its correct label. The normal runs (02, 03, 04, 01-12col) stay silent |
| **Great** | Catches faults **early, often before the robot reaches them**, and picks an action a lab tech would agree with | The alarm comes within 60 s of the fault (ideally at about 10 s, before the first aspirate), and the action depends on *when* the fault was caught |

Scoring per run (max 5): 2 for the right fault, +1 for the right detail, +1 for an alarm within 60 s, +1 for a sensible action. A false alarm on a normal run scores 0, so **staying quiet matters as much as catching faults**.

## Key insight: the robot's own data can't see most faults

Compared across runs, train_02 (normal), train_06 (missing_tips) and train_07 (low_water) all have 109 steps and take about 319 s. The pickUpTip times match (~11.7 s), the tip sensor says True, and the door stays closed.
Only **tip_miss** shows up in `steps.csv` (a failed step, error 3003). Everything else has to be caught by **comparing the camera against the twin's expected deck state**.

Almost every fault is set up *before* the run starts, so it is already visible on the deck at t≈7 s (the `00_start` photo). That makes catching it before the robot reaches it possible.

## Timeline of a normal 6-column run (twin reference)

| t (s) | Phase | Camera checkpoint |
|---|---|---|
| 0–7 | home, load, **3 light flashes** (sync) | |
| 7–10 | | `00_start` photo, **pre-flight check** |
| 10–22 | pickUpTip (tip-box C1, column `tip_column_used`) | robot video |
| 22–55 | water: trough 2 → deep-well columns 2–6 (2 trips) | robot video |
| 55–75 | home | `01_water` photo |
| 75–90 | dye: trough 1 → column 1 | robot video |
| 90–~200 | carry and mix column 1 → 6, then the extra goes to waste | `03_dilution` photo |
| ~200–300 | copy deep-well → clear plate D3, lightest column first | `04_copy` photo |
| ~300–320 | tip returned | `05_end` photo |

## CATCH: one check per fault, earliest first

| Fault | Pre-flight (t≈10 s, `00_start`) | In-run confirmation | Detail to report |
|---|---|---|---|
| **plates_swapped** | Clear plate in D1 / deep-well in D3 (shape and brightness differ; reference photos in train_08) | | |
| **tip_miss** | Tip-box column `tip_column_used` is empty (reuse the hole grid from `common.c1_hole_centers`) | pickUpTip `failed`, error 3003 | |
| **missing_tips** | 1–7 holes empty in column `tip_column_used`, read with the same grid. **Only possible with vision: the tip sensor still says True** | Whole **rows** pale in D1/D3 at `03_dilution` / `05_end` | Rows that are missing (e.g. `B D G`) |
| **low_water** | Trough 2 liquid level / colour below normal | Columns 2–6 under-filled at `01_water`; columns stay too dark at the end | |
| **low_dye** | Trough 1 less pink / lower than normal | Column 1 paler than the twin after the dye step (~90 s); the whole gradient is pale | |
| **prefilled_wells** | Wells in D1 that are not empty before any dispense (may be too faint to see: if so, report that as a finding) | Those wells look lighter than the twin after the dilution | Well names |
| **other** | | Any ROI more than 3σ away from the twin with no named pattern, sustained ≥ 2 s | |

**Regions of interest** (robot camera, 1920×1080): trough wells 1 / 2 / 12 (D2), deep-well columns 1–6 (D1), clear-plate columns 1–6 (D3), tip-box C1 column holes. The colour feature is the starter's R−G "pinkness" plus brightness for liquid level. Start from the `PLATE_D3` / `TROUGH_DYE` boxes in `starter/catch_respond.py`.

### Guarding against false alarms
- Build mean ± std per ROI and checkpoint from the normal runs, then tune thresholds **leave-one-out**: every normal run must stay silent when it is held out.
- Mask any ROI that the arm covers during the current step (`steps.csv` gives the labware and well).
- Raise an alarm only if the deviation lasts ≥ N frames, or is seen at two checkpoints. One bad frame (a flash or glare) is not a fault.
- If the evidence is weak, call it `normal`. A missed fault still keeps points for the other runs; a false alarm on a normal run scores 0.

## RESPOND: the action depends on when the fault was caught

| Fault | Caught pre-flight (nothing used yet) | Caught mid-run | Caught at the end |
|---|---|---|---|
| plates_swapped | **pause**: a person swaps the plates, then start | call_human | call_human |
| tip_miss | **retry** on the next full tip column | **retry** (robot stopped at pick-up) | |
| missing_tips | **pause**: switch to a full tip column | **call_human**: rows are already wrong | call_human |
| low_water | **pause**: top up trough 2 | before ~55 s, pause and top up; after that, **call_human** | call_human |
| low_dye | **pause**: top up trough 1 | before the dye step (~75 s), pause; after that, **call_human** | call_human |
| prefilled_wells | **pause**: swap in a fresh plate | **call_human** | call_human |
| other | pause | pause | call_human |

Rule of thumb: **pause while nothing is spoiled yet; call a human once the plate is already wrong**. In the live round a host approves every action before it reaches the robot, so each alarm includes a one-line reason (e.g. "3 of 8 tips missing in C1 col 9: rows B D G").

## Hard-to-catch faults: wrong volumes and subtle errors

**What the logs can and can't tell us.** `robot_moves.log` records the *commanded* volume of every aspirate and dispense, plus the plunger axis (`P_L`) positions. It never records the *actual* volume. Aspirates happen at a fixed height (`meniscus_tracking=None`, z = 6.55 in the trough). That means a trough running low just sucks air, and nothing in the logs changes.
- **Logs catch:** plan-level errors. Diff every logged command (labware, well, volume) against the twin's expected sequence. This flags a wrong parameter or protocol instantly, as `other`.
- **Camera must catch:** anything physical, meaning how much liquid actually moved.

### 1. Use the twin as a physics model, not just a reference photo
The protocol fixes the chemistry. Column 1 is pure dye, and each carry is 200 µL into 200 µL, so **each column should be half as concentrated as the one before**.
- Calibrate a *concentration → colour* curve from the normal runs. Columns 1–6 give 6 known concentrations per run, so 18+ calibration points.
- Check the **ratio between neighbouring columns**, not just the absolute colour. Ratios are robust to lighting and exposure, and one wrong volume anywhere shows up as a break in the halving pattern at that column.
- **Simulate every fault through the twin.** Change the volumes (short water, short dye, extra liquid in a well, 5 of 8 channels), recompute the expected concentration in all 48 wells, and predict the colours. Then name the fault whose prediction best matches what the camera sees. This is how we name faults **with no train example**.
  - Expected fingerprints: low water → columns 2–6 too dark, ratio < 2. Prefilled wells → individual wells too pale. Missing tips → whole rows near zero. Low dye → column 1 may look *normal in colour but low in volume*, so it needs a fill-level check (see 2).

### 2. Measure volume directly, not only colour
- **Per-well grid** (8 rows × 6 columns on D1 and D3) instead of the starter's 6 bands. This gives row-level detail (missing tips) and well-level detail (prefilled wells).
- **Trough as a fuel gauge.** Track the trough 1 and trough 2 fill (area or brightness) from the video. Each aspirate should take away a known amount (8 × 620 µL, then 8 × 420 µL of water). If the level drops less than expected, or hits empty early, that is low water or low dye, caught at the aspirate (~22 s or ~75 s).
- **Liquid in the tips** (iPhone side view). After each aspirate, the pink column height in the tips scales with the volume. A short or air-gapped tip means a short aspirate, and an uneven height across the 8 tips means one channel is bad. *Check first whether the iPhone resolution shows this; if not, record that as a finding.*
- **Fill height in the clear plate** (iPhone side view of D3): 100 µL per well. An under- or over-filled well shows up as a different meniscus height.

### 3. Small-sample statistics
There are only 3 normal 6-column runs, so per-ROI standard deviations are unreliable.
- Pool variance across similar ROIs, and take many video frames per checkpoint, not one photo.
- Use robust scores (median / MAD).
- Raise thresholds until **every** normal run is silent under leave-one-out, then report how much margin is left.

## Certainty scores: only stop the robot when we're sure

Every measurement and every fault call carries a certainty, and only a high-certainty call stops the run.

**Per measurement (e.g. a well's volume or a trough level):**
- Report an estimate with an uncertainty band, e.g. "trough 2: 4.1 mL ± 1.2". The band comes from how much the calibration varies across the normal runs, at that ROI and checkpoint.
- Multiply in a **view-quality factor** (0–1). It drops when the arm covers the ROI, when there's glare or blur, when the robot camera has cut out, or when the two cameras disagree. Low quality means "can't tell", never "fault".

**Per fault hypothesis:**
- For each fault, the twin predicts what we should see (see "Use the twin as a physics model"). Compare how well the observation fits *normal* against how well it fits *that fault*, and express the result as log-odds.
- **Accumulate the evidence over time and across signals.** For example, low trough 2 at pre-flight, then a short level drop at the water aspirate, then dark columns 2–6 at `01_water` each add to the same score. One noisy frame can't push it over the line; three agreeing signals can.
- Convert to a probability, e.g. P(low_water) = 0.93.

**Three tiers, so the watcher doesn't error out when it doesn't need to:**

| Tier | Certainty | What happens | Counts as alarm? |
|---|---|---|---|
| **Watch** | < 0.6 | Logged, shown on the live view as a yellow outline | No |
| **Warn** | 0.6–0.9 | Shown to the host with the evidence; the watcher looks harder (more frames, the iPhone view) | No |
| **Alarm** | ≥ 0.9, or a hard fact (step failed, error 3003) | `alarm_s` is set, and an action is proposed to the host | Yes |

The thresholds are a choice we tune, not fixed. A false alarm on a normal run costs the full 5 points, while a slow catch only loses the +1 timing point. So **set the alarm threshold so all normal runs stay in Watch or below, with a margin**.

**Is the certainty honest?** Check calibration on the train runs (including the synthetic faults): calls made at "0.9" should be right about 9 times out of 10. With only three normal 6-column runs the extremes are poorly known, so report certainty in bands (low / medium / high) rather than claiming "0.97".

**Certainty shapes the action too:** medium certainty early in the run → **pause** (cheap, reversible, a person looks). High certainty after the plate is spoiled → **call_human**.

## Scorecards

**Run scorecard**, printed after every change to the watcher, one row per train run (and per synthetic fault):

| run | truth | called | certainty | detail (truth / called) | alarm_s | earliest possible | action | points /5 | peak normal-run score |
|---|---|---|---|---|---|---|---|---|---|

- **earliest possible**: when the best signal first crossed the threshold, so the gap to alarm_s shows how much faster we could be.
- **peak normal-run score**: the highest certainty any fault reached on that run. On a normal run this shows how close we came to a false alarm.

**Signal scorecard**, from the separation report: one row per signal (ROI × checkpoint × colour/level/ratio), showing how well it separates each fault from normal, how early it's usable, and how often view quality knocks it out.

**Calibration table**: stated certainty band vs. how often the call was right.

Saved as `scorecards/<date>_<change>.csv` so improvements are visible across changes, and they make ready-made slides for the talk.

## Using the training runs to improve detection

Treat train as a feedback loop, not a one-time fit:

1. **Separation report** (`starter/separation.py`). For every feature (ROI × checkpoint × colour / level / ratio), score how well it separates normal from each fault. Use the z-score gap, or AUC once there are synthetic samples. Rank the features, keep the top few per fault, and drop the noisy ones. This tells us *which* signals to trust and *how early* each fault becomes visible.
2. **Earliest-detection curve.** For each train fault, plot the best feature's z-score over run time. Where it first crosses threshold is the earliest possible alarm, and the gap to our actual alarm_s is what is left to improve.
3. **Miss and false-alarm review.** After each change, rerun all train runs and print the run scorecard (see "Scorecards"). Look at the frames of every miss and every near-false-alarm before changing thresholds.
4. **Grow the train set synthetically.** Use the twin's fault simulation (above) to edit normal frames: tint wells, darken troughs, blank rows. That gives labelled examples of low_dye, prefilled_wells and partial volume errors. Check the watcher names them, but **tune thresholds only on real runs**.
5. **Check against the held-out tests.** Look at the test-run predictions only after train is frozen, and write down each guess with its evidence. Any test run that looks like none of our faults is a candidate new failure mode for the talk.

## Live round: what we get and how the watcher uses it

Three stages: **train** runs (labelled) to build and tune, **test_A to test_D** (recorded, no labels) for the scored hand-in, then the **live run**. In the live run the watcher only sees what has happened so far, so the replay must follow the same rule: never read data from later than the current time.

| Live input | Recorded stand-in | Used for | Watch out for |
|---|---|---|---|
| **Opentrons robot camera stream** | `video_robot_N.mp4` + `info.json` offsets | Pre-flight deck check, tip column, troughs, plate colours | Stream **cuts out while the robot takes a photo**, so each gap must not count as a fault. There are no checkpoint stills live: grab the first clear frame after each `captureImage` step instead |
| **iPhone view** (front, through the door) | `video_iphone.mp4` (15 fps) | Backup view when the robot cam drops; side view of plate colour | Glare on the door; different angle, so it needs its own ROIs and its own twin reference |
| **Logs as they come in** (to confirm: step log, sensors, or the raw motion log) | `steps.csv`, `sensors.csv`, `robot_moves.log` | Knowing which phase the run is in (tells the watcher what the deck *should* look like now); tip_miss error 3003; masking the arm | If only the raw motion log comes through, we need a parser that turns it into steps like `steps.csv` |

**Sync:** the three light flashes at the start set t = 0 on both video feeds, so detect them live rather than trusting wall clocks.

**One interface for both:** every source (file replay or live) gives `(t, kind, payload)` events: a frame from a camera, a step, or a sensor reading. The watcher doesn't know which it is getting, so what passes on the recorded runs is the same code that runs live.

**Before the live round:** test a dry connection to both streams and the log feed. Confirm the frame rate and resolution match the recordings; if not, rescale the ROIs.

## Build order

1. **Twin reference** (`starter/twin.py`): load the normal runs with `common.load_run`, then extract per-ROI features at each checkpoint photo and keep their mean and std.
1b. **Separation report**: rank features per fault on the train runs before writing any rules (see "Using the training runs").
1c. **Concentration model**: calibrate colour against the halving series and add fault simulation to the twin.
2. **Pre-flight check** on `00_start`: plates, the tip column (reuse the `count_tips.py` hole-grid logic), trough levels, prefilled wells. This alone should catch most faults in about 10 s.
3. **In-run confirmation**: step failures from `steps.csv`; `01_water` / `03_dilution` / `05_end` photos; later, robot-video frames aligned with `info.json` offsets for faster catches.
4. **Streaming replay** (`starter/live_watch.py`): step through sensors, steps and frames in run-time order and print alarms as they fire. Sources plug in behind the `(t, kind, payload)` interface: file replay now, the live robot stream, iPhone stream and log feed for the live round.
5. **Respond**: replace the `decide()` lookup in `catch_respond.py` with the time-aware table above.
6. Write `<team>_runs.csv` for test_A to test_D.

## Validation

- Train scorecard: each labelled run gives the right fault, the right detail (train_06 → `B D G`), alarm_s within 60 s, and a sensible action. Normal runs stay silent.
- Leave-one-out over the normal runs: 0 false alarms.
- Faults with **no train example** (low_dye, prefilled_wells, plates_swapped in a full run): fake them by editing a normal `00_start` photo (darken a trough, tint wells) and check that the watcher names them.
- Compare our test predictions against the baseline `catch_respond.py`, which only alarms at the end of the run.

# Task List: Exoplanet Finder (2-hour subset)

## Task 1: Project skeleton and Python env

**Description:** Create the repo layout from the guide, a virtualenv, pinned requirements, and gitignore so later scripts have a place to write data, models, and metrics.

**Acceptance criteria:**
- [x] `data/`, `src/`, `results/`, `requirements.txt`, `.gitignore`, and a venv exist
- [x] `data/` and the venv are gitignored
- [x] `pandas`, `numpy`, `scikit-learn`, `torch`, `lightkurve`, and `matplotlib` import inside the venv

**Verification:**
- [x] Tests pass: `python -c "import pandas, numpy, sklearn, torch, lightkurve, matplotlib"`
- [x] Build succeeds: venv activate + pip install -r requirements.txt
- [x] Manual check: `git status` does not list `data/` contents or the venv

**Dependencies:** None

**Files likely touched:**
- `.gitignore`
- `requirements.txt`
- `README.md` (stub only)

**Estimated scope:** Small: 1-2 files

## Task 2: Labeled TCE table

**Description:** The CSV in the repo has TCE physics but no `av_training_set`. Fetch labels from NASA TAP, join them, drop unlabeled rows, and write a modeling table with a binary planet label.

**Acceptance criteria:**
- [x] `data/tce_labeled.csv` contains `kepid`, `tce_plnt_num`, `tce_period`, `tce_time0bk`, `tce_duration`, `av_training_set`, `planet`
- [x] Only `PC`, `AFP`, and `NTP` rows remain
- [x] `planet` is 1 for `PC` and 0 otherwise
- [x] `av_pred_class` and `av_pp_*` are not used as features (drop them if present)

**Verification:**
- [x] Tests pass: `python src/make_labels.py` then a short assert that labels are only PC/AFP/NTP and planet matches PC
- [x] Build succeeds: script exits 0
- [x] Manual check: labeled row count is in the same ballpark as the guide (~15,737), not 20,367

**Dependencies:** Task 1

**Files likely touched:**
- `src/make_labels.py`
- `data/tce_labeled.csv`

**Estimated scope:** Small: 1-2 files

## Task 3: Star split and sample list

**Description:** Split stars into train/val/test, then choose a stratified sample of stars that can actually be downloaded in the timebox.

**Acceptance criteria:**
- [x] Split is by `kepid`, seed 42, about 10% test stars and 10% of the rest for validation
- [x] No `kepid` appears in more than one split
- [x] `data/sample_stars.csv` lists the stars to download, mixed PC and non-PC, with a first-wave size of about 40 stars and a cap of 400

**Verification:**
- [x] Tests pass: `python src/split_stars.py` and an assert that split star sets are disjoint
- [x] Build succeeds: script exits 0
- [x] Manual check: sample file has both planet and not-planet stars

**Dependencies:** Task 2

**Files likely touched:**
- `src/split_stars.py`
- `data/splits.csv`
- `data/sample_stars.csv`

**Estimated scope:** Small: 1-2 files

## Checkpoint: After Tasks 1-3
- [x] Labeled table exists and uses only PC/AFP/NTP
- [x] Train/val/test stars are disjoint
- [x] Sample star list is ready to download
- [x] Review with human before proceeding if label counts look wrong

## Task 4: Download and cache sample light curves

**Description:** For each sample star, download Kepler long-cadence light curves with lightkurve, stitch quarters, drop NaNs, and cache time/flux so a rerun does not hit MAST again.

**Acceptance criteria:**
- [x] Each successful star is saved at `data/lightcurves/{kepid}.npz`
- [x] A second run skips stars that are already cached
- [x] Failures are logged and skipped; the script still finishes
- [x] First wave is ~40 stars; continue toward 200-400 only while time remains

**Verification:**
- [x] Tests pass: `python src/download_lightcurves.py --limit 3` writes 3 cache files or logs why a star failed
- [x] Build succeeds: script exits 0 even if some stars fail
- [x] Manual check: one cached file loads and has finite time and flux arrays

**Dependencies:** Task 3

**Files likely touched:**
- `src/download_lightcurves.py`
- `data/lightcurves/`

**Estimated scope:** Small: 1-2 files

## Task 5: Folded global and local views

**Description:** Turn each cached TCE into the two normalized views the CNN will see, plus the depth used by the baseline. Mask transits before flatten, convert duration from hours to days, and fold so the transit sits at phase 0.

**Acceptance criteria:**
- [x] Each kept TCE has a global view of length 2001 and a local view of length 201
- [x] Both views have median ~0 and deepest point ~-1
- [x] Depth is computed from the flattened flux near phase 0
- [x] Views and metadata are saved under `data/views/`

**Verification:**
- [x] Tests pass: `python src/make_views.py` plus asserts on view lengths and normalization for one TCE
- [x] Build succeeds: script exits 0
- [x] Manual check: plot one PC local view and confirm a dip at the center

**Dependencies:** Task 4

**Files likely touched:**
- `src/views.py`
- `src/make_views.py`
- `data/views/`

**Estimated scope:** Medium: 3-5 files

## Checkpoint: After Tasks 4-5
- [x] Cached light curves exist for the sample
- [x] Views have the expected shapes and normalization
- [x] Failed downloads are counted, not silently dropped from the README later

## Task 6: Period, duration, depth baseline

**Description:** Train the guide's baseline that sees only period, duration, and depth, then score AUC on test stars. This is the number the CNN has to beat.

**Acceptance criteria:**
- [x] Features are only `tce_period`, `tce_duration`, and `depth`
- [x] Fit on train stars, score on test stars
- [x] Test AUC, planet precision, and planet recall are appended to `results/metrics.csv`

**Verification:**
- [x] Tests pass: `python src/train_baseline.py`
- [x] Build succeeds: script exits 0
- [x] Manual check: metrics row names the baseline and the test star count

**Dependencies:** Task 5

**Files likely touched:**
- `src/train_baseline.py`
- `results/metrics.csv`

**Estimated scope:** Small: 1-2 files

## Task 7: Two-view CNN

**Description:** Train a small two-branch 1D CNN on the global and local views, using validation stars for early stopping, then score the same test stars as the baseline.

**Acceptance criteria:**
- [x] Model takes global (2001) and local (201) views and outputs a planet probability
- [x] Training uses train stars only; validation stars pick the checkpoint
- [x] Test AUC, planet precision, and planet recall are appended to `results/metrics.csv`
- [x] Seeds are fixed; weights saved under `results/`

**Verification:**
- [x] Tests pass: `python src/train_cnn.py`
- [x] Build succeeds: script exits 0 on CPU
- [x] Manual check: CNN test AUC is recorded next to the baseline AUC

**Dependencies:** Task 6

**Files likely touched:**
- `src/model.py`
- `src/train_cnn.py`
- `results/cnn.pt`
- `results/metrics.csv`

**Estimated scope:** Medium: 3-5 files

## Task 8: Test metrics, plots, README

**Description:** Produce the plots and README a recruiter can read in a minute: baseline vs CNN numbers, a planet local view next to a false positive, and a short limitations note that this run used a star sample.

**Acceptance criteria:**
- [x] `results/` contains a precision-recall or ROC plot and a planet-vs-false-positive view plot
- [x] README states what the model does, the sample size, baseline vs CNN AUC, and limitations (Kepler only, sample not full DR24, labels can be wrong)
- [x] Resume-line numbers come from `results/metrics.csv`

**Verification:**
- [x] Tests pass: `python src/evaluate.py`
- [x] Build succeeds: plot files exist
- [x] Manual check: README numbers match `results/metrics.csv`

**Dependencies:** Task 7

**Files likely touched:**
- `src/evaluate.py`
- `results/views_planet_vs_fp.png`
- `README.md`

**Estimated scope:** Medium: 3-5 files

## Checkpoint: Complete
- [x] Baseline and CNN test AUC are saved
- [x] README has results, one strong plot, and limitations
- [x] Ready for review

## Task 9: Dashboard data API

**Description:** Serve the cached TCEs, folded views, labels, and CNN planet probabilities as JSON so the dashboard never has to recompute the science pipeline.

**Acceptance criteria:**
- [x] `GET /api/tces` returns the 59 `status=ok` rows with kepid, label, split, period, duration, depth, and CNN probability
- [x] `GET /api/tces/{kepid}/{n}` returns global (2001) and local (201) views for that TCE
- [x] Server starts locally and reads `results/cnn.pt` plus the view cache

**Verification:**
- [x] Tests pass: start the server, then request `/api/tces` and one view URL
- [x] Build succeeds: server stays up
- [x] Manual check: one PC row has `planet=1` and a probability between 0 and 1

**Dependencies:** Task 8

**Files likely touched:**
- `src/serve_dashboard.py`
- `requirements.txt`

**Estimated scope:** Small: 1-2 files

## Task 10: Catalog with select and deselect

**Description:** Build the dashboard catalog: a filterable list of TCEs where the user can select one to inspect, pin up to 3 for comparison, and deselect them.

**Acceptance criteria:**
- [x] Page lists all 59 cached TCEs with KIC, label, split, and CNN score
- [x] Filters for PC / AFP / NTP and train / val / test work
- [x] Click selects a TCE; click again or a clear control deselects it
- [x] Pin / unpin works, max 3 pinned TCEs

**Verification:**
- [x] Tests pass: page loads against the local server
- [x] Build succeeds: no console errors on first load
- [x] Manual check: filter to PC, select one, deselect it, pin two others

**Dependencies:** Task 9

**Files likely touched:**
- `dashboard/index.html`
- `dashboard/app.js`
- `dashboard/styles.css`

**Estimated scope:** Medium: 3-5 files

## Task 11: Selected TCE inspector

**Description:** When a TCE is selected, show its global view, local view, metadata, true label, and CNN probability. Pinned TCEs overlay on the local-view plot.

**Acceptance criteria:**
- [x] Selected TCE shows global and local folded views from the API
- [x] Inspector shows period, duration, depth, label, split, and CNN probability
- [x] Pinned TCEs overlay on the local view and can be removed
- [x] Empty selection shows a clear empty state

**Verification:**
- [x] Tests pass: selecting KIC 2837111 draws a centered dip
- [x] Build succeeds: plots update without a full page reload
- [x] Manual check: overlay a PC and an AFP and tell them apart by eye

**Dependencies:** Task 10

**Files likely touched:**
- `dashboard/app.js`
- `dashboard/index.html`
- `dashboard/styles.css`

**Estimated scope:** Medium: 3-5 files

## Task 12: 3D observatory scene

**Description:** Add the movie layer: a 3D star, a transiting body, and the selected local view as a light ribbon. The scene follows the current selection.

**Acceptance criteria:**
- [x] 3D scene renders a star and a body that crosses it
- [x] Light ribbon matches the selected TCE local view
- [x] Changing or clearing the selection updates or resets the scene
- [x] Scene can be orbited with the mouse; 2D plots remain visible

**Verification:**
- [x] Tests pass: page loads Three.js with no WebGL error on this laptop
- [x] Build succeeds: selecting another TCE changes the ribbon
- [x] Manual check: PC transit looks like a dip; clearing selection returns to idle

**Dependencies:** Task 11

**Files likely touched:**
- `dashboard/scene.js`
- `dashboard/app.js`
- `dashboard/index.html`

**Estimated scope:** Medium: 3-5 files

## Task 13: Visual polish, run instructions, browser check

**Description:** Make the dashboard look like a film observatory console, document how to start it, and verify the select / deselect flow in the browser.

**Acceptance criteria:**
- [x] UI uses a dark mission-console look with real Kepler labels and numbers
- [x] README says how to start the dashboard and what to click
- [x] Desktop and a narrower window both remain usable
- [x] Browser check covers filter, select, pin, deselect, and 3D update

**Verification:**
- [x] Tests pass: dashboard still serves `/api/tces`
- [x] Build succeeds: README run command starts the page
- [x] Manual check: browser walkthrough of the full inspect flow

**Dependencies:** Task 12

**Files likely touched:**
- `dashboard/styles.css`
- `README.md`
- `dashboard/index.html`

**Estimated scope:** Medium: 3-5 files

## Checkpoint: After Tasks 9-13
- [x] Local dashboard lists the cached TCEs
- [x] Select, pin, and deselect update plots, score, and 3D scene
- [x] Browser verification done
- [x] Ready for review

## Phase 5: Credible ML

- [x] Task 14: Download the 400-star sample and rebuild views
- [x] Task 15: Cross-validated evaluation harness
- [x] Task 16: Results figures, error analysis, README and Model page
- [x] Task 17: Dashboard shows out-of-fold scores, fold filter, grouped navigator

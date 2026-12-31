# PS-02 V3: pre-disbursal loan fraud and ring detection

## Architecture
ER V4 (frozen) -> causal features (graph, velocity, empirical-Bayes surprise, 3 same-amount)
-> real LightGBM Pass 1 -> causal 1/2-hop propagation -> Pass 2, blended
0.90 LightGBM + 0.07 ECOD + 0.03 IsolationForest (NumPy scoring) -> batch diffusion (alpha 0.30,
hub-attenuated) -> ring clustering (6 h burst cap, cross-PIN, backstop).
Training batches (seeds 101-110) are augmented in src/augment.py with cafe phones, scheme-day
crowds, family phones, blank device IDs and zero-hardware burst rings. Only the 11 application
columns are used; no raw ID or PIN value is a model feature.

## Layout
    run.py app.py eval_er.py eval_v3.py test_phase2.py requirements.txt CLAUDE.md v3_report.txt
    src/    generator resolver features ecod propagation ring_clustering augment train
    tests/  test_malformed.py test_app.py
    models/ pass1 pass2 ecod iso_forest (.joblib) config.json lofo.json
    data/   applications labels er_ground_truth scores (.csv)

## Setup and commands (Windows PowerShell; Python 3.12, CPU only)
    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python run.py --input data\applications.csv --output data\scores.csv --verify
    python eval_er.py
    python eval_v3.py
    python tests\test_malformed.py
    python tests\test_app.py
    python src\train.py          # about 2.5 minutes on one core; overwrites models\
    python app.py                # http://127.0.0.1:7860
On Linux or macOS activate with `source .venv/bin/activate` and use `/` in paths.
Options: `--causal-only`, `--ring-mode strict|backfill` (default backfill).
`python eval_v3.py --v2 PATH` adds the V2 columns if you have the V2 folder.

## Contracts
Input: application_id, ts, name, dob, pin_code, device_id, sim_hash, payout_account_hash,
ifsc, amount, channel. Output: application_id, fraud_score (6 decimals), ring_id (`""` if
blank), in input order. Thresholds `tau` and `tau_causal` are in models/config.json (not 0.5).

## Analyst UI
Upload applications.csv (labels.csv optional) or press "Run on Seed-42 Holdout".
Tabs: Summary & Download, Detected Rings, Accuracy & Evaluation, Ring View. In Ring View the
queue is ranked by highest score; pick a ring to see its graph (circles are applicants, red if
above tau; squares are shared device, SIM or payout account; hover for detail) and three
reasons taken from the ring's feature values. Graphs show at most 40 applicants.

## Verified results
| Metric (diffused unless noted) | V2 | V3 |
|---|---|---|
| Seed-42 ROC-AUC / PR-AUC | 0.9964 / 0.9778 | 0.9962 / 0.9764 |
| Recall / precision / F1 | 96.21% / 92.45% / 0.9429 | 94.31% / 94.05% / 0.9418 |
| FPR (false positives) | 0.63% (29) | 0.48% (22) |
| First applicants / later | 69/80, 286/289 | 65/80, 283/289 |
| Causal-only recall / FPR | 75.61% / 0.82% | 74.25% / 0.56% |
| PS-style score | 97.2 | 97.2 |
| Busy-branch FP / family-phone FP | 14/153, 4/80 | 14/153, 1/80 |
| ER-merged twins flagged | 0/11 | 0/11 |
| F06 caught (rings) | 18/25 (4/4) | 15/25 (4/4) |
| Ring F1 backfill / strict | 0.9454 / 0.9454 | 0.9426 / 0.9312 |
| Pure rings / clean rows in a ring | 95.2% / 0.17% | 95.2% / 0.17% |
| Mean LOFO recall F01-F15 | 0.766 | 0.821 |
| LOFO F02 | 0.705 | 0.057 |
| LOFO F05 | 0.105 | 0.876 |
| LOFO F06 | 0.048 | 0.362 |
| LOFO F13 | 1.000 | 0.867 |
| LOFO F14 | 0.010 | 0.829 |
| LOFO F15 | 0.750 | 0.988 |
| Worst honest-flagged, 6 unseen batches | 1.14% | 0.89% |
| V2+outliers 301 / 302: PS score | 46.3 / 45.4 | 93.8 / 95.1 |
| V2+outliers 301 / 302: honest flagged | 7.61% / 6.83% FAIL | 0.83% / 0.71% PASS |
| Malformed-input crashes (25-case suite here) | 19 | 0 |
| Cold start, 5,000 rows, worst of 3 | 1.20 s (earlier run) | 1.13 s |

## Scale decision
HONEST_SHARED_PHONE_SCALE = 0.5 is the shipped default. Against 1.0, leave-one-family-out F13
rose from 0.114 to 0.867 and the F01-F15 mean from 0.772 to 0.821; F05 and F14 were unchanged,
F06 moved 0.381 -> 0.362, and V2+outliers stayed under 2% (0.83% / 0.71% against 0.77% / 0.81%).
Cost: seed-42 F06 drops from 20/25 to 15/25 and recall from 0.959 to 0.943.
The choice rests on LOFO and the stress sets, not seed 42. To switch back:
`python src/train.py --scale 1.0`.

## 10% ring-label backstop
No friend code was available, so this is a new, conservative rule (src/ring_clustering.py).
Backfill mode only. An unlabelled row scoring at least tau/2, with the same PIN, branch and
amount as a member of a zero-hardware burst ring and inside its 6 hours, joins that ring.
It never creates a ring, adds at most 1% of the batch (far below 10%), and leaves strict mode
alone. On seed 42 it added 2 rows, both real F06 fraud.

## Cross-PIN grouping
Flagged rows with no shared ID are also linked across PINs when they share the first 3 PIN
digits, amount and channel within 10 minutes; bursts still never exceed 6 hours.

## Input repair (run.py)
Missing columns are added blank. Duplicate or blank application_id is suffixed internally only;
output keeps the supplied values and order. Unreadable ts is placed after the last good ts, one
day apart, so it cannot create a burst or influence earlier rows. NaN, infinite, negative or
huge amounts become 0. UTF-8, BOM, UTF-16 and cp1252 are read; broken quoting and extra fields
are tolerated. Every repair prints a warning (the app lists them in its summary).
A file with none of the expected columns is still scored, so read the warnings.

## Honest limits
* On the plain seed-42 holdout V3 is not better than V2: recall, first-applicant recall, F06 and strict ring F1 are lower. Its gains are fewer false positives and robustness to shared-phone and crowd traffic.
* F02 (device farm) collapses when left out of training (0.705 -> 0.057): the honest shared-phone examples teach that a shared device is harmless. It is caught 25/25 when trained on.
* The V2+outliers sets reuse the training augmentation recipe with wider ranges and new seeds. They are not an independent generator, so read 0.8% as optimistic.
* LOFO for F05, F06 and F14 is not fully unseen in V3: the zero-hardware augmentation contains similar bursts. V2 and V3 LOFO also use different training data.
* Diffusion reads later applications. It is not available at disbursal time; use `--causal-only` for that (first-applicant recall is then 0/80).
* All data is synthetic. No independent-generator, 9-family or old-outlier CSVs, and no friend V3 files, were in the workspace.
* The malformed suite here is this project's own; V2 failed 19 of it (another 25-case list gave 3).
* Windows commands below were not run on Windows.

# PS-02 Synthetic Benchmark Dataset (`testcases/`)

We generated 5,000 synthetic Indian digital lending applications across a 90-day window (`2026-09-01` to `2026-11-29`) using only RBI Digital Lending Directions (2025) and Google Play Policy-compliant attributes (no contacts, call logs, or SMS). Legitimate applications (4,680 rows, 93.6%) combine regional Latin-script names from `indic-faker` (`bn`, `hi`, `ta`, `te`, `ml`), paired Tier 2–4 PIN codes, local bank IFSC prefixes, diurnal application timing, right-skewed instant-loan tickets (`₹1,000–₹50,000`), and realistic channel shares (`82%` Android, `11%` Web, `7%` iOS). Benign hard negatives—repeat borrowers applying 30–75 days apart, household/twin pairs sharing surname, PIN, IFSC, or family device, `YYYY-01-01` default DOBs, and common names across distant cities—stress-test false-positive control. Ground-truth labels cover 320 applications (6.4%) across 48 adversarial rings (sizes 4–9):

Attack family: shared_payout_mule — Distinct individuals and devices funnel loans into 1–2 bridged payout accounts within tight multi-hour windows.
Attack family: device_farm_fuzzy_id — One or two farm devices cycle burner SIMs and fresh accounts using Jaro-Winkler/phonetic name typos, initials, and ±1–2 day DOB shifts.
Attack family: burner_sim_hopper — Two burner SIMs rotate across separate devices and distant regional PIN codes within hours, linked across an obfuscated persona bridge.
Attack family: identifier_rotation_relay — Multi-hop chains share one rotating attribute per step (`device_id` → `sim_hash` → `payout_account_hash` → fuzzy `name+dob`).
Attack family: coordinated_branch_burst — Synchronized late-night (`01:00–04:00`) bursts at identical `pin_code` + `ifsc` branches with uniform round ticket amounts and zero shared hardware.
Attack family: bursting_mule_farm — Hybrid late-night device farm using fuzzy names/DOBs funneling into two mule accounts at one `pin_code` + `ifsc` branch.
Attack family: fuzzy_relay_chain — Hybrid identifier-rotation relay whose halves share zero hardware or accounts and bridge solely via fuzzy `name` + `±1d dob`.

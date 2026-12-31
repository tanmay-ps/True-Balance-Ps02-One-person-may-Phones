# Data Generation Assumptions & Sources (`generator/assumptions.md`)

This document records the regulatory, behavioral, and statistical assumptions implemented in [`generate.py`](./generate.py) for **PS-02: One Person, Many Phones**.

---

## 1. Regulatory & Platform Data Compliance

- **RBI Digital Lending Directions (2025):** Under the Reserve Bank of India's consolidated Digital Lending Directions, Regulated Entities (REs), Lending Service Providers (LSPs), and Digital Lending Apps (DLAs) are strictly prohibited from accessing mobile phone resources including contact lists, call logs, files/media, and telephony/SMS logs. All collected attributes must be strictly need-based and consent-backed.
  - Reference: Reserve Bank of India — *Digital Lending Directions, 2025* (`https://www.rbi.org.in/`).
- **Google Play Financial Services Policy (Personal Loans — India):** Google Play bans personal loan apps from requesting `READ_CONTACTS`, `READ_CALL_LOG`, `READ_SMS`, or external media/storage permissions, and requires RBI DLA verification.
  - Reference: Google Play Policy Center — *Financial Services / Personal Loans* (`https://support.google.com/googleplay/android-developer/answer/9876821`).
- **Schema Restriction:** Every generated record contains only the 11 compliant onboarding, KYC, device/SIM hash, and bank payout attributes (`application_id,ts,name,dob,pin_code,device_id,sim_hash,payout_account_hash,ifsc,amount,channel`). No contact graphs, call logs, or SMS contents are simulated or inferred.

---

## 2. Population, Regional Locales, PIN Codes & Bank Branches

- **Linguistic & Geographic Stratification:** Applicant names are generated in Latin script via `indic-faker` (`0.3.0`, with `Faker("en_IN")` / curated fallback) across five major regional Indian locales weighted to approximate Tier 2–4 digital lending demographics:
  - `hi` (Hindi belt, 36%): Jaipur (`302012`, `302001`), Lucknow (`226010`, `226001`), Motihari (`845401`), Begusarai (`851101`), Varanasi (`221001`), Kanpur (`208001`), Indore (`452001`), Bhopal (`462001`), Patna (`800001`), Ranchi (`834001`).
  - `bn` (Bengali / Northeast corridor, 22%): Guwahati (`781001`, `781039`), Dibrugarh (`786001`), Jorhat (`785001`), Tezpur (`784001`), Silchar (`788001`), Siliguri (`734001`), Durgapur (`713201`), Malda (`732101`), Howrah (`711101`).
  - `ta` (Tamil Nadu, 16%): Madurai (`625001`, `625014`), Coimbatore (`641001`), Trichy (`620001`), Salem (`636001`), Tirunelveli (`627001`), Vellore (`632001`).
  - `te` (Andhra Pradesh / Telangana, 16%): Vijayawada (`520001`), Visakhapatnam (`530001`), Warangal (`506001`), Tirupati (`517501`), Guntur (`522001`), Karimnagar (`505001`).
  - `ml` (Kerala, 10%): Kochi (`682001`, `682016`), Kozhikode (`673001`), Thrissur (`680001`), Thiruvananthapuram (`695001`), Kannur (`670001`).
- **Bank IFSC & Account Binding:** Each PIN code maps deterministically to 16 regional branches across major Indian banks (`SBIN`, `HDFC`, `ICIC`, `AXIS`, `PUNB`, `BARB`, `CNRB`, `UBIN`, `IDIB`, `UCBA`, `CBIN`, `KKBK`, `INDB`, `IOBA`, `YESB`, `FDRL`). Honest applicants select a local branch IFSC 78% of the time and an out-of-city IFSC 22% of the time (migrant workers, digital/neobank accounts). Each `payout_account_hash` is bound to a single `ifsc`.
- **Channels:** `82% android`, `11% web`, `7% ios`, reflecting Android's dominance in Indian Tier 2–4 instant lending. Each `device_id` retains a consistent platform channel (with device farms weighted 90% `android` / 10% `web`).
- **Applicant Age (DOB):** Sampled across `1968-01-01` to `2005-12-31` (ages ~21–58 in 2026).

---

## 3. Temporal Window, Diurnal Cycle & SIM Recycling Rule

- **90-Day Window & TRAI 90-Day SIM Recycling Rule:** All timestamps lie strictly inside a single 90-day window (`2026-09-01T00:00:00` to `2026-11-29T23:59:59`). Under Telecom Regulatory Authority of India (TRAI) regulations, a prepaid mobile number cannot be permanently deactivated for non-usage before 90 continuous days of inactivity, and once disconnected it enters a mandatory minimum **90-day cooling/quarantine period** before reallocation to a new subscriber. Consequently, legitimate SIM recycling cannot cause the same number (`sim_hash`) to jump cleanly between unrelated individuals within one 90-day observation window, justifying intra-window multi-identity `sim_hash` reuse as a fraud indicator.
  - Reference: TRAI / Indian telecom number deactivation & Mobile Number Revocation List (MNRL) guidelines.
- **Diurnal Traffic Curve:** Modeled after PaySim's hourly (`step % 24`) separation between human daytime activity and off-hours automated/coordinated fraud. Legitimate background traffic follows an explicit 24-hour weight vector with ~84.6% of applications during `08:00–22:00` and only ~1.7% during `01:00–05:00`.
  - Reference: Lopez-Rojas et al., *PaySim: A financial mobile money simulator for fraud detection* (`https://www.kaggle.com/datasets/ealaxi/paysim1`).

---

## 4. Loan Ticket Size (`amount`) Distribution

- Modeled on PaySim's right-skewed monetary distributions and Indian small-ticket instant digital lending:
  - Discrete slabs spanning `₹1,000` to `₹50,000` weighted toward `₹1,000–₹10,000` (~82% of legitimate volume, median ~`₹5,000`), with a 12% `±₹500–₹1,500` jitter to avoid artificial quantization.
  - Coordinated branch burst attacks (`coordinated_branch_burst`) use uniform high-value round tickets (`₹10,000–₹50,000`) within each burst, mimicking scripted loan-amount maximization.

---

## 5. Fraud Rate & Adversarial Ring Topologies

- **Fraud Prevalence:** Default `--fraud-ratio 0.064` generates `320 / 5,000` ring members (`6.40%`), targeting the `6.0%–7.0%` benchmark band (strictly inside the `2%–10%` competition rule) across `48` rings of size `4–9` (`mean ~6.67` members/ring).
- **Structural Motifs (IBM AMLSim):** Ring topologies adapt graph laundering motifs from IBM AMLSim—fan-in mule aggregation, multi-hop layering chains, and synchronized velocity bursts—to digital-lending identity/device telemetry:
  - Reference: IBM Research — *AMLSim: Anti-Money Laundering Multi-Agent Simulator* (`https://github.com/IBM/AMLSim`).
  - `shared_payout_mule` (core, weight 1.0): Fan-in aggregation of distinct devices/SIMs/identities into 1–2 bridged `payout_account_hash` targets within hours.
  - `device_farm_fuzzy_id` (core, weight 1.0): 1–2 farm devices cycling fresh SIMs/accounts with Jaro-Winkler/phonetic name variations (initials, doubled letters, dropped vowels, transpositions, Indian transliteration swaps) and `±1–2` day DOB shifts.
  - `burner_sim_hopper` (core, weight 1.0): Pool of 2 SIMs rotated across separate devices and distant regional PIN codes within hours, connected via a fuzzy persona bridge.
  - `identifier_rotation_relay` (core, weight 1.0, size 5–9): Multi-hop layering chain cycling 1 shared attribute per hop (`device_id` → `sim_hash` → `payout_account_hash` → fuzzy `name+dob`), breaking exact-match union-find detectors.
  - `coordinated_branch_burst` (core, weight 1.0): Zero shared hardware/accounts; synchronized `01:00–04:00` burst on one `(pin_code, ifsc)` branch with uniform round amounts.
  - `bursting_mule_farm` (hybrid, weight 0.625, size 5–9): Combines late-night `01:00–04:00` branch synchronization, device farm fuzzy IDs, and 2 shared mule payout accounts.
  - `fuzzy_relay_chain` (hybrid, weight 0.625, size 5–9): Two hardware/account relay sub-chains joined solely across a middle zero-hardware fuzzy `name + ±1d dob` bridge.

---

## 6. Benign Hard Negatives (False-Positive Stress Tests)

Real lending pipelines suffer false positives when naive entity-resolution rules equate any shared identifier or name collision with fraud:
- **Repeat Borrowers (`~1.5%`, 75 rows):** Legitimate borrowers taking 2 (or occasionally 3) sequential short-term loans 30–75 days apart with identical `name`, `dob`, `pin_code`, `device_id`, `sim_hash`, `payout_account_hash`, `ifsc`, and `channel`.
- **Household / Twin Pairs (`~1.0%`, 50 rows):** Pairs sharing surname, `pin_code`, `ifsc`, and/or a family `device_id` (or identical `dob` for twins), with distinct `first_name`, `sim_hash`, and `payout_account_hash`, applying 5–45 days apart during daytime hours.
- **KYC Artifacts & Common Names:** ~3.6% of background borrowers carry `YYYY-01-01` default DOBs (common in older Indian KYC records lacking exact birth day/month) and ~1.4% carry high-frequency Indian names (`Rahul Kumar`, `Priya Sharma`, `Amit Singh`, etc.) across unrelated cities.

---

## 7. Leave-One-Attack-Family-Out (LOFO) Splits

Running `--exclude-family <family>` omits the specified family while holding total rows (`5,000`), fraud ratio (`0.064`), and seed (`2026`) constant across the remaining active families (`data/lofo/no_<family>/`), enabling controlled generalization testing without class-imbalance shift.

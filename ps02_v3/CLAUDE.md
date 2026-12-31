# PS-02 project rules
- Frozen: src/generator.py, src/resolver.py (ER V4), eval_er.py, seed-42 files in data/.
- Inputs: the 11 columns of applications.csv only (RBI Digital Lending Directions, 2025). No contacts, SMS, call logs or external PII.
- X1, Pass 1 and Pass 2 are causal: row i reads only earlier (ts, application_id) rows. `--causal-only` must stay prefix-invariant.
- Exception (V2): default batch diffusion reads later rows. It is not a pre-disbursal decision score.
- Graph edges: res_device_id, res_sim_id, res_account_id, res_person_id only. Never blank, PIN, IFSC or session.
- Model is binary fraud / not fraud. attack_family is for LOFO and diagnostics only.
- Never fit, tune or pick tau on seed 42. FPR must stay under 2% (tau targets 0.8% on OOF).
- Never weaken a failing test. gradio is imported only in app.py. CLI output is ASCII.

## V3
- Real lightgbm only; no stand-in or import fallback.
- Augmentation lives in src/augment.py (training and stress only); shipped scale is 0.5.
- Malformed input is repaired in run.py with a warning, never in resolver.py.

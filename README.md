# Can Your Typing Rhythm Be Your Password?
### Reproduction & Critical Evaluation of Keystroke-Dynamics Authentication

**Author:** Gal Bareket · Final project for **Data Science in Cybersecurity (203-3888)**.

## Project description
Keystroke-dynamics authentication claims that *how* you type a password — the hold time of each key and the
gaps between keys — identifies you even if an attacker knows the password. This project reproduces the canonical
benchmark of **Killourhy & Maxion (DSN 2009)** on the public **CMU keystroke dataset** (51 users typing
`.tie5Roanl` 400 times over 8 sessions) and then **critically evaluates** what the headline result really means.

We confirm the benchmark — a **scaled Manhattan** anomaly detector reaches **9.6% equal-error rate (EER)**
(our reproduction: **0.0955**) — but show the number is *directionally true yet optimistic*:

| Finding | Evidence |
|---|---|
| Mean hides per-user variance | 3/51 users > **25%** EER (worst **0.33**); 7/51 > 15% |
| Post-hoc per-user threshold flatters it | a single **global** threshold gives **11.4%** EER |
| Typing is **non-stationary** | session-1 model finds the same user **+52%** more anomalous by session 8 |
| "Impostors" never mimic | impostor attempts are other users typing *normally*, not attackers |
| Feature redundancy | **10 of 31** features are exact linear combinations (`DD = H + UD`) |

**Conclusion:** typing rhythm is a useful *second* factor, but the published EER overstates its strength as a
sole authentication gate.

## Source under study
- Killourhy, K. & Maxion, R. *Comparing Anomaly-Detection Algorithms for Keystroke Dynamics.* DSN 2009 —
  dataset & paper: https://www.cs.cmu.edu/~keystroke/
- Public reproduction (GitHub): https://github.com/rehassachdeva/Anomaly-Detection-for-Keystroke-Dynamics

## Dataset source
CMU Keystroke Dynamics Benchmark (`DSL-StrongPasswordData.csv`), Kevin Killourhy & Roy Maxion, Carnegie Mellon
University: https://www.cs.cmu.edu/~keystroke/ (51 subjects × 8 sessions × 50 reps; 31 timing features).

## Repository contents
- `Keystroke_Dynamics_Authentication.ipynb` — full, executed analysis notebook.
- `report.pdf` / `report.tex` — the written report (all 8 sections).
- `analysis.py` — standalone script producing every number/figure (`results.json`, `figs/`).
- `build_notebook.py` — assembles the notebook from source.
- `requirements.txt`, `fetch_data.sh` — environment and dataset download.

## How to run
```bash
bash fetch_data.sh                     # downloads the CMU dataset into data/
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
python analysis.py                     # writes results.json + figs/*.png
jupyter nbconvert --to notebook --execute --inplace Keystroke_Dynamics_Authentication.ipynb
```
Fixed seed (42). Uses only techniques taught in the course: EDA, distributions/outliers, Spearman correlation
and redundancy, robust scaling, **temporal analysis**, distance- and covariance-based **anomaly detection**, and
the EER / ROC-AUC / precision / recall / F$_\beta$ / MCC metric family.

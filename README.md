# Semantic sampling for cart–pole control

Can a controller use a task-relevant semantic feature to decide how often a sensor should report? This repository reproduces the final sampling experiment on a nonlinear inverted pendulum. The sensor measures cart position and pendulum angle. The Kalman estimator and LQR controller run every 10 ms. The adaptive policy changes the sensor's reporting rate among 15, 20, 25 and 50 Hz.

The experiment compares seven feature options under nominal noise, random force pulses and a recovery push. Each assessment uses the same 64 trial seeds per condition. Communication is the sum of measurement reports and rate-change instructions, with one count per transmission. The actuator receives commands on a fixed schedule.

## Install

Run the commands from the directory containing `run_experiment.py`. The reference environment used CPython **3.11.9**. Create a virtual environment and install the pinned dependencies.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_experiment.py smoke --workers 2
```

The first command uses the Windows Python launcher. If you invoke Python 3.11 through `python` or by its full executable path, use that interpreter with `-m venv .venv`.

**Linux or macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiment.py smoke --workers 2
```

The smoke test runs 13 full 20-second simulations, covers all seven feature options, and checks their control costs, disturbance sequences and message counts against saved trial records. A successful run prints `Passed 13 first-trial checks.`

## Reproduce the report

Run the full assessment with the frozen policies and fixed-rate references. On Windows, use the virtual environment's Python as shown above.

```bash
python run_experiment.py assess --workers 4
```

This is the long run. It generates the paired trials, both fixed-reference comparisons, the component and recovery tables, the three simulation figures and the serial timing benchmark. It checks the resulting estimates against the published analysis. Completed simulations are checkpointed. To resume, use the same command and output directory. Use `--output PATH` to choose a different directory.

Key outputs under `results/assessment/`:

| File | What to read |
| --- | --- |
| `traffic_matched_summary.csv` | Percentage change in control cost against a fixed rate chosen to match development communication. Negative values favour adaptive sampling. The assessment traffic mismatch is shown alongside. |
| `cost_matched_summary.csv` | Percentage of transmissions saved against a fixed rate chosen to match development control cost. Positive values mean fewer messages. Check the assessment cost mismatch alongside each saving. |
| `component_comparisons.csv`, `recovery_summary.csv` | The combined feature against its two individual components, and paired recovery times for the development-selected policies. |
| `runtime_summary.csv` | Median and 95th-percentile decision time, relative median and total processing time on the machine running the benchmark. |
| `assessment_trials.csv`, `cost_matched_trials.csv` | Trial-level costs, outcomes and communication counts for further analysis. |
| `figures/` | Disturbance profiles, the cost–communication comparison and the recovery response, in PNG and SVG. |

To inspect the original numerical comparisons immediately, open [reported_comparisons.csv](reference/reported_comparisons.csv). It contains one row per feature, development target and condition. The 350 and 500 targets are pooled development budgets. Actual communication can differ on assessment trials. The 42 reported primary cost comparisons retain the original Holm correction over 54 tests. The runner evaluates two additional policy families solely to reconstruct that correction.

## Optional runs

| Command | Purpose |
| --- | --- |
| `python run_experiment.py figures` | Generate the disturbance and recovery illustrations directly from the frozen policies and seeds. Also draw the cost–communication figure when an assessment summary exists. |
| `python run_experiment.py timing` | Measure the policies serially on the first pulse trial. Use a fresh output directory for a new timing measurement. |
| `python run_experiment.py verify` | Recheck both assessment summary tables against the archived numerical comparisons. |
| `python run_experiment.py develop --workers 4` | Repeat the pilot and policy searches on the original development seeds and check the selected scales, settings and traffic references. |
| `python run_experiment.py calibrate --workers 4` | Rebuild the cost-matched fixed references from development trials, including the fixed rates evaluated before the final refinement. |

Development and calibration write to their own directories under `results/`. All run commands use local inputs. No trial archive or thesis folder is needed.

## Repository layout

- `run_experiment.py` is the command-line entry point.
- `control_experiments/` contains the physical model, estimator, controller, sampling policies, simulation, development search and statistical analysis.
- `configs/` contains the experiment settings, original seeds, search candidates and frozen configurations. The assessment seeds are reconstructed deterministically and saved in the output provenance file.
- `figures/` contains the plotting code. `reference/` contains the compact numerical checks used by `smoke` and `verify`.

# QRAFT-Net

**Quality-Guided Reliability-Aware Fusion for Temporal Attention Assessment**

QRAFT-Net is a research prototype designed to support screening for attention-related difficulties in children. Clinical diagnosis is outside its scope.

`NeuroFocus` is the working name and GitHub repository name. The title shown here is provisional pending review with the project guide.

## Motivation

A missed cue could reflect a momentary distraction, confusion about the rules, or a late keypress. Game events record what happened, webcam features describe visible movement, and EEG measures brain activity during the task. The project explores whether combining these observations helps when any one signal gives an incomplete picture.

## Architecture

The diagram shows the planned full system. The game and webcam prototype and the initial EEG experiment run separately today.

```mermaid
flowchart TD
    EEG["EEG band-power features"] --> Fusion["Reliability-aware fusion"]
    Webcam["Webcam observations"] --> Fusion
    Game["Game response features"] --> Fusion
    Quality["EEG quality and webcam tracking quality"] --> Fusion
    Available["Available inputs, with EEG optional"] --> Fusion
    Fusion --> Temporal["Temporal model (planned GRU or LSTM)"]
    Temporal --> Report["Attention-risk estimate and explanation"]
```

- **EEG** extracts features such as band power from short sections of a recording.
- **Webcam** records face visibility, blinks, and head movement during gameplay.
- **Game behaviour** records reaction times, missed targets, and responses to cues that should be ignored.
- **Reliability-aware fusion** will use EEG signal quality and webcam tracking quality to adjust how much each input contributes. The planned EEG-optional mode will use the webcam and game inputs when EEG is unavailable.
- **Temporal model** will use a GRU or LSTM to learn how the combined features change across a session.
- **Risk output** is designed to show an attention-risk estimate, the observations behind it, and any quality issues that limit its interpretation.

## Datasets

- **EEG Data for ADHD / Control Children** contains 19-channel EEG recordings from 121 children aged 7–12 during a visual attention task. The recordings were collected at Roozbeh Hospital in Tehran, Iran, and released by Ali Motie Nasrabadi, Armin Allahverdy, Mehdi Samavati, and Mohammad Reza Mohammadi. IEEE DataPort lists the dataset under Creative Commons Attribution 4.0 (CC BY 4.0). Raw files are kept outside this repository. [IEEE DataPort dataset and licence](https://ieee-dataport.org/open-access/eeg-data-adhd-control-children) · [Collection details](https://pmc.ncbi.nlm.nih.gov/articles/PMC11297883/)
- **BALLADEER ADHD Dataset** was collected by the University of Alicante research team in Spain. It includes EEG and task performance data, with eye-tracking data for Attention Robots. The project plans to start with the Attention Robots recordings. The Figshare v2 release is licensed under CC BY 4.0. [Dataset citation and download](https://doi.org/10.6084/m9.figshare.28676042.v2) · [Licence record](https://observatorio-cientifico.ua.es/documentos/69c4170851799c7f541aa529)

**BALLADEER citation** — Trujillo, J., Ferrer-Cascales, R., Teruel, M. A., et al. (2026). *A Multimodal Dataset for Neurophysiological and AI Applications*. Scientific Data, 13, 436. [Paper](https://doi.org/10.1038/s41597-026-06758-7)

## Data notes and limitations

- In BALLADEER, `group` identifies how children were recruited. The comparison group includes children with `yes`, `no`, and `undetermined` values in the separate `diagnosed` field. A model trained on `group` measures how well it distinguishes the recruitment groups. [BALLADEER cohort and label details](https://arxiv.org/abs/2611.27970)
- BALLADEER participants were recruited in Spain. The initial EEG cohort was collected in Iran. Performance on children in India has yet to be evaluated.
- Neither dataset used in this project provides paired webcam video, EEG, and game responses for the same children. BALLADEER uses a dedicated eye tracker, which produces a different kind of input from the project's webcam. The webcam branch is currently a feasibility demo, and three-input fusion has yet to be evaluated.
- Attention Robots and Last Train Home are different tasks. Results from one game do not establish performance on the other.

## Project structure

```text
NeuroFocus/
├── eeg_dev/               # EEG preprocessing, feature extraction, and evaluation
├── modules/               # Webcam tracking experiments
├── last_train_logs/       # Local session logs and reports, created during use
├── last_train_home.py
├── session_summary.py
├── requirements.txt
└── README.md
```

## How to run

Use Python 3.12 and run the commands below from the NeuroFocus repository root in Windows PowerShell.

`requirements.txt` pins NumPy, OpenCV Contrib, and MediaPipe. Pygame, SciPy, and scikit-learn have no exact version pins.

### Last Train Home demo

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe last_train_home.py --webcam
```

Sit facing the webcam for calibration. Press **Space** when a star ticket appears and wait when a station pass appears. Finish a round to save the session. Then generate the HTML report for the latest webcam session.

```powershell
.\.venv\Scripts\python.exe session_summary.py
```

The report is saved as `session_summary.html` in that session's folder under `last_train_logs/`. Omit `--webcam` to play the game by itself. The report script expects a session with both game and webcam CSV files.

### Initial EEG experiment (local workflow)

At the last repository check, `eeg_dev/prepare_windows.py` and `eeg_dev/cv_windows.py` were untracked. A fresh clone alone cannot reproduce the result. The commands below record the team's local workflow.

Download the 121-child dataset from its source. Place the four extracted folders directly under `eeg_dev/` as `ADHD_part1/`, `ADHD_part2/`, `Control_part1/`, and `Control_part2/`.

```powershell
Push-Location .\eeg_dev
..\.venv\Scripts\python.exe prepare_windows.py
..\.venv\Scripts\python.exe cv_windows.py
Pop-Location
```

The preprocessing command creates the window features, labels, and child IDs required by the evaluation command.

## Results

| Experiment | Children evaluated | Split method | Child-level accuracy, mean ± fold SD | Child-level AUROC |
| --- | ---: | --- | ---: | ---: |
| Initial EEG-only random forest | 121 | Repeated stratified 5-fold cross-validation grouped by child | 62.77% ± 7.53 percentage points | |
| BALLADEER Attention Robots prevalence baseline | | Planned child-wise cross-validation | | |
| BALLADEER Attention Robots behaviour-only model | | Planned child-wise cross-validation | | |
| BALLADEER Attention Robots EEG-only model | | Planned child-wise cross-validation | | |

On the 121-child dataset, a fair coin guess averages 50% accuracy. Predicting the larger group for every child would score 50.4% across the full cohort (61 out of 121). A chance-level AUROC is 0.50. The reported 7.53 percentage points describe how much accuracy varied across folds.

The EEG model averages held-out window probabilities to produce one score per child. All windows from the same child stay together during splitting, so test children are unseen during training. Blank cells indicate results or cohort counts that have yet to be measured.

## Ethics and use

Research and demonstration only. The prototype is not for clinical use or diagnosis.

**Webcam privacy** — The game processes frames locally as it runs and saves extracted features such as face visibility, blink counts, and head angles as CSV data. Raw frames and video are discarded. Session logs and reports stay local.

**Testing and consent** — A project team member has tested the prototype during development. Formal participant testing and consent collection have yet to be documented.

## Status and roadmap

- **Done** — Last Train Home game, webcam feature logging, local session report, and the first child-wise EEG evaluation.
- **In progress** — BALLADEER Attention Robots data inventory and preparation for the behaviour-only baseline.
- **Planned** — BALLADEER EEG model, quality-based weighting, EEG-optional fusion, the temporal model, and risk-output evaluation.

## Code licence

MIT is proposed for the project code pending the team's confirmation. The datasets have their own licences listed above. [MIT licence text](https://opensource.org/license/mit)

## Team and acknowledgements

**Vamshika C** and **Suha Afreen**  
Department of Computer Science and Engineering, Global Academy of Technology

We thank our project guide for feedback and acknowledge the researchers who collected and shared the EEG Data for ADHD / Control Children and BALLADEER datasets.

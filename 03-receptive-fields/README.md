# Receptive fields — computational demonstrations

**Introduction to Neuroscience · Computational Cognition Lab · 2026**

Original, self-contained teaching code accompanying the receptive-fields lecture. Every demonstration has **one MATLAB and one Python implementation**. All responses are simulated; no biological recordings or third-party datasets are included.

## Quick start

**MATLAB (R2020a or newer, base MATLAB only)**: In MATLAB, change the current folder to `matlab/` and run:

```matlab
RF_Demo1_CenterSurround
RF_Demo2_OrientationTuning
RF_Demo3_SimpleComplex
RF_Demo4_MotionTuning
RF_Demo5_AuditorySTRF      % optional
```

**Python (Python 3.9+, NumPy and Matplotlib only)**: from the `03-receptive-fields` folder:

```bash
python -m pip install -r python/requirements.txt
python python/RF_Demo1_CenterSurround.py
python python/RF_Demo2_OrientationTuning.py
python python/RF_Demo3_SimpleComplex.py
python python/RF_Demo4_MotionTuning.py
python python/RF_Demo5_AuditorySTRF.py     # optional
```

Scripts open a figure and print a short diagnostic in the console. Change the variables near the top of each script and run again. Each script runs independently; data are generated locally using fixed random seeds where appropriate. Sample plots are in `examples/`.

## What each demonstration teaches

| File prefix | Computational model | Student observation | Suggested live time |
|---|---|---|---|
| `RF_Demo1_CenterSurround` | Difference-of-Gaussians ON-centre/OFF-surround kernel, flashed spot, noisy spike counts | Excitation in the centre; suppression in the surround; estimating the RF from responses | 5 min |
| `RF_Demo2_OrientationTuning` | Linear Gabor-like filter and rectified response | Orientation tuning, ON/OFF subregions, sensitivity to position | 5 min |
| `RF_Demo3_SimpleComplex` | Quadrature Gabor energy model | Phase-sensitive simple-filter output versus locally phase-tolerant complex output | 5 min |
| `RF_Demo4_MotionTuning` | Moving-dot display plus **phenomenological** direction/speed tuning function | MT-like tuning and how stimulus coherence changes response amplitude | optional 4 min |
| `RF_Demo5_AuditorySTRF` | Signed time-frequency spectrotemporal filter | Auditory selectivity for frequency trajectories (up/down sweeps) | optional 4 min |

The core demonstrations (1–3) can run in about 15 minutes of a 90-minute lecture. See `LESSON_PLAN.md` and `STUDENT_EXERCISES.md`.

## What the simulations are — and are not

- **Demo 1** creates a known RF and maps it through brief flashed spots. The noisy measurement uses independent Poisson spike counts; the RF is synthetic.
- **Demo 2** uses a Gabor-like spatial filter as an illustrative simple-cell model, not a fitted empirical V1 cell. Its signed linear response is not itself a firing rate.
- **Demo 3** uses a pair of filters 90° apart in spatial phase, combining them with a square-root sum of squares. This gives phase tolerance *within a localized region*, not complete position/scale invariance. It is an energy-model example; it does not assert this is the unique biological mechanism.
- **Demo 4** visualizes moving dots, but its neural rate function takes the motion direction, speed, and coherence as **parameters**. It does **not** extract direction from the dot frames. This is descriptive tuning, not a mechanism of motion detection.
- **Demo 5** uses an illustrative spectrotemporal kernel and abstract time-frequency images. It does not synthesize real sounds or estimate an STRF from recordings.
- Simulation parameter values were chosen for pedagogical clarity. No specific dataset or measured neuron is reproduced.

## Folder structure

```text
03-receptive-fields/
├── README.md
├── LESSON_PLAN.md
├── STUDENT_EXERCISES.md
├── matlab/
│   ├── RF_Demo1_CenterSurround.m
│   ├── RF_Demo2_OrientationTuning.m
│   ├── RF_Demo3_SimpleComplex.m
│   ├── RF_Demo4_MotionTuning.m
│   └── RF_Demo5_AuditorySTRF.m
├── python/
│   ├── requirements.txt
│   ├── RF_Demo1_CenterSurround.py
│   ├── RF_Demo2_OrientationTuning.py
│   ├── RF_Demo3_SimpleComplex.py
│   ├── RF_Demo4_MotionTuning.py
│   └── RF_Demo5_AuditorySTRF.py
└── examples/
    └── Sample output PNGs
```

## To add to the existing teaching repository

Copy the **entire `03-receptive-fields` folder** into the root of:

<https://github.com/ChristophDahl/Introduction-to-Neuroscience>

Keep the existing `01-neural-plasticity` and `02-Artificial-Neural-Networks` directories untouched. Then commit/push the new directory. Do not place this directory inside `02-Artificial-Neural-Networks`.

If the repository is public, students can download the ZIP from GitHub (Code > Download ZIP) or clone it. If private, grant students access first.

## Scientific origins of the ideas

The models use standard, simplified computational motifs associated with receptive-field research: centre–surround organization in the retina, orientation-selective filters in V1, quadrature energy models of complex-cell responses, direction/speed tuning in MT, and auditory spectrotemporal selectivity. They are **new teaching implementations**, not reproductions of individual experimental figures or quantitative fits to published data.

References for lecture context: Hubel & Wiesel (1962); Maunsell & Van Essen (1983); Adelson & Bergen (1985, motion energy); Carandini et al. (2005, modeling responses of visual neurons). These references motivate the topics, not the exact model settings.

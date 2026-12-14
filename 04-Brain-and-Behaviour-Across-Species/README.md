# Brain and Behaviour in Different Species

**Introduction to Neuroscience — two 50-minute sessions**  
Teaching resources: a 25-slide PowerPoint, MATLAB and Python demonstrations, and classroom exercises.

## Start here

1. Open `lecture/Brain_and_Behaviour_Across_Species_25_slides.pptx` (contains speaker notes).
2. **Live demo (slide 5):** run `matlab/adaptation_demo.m` or `python/adaptation_demo.py`.
3. **Allometry (slide 7):** use `matlab/allometry_demo.m` or `python/allometry_demo.py` (optional live demo).
4. **Extra exercise:** `matlab/specialisation_demo.m` or `python/specialisation_demo.py` (not required in class).

### Python

Requires Python 3.9+ (tested with the installed Python environment). From the repository root:

```bash
python -m pip install -r requirements.txt
python python/adaptation_demo.py
python python/allometry_demo.py
python python/specialisation_demo.py
```

Plots will be saved in `figures/`. If running on a server without a display, set `MPLBACKEND=Agg`.

### MATLAB

MATLAB R2020a compatible scripts, using basic MATLAB functions with no special toolboxes. In MATLAB, change to the repository folder and run:

```matlab
run(fullfile('matlab','adaptation_demo.m'))
run(fullfile('matlab','allometry_demo.m'))
run(fullfile('matlab','specialisation_demo.m'))
```

The MATLAB scripts have been reviewed but **not run in MATLAB** in this environment. If you run them from outside the repo, their outputs still use paths relative to the script. 

## Lecture map

| Slides | Section | Demonstration / evidence |
|---|---|---|
| 1–5 | Evolution, convergence and natural selection | **Adaptation demo (slide 5)** |
| 6–8 | Brain–body allometry and EQ | Optional allometry demo (slide 7) |
| 9–14 | Cetacean evolution and echolocation | Berger (2025); McCurry (2021); Vance (2021) |
| 15–18 | Mantis shrimp colour vision | Thoen et al. (2014) |
| 19–22 | Jumping-spider visual neural processing | Menda et al. (2014) |
| 23–25 | Synthesis and discussion | Three review questions |

## The three demonstrations

**A. Adaptation to environmental change** (`adaptation_demo`): An individual-based model of 600 organisms with a heritable continuous trait. The environmental optimum changes at generation 40. Fitness-weighted parental sampling and small inherited variation shift population distributions across generations. The model is a didactic abstraction—not a genetic or neuronal mechanism model. Key parameters at top of both scripts: `SELECTION_WIDTH`, `HERITABILITY_NOISE`, `CHANGE_AT`.

**B. Allometry** (`allometry_demo`): Two synthetic power-law curves show `brain_mass = a * body_mass**b`. A tenfold body-mass multiplier gives a `10**b` brain-mass multiplier. This is a general mathematical example, **not** a fit to a particular species group.

**C. Ecological specialisation** (`specialisation_demo`): A synthetic phenotype-frequency distribution under two habitat-specific fitness curves. Habitat frequencies affect which trait values are selected. Neighbouring-bin mixing is a phenomenological variation mechanism, **not an explicit model of genetic mutation**. Mean phenotype can conceal population polymorphism.

## Files

- `lecture/`: final PowerPoint with presenter notes and research figures.
- `matlab/` and `python/`: aligned demonstrations.
- `figures/`: sample Python outputs.
- `exercises/`: student activities.
- `instructor/`: answer key (remove this folder before publishing a student-facing repository).
- `references/`: source citations and figure-use notes.

## Scientific limits

A population adapting under selection is distinct from individual neural plasticity. A high EQ does not establish intelligence. CT endocasts approximate endocranial anatomy but are not preserved neural tissue. Sensory receptor diversity does not directly predict discrimination thresholds. A selective extracellular unit does not establish an abstract object category.

## Redistribution and permissions

The **original demo code and repository documentation** are licensed under MIT (see `LICENSE-CODE`). The lecture contains third-party published figures and photographs; the code licence **does not apply to those materials**. See `references/FIGURE_CREDITS.md` for sources. Verify figure/photo redistribution rights and obtain permissions where needed **before publishing the PowerPoint in a public GitHub repository**. The PDFs of research articles are intentionally not redistributed here. A private course repository is the safer starting point.

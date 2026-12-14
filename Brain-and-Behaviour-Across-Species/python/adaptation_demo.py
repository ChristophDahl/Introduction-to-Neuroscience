"""Evolutionary adaptation: a minimal individual-based model.
Run: python adaptation_demo.py   (requires numpy and matplotlib)
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

N = 600
GENERATIONS = 90
CHANGE_AT = 40
OPTIMUM_1, OPTIMUM_2 = 0.30, 0.75
SELECTION_WIDTH = 0.16  # smaller = stronger selection
HERITABILITY_NOISE = 0.035  # offspring deviations from parent

rng = np.random.default_rng(19)
traits = np.clip(rng.normal(OPTIMUM_1, 0.11, N), 0, 1)
means = np.zeros(GENERATIONS)
snapshots = {}

for g in range(GENERATIONS):
    if g in (0, CHANGE_AT - 1, GENERATIONS - 1):
        snapshots[g] = traits.copy()
    means[g] = traits.mean()
    optimum = OPTIMUM_1 if g < CHANGE_AT else OPTIMUM_2
    fitness = np.exp(-0.5 * ((traits - optimum) / SELECTION_WIDTH)**2)
    parents = rng.choice(N, size=N, replace=True, p=fitness / fitness.sum())
    traits = np.clip(traits[parents] + rng.normal(0, HERITABILITY_NOISE, N), 0, 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
bins = np.linspace(0, 1, 31)
for g, style in zip((0, CHANGE_AT-1, GENERATIONS-1), ('-', '--', '-')):
    h, edges = np.histogram(snapshots[g], bins=bins, density=True)
    x = (edges[:-1] + edges[1:]) / 2
    ax1.plot(x, h, linestyle=style, lw=2, label=f'Generation {g}')
ax1.set(xlabel='Inherited trait value', ylabel='Probability density',
        title='Population trait distributions', xlim=(0, 1))
ax1.legend(frameon=False)

gens = np.arange(GENERATIONS)
ax2.plot(gens, means, color='black', lw=2, label='Population mean')
ax2.plot([0, CHANGE_AT-1], [OPTIMUM_1]*2, '--', color='0.4', label='Ecological optimum')
ax2.plot([CHANGE_AT, GENERATIONS-1], [OPTIMUM_2]*2, '--', color='0.4')
ax2.axvline(CHANGE_AT, color='0.65', ls=':', lw=1.5)
ax2.set(xlabel='Generation', ylabel='Mean inherited trait',
        title='Adaptation after environmental change', xlim=(0, GENERATIONS-1), ylim=(0, 1))
ax2.legend(frameon=False)
for ax in (ax1, ax2):
    ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / 'figures' / 'adaptation_demo_python.png'
fig.savefig(out, dpi=180)
print(f'Initial mean: {means[0]:.3f}; mean at change: {means[CHANGE_AT]:.3f}; final mean: {means[-1]:.3f}')
print(f'Figure saved: {out}')
plt.show()

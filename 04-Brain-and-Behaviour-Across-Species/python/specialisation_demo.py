"""DEMO 2 | Adaptation and ecological tradeoffs.
Run: python demo2_specialisation_tradeoff.py
A synthetic, deterministic phenotype-frequency model. Not species data.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

TRAITS = np.linspace(0, 1, 201)
GENERATIONS = 200
MUTATION = 0.012       # phenomenological neighbour-bin mixing (not genetic mutation)
WIDTH = 0.21
OPT_A, OPT_B = .20, .80

# Two ecological niches favour different sensory phenotypes.
fit_a = np.exp(-0.5 * ((TRAITS - OPT_A) / WIDTH)**2)
fit_b = np.exp(-0.5 * ((TRAITS - OPT_B) / WIDTH)**2)

def evolve(prob_a):
    # The proportion of reproductive opportunities in habitat A is prob_a.
    fitness = prob_a * fit_a + (1-prob_a) * fit_b
    density = np.exp(-.5*((TRAITS - .5)/.13)**2)
    density /= density.sum()
    history = []
    for _ in range(GENERATIONS):
        history.append(float(density @ TRAITS))
        selected = density * fitness
        selected /= selected.sum()
        moved = selected.copy()
        moved[1:-1] = (1-MUTATION)*selected[1:-1] + MUTATION/2 * (selected[:-2]+selected[2:])
        moved[0] = (1-MUTATION/2)*selected[0] + MUTATION/2*selected[1]
        moved[-1] = (1-MUTATION/2)*selected[-1] + MUTATION/2*selected[-2]
        density = moved / moved.sum()
    return np.array(history), density, fitness

h_a, pop_a, w_a = evolve(.90)
h_balanced, pop_balanced, w_balanced = evolve(.50)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axes[0]
ax.plot(TRAITS, fit_a, lw=2, label='Fitness in habitat A')
ax.plot(TRAITS, fit_b, lw=2, label='Fitness in habitat B')
ax.set(xlabel='Sensory phenotype', ylabel='Relative fitness',
       title='Ecological tradeoff')
ax.legend()
ax.grid(alpha=.15)
ax = axes[1]
ax.plot(np.arange(GENERATIONS), h_a, lw=2, label='90% habitat A')
ax.plot(np.arange(GENERATIONS), h_balanced, lw=2, label='50% A / 50% B')
ax.axhline(OPT_A, linestyle=':', color='0.5', lw=1)
ax.axhline(OPT_B, linestyle=':', color='0.5', lw=1)
ax.set(xlabel='Generation', ylabel='Mean sensory phenotype',
       title='Selection depends on habitat frequencies', ylim=(0,1))
ax.legend()
ax.grid(alpha=.15)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / 'figures' / 'specialisation_demo_python.png'
fig.savefig(out, dpi=180)
print(f'Saved {out}; final mean 90% A={h_a[-1]:.3f}; balanced={h_balanced[-1]:.3f}')
plt.show()

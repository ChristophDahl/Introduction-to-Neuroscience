"""Illustrative brain-body allometry: synthetic curves, not measurements."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

EXPONENTS = (1.0, 0.75)
BODY_MULTIPLIER = 10
body = np.logspace(0, 2, 150)  # relative body mass
fig, ax = plt.subplots(figsize=(7.2, 4.5))
for b, style in zip(EXPONENTS, ('--', '-')):
    brain = body ** b
    ax.loglog(body, brain, style, lw=2, label=f'b = {b:g}')
ax.set(xlabel='Body mass (relative units)', ylabel='Brain mass (relative units)',
       title='Illustrative allometric scaling')
ax.legend(frameon=False)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / 'figures' / 'allometry_demo_python.png'
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=180)
print('Brain mass multiplier for 10x body mass:')
for b in EXPONENTS:
    print(f'  b={b:g}: 10^{b:g} = {BODY_MULTIPLIER**b:.3f}x')
print('Saved:', out)
plt.show()

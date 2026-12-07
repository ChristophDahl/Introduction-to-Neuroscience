"""Demo 1: map a simulated ON-centre/OFF-surround receptive field.

Requires NumPy and Matplotlib. Synthetic, not recorded neural data.
Alter SPOT_RADIUS, SURROUND_STRENGTH, or N_REPEATS, then rerun.
"""
import numpy as np
import matplotlib.pyplot as plt

# Classroom parameters
GRID_N = 65
SPOT_RADIUS = 0.75
SURROUND_STRENGTH = 1.0
BASELINE_HZ = 12.0
GAIN_HZ = 65.0
N_REPEATS = 30
TRIAL_DURATION_S = 0.25

rng = np.random.default_rng(2026)
axis = np.linspace(-7, 7, GRID_N)
X, Y = np.meshgrid(axis, axis)

def gaussian(sd):
    g = np.exp(-(X**2 + Y**2) / (2 * sd**2))
    return g / g.sum()

K = gaussian(1.0) - SURROUND_STRENGTH * gaussian(2.8)

def spot(cx, cy, radius=SPOT_RADIUS):
    return ((X - cx)**2 + (Y - cy)**2 <= radius**2).astype(float)

def rate(stimulus):
    # Rectified firing rate; negative linear input suppresses baseline activity.
    return max(0.0, BASELINE_HZ + GAIN_HZ * np.sum(K * stimulus))

positions = np.linspace(-5, 5, 21)
true_map = np.array([[rate(spot(cx, cy)) for cx in positions] for cy in positions])
# Repeated spike counts add realistic measurement variability without affecting the model RF.
counts = rng.poisson(true_map[:, :, None] * TRIAL_DURATION_S,
                     size=true_map.shape + (N_REPEATS,))
measured_map = counts.mean(axis=2) / TRIAL_DURATION_S

centre_response = rate(spot(0, 0))
surround_response = rate(spot(3, 0))
diffuse_response = rate(np.ones_like(X))
print('Demo 1 (synthetic ON-centre cell)')
print(f'Baseline: {BASELINE_HZ:.1f} Hz; centre spot: {centre_response:.1f} Hz; '
      f'surround spot: {surround_response:.1f} Hz; full-field light: {diffuse_response:.1f} Hz')

fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
im0 = axs[0, 0].imshow(K, extent=[-7,7,-7,7], origin='lower', cmap='RdBu_r',
                        vmin=-np.max(abs(K)), vmax=np.max(abs(K)))
axs[0, 0].set(title='Model receptive field (hidden from student initially)', xlabel='Visual position', ylabel='Visual position')
fig.colorbar(im0, ax=axs[0,0], label='Filter weight')
im1 = axs[0, 1].imshow(measured_map - BASELINE_HZ, extent=[-5,5,-5,5], origin='lower',
                        cmap='RdBu_r', vmin=-22, vmax=22)
axs[0, 1].set(title='Mapped response from repeated light flashes', xlabel='Flash position', ylabel='Flash position')
fig.colorbar(im1, ax=axs[0,1], label='Change in firing rate (Hz)')
centre_row = len(positions)//2
axs[1, 0].plot(positions, true_map[centre_row], lw=2, label='Expected firing rate')
axs[1, 0].plot(positions, measured_map[centre_row], 'o', ms=4, label='Measured rate')
axs[1, 0].axhline(BASELINE_HZ, linestyle='--', color='gray', label='Baseline')
axs[1, 0].set(xlabel='Flash x-position (y = 0)', ylabel='Firing rate (Hz)', title='Scan across the receptive field')
axs[1, 0].legend(fontsize=8)
labels = ['Centre spot','Surround spot','Full-field light']
values = [centre_response, surround_response, diffuse_response]
axs[1, 1].bar(labels, values, color=['#287a7b','#b36e49','#848fa0'])
axs[1, 1].axhline(BASELINE_HZ, ls='--', color='gray', label='Baseline')
axs[1, 1].set(title='Why more light need not mean more spikes', ylabel='Firing rate (Hz)')
axs[1, 1].tick_params(axis='x', labelrotation=13)
fig.suptitle('Demo 1 — Centre–surround receptive-field mapping (synthetic data)', fontsize=13)
plt.show()

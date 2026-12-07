"""Demo 4: moving-dot stimulus plus illustrative MT-like tuning curves.

The direction/speed response model is phenomenological: it DOES NOT compute
motion from the dot frames. Students should distinguish stimuli from RF models.
"""
import numpy as np
import matplotlib.pyplot as plt

PREFERRED_DIRECTION_DEG = 90
PREFERRED_SPEED = 8.0  # degrees/s
COHERENCE = 0.70
TEST_DIRECTION_DEG = 90
TEST_SPEED = 8.0
DT = 0.12
N_DOTS = 110
rng=np.random.default_rng(2026)
pos=rng.uniform(-5,5,size=(N_DOTS,2))
move_dirs=rng.uniform(0,360,size=N_DOTS)
coherent=rng.random(N_DOTS)<COHERENCE
move_dirs[coherent]=TEST_DIRECTION_DEG
vector=np.column_stack((np.cos(np.deg2rad(move_dirs)),np.sin(np.deg2rad(move_dirs))))
pos2=((pos+TEST_SPEED*DT*vector+5)%10)-5

def predicted_rate(direction,speed,coherence):
    # Wrapped circular-tuning profile with baseline and log-speed selectivity.
    angle=np.deg2rad(np.asarray(direction)-PREFERRED_DIRECTION_DEG)
    dir_gain=np.exp(2.8*(np.cos(angle)-1))
    speed_gain=np.exp(-0.5*(np.log(np.asarray(speed)/PREFERRED_SPEED)/0.65)**2)
    return 5+50*coherence*dir_gain*speed_gain

angles=np.arange(0,361,5)
speeds=np.linspace(1,25,100)
fig,ax=plt.subplots(2,2,figsize=(11.5,8),constrained_layout=True)
for a,p,label in ((ax[0,0],pos,'Frame 1'),(ax[0,1],pos2,'Frame 2 (after 120 ms)')):
    a.scatter(p[~coherent,0],p[~coherent,1],s=12,color='#aaaaaa',label='Random-motion dots')
    a.scatter(p[coherent,0],p[coherent,1],s=12,color='#13778c',label='Coherent dots')
    a.set(xlim=(-5,5),ylim=(-5,5),xlabel='Visual x (deg)',ylabel='Visual y (deg)',title=label)
    a.set_aspect('equal')
ax[0,0].legend(fontsize=8,loc='upper right')
for coherence,label in ((0.2,'20% coherence'),(0.7,'70% coherence'),(1.0,'100% coherence')):
    ax[1,0].plot(angles,predicted_rate(angles,PREFERRED_SPEED,coherence),lw=2,label=label)
ax[1,0].set(xlabel='Motion direction (deg)',ylabel='Predicted rate (Hz)',title='Illustrative direction tuning')
ax[1,0].legend(fontsize=8)
ax[1,1].plot(speeds,predicted_rate(PREFERRED_DIRECTION_DEG,speeds,0.7),lw=2)
ax[1,1].axvline(PREFERRED_SPEED,ls='--',color='gray')
ax[1,1].set(xlabel='Motion speed (deg/s)',ylabel='Predicted rate (Hz)',title='Illustrative speed tuning')
fig.suptitle('Demo 4 — Random-dot motion and a phenomenological MT-like neuron',fontsize=13)
print('Demo 4: frame dots are illustrative; rate model receives direction, speed, coherence parameters.')
plt.show()

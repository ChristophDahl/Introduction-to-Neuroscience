# Student exercises (MATLAB or Python)

Run the demonstrations in either language and modify the parameters named below. Submit one short figure and 2–4 sentences of interpretation for each exercise, if requested by your instructor.

## 1. Receptive-field mapping

In `RF_Demo1_CenterSurround`, change `SPOT_RADIUS` / `spotRadius` from `0.75` to `1.5`. How do the measured centre and surround responses change? Next, double `N_REPEATS` / `nRepeats`. What changes in the *noise* of the reconstructed map, and what stays the same?

## 2. Orientation tuning

In `RF_Demo2_OrientationTuning`, change `PREFERRED_DEG` / `preferredDeg` from `35` to `75`. Does the orientation-tuning peak move? Then widen `BAR_WIDTH` / `barWidth`. Explain why the result may change even though the RF itself has not changed.

## 3. Why a complex-cell energy model is different

In `RF_Demo3_SimpleComplex`, inspect the response as grating phase changes. Why does the signed simple-filter response oscillate while the energy-model response stays relatively stable? Explain why the final position-displacement panel does **not** demonstrate complete position invariance.

## 4. Motion selectivity (optional)

In `RF_Demo4_MotionTuning`, vary `COHERENCE` / `coherence` between `0.2`, `0.7`, and `1.0`. What changes in the dot display? Compare it with the direction-tuning curves. Does the rate model calculate motion directly from the displayed dots, or is it supplied with motion parameters?

## 5. Auditory receptive fields (optional)

In `RF_Demo5_AuditorySTRF`, change `SWEEP_SLOPE_OCT_PER_S` / `sweepSlope` from positive to negative, leaving the direction labels in mind. Predict which abstract spectrogram will match the RF better, then test it. How does this example differ from a spatial receptive field?

## Reflection

Distinguish the following in one sentence each: (a) receptive-field extent, (b) tuning or selectivity, and (c) tolerance or invariance. Give one example of each from the demonstrations.

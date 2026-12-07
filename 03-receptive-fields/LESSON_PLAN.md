# Instructor plan: 90-minute receptive-fields lecture

The demonstrations are designed to complement, not replace, the historical experiments in the 2025 slide deck. Do not run all five at full length if discussion time is limited.

| Time | Lecture topic | Code | Teaching question |
|---|---|---|---|
| 0–13 min | What is a receptive field? How is it inferred? | Demo 1 | How can we discover a neuron's RF without seeing its internal weights? |
| 13–30 min | Retina and LGN: centre versus surround | Demo 1 | Why is a small central spot more effective than diffuse illumination? |
| 30–45 min | V1 simple cells, orientation and position | Demo 2 | Why does changing orientation change the response? |
| 45–58 min | Simple vs complex cells | Demo 3 | How can pooling reduce exact-phase dependence? |
| 58–68 min | V4 / MT: different feature spaces | Demo 4 optional | Can a neuron be tuned to speed as well as direction? |
| 68–79 min | IT and object selectivity / invariance | No code needed | Is feature selectivity the same as viewpoint invariance? |
| 79–86 min | Auditory receptive fields | Demo 5 optional | What constitutes the sensory coordinates for hearing? |
| 86–90 min | Synthesis | All | Compare spatial RF, feature tuning and tolerance. |

**Suggested classroom sequence**: Reveal plots in the order the instructor chooses; for Demo 1 show the reconstructed response map before the underlying known kernel if possible. Have students predict a parameter change before rerunning the code.

**Scientific cautions**: Do not treat quadrature energy as full invariance; do not treat illustrative MT tuning as a detector derived from dot motion; do not describe model filter weights as a recording of actual biological synapses.

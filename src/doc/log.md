# 0.0.55a->0.0.163a - 2024-11-09:
- possibly had an incorrect dimension that slipped notice; so all results are invalid
- in actuality, likely correct, I just deleted it too quickly
- also did not have normalization.
# 0.0.167a - 2024-11-09:
- simple CNN and Sum models with ReLU activation; Sum converges somewhat, CNN is stagnant (not sure why, as it is a larger model including Sum).
# 0.0.170a - 2024-11-09:
- concatenation of CNN as opposed to through CNN allows convergence, but doesn't seem to improve performance.
- by past (~0.0.55) data, Sum (with ReLU or Sine) has similar performance so activation might not be the issue.
# 0.0.173a - 2024-11-09:
- switching tacks: Since Sum w Sine was best (and that is a SIREN architecture), let's try a much deeper version and train longer.
- [0.0.173a-2] Not exactly good; deep SIREN has issues with convergence due to initalization; the sine wavelength has to be chosen carefully.
- For now let's just do ReLU then [0.0.173a-3] --- not bad, shows grokking though.
- Let's try the Sine version again [0.0.173a-4] --- exploded partway, but did reach similar accuracy first. 
Wavelength adaptation will help, but that is not trivial to solve.
[0.0.174a-1] --- 3-layer ReLU Sum, with now 16-worker dataloader (so faster to train). Also exploded, pretty close to the sine location...will try lower learning rate and longer for both.
[0.0.174a-2] --- sine is just not performing as well, and we can still train longer. Will add a longer run for the ReLU with a slightly higher lr.
[0.0.174a-3] --- ReLU has best accuracy; let's try another layer (4 hidden layers or 6 matmuls: almost too deep now)...and will run this on 2-GPUs
# 0.0.174-> - 2024-11-10:
Fixing WandB parameter logging (and GPU logging) for multi-GPU training, so we can see the parameters and GPU utilization.
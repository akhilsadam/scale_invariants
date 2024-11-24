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
- `[0.0.173a-2]` Not exactly good; deep SIREN has issues with convergence due to initalization; the sine wavelength has to be chosen carefully.
- For now let's just do ReLU then `[0.0.173a-3]` --- not bad, shows grokking though.
- Let's try the Sine version again `[0.0.173a-4]` --- exploded partway, but did reach similar accuracy first. 

Wavelength adaptation will help, but that is not trivial to solve.
`[0.0.174a-1]` --- 3-layer ReLU Sum, with now 16-worker dataloader (so faster to train). Also exploded, pretty close to the sine location...will try lower learning rate and longer for both.
`[0.0.174a-2]` --- sine is just not performing as well, and we can still train longer. Will add a longer run for the ReLU with a slightly higher lr.
`[0.0.174a-3]` --- ReLU has best accuracy; let's try another layer (4 hidden layers or 6 matmuls: almost too deep now)...and will run this on 2-GPUs
# 0.0.174-> - 2024-11-10:
Fixing WandB parameter logging (and GPU logging) for multi-GPU training, so we can see the parameters and GPU utilization.
# 0.0.194a-0.1.5a - 2024-11-23:
Debugged an interesting error; turns out `holoviews` has a package called `param` which conflicts with the `param` folder.

Tested and plotted results; turns out the model cannot capture fine scale at all...(even after 36k iterations).
### 0.1.3a (ReLU)
<video controls src="https://mseas.mit.edu/group/a1744874/ml_scope/scale_invariants/run/v-0.1.3a-0-AE-dev/0-SumAE-dev-relu-test/0/valid.mp4" title="Validation_Sum_AE-0.1.3"></video>
<video controls src="https://mseas.mit.edu/group/a1744874/ml_scope/scale_invariants/run/v-0.1.3a-0-AE-dev/0-SumAE-dev-relu-test/0/infer.mp4" title="Inference_Sum_AE-0.1.3"></video>

### 0.1.4a-1 (Sine)
<video controls src="https://mseas.mit.edu/group/a1744874/ml_scope/scale_invariants/run/v-0.1.4a-1-AE-dev/1-SumAE-dev-sine/0/valid.mp4" title="Validation_Sum_AE-0.1.4"></video>
<video controls src="https://mseas.mit.edu/group/a1744874/ml_scope/scale_invariants/run/v-0.1.4a-1-AE-dev/1-SumAE-dev-sine/0/infer.mp4" title="Inference_Sum_AE-0.1.4"></video>

### 0.1.5a-1 (x + a*Sin(bx))

Likely needs more testing with a higher initialization for b (starting at a=0, b=1 clearly doesn't work; wil try again later).

<details>

<video controls src="https://mseas.mit.edu/group/a1744874/ml_scope/scale_invariants/run/v-0.1.5a-1-AE-dev/0-SumAE-dev-add_sine/0/valid.mp4" title="Validation_Sum_AE-0.1.5"></video>
<video controls src="https://mseas.mit.edu/group/a1744874/ml_scope/scale_invariants/run/v-0.1.5a-1-AE-dev/0-SumAE-dev-add_sine/0/infer.mp4" title="Inference_Sum_AE-0.1.5"></video>

</details>

# 0.1.16a - 2024-11-24:
- Possibly the CNNs earlier failed since we are not in a translationally invariant space; let's try CNNs in between the linear layers instead.

<details>
only 4k iterations to test:

<video controls src="https://mseas.mit.edu/group/a1744874/ml_scope/scale_invariants/run/v-0.1.16a-1-AE-dev/0-CNNAE-dev-relu/0/valid.mp4" title="Validation_CNN_AE-0.1.16"></video>
<video controls src="https://mseas.mit.edu/group/a1744874/ml_scope/scale_invariants/run/v-0.1.16a-1-AE-dev/0-CNNAE-dev-relu/0/infer.mp4" title="Inference_CNN_AE-0.1.16"></video>

</details>
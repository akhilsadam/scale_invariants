# Autoencoder Only
All plots are individually normalized to max/min of ground-truth data. $u$, $v$ labels may be reversed but are consistent throughout.

## [0.0.55a->0.0.163a](## "2024-11-09")
- Possibly had an incorrect dimension that slipped notice; so all results are invalid
- In actuality, likely correct, I just deleted it too quickly
- Also did not have normalization.
## [0.0.167a](## "2024-11-09")
- Simple CNN and Sum models with ReLU activation; Sum converges somewhat, CNN is stagnant (not sure why, as it is a larger model including Sum).
## [0.0.170a](## "2024-11-09")
- Concatenation of CNN as opposed to through CNN allows convergence, but doesn't seem to improve performance.
- By past (~0.0.55) data, Sum (with ReLU or Sine) has similar performance so activation might not be the issue.
## [0.0.173a](## "2024-11-09")
- Switching tacks: Since Sum w Sine was best (and that is a SIREN architecture), let's try a much deeper version and train longer.
- `[0.0.173a-2]` Not exactly good; deep SIREN has issues with convergence due to initalization; the sine wavelength has to be chosen carefully.
- For now let's just do ReLU then `[0.0.173a-3]` --- not bad, shows grokking though.
- Let's try the Sine version again `[0.0.173a-4]` --- exploded partway, but did reach similar accuracy first. 

Wavelength adaptation will help, but that is not trivial to solve.
`[0.0.174a-1]` --- 3-layer ReLU Sum, with now 16-worker dataloader (so faster to train). Also exploded, pretty close to the sine location...will try lower learning rate and longer for both.
`[0.0.174a-2]` --- sine is just not performing as well, and we can still train longer. Will add a longer run for the ReLU with a slightly higher lr.
`[0.0.174a-3]` --- ReLU has best accuracy; let's try another layer (4 hidden layers or 6 matmuls: almost too deep now)...and will run this on 2-GPUs
## [0.0.174+](## "2024-11-10")
Fixing WandB parameter logging (and GPU logging) for multi-GPU training, so we can see the parameters and GPU utilization.
## [0.0.194a-0.1.5a](## "2024-11-23")
Debugged an interesting error; turns out `holoviews` has a package called `param` which conflicts with the `param` folder.

Tested and plotted results; turns out the model cannot capture fine scale at all...(even after 36k iterations).

Activations: `ReLU, Sine, x + aSin(bx)` in `0.1.3a, 0.1.4a-1, 0.1.5a-1, 0.1.17a-0`.

### ReLU
<object id='plot' data-src="run/v-0.1.3a-0-AE-dev/0-SumAE-dev-relu-test/0/valid.mp4" title="Validation_Sum_AE-0.1.3"></object>
<object id='plot' data-src="run/v-0.1.3a-0-AE-dev/0-SumAE-dev-relu-test/0/infer.mp4" title="Inference_Sum_AE-0.1.3"></object>

### Sine

<object id='plot' data-src="run/v-0.1.4a-1-AE-dev/1-SumAE-dev-sine/0/valid.mp4" title="Validation_Sum_AE-0.1.4"></object>
<object id='plot' data-src="run/v-0.1.4a-1-AE-dev/1-SumAE-dev-sine/0/infer.mp4" title="Inference_Sum_AE-0.1.4"></object>

### x + a*Sin(bx)

Likely needs more testing with a higher initialization for b (starting at a=0, b=1 clearly doesn't work; a=0.001,b=30 is comparable).

<details>

<object id='plot' data-src="run/v-0.1.5a-1-AE-dev/0-SumAE-dev-add_sine/0/valid.mp4" title="Validation_Sum_AE-0.1.5"></object>
<object id='plot' data-src="run/v-0.1.5a-1-AE-dev/0-SumAE-dev-add_sine/0/infer.mp4" title="Inference_Sum_AE-0.1.5"></object>

</details>

<object id='plot' data-src="run/v-0.1.17a-0-AE-dev/0-SumAE-dev-add_sine/0/valid.mp4" title="Validation_Sum_AE-0.1.17"></object>
<object id='plot' data-src="run/v-0.1.17a-0-AE-dev/0-SumAE-dev-add_sine/0/infer.mp4" title="Inference_Sum_AE-0.1.17"></object>

## [0.1.16a](## "2024-11-24")
- Possibly the CNNs earlier failed since we are not in a translationally invariant space; let's try CNNs in between the linear layers instead.

<details>
only 4k iterations to test:

<object id='plot' data-src="run/v-0.1.16a-1-AE-dev/0-CNNAE-dev-relu/0/valid.mp4" title="Validation_CNN_AE-0.1.16"></object>
<object id='plot' data-src="run/v-0.1.16a-1-AE-dev/0-CNNAE-dev-relu/0/infer.mp4" title="Inference_CNN_AE-0.1.16"></object>

</details>

### ReLU

<object id='plot' data-src="run/v-0.1.16a-2-AE-dev/0-CNNAE-dev-relu/0/valid.mp4" title="Validation_CNN_AE-0.1.16"></object>
<object id='plot' data-src="run/v-0.1.16a-2-AE-dev/0-CNNAE-dev-relu/0/infer.mp4" title="Inference_CNN_AE-0.1.16"></object>

### Sine

<object id='plot' data-src="run/v-0.1.16a-2-AE-dev/1-CNNAE-dev-sine/0/valid.mp4" title="Validation_CNN_AE-0.1.16"></object>
<object id='plot' data-src="run/v-0.1.16a-2-AE-dev/1-CNNAE-dev-sine/0/infer.mp4" title="Inference_CNN_AE-0.1.16"></object>

Repeating with more layers failed to converge; there seems to be vanishing gradients.
Will try adding residual connections.

## [0.1.17a-9](## "2024-11-24")
Since compression is failing, let's just try a simple integer quantization (no real ML) to see how bad that is...(actually, this is not possible, since Pytorch can't do binary addition with backprop).


## [0.1.24a-0-FPC](## "2024-11-26")
A quick test on flow-past-cylinder data; the model almost looks worse, since this data is a downsampled FPC dataset...
As this is toy data, we know that even if there is a scale relation, this model may not capture it.

**Note**: FPC was retried with EMD, and that obviously doesn't work since the data is already low-resolution and downsampled.

High error may be due to training from the initial (simulation start) frames.... sharper training data did not help, and a larger latent space failed to converge.

<object id='plot' data-src="run/v-0.1.24a-0-FPC-AE-dev/0-FPC-CNNAE-dev-sine/0/valid.mp4" title="Validation_CNN_AE-0.1.24"></object>

## [0.1.26a-8-EMD](## "2024-11-27")
Testing a earth-mover-like loss (min L2 in position and value) to prove that the model itself is insufficient.
Qualitatively does look slightly better (though loss is about equal) and training is slightly smoother so will use this loss moving forward.

<object id='plot' data-src="run/v-0.1.26a-8-EMD-AE-dev/0-EMDLoss-CNNAE-dev-sine/0/valid.mp4" title="Validation_CNN_AE-0.1.26"></object>
<object id='plot' data-src="run/v-0.1.26a-8-EMD-AE-dev/0-EMDLoss-CNNAE-dev-sine/0/infer.mp4" title="Inference_CNN_AE-0.1.26"></object>

With a larger kernel size (10, previously 5 pixels) - actually better!.

<object id='plot' data-src="run/v-0.1.27a-0-EMD-AE-dev/0-EMDLoss-CNNAE-dev-sine/0/valid.mp4" title="Validation_CNN_AE-0.1.27"></object>
<object id='plot' data-src="run/v-0.1.27a-0-EMD-AE-dev/0-EMDLoss-CNNAE-dev-sine/0/infer.mp4" title="Inference_CNN_AE-0.1.27"></object>

## [0.1.31a-3-Split](## "2024-11-29")

Maybe we can add a position-dependent batch mean? Essentially a separate path for 'nuisance' / difficult to learn features.

**Danger**: This run may have data leakage, since the mean is 'batch-wise' with batch-size=12 and thus not independent of the data (while training data is shuffled, the below validation and inference are not)!  
Below are with EMD loss @ kernel size=5, so not optimal.

<object id='plot' data-src="run/v-0.1.31a-3-AE-dev/0-Split_AE-EMD-sine/0/valid.mp4" title="Validation_Split_AE-0.1.31"></object>
<object id='plot' data-src="run/v-0.1.31a-3-AE-dev/0-Split_AE-EMD-sine/0/infer.mp4" title="Inference_Split_AE-0.1.31"></object>

## [0.1.35a-KHI Dataset](## "2024-11-29 to 31")

Without split (so no data leaks):

<object id='plot' data-src="run/v-0.1.35a-1-AE-dev/0-KHI-CNN_AE-EMD-sine/0/valid.mp4" title="Validation_Split_AE-0.1.31"></object>
<object id='plot' data-src="run/v-0.1.35a-1-AE-dev/0-KHI-CNN_AE-EMD-sine/0/infer.mp4" title="Inference_Split_AE-0.1.31"></object>

With split (so possible data leaks); oddly worse!:

<object id='plot' data-src="run/v-0.1.35a-0-AE-dev/1-KHI-Split_AE-EMD-sine/0/valid.mp4" title="Validation_Split_AE-0.1.35"></object>
<object id='plot' data-src="run/v-0.1.35a-0-AE-dev/1-KHI-Split_AE-EMD-sine/0/infer.mp4" title="Inference_Split_AE-0.1.35"></object>

Clearly everything but caustics can be captured...and this is just in the 120-dim vector space.
(Split doesn't seem to help much, and optimization is worse. Further, the "averaged" basis may be incorrect.)

Likely we need to learn a separate wave model to correct the ML model (or "close the ML model" in the sense of closure).

## [0.1.38a-FP, just in case](## "2024-12-01")

Just in case, switching out the intermediate compression layers for a 3x iterate of the same layer (like a small fixed point iteration).

"1st-order" shocks / caustics are sharper (see 0:02), but not much else is improved.
Training is also starting to take forever...(14+ hours for this run, @ 36k iterations).

<object id='plot' data-src="run/v-0.1.38a-0-AE-dev/0-KHI-FP_CNN_AE-EMD-sine/0/valid.mp4" title="Validation_Split_AE-0.1.38"></object>
<object id='plot' data-src="run/v-0.1.38a-0-AE-dev/0-KHI-FP_CNN_AE-EMD-sine/0/infer.mp4" title="Inference_Split_AE-0.1.38"></object>


## [0.1.42 to 47](## "2024-12-02 to 05")

Information loss on KHI (with and without):

<object id='plot' data-src="run/v-0.1.47a-2-AE-dev/0-KHI-FP-EMD-sine-info/0/valid.mp4" title="Validation_Fixed Point KHI_with Info-0.1.47"></object>
<object id='plot' data-src="run/v-0.1.46a-1-AE-dev/0-KHI-FP-EMD-sine-no_info/0/valid.mp4" title="Validation_Fixed Point KHI_without Info-0.1.47"></object>


note: larger latent space on MassBay completely failed to train for both Fixed Point and regular AE.
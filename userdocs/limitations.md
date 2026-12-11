# Limitations

What AutoFork cannot do today, and where its numbers are weaker than they
look.

## `generate_matrix` is synthetic

The strain that `generate_matrix` produces comes from a formula in which angle
and load both drive the ten readings. It is not a simulation of a fork and it
is not based on measurements.

Consequences:

- Scores on a synthetic matrix describe how well a model learns that formula.
  They say nothing about accuracy on a real fork.
- Every accuracy figure in this documentation comes from this synthetic data.
  Treat them as evidence that the method works, not as an accuracy claim for
  your bench.

This stays true until the formula is replaced with real bench data, which is
planned as milestone M5 of the AutoFork project. Until then, use synthetic data
to try the library and to pre-train; use your own measurements for anything you
act on.

## Load error between swept levels is about three times the reported figure

Scoring holds out whole **angle** levels. Every **load** level stays in the
training set. So the reported load error (`mae_load`) is the error at load
values the model has already seen.

At load values between the swept increments, the error is larger. Measured by
holding out load levels instead of angle levels, on the default synthetic
grid, load error rose from 1.19 kN to 3.84 kN — roughly three times.

What to do about it:

- Read `mae_load` as the error **at the swept load levels**.
- If you will ask for loads between the levels you measured, expect about
  three times that error, or measure more load levels.
- A recommendation that lands on a load level the data was collected at is
  within the better-supported case. `recommend` returns whole numbers by
  default, so most recommendations fall between levels.

This figure is recorded from one measurement on synthetic data. It is not
recomputed for each model.

## The hybrid tier assumes physical gauge order

The `hybrid-mlp-cnn` tier includes a 1-D convolution over the strain columns,
in the order the matrix has them. A convolution treats neighbouring inputs as
related: it assumes SG4 sits between SG3 and SG5 on the fork. In a bench
export, `la1_max` and `la1_min` are neighbours too.

If your gauges are numbered in an order that does not follow their physical
position, that assumption is false. The model still trains and still produces
numbers, but its convolution branch is working from a wrong picture.

- Number the gauges in order of physical position, and keep that order fixed.
- If that is not possible, prefer the PCR tier, which makes no such
  assumption.

Whether the assumption helps on real fork data has not been established; so
far it has only been exercised on synthetic data.

## Angle is hard to recover at low load

With little or no load applied, the readings carry little information about
the angle. On the default synthetic grid, angle error at zero load is around
28 degrees. Recommendations for targets that correspond to very low loads
have a poorly determined angle.

## Small data sets give noisy scores

On a matrix of a few dozen rows, the held-out set is two angle levels. Scores
move noticeably with the seed, which changes the levels held out. Before
trusting a comparison between two models or two hyperparameter settings, repeat
it with several seeds.

For the same reason, which exact PCR `n_components` or which head a search
picks is not meaningful on small data: several choices score within noise of
each other.

## Extrapolation is flagged, not prevented

`recommend` names gauges whose target lies outside the training range in
`out_of_range`, and still returns a recommendation. The check is per gauge: a
target can be inside every gauge's individual range and still be a combination
the model never saw.

## Models from the desktop app carry less metadata

A run folder written by the desktop app has no `model_meta.json`. It loads,
with a warning, but the library versions it was trained with are unknown and
cannot be checked. See [Saving and loading models](guides/model-files.md).

## Not in scope

By design, and not planned:

- communication with machines, PLCs or sensors;
- sensor calibration and unit conversion;
- live monitoring.

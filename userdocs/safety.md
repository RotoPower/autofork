# Safety and data contract

Read this page before connecting AutoFork's output to anything that moves.

## Recommendations are advisory

AutoFork produces a suggested angle and load from a statistical model. It is
advice.

- **AutoFork never communicates with a machine.** It has no connection to a
  PLC, an actuator or a sensor, and no code to make one. The library
  recommends; your system decides and acts.
- **The machine or its PLC must enforce its own limits.** Maximum load, travel
  limits, interlocks and emergency stops belong in the machine's own control
  system, and must work the same whatever AutoFork says.
- **The envelope is not a safety limit.** It keeps a recommendation on the
  grid of settings you described. It knows nothing about what is safe for the
  fork, the jig or the actuator.
- **A recommendation can be wrong.** A model can be confidently wrong,
  particularly outside the data it was trained on. Have a person, or an
  independent check, approve a setting before it is applied.

Every recommendation carries three flags. Check all three before acting:

| Flag | When to stop |
|---|---|
| `in_envelope` | `False`: the model wanted a setting outside the envelope. The value returned is outside it too, unless you snapped. |
| `out_of_range` | Not empty: the named gauges have targets beyond the training data. The model is extrapolating. |
| `synthetic` | `True`: the model was trained on generated data, not a fork. |

## The data contract

A model is only as good as the agreement between the data it was trained on
and the data it is later asked about. The library cannot check any of the
following. They are yours to guarantee.

### Strain columns must keep the same physical gauge positions

`SG1` (or `la1_max`) must be the same gauge, at the same place on the fork, in
the training file, in every fine-tuning file, in every set you concatenate,
and in every target you request a recommendation for. The same holds for every
other strain column. Passing the target as a `{column: value}` mapping removes
the risk of a wrong *order*; it cannot detect a gauge that moved.

A swapped, renumbered or re-bonded gauge produces a model that runs without
error and gives wrong answers. Nothing in the numbers reveals it.

### Units

| Quantity | Unit |
|---|---|
| Strain, every gauge column | microstrain |
| Load | kN |
| Angle | degrees |

The library does not convert units and cannot detect a wrong one. A file in
newtons, or strain in raw bridge millivolts, will train a model that is
internally consistent and useless against a target in the documented units.
Conversion from raw sensor signals to these units is the job of the
measurement hardware, before the data reaches AutoFork.

### One model per fork type and jig setup

A model describes one fork design, mounted one way, on one jig, with one gauge
layout. Any of these makes it a different problem needing its own model:

- a different fork model or material;
- a changed fixture, clamp position or loading point;
- gauges moved, replaced or re-bonded.

Do not reuse a model across setups, and do not pool data from different setups
into one training file.

## Model files are code

!!! danger ".joblib is pickle — load only trusted files"

    A PCR model is saved as `model.joblib`, a Python pickle. Loading a pickle
    **executes code contained in the file**. A model folder from an untrusted
    source can run anything on the machine that loads it.

    Load only model folders that you, or systems you control, wrote. Treat a
    model folder received by email or downloaded from the internet the way
    you would treat an executable.

Hybrid weights (`model.pt`) are loaded in a tensors-only mode and do not carry
this risk, but a folder can contain both kinds of file.

## Synthetic data

`generate_matrix` produces strain from a formula, not from a fork. It exists
for trying the library and for pre-training a model that is then
[fine-tuned](guides/fine-tuning.md) on measurements.

A model trained only on synthetic data says nothing about a real part, however
good its scores. The library marks this at every step — the matrix, the
training warning, the model metadata, and each recommendation — so that it
cannot be lost by accident. Do not act on a recommendation whose `synthetic`
flag is `True`.

## What the library does not do

- It does not communicate with hardware.
- It does not calibrate sensors, or convert raw signals to engineering units.
- It does not judge whether a setting is safe.

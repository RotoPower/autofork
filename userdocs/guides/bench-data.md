# Bench data format

`autofork.load_matrix(path)` reads a `.csv` or `.xlsx` file. For a workbook,
only the first sheet is read.

## Columns

| Column | Meaning | Unit |
|---|---|---|
| `angle` | Fork angle the bench was set to | degrees |
| `load` | Load the bench applied | kN |
| `SG1` .. `SG10` | Reading of each strain gauge | microstrain |

- Column names are matched without regard to case or surrounding spaces.
- Columns may be in any order.
- Extra columns are ignored, and listed in `matrix.notes`.
- An `index` column is optional and is regenerated on load.

```text
angle,load,SG1,SG2,SG3,SG4,SG5,SG6,SG7,SG8,SG9,SG10
0,0,18.2,20.5,22.9,25.1,27.4,29.8,32.0,34.3,36.7,38.9
0,2,31.6,35.4,39.3,43.2,47.0,50.9,54.8,58.6,62.5,66.4
5,0,18.9,21.3,23.6,26.0,28.3,30.7,33.0,35.4,37.7,40.1
```

## Bench exports: a max and a min per gauge

A fatigue bench usually reports each gauge as the maximum and the minimum of
the load cycle, and not every fork carries ten gauges. `load_matrix` reads
that layout directly:

| Column | Meaning |
|---|---|
| `load_angle` (or `angle`) | Fork angle the bench was set to, degrees |
| `target_load` (or `load`) | Load the bench applied |
| `la1_max`, `la1_min`, `la2_max`, … | One column per gauge reading, microstrain |

```text
load_angle,target_load,la1_max,la1_min,la2_max,la2_min,la3_max,la3_min
18,50,57,-75,37,-86,34,-29
18,60,56,-84,47,-69,37,-35
15,50,69.2,-69.2,35.8,-84.2,44.8,-22
```

- A strain column is any column named letters, then a gauge number, then an
  optional `_max` or `_min`: `la3_min`, `sg7`, `ch12_max`. Two is the minimum;
  there is no maximum.
- A file that has all of `SG1` .. `SG10` is read as those ten, as before.
- Readings may be negative. A minimum usually is.
- `matrix.features` lists the strain columns in the order the file had them.
  A model trained on the matrix reads exactly those, in that order
  (`model.meta.features`).

### Sets with different gauge counts

Gauge `la3` must be the same physical position in every set. When it is, sets
with different gauge counts can train one model — on the gauges every row has:

```python
import pandas as pd
import autofork

both = pd.concat([pd.read_excel("six_gauges.xlsx"),
                  pd.read_excel("eight_gauges.xlsx")], ignore_index=True)
matrix = autofork.Matrix.from_dataframe(both, source="measured")
print(matrix.features)   # la1_max .. la6_min
print(matrix.warnings)   # one line per dropped column: la7_max, la7_min, ...
```

A strain column that is empty in some rows is dropped, with a warning that
names it and counts the rows. Nothing is filled in. The same rule applies to a
single file with blank cells, so read the warnings: a column dropped because
of one blank cell is a typing slip, not a missing gauge. The exception is a
file with all of `SG1` .. `SG10`, where an empty cell stays an error.

The desktop app reads only the `SG1` .. `SG10` layout for now.

## What must be true

Every cell in the required columns must be a finite number. A file that
breaks this is refused with a `MatrixError`:

```python
import autofork

try:
    matrix = autofork.load_matrix("bench.csv")
except autofork.MatrixError as error:
    print(error)                 # names each row and column, up to ten lines
    for issue in error.issues:   # every problem, individually
        print(issue.row, issue.column, issue.message)
```

Row numbers match the spreadsheet: the header is row 1.

## What produces a warning

These do not stop the load. They are returned in `matrix.warnings`:

| Condition | Why it matters |
|---|---|
| Fewer than 10 rows | Training refuses a matrix this small. |
| Fewer than 4 distinct angle levels | Whole angle levels cannot be held out for scoring, so the scores fall back to a weaker random split. |
| Uneven spacing between levels | The envelope guess may be wrong. Check it. |
| Values that jitter around a level | Readings such as 29.98 and 30.02 are kept as they are, not merged. |

**Values are stored exactly as read.** The library never rounds, snaps or
averages your data.

## The envelope guess

`matrix.envelope` holds the angle and load range found in the file, with an
increment estimated from the spacing between levels. The range is exact. The
increment is a guess — check it before passing the envelope to `recommend`,
or build your own `Envelope` from the settings the machine can really take.

## Gauge order is part of the data

Each strain column must mean the same physical gauge position in every file
you ever use with a model — the training file, a fine-tuning file, and every
target you ask a recommendation for. The library cannot detect a swapped
column. See [Safety and data contract](../safety.md).

## Data you already hold in memory

```python
matrix = autofork.Matrix.from_dataframe(frame, source="measured")
```

`source` is required and is never guessed. Use `"measured"` for bench data and
`"synthetic"` for anything generated or simulated. The same checks apply as
for a file.

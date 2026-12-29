# Cycle counting modeling tool

Python cycle counting scripts and sample load histories for fatigue analysis, part of Fatigue Fracture, led by Dr. Ali P. Gordon (2025). Dr. Ali P. Gordon led the project and helped with feedback and resources, while I (Daniyal Siddiquie) and Drew Takeda from the University of Central Florida wrote the code.

The tool runs on Fatigue Fracture. You upload a load history, choose a counting method, and it shows the counted cycles. Example histories for an ankle load and a sawtooth load can be downloaded from that page. The public GitHub repository includes the Python counting scripts and 29 sample load histories.

## Pipeline & Workflow

```text
+-------------------------------------------------------------------+
| 1. Two-Column Load History Input                                  |
|    Col 1: Time / sample index (order matters)                     |
|    Col 2: Load signal (stress, strain, force, displacement)       |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| 2. Shared Reader & Signal Prep                                    |
|    - Ignores header row                                           |
|    - Drops repeated equal samples (most scripts)                  |
|    - Keeps peaks, valleys, and first/last samples as turning pts  |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| 3. Cycle Counting (15 Methods)                                    |
|    - Stack turning-point walk: Hayes, NRL, Racetrack, Range Pair  |
|    - Level/mean crossings: Level-Crossing, Fatigue-Meter, Mean-X   |
|    - Neighboring / sorted ranges: Simple Range, Peak-Valley,      |
|      Ordered Overall Range                                        |
|    - Rainflow & distribution/RMS: 4-Pt Rainflow, 3-Pt Rainflow,   |
|      Markov Matrix, Reservoir, 3-Band RMS                         |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| 4. Outputs & Fatigue Damage Context                               |
|    - Plots: Scatter, 2D Histogram, Colormap, 3D Histogram         |
|    - Data: CSV (range, mean, count, start/end sample; -1 for lvl) |
|    - Fatigue life steps: Record -> Count -> Calc Damage -> Sum    |
+-------------------------------------------------------------------+
```

## How the code was written

Dr. Ali P. Gordon led the project and provided feedback and resources. Daniyal Siddiquie and Drew Takeda (from the University of Central Florida) wrote the Python counting scripts, with the public GitHub repository holding both the scripts and the 29 sample load histories.

- Hayes, level-crossing, NRL, ordered overall range, racetrack, and range pair each have an earlier file and an updated file.
- Files with an author line list Daniyal Siddiquie and Ali P. Gordon.
- A shared reader ignores the header row and reads the first column as time or a sample index and the second column as the load signal.
- Most scripts drop repeated equal samples and keep peaks and valleys as turning points, preserving the first and last samples in that list.
- Hayes, NRL, racetrack, and range pair walk turning points on a stack to record each cycle's range, mean, and whether it is a half cycle or a full cycle.
- Level-crossing and fatigue-meter count upward crossings at each level and report a count for each level band; mean-crossing reports upward and downward crossings at the signal mean.
- Simple range, peak-valley, and ordered overall range form a half cycle from neighboring turning points, and ordered overall range sorts those half cycles by range.
- 4-point rainflow, 3-point rainflow, Markov matrix, reservoir, and 3-band RMS return counted cycles and can plot histograms.

## Problem

Most structures see irregular vibration rather than a clean repeating wave. Fatigue rules such as the Palmgren-Miner rule need the number of cycles at each stress or strain amplitude before damage can be added up.

A fatigue life estimate usually has four steps:

1. Record the load history
2. Count the cycles
3. Calculate the damage from those cycles
4. Add the damage together

## Input format

An input file has two columns:

- The first column is time or a sample index. It keeps the readings in order and can be used for plots. The count itself needs the order of the readings, not even time spacing. Time can be seconds or a sample index.
- The second column is the load history, such as stress, strain, force, or displacement, in consistent units such as MPa, N, or mm.

## Counting methods

The tool and repository cover 15 cycle counting methods (rainflow, level-crossing, and peak counting are among the common ones, and the same history can give different counts depending on the method):

- 4-point rainflow
- 3-point rainflow
- Fatigue-meter
- Hayes
- Level-crossing
- Markov matrix
- Mean-crossing
- NRL
- Ordered overall range (also referred to as overall ordered range)
- Peak-valley
- Racetrack
- Range pair
- Reservoir
- 3-band RMS
- Simple range

## Outputs

The tool takes a stress or strain history and a counting method, shows counted results as a histogram, and supports:

- Scatter plot
- 2D histogram
- Colormap
- 3D histogram
- CSV export

The library scripts can write a CSV with range, mean, count, and the start and end sample of each cycle. Level-crossing, fatigue-meter, and mean-crossing store `-1` for those sample indexes because each row is a level total.

## Sample load histories

The public repository includes 29 sample load histories, from short ASTM figure data and textbook cases such as Bannantine, Dowling, Hayes, and Lee to longer records such as:

- Ankle load
- Hip load
- Sawtooth load
- Bracket load
- Suspension load
- Transmission load
- Notched tractor shaft in bending
- Helicopter blade load
- Hypersonic platform load

## Skills used

- Python
- Cycle counting
- Rainflow
- Data plots
- CSV output

## Lessons learned

- The same load history can give different cycle counts depending on the counting method.
- Fatigue life depends on how large the load swings are, not only on the peak load.

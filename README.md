# Cycle counting modeling tool

Python cycle counting scripts and sample load histories for fatigue analysis, part of **Fatigue Fracture**, led by **Dr. Ali P. Gordon** (2025–2026). Dr. Ali P. Gordon led the project and provided feedback and resources, while **Daniyal Siddiquie** and **Drew Takeda** (University of Central Florida) wrote the code.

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

Most structures see irregular vibration rather than a clean repeating wave. Fatigue rules such as the **Palmgren-Miner rule** need the number of cycles at each stress or strain amplitude before damage can be summed across a load history.

A fatigue life estimate usually has four steps:

1. Record the load history
2. Count the cycles
3. Calculate the damage from those cycles
4. Add the damage together

## Input format

An input file has two columns:

| Column | Description | Notes |
| :---: | :--- | :--- |
| **1** | Time or sample index | Keeps readings in order (seconds or index). Even time spacing is not required for counting. |
| **2** | Load history | Stress, strain, force, or displacement in consistent units (e.g., `MPa`, `N`, `mm`). |

A shared reader ignores the header row and takes the first column as time and the second column as the signal. Most scripts drop repeated equal samples and retain peaks and valleys (plus the first and last samples) as turning points.

## Counting methods

The tool and repository cover 15 cycle counting methods (rainflow, level-crossing, and peak counting are among the common ones, and the same history can give different counts depending on the method):

| Method | Implementation Notes |
| :--- | :--- |
| **4-point rainflow** | Returns counted cycles; supports histogram plots |
| **3-point rainflow** | Returns counted cycles; supports histogram plots |
| **Fatigue-meter** | Counts upward crossings at each level band (`-1` for sample indices in CSV) |
| **Hayes** | Stack-based turning-point walk (range, mean, half/full cycle); earlier + updated files |
| **Level-crossing** | Counts upward crossings per level band (`-1` for sample indices in CSV); earlier + updated files |
| **Markov matrix** | Returns counted cycles; supports histogram plots |
| **Mean-crossing** | Counts upward and downward crossings at signal mean (`-1` for sample indices in CSV) |
| **NRL** | Stack-based turning-point walk (range, mean, half/full cycle); earlier + updated files |
| **Ordered overall range** | Forms half cycles from neighboring turning points, sorted by range; earlier + updated files |
| **Peak-valley** | Forms half cycles from neighboring turning points |
| **Racetrack** | Stack-based turning-point walk (range, mean, half/full cycle); earlier + updated files |
| **Range pair** | Stack-based turning-point walk (range, mean, half/full cycle); earlier + updated files |
| **Reservoir** | Returns counted cycles; supports histogram plots |
| **3-band RMS** | Returns counted cycles; supports histogram plots |
| **Simple range** | Forms half cycles from neighboring turning points |

## Outputs

The tool takes a stress or strain history and a counting method, shows counted results as a histogram, and supports:

- **Visualizations:** Scatter plot, 2D histogram, colormap, and 3D histogram
- **CSV Export:** Outputs cycle **range**, **mean**, **count**, and **start/end sample index** (`-1` is recorded for sample indices in level-crossing, fatigue-meter, and mean-crossing because each row is a level total)

## Sample load histories

The public repository includes **29 sample load histories**, ranging from short ASTM figure data and textbook cases (**Bannantine, Dowling, Hayes, and Lee**) to longer real-world records:

- Ankle load
- Hip load
- Sawtooth load (available on Fatigue Fracture)
- Bracket load
- Suspension load
- Transmission load
- Notched tractor shaft in bending
- Helicopter blade and hypersonic platform loads

## Skills & Stack

- Python
- Cycle counting & Rainflow algorithms
- Data plotting & visualization
- CSV export

## Lessons learned

- The same load history can give different cycle counts depending on the counting method.
- Fatigue life depends on how large the load swings are, not only on the peak load.

## Credits

- **Project Lead:** Dr. Ali P. Gordon
- **Code Authors:** Daniyal Siddiquie & Drew Takeda (University of Central Florida)

## Author

**Daniyal Siddiquie** — Mechanical Engineering @ Georgia Tech  
[GitHub](https://github.com/DaniSid8002) | [LinkedIn](https://www.linkedin.com/in/daniyal-siddiquie-760a392a9)

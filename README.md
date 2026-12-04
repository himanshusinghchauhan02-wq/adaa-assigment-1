# Intelligent Courier Planning System

## Overview
A Python prototype for planning a courier delivery trip. It sorts parcels, selects a high-priority feasible subset under a vehicle capacity, computes shortest paths on a weighted road graph, creates an approximate delivery tour, and benchmarks algorithm runtimes.

## Requirements
- Python 3.8 or newer
- No third-party packages

## Run
```bash
python courier_planner.py
```

## Algorithms
1. Merge Sort: sorts parcels by earliest deadline, then highest priority.
2. 0/1 Knapsack (2D dynamic programming): maximizes total priority subject to vehicle capacity.
3. Dijkstra: computes shortest paths on a non-negative weighted graph.
4. Nearest Neighbor TSP heuristic: repeatedly visits the nearest unvisited delivery point using Dijkstra distances and returns to the depot.
5. `time.perf_counter()`: measures runtime for different parcel dataset sizes.

## Data model
Each parcel has:
- `parcel_id`: unique parcel identifier
- `destination`: delivery location
- `weight`: capacity units
- `priority`: positive priority score
- `deadline`: integer deadline rank (smaller means earlier)

The road network is an undirected weighted adjacency list. Edge weights represent distance units.

## Important interpretation
The packing DP maximizes the sum of parcel priority values; deadline is used for sorting, not as a hard feasibility constraint. The route heuristic is approximate and is not guaranteed to be globally optimal. The sample data uses integer distance and weight units for easy demonstration.

## Files
- `courier_planner.py`: complete runnable source code
- `Courier_Capstone_Report.docx`: written report aligned to the five assessment phases
- `execution_output.txt`: console output from a successful run

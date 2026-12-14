# Block Superstructure Process Optimization & Graph Representation

A Python-based framework for **chemical process synthesis** using block-based superstructure modeling, mathematical programming (**Pyomo**), and graph-theoretic representation (**NetworkX**). 

This repository explores the formulation of separation and reaction networks across scalable grid topologies (from $2 \times 2$ baselines to $3 \times 3+$ grids) and establishes mathematical equivalence between process flowsheets and **Directed Acyclic Graphs (DAGs)**.

---

## Key Modules & Research Progression

* **`01_baseline_2x2/` — Separation Superstructure Baseline**
  * Grid topology construction (`step1_grid.py`), component/overall mass balance formulation (`step2_mass_balance.py`), and MILP/MINLP cost minimization (`step3_optimize.py`) for multi-component separation networks.
* **`02_reaction_2x2/` — Reaction-Integrated Superstructure**
  * Extends the $2 \times 2$ block network by incorporating reaction extent ($\xi$), stoichiometric/conversion parameters ($\phi$), and binary existence variables ($z_{\text{rxn}}$) via Big-M reformulations.
* **`03_scaling_3x3/` — Multi-Scale Grid Expansion**
  * Investigates combinatorial scaling (binary variable growth from $2 \times 2$ up to $5 \times 5$ grids), solver convergence behavior, and structural symmetries.
* **`04_dag_representation/` — Flowsheet-to-DAG Equivalence**
  * Translates superstructure solutions and active material streams into directed acyclic graphs to analyze structural isomorphism and automated flowsheet generation.

---

## Tech Stack & Prerequisites

* **Language:** Python 3.10+
* **Core Libraries:**
  * `pyomo` — Algebraic modeling for MILP/MINLP optimization
  * `networkx` — Graph construction, topology analysis, and DAG mapping
  * `numpy` / `matplotlib` — Numerical processing and flowsheet visualization
* **Solvers:** Compatible with open-source and commercial solvers such as **HiGHS**, **CBC**, **GLPK**, **IPOPT**, or **Gurobi** (ensure your preferred solver executable is added to the system `PATH`).

---

## Quick Start

1. **Clone the repository**
   ```bash
   git clone [https://github.com/Irisabai/block-superstructure-2x2.git](https://github.com/Irisabai/block-superstructure-2x2.git)
   cd block-superstructure-2x2

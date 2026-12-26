# Molecular Dynamics Analysis Toolkit
This collection includes a variety of Python functions and classes for analyzing molecular dynamics (MD) simulation data. The code is organized into modules focusing on specific tasks, such as analyzing anion distributions, extracting z-coordinates with periodic boundary corrections, plotting interaction data, and generating insights from trajectory files. 

## Organized Structure of the Code
1. File Parsing and Data Processing

   - load_xyz_with_numpy(): Reads .xyz files into a structured format.
   - read_geometry_with_ase(): Parses geometry and lattice data using ASE.
 
   - check_trajectory(): Reads every frame, reports atoms, frames, cell size and largest move, and stops at the first error.

2. Periodic Boundary Corrections

   - unwrap_trajectory(): Writes a copy of a trajectory without jumps at the cell boundary.
   - unwrap_positions(): Does the same for an array, in all three directions and for any cell.
   - correct_pbc(): Adjusts z-coordinates to correct for periodic boundary conditions (PBC).
   - extract_z_coordinates_with_pbc(): Extracts z-coordinates of atoms with PBC corrections.

3. Analysis Classes

   - COFAnalyzer:
     - Analyzes anion distributions relative to specific atomic sites.
     - Calculates potential of mean force (PMF) along z-axes and distances, and g(r).
   - HalideInteractionAnalyzer:
     - Tracks interactions between halide ions and positively charged atoms.
     - Generates per-step interaction data and rolling trends.
     - Saves results as CSV files and visualizes interaction patterns.
    
   - ReactionCoordinate:
     - PMF along a chosen coordinate, with its zero attached to a pore center, a layer or a group of atoms.
   - IonDynamics:
     - Mean square displacement and diffusion coefficient, along the pore and in the plane.
     - Residence time at the N sites and hops between them.
     - Finds trapped ions: where, how long, and near which group.
   - HydrationAnalyzer and read_hydration_file():
     - Hydration number of ions inside and outside a membrane, and the dehydration in percent.
   - read_abf():
     - PMF from an ABF run with Colvars, with the barriers and the parts that were not sampled enough.
   - write_abf_windows() and join_abf_windows():
     - Prepare ABF runs in overlapping windows, and join them into one PMF.

4. Data Visualization

   - plot_relative_displacement(): Visualizes z-displacements of atoms over time.
   - compare_halide_interactions(): Compares halide ion interactions using boxplots and KDE.
   - plot_pmf(): Creates PMF plots for atomic group interactions.
   - High-quality visualizations using libraries like Matplotlib and Seaborn.

5. Utility Functions

   - sphere_volume() and calculate_overlap(): Calculate sphere volumes and overlaps in molecular geometries.
   - minimum_image_distances() and calculate_minimum_distance(): Compute minimum distances between atoms considering periodicity.

## Features

- **Coordinate Processing**: Handles `.xyz` files, LAMMPS dump files, AMS trajectories and the formats of MDAnalysis, and applies periodic boundary corrections.
- **Anion and Ion Analysis**:
  - Analyze distances and potential of mean force (PMF) for anions relative to molecular frameworks.
  - Track and compare halide ion interactions across time.
- **Visualization**: Create high-quality plots for relative displacements, PMF, interaction trends, and spatial overlaps.
- **Integration with Tools**: Compatible with ASE, MDAnalysis, and Matplotlib for efficient analysis.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/shuangjiezhao/Molecular-Dynamics-Analysis-Toolkit.git
   ```

2. Install required dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn ase MDAnalysis
   ```

## Usage
0. Check and unwrap a trajectory first
```python
from trajectory import check_trajectory, unwrap_trajectory

check_trajectory("trajectory.dcd", "topology.psf")
unwrap_trajectory("trajectory.dcd", "unwrapped.dcd", "topology.psf")
```
   `check_trajectory` prints the cell in every direction (mean, smallest and largest), the volume, and the largest move between two frames. All analyses use the same reader. It stops with an error if

   - a frame has no cell, an impossible cell, or a cell that is not in Å
   - positions are missing or not numbers
   - the number or the order of the atoms changes (`.xyz`), or does not match the topology

   It warns if the last frame is cut off, frames are repeated after a restart, bonds in the topology are far too long (wrong cell or atom order), or atoms move too far between frames to be followed.

   The cell is read from the trajectory, or from the `Lattice` entry of an extended `.xyz` file. A `.dcd` box holds only lengths and angles, so a must lie along x and b in the xy plane. Otherwise pass `cell_vectors`, as a 3 x 3 matrix or `[a, b, c, alpha, beta, gamma]`. For diffusion in a cell that changes size, unwrap with `method="displacement"`.

   **LAMMPS**: pass the dump file directly, with a data file as `topology_file` if you need atom names. The atoms may be in any order, and the coordinates wrapped, unwrapped or scaled (`x`, `xu`, `xs`, `xsu`). The dump needs the column `id`. Ions can be chosen by type, such as `"type 5"`. If LAMMPS flips a strongly tilted cell during the run, the atoms are still followed correctly.

   **AMS**: convert the trajectory first. This also returns the time between frames for the functions below.
```python
from ams import convert_ams_trajectory

frame_time_ps = convert_ams_trajectory("ams.rkf", "trajectory.xyz")
```

1. Analyze Z-Displacement with Periodic Boundaries
```python
from analysis import extract_z_coordinates_with_pbc, subtract_first_frame, plot_relative_displacement

xyz_file_path = "path/to/structure.xyz"
atom_indices = [1, 2, 3]  # atom numbers, starting at 1
c_vector_length = 10.0    # the z component of the c vector, not its length; or the whole 3 x 3 cell; or leave it out for extended xyz files

z_coords, num_frames = extract_z_coordinates_with_pbc(xyz_file_path, atom_indices, c_vector_length)
plot_relative_displacement(subtract_first_frame(z_coords), num_frames)
```

2. Anion Distribution Analysis
```python
from cof_analyzer import COFAnalyzer

cell_vectors = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
analyzer = COFAnalyzer("trajectory.dcd", cell_vectors, topology_file="topology.psf", temperature=300)

# Distance to the nearest N atom, and position along c, for every anion and frame
distances, z_positions = analyzer.analyze_anion_distribution("F")

# PMF against the distance to the nearest N atom, and along c
analyzer.plot_pmf(*analyzer.calculate_distance_pmf("F"))
analyzer.plot_pmf(*analyzer.calculate_pmf(z_positions), xlabel="Position along c (fraction of cell)")
```

   There is more space at larger distances, so a plain histogram of distances has a minimum even if nothing attracts the anions. The choices are:

   | Function | Definition | Use it for |
   |---|---|---|
   | `calculate_distance_pmf("F")` | -kT ln of the anion density at each distance to the **nearest** N, relative to an even spread | How strongly N attracts the anions, with many N atoms nearby |
   | `calculate_rdf_pmf("F")` | -kT ln g(r) over **all** N atoms | Comparing with published PMFs from g(r) |
   | `calculate_pmf(distances)` | -kT ln P(distance), without volume correction | Free energy of the distance itself. Do not read its minimum as attraction |

   Pass `cell_vectors=None` for a constant pressure run, `n_indices` to use only the charged N atoms, `start_frame` to skip the equilibration, and `remove_drift=True` if the framework moves along c.
   A trajectory that holds atom names, such as `.xyz`, does not need `topology_file`.

   **Choose the reaction coordinate and its zero**
```python
from reaction_coordinate import ReactionCoordinate

# Distance from the pore axis; 0 is the pore center, found automatically
pore = ReactionCoordinate("trajectory.dcd", "CL", kind="radial", origin="pore", topology_file="topology.psf")
pmf = pore.calculate_pmf(energy_zero=(0, 3))   # energy 0 is the average within 3 Å of the center
print(pmf)                                     # states the x axis, its zero and the energy zero
pmf.plot()
pmf.save("pmf_radial.csv")

# Height above one COF layer (atoms 1 to 72)
layer = ReactionCoordinate("trajectory.dcd", "CL", kind="height", origin=range(1, 73), topology_file="topology.psf")

# Distance from the nearest charged N; the double brackets make each N its own origin
sites = ReactionCoordinate("trajectory.dcd", "CL", kind="distance", origin=[[15], [48]], topology_file="topology.psf")
```
   A PMF needs three choices, which are separate:

   | Choice | Meaning | Options |
   |---|---|---|
   | `kind` | What the x axis measures | `height` above a layer, `radial` distance from the pore axis, `distance` from a point |
   | `origin` | Where x is 0 | `"pore"`, atom numbers, several groups, or `{"point": [x, y, z]}` |
   | `energy_zero` | Where the PMF is 0 | `"even"` (evenly spread ions), `"minimum"`, or a range of x |

   The origin moves with the framework in every frame, so drift does not smear the PMF. All PMFs are corrected for the volume at each x, and have error bars. The volume is measured with random points: if a warning says that there are too few, increase `num_reference`. With solvent, pass the COF atoms as `framework_indices`.

3. Halide Interaction Analysis
```python
from halide_interaction_analyzer import HalideInteractionAnalyzer

analyzer = HalideInteractionAnalyzer("topology.psf", "trajectory.dcd", [1, 2, 3], interaction_cutoff=5.0, halide_name="CL")
interactions, matrix = analyzer.run_analysis(output_prefix="cl", plot=True)
```
   The contact distance grows from F to I, so one cutoff does not suit all halides. `calculate_rdf()` returns g(r); its first minimum is the usual cutoff:
```python
r, g_r, edges, coordination = analyzer.calculate_rdf()
```
   `run_analysis` writes `cl_interactions.csv` (interactions per step and rolling average) and `cl_per_ion.csv`. Distances use the nearest periodic image, with the cell read from the trajectory. If the trajectory has no cell, pass `cell_vectors`, or `periodic=False` for a system without periodic boundaries.

4. Diffusion, Residence Time, Hopping and Trapped Ions
```python
from ion_dynamics import IonDynamics

# frame_time_ps: time step x output interval
ions = IonDynamics("trajectory.dcd", "CL", frame_time_ps=1.0, topology_file="topology.psf", n_indices=[1, 2, 3])

ions.plot_msd()                                   # choose the straight part for the fit
print(ions.calculate_diffusion(fit_start_ps=100, fit_end_ps=500))

residence = ions.calculate_residence(cutoff=4.0)  # cutoff: first minimum of g(r)
print(residence["residence_time_ps"], "+/-", residence["standard_error_ps"])
print(ions.find_hops(cutoff=4.0))

print(ions.find_trapped_ions(radius=2.0, groups={"N": [1, 2, 3], "OH": [10, 11]}))
```
   - All motion is measured relative to the framework. If there is solvent, pass the COF atoms as `framework_indices`.
   - Diffusion is given along the pore (the c vector, or `axis`), in the plane perpendicular to it, and in total. Only use D if `exponent` is close to 1. Inside a narrow pore the motion in the plane is confined, so it has no D.
   - Trapped ions are searched everywhere, not only at the N sites. `status` is `trapped` if the ion moves enough to leave but stays, and `slow` if the trajectory is too short to tell. Defaults: stays within 2 Å for a quarter of the trajectory, and at least 15 times longer than a free ion with the same small motions would. All three can be changed.

5. Hydration Number Inside and Outside a Membrane
```python
from hydration import HydrationAnalyzer, read_hydration_file

# From a trajectory. membrane: only the COF atoms, without water and ions
analyzer = HydrationAnalyzer("dump.lammpstrj", "type 5", membrane="type 1 2 3", frame_time_ps=2.0, topology_file="system.data")
r, g_r, edges, coordination = analyzer.calculate_rdf()   # cutoff: first minimum of g(r)
hydration = analyzer.calculate(cutoff=3.5, analysis_start_ns=1.6)

# Or from a LAMMPS output file with the columns step, inside, outside
hydration = read_hydration_file("coordination_numbers.dat", timestep_fs=2.0, analysis_start_ns=1.6)

print(hydration.summary())
hydration.plot()
hydration.save("hydration.csv")
```
   - An ion is inside if it is between the lowest and the highest membrane atom in the same frame, so the limits follow the membrane. `surface_width` leaves out ions close to either surface.
   - `standard_error` says how well the average is known, and accounts for frames that are not independent. `fluctuation` is the standard deviation between frames. It is not the error of the average.

6. PMF from an ABF Run
```python
from abf import read_abf

pmf = read_abf("abf_output.czar.pmf", "abf_output.zcount", membrane="cof_boundaries.dat")
print(pmf)          # wells, barriers in both directions, and how much of the membrane was sampled
pmf.plot()
```
   - x = 0 is the center of the membrane. `membrane` is a file with the columns step, lowest z and highest z, or `(low, high)`.
   - Use `.czar.pmf` with `.zcount`. The files `.pmf` and `.count` of an extended ABF run belong to an extra variable, not to the ion.
   - If the ion did not cross the membrane, the barrier for crossing is not known, and the output says so.
   - If the Colvars input has `harmonicWalls` inside the grid, pass the part between the walls as `valid_range`. Beyond a wall, the PMF contains the energy of the wall.

   **Windows.** One long run often gets stuck in the membrane. Several runs in overlapping windows avoid this:
```python
from abf import join_abf_windows, write_abf_windows

# Writes abf.in for each window. Heights are relative to the center of the COF atoms (1 to 1200)
print(write_abf_windows("windows", -40, 40, ion=5000, membrane=range(1, 1201), window=10, overlap=3))

# After running LAMMPS in every folder, with the ion starting inside its window
folders = [f"windows/window_{i:02d}" for i in range(1, 12)]
pmf = join_abf_windows([f"{folder}/abf_output.czar.pmf" for folder in folders],
                       [f"{folder}/abf_output.zcount" for folder in folders], membrane=(-27, 27))
print(pmf)
print(pmf.overlaps)   # do neighboring windows agree? Differences should be well below 1 kcal/mol
```
   Here `membrane` is relative to its center, because the coordinate is. Compare longer and shorter runs before you trust a barrier.

   - Do not use the PMF functions of section 2 on a biased trajectory (ABF, metadynamics, umbrella sampling). They count positions, which is only right without a bias.

7. Generate Interaction Comparison Plots
```python
from interaction_plotter import compare_halide_interactions

interaction_files = {
    "CL": "cl_interactions.csv",
    "BR": "br_interactions.csv",
    "I": "i_interactions.csv"
}
compare_halide_interactions(interaction_files)
```

## Tests
```bash
pip install pytest
python -m pytest tests
```

## Dependencies
- Python 3.7+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- ASE
- MDAnalysis
- SciPy
- PLAMS, only for AMS trajectories (`pip install plams`)

## License
This project is licensed under the MIT License.

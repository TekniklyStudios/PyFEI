# PyFEA Workbench for Streamlit

Run a linear static analysis in your browser. Upload an STL or STEP solid, choose a meshed bracket or cantilever, or open a tetrahedral mesh JSON. Set the material, force and optional environment loads, then inspect displacement, von Mises stress and support reactions in an interactive 3D viewer. Download the results as CSV and JSON.

## Run locally

From this directory with Python 3.13 installed:

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

In a GitHub checkout of PyFEI, run these commands from `streamlit/`. To host the interface with [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), select the repository and branch and set the entrypoint to `streamlit/streamlit_app.py`. Select Python 3.13. Streamlit runs on a Python server.

To run solves on your computer while using the same browser controls, run
`python compute/local_host.py` from the repository root after installing the
requirements. See the [compute setup](../compute/README.md) for the local worker
and optional connection to the public website.

## Upload an STL or STEP

1. Set **Mesh source** to **Upload CAD**. Choose a watertight STL or one closed STEP solid (`.step` or `.stp`). Set the STL source units if needed. STEP is converted to millimeters by the CAD importer.
2. Choose a target element size and select **Generate mesh**. Use a larger element size if the mesh exceeds the selected solver's limit.
3. Use **Locate a surface** to identify a boundary in blue. Add one or more surfaces to **Fixed surfaces** and **Loaded surfaces**. The two groups must have disjoint mesh nodes. Teal marks fixed surfaces and amber marks loaded surfaces.
4. Set the material and load, then select **Run analysis**. The Tet10 option adds straight-edge midside nodes to the generated mesh.

The CAD path uses separately installed [Gmsh](https://gmsh.info/#Licensing) for meshing. Gmsh is distributed under its own GPL license. For the hosted app, the root `packages.txt` installs the Debian Gmsh program through [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies#apt-get-dependencies). For the local app, install Gmsh on `PATH` or install the official `gmsh` Python distribution in the interpreter that runs Streamlit. Geometry uploads are limited to 4 MiB and STL files to 20,000 triangles. Surface sheets, open STL files, and multi-solid assemblies require separate preparation.

## Upload an existing mesh JSON

Save the example below as `tetra.json` and choose **Upload Tet4 JSON**. The mesh must be a single solid connected through shared faces. Mesh and CSV IDs are zero-based. `fixed_nodes` and `load_nodes` must describe disjoint sets of complete exterior triangles. The browser solver accepts up to 2 MiB, 5,000 nodes and 6,000 tetrahedra. Prepare meshes with a mesh generator that checks global intersections.

```json
{
  "name": "Triangular prism",
  "units": "mm",
  "nodes": [[0, 0, 0], [0, 10, 0], [0, 0, 10], [10, 0, 0], [10, 10, 0], [10, 0, 10]],
  "tetrahedra": [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]],
  "fixed_nodes": [0, 1, 2],
  "load_nodes": [3, 4, 5]
}
```

For Tet10, use ten IDs per element. Put the four corner IDs first, followed by the six midside IDs for edges `01`, `12`, `20`, `03`, `13`, `23`, where the digits are positions in the corner list. The midside nodes must be straight-edge midpoints. Include the midside IDs of fixed and loaded faces in their corresponding node sets. The viewer uses a triangulated exterior, and the solver uses quadratic displacements. The Tet10 stress export includes the stress tensor at the highest von Mises corner of each element. The equivalent stress shown is the corresponding corner value.

The workbench uses small-strain linear elasticity in mm, N and MPa and applies a constant traction with the entered total force across the selected exterior faces. Tet4 stress is constant within each element. Material presets are illustrative. The website allows up to 500 Tet10 elements. The PC worker accepts up to 2,000 Tet10 elements and 5,000 nodes, subject to the job size and solve time limits.

## Environment loads and playback

Expand **Environment** in **Analysis setup** to change gravity and pressure. **Earth (−Z)** uses 9.80665 m/s² along the global negative Z axis. **Custom** lets you enter an XYZ acceleration vector. Density controls the solid's weight and starts at the material preset's illustrative value. Change it to match the actual material.

**Pressure difference (kPa)** acts perpendicular to each selected loaded face. Positive pressure pushes inward and negative pressure pulls outward.

Enable **Temperature** to model expansion or contraction of the entire solid. Enter the stress-free reference temperature and uniform specimen temperature in °C. The linear thermal expansion coefficient is entered in µm/(m·°C) and starts at the selected material's illustrative value. A positive temperature change usually expands the part. Fixed supports can restrain that expansion and create stress. Use a reference temperature that matches the model's unloaded, stress-free geometry. The structural solver takes the temperature directly as an input.

Gravity, pressure and thermal expansion affect the same solution as the XYZ force. Set all three force components to zero for an environment-only run. The **Run JSON** download records the environment used for the solve.

The result viewer plays the prepared frames from zero to full load. Use the player controls to pause, replay, or inspect a frame. The frame percentage scales the combined linear static response, including the temperature change. The metrics and downloads report the full solution.

## Tests

```sh
python -m unittest discover -s tests -v
```

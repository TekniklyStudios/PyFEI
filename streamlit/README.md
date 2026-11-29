# PyFEA Workbench for Streamlit

Run a linear static analysis in your browser. Choose a meshed bracket or cantilever, or upload a Tet4 JSON mesh. Set a uniform isotropic material and a three-component force, then inspect displacements, von Mises stress and support reactions in an interactive 3D viewer. Download the results as CSV and JSON.

## Run locally

From this directory with Python 3.13 installed:

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

In a GitHub checkout of PyFEI, run these commands from `streamlit/`. To host the interface with [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), select the repository and branch and set the entrypoint to `streamlit/streamlit_app.py`. Select Python 3.13. Streamlit runs on a Python server.

## Mesh input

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

This interface includes a separate, small-strain linear elastic Tet4 solver. Each tetrahedron has constant stress. Results are in mm, N and MPa. The solver applies a constant traction with the entered total force across the selected exterior faces. The supplied material presets are illustrative. Use the desktop PyFEA build for its CAD meshing, native decks, large deformation and other analysis workflows.

## Tests

```sh
python -m unittest discover -s tests -v
```

# PyFEA Workbench for Streamlit

Run a linear static analysis in your browser. Choose a meshed bracket or cantilever, or upload a Tet4 or straight-sided Tet10 JSON mesh. Set a uniform isotropic material and a three-component force, then inspect displacements, von Mises stress and support reactions in an interactive 3D viewer. Download the results as CSV and JSON.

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

For Tet10, use ten IDs per element. Put the four corner IDs first, followed by the six midside IDs for edges `01`, `12`, `20`, `03`, `13`, `23`, where the digits are positions in the corner list. The midside nodes must be straight-edge midpoints. Include the midside IDs of fixed and loaded faces in their corresponding node sets. The viewer uses a triangulated exterior, and the solver uses quadratic displacements. The Tet10 stress export includes the stress tensor at the highest von Mises corner of each element. The equivalent stress shown is the corresponding corner value.

The workbench uses small-strain linear elasticity in mm, N and MPa and applies a constant traction with the entered total force across the selected exterior faces. Tet4 stress is constant within each element. Material presets are illustrative. The website allows up to 500 Tet10 elements. The PC worker accepts up to 2,000 Tet10 elements and 5,000 nodes, subject to the job size and solve time limits.

## Tests

```sh
python -m unittest discover -s tests -v
```

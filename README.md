# PyFEI

PyFEI provides browser and desktop interfaces for small, linear static finite-element analyses. Both workbenches use the same Tet4 solver and JSON mesh format. Try a bracket or cantilever, set a material and a steady force, and inspect displacement, stress and support reactions.

## Browser workbench

```sh
python -m pip install -r streamlit/requirements.txt
python -m streamlit run streamlit/streamlit_app.py
```

See the [Streamlit guide](streamlit/README.md) for input meshes, results and hosting instructions.

## Desktop workbench

```sh
python -m pip install -r desktop/requirements.txt
python desktop/PyFEI_Desktop.pyz
```

See the [desktop guide](desktop/README.md) for Tk setup, mesh controls, and exports.

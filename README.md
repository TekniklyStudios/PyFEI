# PyFEI

PyFEI provides browser and desktop interfaces for small, linear static finite-element analyses. Both workbenches support Tet4. The browser workbench also supports straight-sided Tet10. Try a bracket or cantilever, set a material and a steady force, and inspect displacement, stress and support reactions.

## Browser workbench

```sh
python -m pip install -r streamlit/requirements.txt
python -m streamlit run streamlit/streamlit_app.py
```

See the [Streamlit guide](streamlit/README.md) for input meshes, results and hosting instructions.

## Use your computer for solves

```sh
python -m pip install -r streamlit/requirements.txt
python compute/local_host.py
```

Open `http://127.0.0.1:8501`. **Your computer** uses the background compute worker. See the [compute setup](compute/README.md) to connect an existing Streamlit Community Cloud site through a private relay.

## Desktop workbench

```sh
python -m pip install -r desktop/requirements.txt
python desktop/PyFEI_Desktop.pyz
```

See the [desktop guide](desktop/README.md) for Tk setup, mesh controls, and exports.

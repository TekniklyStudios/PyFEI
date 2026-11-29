# PyFEI

PyFEI provides browser and desktop interfaces for small, linear static finite-element analyses. In the browser workbench, import an STL or STEP solid, generate a Tet4 or straight-sided Tet10 mesh, and select fixed and loaded surfaces. The built-in bracket and cantilever are ready to run with Tet4 or Tet10.

## Browser workbench

```sh
python -m pip install -r streamlit/requirements.txt
python -m streamlit run streamlit/streamlit_app.py
```

See the [Streamlit guide](streamlit/README.md) for CAD import, Gmsh setup, results, and hosting instructions.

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

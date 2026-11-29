# PyFEI Browser Workbench

Run small, linear static finite-element analyses in your browser. Start with a built-in model, mesh an STL or STEP solid, or open a tetrahedral mesh. Inspect how supports, force, gravity, pressure, or temperature affect the part.

[Run locally](#run-locally) · [Deploy the website](#deploy-on-streamlit-community-cloud) · [Workflow guide](WORKFLOW.md) · [Compute setup](../compute/README.md)

![Browser workbench showing a Tet10 bracket with a von Mises stress contour and playback controls](images/browser-results.webp)

## Run locally

With Python 3.13, run these commands from the repository root.

```sh
python -m pip install -r streamlit/requirements.txt
python -m streamlit run streamlit/streamlit_app.py
```

Open [the local workbench](http://127.0.0.1:8501/). The built-in examples are ready to run. To generate a mesh from CAD, install Gmsh and make its executable available on the `PATH` of the machine running Streamlit. [Gmsh downloads](https://gmsh.info/#Download)

To start the local website and background solver together, use `python compute/local_host.py` after installing the requirements. Open the same local address and select **Your computer**. [Local worker and optional remote relay](../compute/README.md)

## Your first analysis

1. Under **Analysis setup**, choose **Build a model → Example** and select **Bracket** or **Cantilever**. Both have supports and loads ready to use.
2. Select **Run analysis**. Use **View field** to switch between displacement, stress, and strain. Open **View geometry → Cross-section** to inspect the inside of the part with a filled or unfilled cutaway.
3. Play or scrub the result, then download the node CSV, stress CSV, or run JSON. Playback scales the applied conditions through a series of static snapshots.
4. Try **Validation presets** to compare the numerical result against a known equation. You can change the material and the load, temperatures, or shear strain used by the selected case.

The workflow guide covers CAD requirements, surface picking, mesh JSON, and result interpretation. [Full browser workflow](WORKFLOW.md) · [Mesh JSON example](WORKFLOW.md#use-a-mesh-json)

## Deploy on Streamlit Community Cloud

Create an app from `TekniklyStudios/PyFEI` on `main`, or select the corresponding branch in your fork.

| Setting | Value |
| --- | --- |
| Main file path | `streamlit/streamlit_app.py` |
| Python version | `3.13` |
| Python dependencies | `streamlit/requirements.txt` |
| System dependency | Root `packages.txt` installs Gmsh |

The hosted app runs analyses on its server by default. To offer **Your computer** on a hosted deployment, configure a relay and start the worker on the chosen computer. [Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Dependency files](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies#apt-get-dependencies) · [Relay setup](../compute/README.md#connect-an-existing-streamlit-community-cloud-site)

## Analysis limits

The browser models one connected solid with a uniform, isotropic, linear-elastic material and small strains. Material presets are illustrative. This workflow is suited to teaching examples, quick comparisons, and checking a model setup. [Modeling assumptions and numeric limits](WORKFLOW.md#modeling-assumptions-and-limits)

## Development

After installing the requirements, run the tests from the repository root. Install Gmsh to include CAD meshing tests.

```sh
cd streamlit
python -m unittest discover -s tests -v
```

[GNU GPL version 2](../LICENSE) · [Attribution](../NOTICE) · [Report an issue](https://github.com/TekniklyStudios/PyFEI/issues)

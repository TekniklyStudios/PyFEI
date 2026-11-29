# PyFEI

PyFEI is a finite-element workbench for exploring how parts deform under load. Start with a built-in bracket in the browser, mesh your own STL or STEP, or download the full **PyFEA Studio 7.60** desktop application for a broader set of analyses and controls.

**[Download PyFEA Studio 7.60](https://github.com/TekniklyStudios/PyFEI/releases/download/pyfea-studio-7.60/PyFEA_Studio_7_60_Documented.py)** · [Release notes and source](https://github.com/TekniklyStudios/PyFEI/releases/tag/pyfea-studio-7.60) · [Browser setup](#run-the-browser-workbench)

![PyFEI browser results with a 3D stress contour, load playback controls and support reaction metrics](docs/images/browser-results.webp)

## Choose a workbench

| Workbench | Use it for | What to open |
| --- | --- | --- |
| **PyFEA Studio 7.60** | The full desktop suite, including CAD and mesh preparation, Standard and Advanced controls in one viewer, and supported static, dynamic, modal, buckling, and steady heat workflows | [Single-file Python download](https://github.com/TekniklyStudios/PyFEI/releases/tag/pyfea-studio-7.60) |
| **PyFEI Browser** | Linear static Tet4 or straight-sided Tet10 analysis, CAD upload and meshing, force and environment loads, interactive contours, and result playback | [`streamlit/streamlit_app.py`](streamlit/streamlit_app.py) |
| **PyFEI Desktop** | A lightweight Tk workbench for built-in examples or a prepared Tet4 mesh | [`desktop/PyFEI_Desktop.pyz`](desktop/PyFEI_Desktop.pyz) |

## Run PyFEA Studio 7.60

Download `PyFEA_Studio_7_60_Documented.py` from the release. Open a terminal in the download folder and run it with Python 3.10 or newer. The launcher contains the application and extracts it on first use. Python and compatible runtime libraries are required. The launcher can set up its private dependency environment when needed.

```sh
python PyFEA_Studio_7_60_Documented.py
```

Run `python PyFEA_Studio_7_60_Documented.py --version` to check the version or use `python PyFEA_Studio_7_60_Documented.py --extract studio-source` to extract the embedded source. The [release notes](https://github.com/TekniklyStudios/PyFEI/releases/tag/pyfea-studio-7.60) include the checksums and the complete source archive.

## Run the browser workbench

From a checkout of this repository, use Python 3.13 for the documented setup.

```sh
python -m pip install -r streamlit/requirements.txt
python -m streamlit run streamlit/streamlit_app.py
```

Open [the local browser workbench](http://127.0.0.1:8501/). The built-in bracket and cantilever are ready to run. Install [Gmsh](https://gmsh.info/) to generate meshes from CAD. The [browser guide](streamlit/README.md) has CAD setup, supported mesh formats, and Streamlit Community Cloud instructions. If you deploy on Community Cloud, use `streamlit/streamlit_app.py` as the main file.

### From CAD to results

1. Choose **Upload CAD** and select a watertight STL or a STEP containing one closed solid. Set the source units for STL and choose an element size.
2. Click **Generate mesh**. Use **Locate a surface** in the viewer, then mark the **Fixed surfaces** and **Loaded surfaces**.
3. Choose a material, enter a force, and expand **Environment** to apply gravity, pressure, or a uniform temperature change. Select **Enable temperature change** to enter the stress-free reference temperature, specimen temperature, and linear expansion coefficient.
4. Click **Run analysis**. Inspect displacement or von Mises stress, play or scrub the 21 snapshots from zero to full load, and download nodal results, element stress, or a run summary. Playback shows the proportional response of the static solution.

![PyFEI Environment panel showing pressure and a temperature change from 20 °C to 80 °C](docs/images/browser-environment.webp)

The browser analyzes a single connected solid with small-strain, linear-elastic material behavior. Its temperature control models uniform thermal expansion or contraction. The browser uses that temperature as an input to the structural solve, with no heat-transfer equation to determine it. Start from the [browser guide](streamlit/README.md) for detailed solver and mesh limits.

### Run solves on your own computer

```sh
python compute/local_host.py
```

Open [the local workbench](http://127.0.0.1:8501/) and select **Your computer**. The worker runs the solve in the background, and the results appear in the same viewer. The [compute setup guide](compute/README.md) also covers connecting an existing Streamlit Community Cloud app through a private relay.

## Repository guide

| Path | Contents |
| --- | --- |
| [`streamlit/`](streamlit/) | Browser workbench, CAD meshing, shared Tet4 and Tet10 solvers, compute worker, and tests |
| [`compute/`](compute/) | Local launcher and optional private relay setup |
| [`desktop/`](desktop/) | Lightweight Tk app, its single-file `.pyz`, and build instructions |
| [`docs/images/`](docs/images/) | Screenshots captured from the workbench with included example models |

Run the browser and solver tests after installing the Streamlit requirements. Install Gmsh to include the CAD meshing tests.

```sh
cd streamlit
python -m unittest discover -s tests -v
```

For a reproducible bug report, include which workbench you opened, your Python version and operating system, the element type, and the shortest steps that reproduce the issue. The built-in examples are useful for sharing a case without uploading a private model. [Open an issue](https://github.com/TekniklyStudios/PyFEI/issues)

## Licensing

This repository and the PyFEA Studio 7.60 public build use the **GNU General Public License, version 2 only**. Optional external tools such as Gmsh are distributed under their respective licenses. [GPLv2 license](LICENSE) · [Copyright and attribution](NOTICE)

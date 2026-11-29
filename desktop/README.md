# PyFEI Tk Example Workbench

The lightweight Tk example runs a local window with the same small-strain linear-elastic
Tet4 solver as the Streamlit workspace. Choose a built-in bracket or cantilever,
or open a Tet4 mesh JSON with fixed and loaded faces already identified. The
workspace shows displacement, von Mises stress, and total support reactions.

For the full desktop application and single-file release, see the [PyFEA Studio 7.60 README](../studio/README.md).

From the repository root, with Python and Tkinter installed:

```sh
python -m pip install -r desktop/requirements.txt
python desktop/PyFEI_Desktop.pyz
```

On a Linux distribution that packages Tkinter separately, install its Tkinter
package for your Python version. The `.pyz` contains the app and shared solver.
With NumPy, SciPy and Tkinter installed, it can run from any folder. For source
development, keep `desktop/` and `streamlit/` together and run
`python desktop/pyfei_desktop.py`. Build the archive from source with
`python desktop/build_zipapp.py`.

The two demos fix the green end face and distribute the total global X, Y, and Z
force over the orange end face. Drag the model to rotate it. Switch between the
mesh, displacement magnitude, and von Mises stress in the viewer. The deformed
view shows its visual scale beneath the model. The field CSV uses zero-based
node and element indices and identifies each row's association and units.

The mesh JSON format is documented in the [browser modeling guide](../streamlit/WORKFLOW.md#use-a-mesh-json).
This desktop targets static displacement and stress exploration on a single
connected, homogeneous Tet4 mesh. Geometry must be meshed before import.

Run the display-independent smoke check:

```sh
python desktop/PyFEI_Desktop.pyz --smoke-test
```

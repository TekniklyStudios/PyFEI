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
3. In **Setup → Exterior**, pick **Surface** or **Triangle**. Click the model or use the dropdown to highlight the boundary in blue. Choose an assignment and click **Assign selection** to apply it. The same controls are available on examples and imported meshes through **Customize fixed and loaded surfaces**.
4. Set the material and load, then select **Run analysis**. The Tet10 option adds straight-edge midside nodes to the generated mesh.

The CAD path uses separately installed [Gmsh](https://gmsh.info/#Licensing) for meshing. Gmsh is distributed under its own GPL license. For the hosted app, the root `packages.txt` installs the Debian Gmsh program through [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies#apt-get-dependencies). For the local app, install Gmsh on `PATH` or install the official `gmsh` Python distribution in the interpreter that runs Streamlit. Geometry uploads are limited to 4 MiB and STL files to 20,000 triangles. Surface sheets, open STL files, and multi-solid assemblies require separate preparation.

## Upload an existing mesh JSON

Save the example below as `tetra.json`, select Tet4, and choose **Upload mesh JSON**. The mesh must be a single solid connected through shared faces. Mesh and CSV IDs are zero-based. With node sets alone, `fixed_nodes` and `load_nodes` must describe disjoint sets of complete exterior triangles. Browser selections use exact face IDs, so adjacent assignments can share nodes. The triangle chooser displays one-based numbers. The browser solver accepts up to 2 MiB, 5,000 nodes and 6,000 tetrahedra. Prepare meshes with a mesh generator that checks global intersections.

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

Expand **Environment** in **Analysis setup**. Earth, Mars, the Moon, and Neptune use 9.80665, 3.71, 1.62, and 11.15 m/s² along global −Z. **Custom** accepts an XYZ acceleration vector. Density controls the solid's weight and starts at the material preset's illustrative value. The Neptune choice is a reference gravitational acceleration. [NASA planetary fact sheet](https://nssdc.gsfc.nasa.gov/planetary/factsheet/) · [JPL physical parameters](https://ssd.jpl.nasa.gov/planets/phys_par.html)

**Pressure difference (kPa)** acts perpendicular to the chosen exterior faces. Positive pressure pushes inward and negative pressure pulls outward. Use **Choose separate pressure surfaces** to select faces or triangles independently of the applied force.

Enable **Temperature change**. In **Uniform solid**, enter a stress-free reference temperature and the temperature of the entire part. In **Selected faces**, assign specimen and reference temperatures to separate face sets. Faces carrying different temperatures cannot share nodes. The solver finds the steady field with constant isotropic conductivity, insulated unassigned boundaries, and no internal heat sources. The temperature varies linearly within each element for both element types. Mechanical displacement remains quadratic with Tet10. The expansion coefficient is in µm/(m·°C) and starts at the material preset's illustrative value. The fused silica preset uses properties representative of fused silica near room temperature. [Corning fused silica data](https://www.corning.com/media/worldwide/csm/documents/Semiconductor_Technologies_Solutions/Corning_HPFSWafer_DataSheet.pdf)

Gravity, pressure and thermal expansion affect the same solution as the XYZ force. Set all three force components to zero for an environment-only run. The **Run JSON** download records the environment used for the solve.

### Result contours and checks

**View field** shows total and X, Y, or Z displacement, von Mises stress, maximum principal stress, or equivalent elastic strain. The color scale and the low and high values refer to the selected view at 100%. Signed fields keep zero at the center of the color scale. The equivalent elastic strain shown in microstrain is von Mises stress divided by Young’s modulus for this isotropic elastic model. [Equivalent elastic strain definition](https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/ans_thry/thy_post12.html)

**Cross-section** offers a filled cutaway, an unfilled opening, and a thin slice. Set the plane and its position on the reference mesh. Use the second plane to remove the quadrant where the two cut sides overlap. The view keeps the remaining solid in 3D. Cut surfaces and outlines move with the material during replay. Stress and strain use the owning element’s values. **Display units** changes the viewer and result readouts between metric and US customary. Inputs and file exports use their labeled units.

Playback scales the prescribed conditions from 0% to 100% through 21 static snapshots. **Material strength check** compares the full result to a supplied limit. Use von Mises stress with an appropriate yield strength or maximum principal stress with an appropriate tensile strength. An exceeded limit leaves the elastic results available for diagnosis.

### Analytical validation presets

Select **Validation presets** to load a bar under tension, cantilever beam, uniaxial stress, free thermal expansion, fully restrained uniaxial expansion, pure shear, or Poisson contraction. Choose a material or enter Young’s modulus and Poisson’s ratio. Each case exposes its axial or tip force, temperature and expansion coefficient, or applied shear strain as appropriate. Open **\* About this test** for the purpose and limitations. The comparison table uses the values from the accepted solve.

## Tests

```sh
python -m unittest discover -s tests -v
```

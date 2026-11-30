# Browser workflow guide

[Browser setup](README.md) · [Compute setup](../compute/README.md)

## Import and mesh a solid

1. Under **Mesh source**, select **Upload CAD**. Use a watertight STL or a STEP file containing one closed solid (`.step` or `.stp`). Choose the source units for STL. The CAD importer converts STEP coordinates to millimeters.
2. Choose a target element size and select **Generate mesh**. With STL, the size controls the interior and the original surface triangles stay in place. If the element count stops decreasing, use a coarser STL export or try STEP. **Tet10** adds straight-edge midside nodes.
3. In **Setup → Exterior**, choose **Surface** or **Triangle**. Click the 3D model or select a boundary in the dropdown. The selection highlights in blue. Choose a destination under **Assign to**, then click **Assign selection**. Assignment lists let you review or remove boundaries.
4. Add a fixed support and choose a material. Assign a loaded boundary when you enter a nonzero force. Set all force components to zero for an environment-only run.

The same picker works on built-in examples and uploaded meshes through **Customize fixed and loaded surfaces**. The CAD import uses a separate Gmsh installation. Open shells, surface sheets, and assemblies need preparation as a single closed solid. [Gmsh licensing](https://gmsh.info/#Licensing)

## Set environment loads

Open **Environment** in **Analysis setup**. Gravity, pressure, and thermal expansion contribute to the same solution as the XYZ force.

- **Gravity** starts with a preset density you can edit. Earth, Mars, the Moon, and Neptune use 9.80665, 3.71, 1.62, and 11.15 m/s² along global −Z. **Custom** takes an XYZ vector. Neptune's value is a reference acceleration. [NASA planetary fact sheet](https://nssdc.gsfc.nasa.gov/planetary/factsheet/) · [JPL physical parameters](https://ssd.jpl.nasa.gov/planets/phys_par.html)
- **Pressure difference** acts normal to the chosen faces. A positive value pushes inward. A negative value pulls outward. Enable **Choose separate pressure surfaces** to apply pressure independently of the force boundary.
- **Temperature change** supports uniform heating or cooling of the solid. In **Selected faces**, assign specimen and reference temperatures to separate face sets. Faces at different temperatures cannot share nodes. The solver calculates a steady temperature field with constant isotropic conductivity, insulated unassigned boundaries, and no internal heat sources. Temperature varies linearly within each element for either element order. Mechanical displacement remains quadratic for Tet10. The expansion coefficient is in µm/(m·°C). [Fused silica material data](https://www.corning.com/media/worldwide/csm/documents/Semiconductor_Technologies_Solutions/Corning_HPFSWafer_DataSheet.pdf)

![Environment controls with pressure, specimen temperature, and reference temperature](images/browser-environment.webp)

## Inspect and export results

- **View field** shows total and directional displacement, von Mises stress, maximum principal stress, or equivalent elastic strain. The legend and numerical extrema correspond to the chosen view at 100% load. Signed fields put zero in the center of the color scale. Equivalent elastic strain is von Mises stress divided by Young's modulus for this material model. [Equivalent elastic strain definition](https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/ans_thry/thy_post12.html)
- **Cross-section** offers a filled cutaway, an unfilled opening, and a thin slice. Set a plane axis and position. Use a second plane to remove the quadrant where the two cut sides overlap. Cut surfaces and edges follow the part during playback. The stress and strain values come from the element at each plotted face.
- **Playback** scales the prescribed conditions from 0% to 100% over 21 static snapshots. **Display units** changes the viewer and result readouts between metric and US customary units. Inputs and exports use the units shown on their labels or fields.
- **Material strength check** compares the full-load result with a limit you supply. Choose von Mises stress for an appropriate yield strength or maximum principal stress for an appropriate tensile strength. The linear-elastic solver can flag a limit exceedance. Assess yielding or fracture with an appropriate model before relying on results beyond the limit.
- **Node CSV**, **Stress CSV**, and **Run JSON** save displacements, element stress and strain, and run inputs and summary metrics. Tet10 stress export reports the stress tensor at the highest von Mises corner of each element. The maximum principal stress column reports the highest principal stress separately.

## Compare against known solutions

Choose **Validation presets** for bar tension, cantilever bending, uniaxial stress, free thermal expansion, fully restrained uniaxial expansion, pure shear, or Poisson contraction. Each preset shows the governing equation and a comparison table after the solve. Change the material or enter Young's modulus and Poisson's ratio, then edit the case's force, temperatures, expansion coefficient, or shear strain as applicable. Open **\* About this test** for its assumptions and interpretation.

## Use a mesh JSON

Save this example as `tetra.json`, select **Tet4**, and choose **Upload mesh JSON**. The mesh must be connected through shared faces. Coordinates use millimeters. Mesh and CSV indices are zero-based.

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

With node sets alone, `fixed_nodes` and `load_nodes` must describe disjoint groups of complete exterior triangles. In the browser, exact face assignments can share edge nodes. The triangle chooser displays one-based numbers.

For **Tet10**, list the four corner IDs first. Append the six midside IDs in edge order `01`, `12`, `20`, `03`, `13`, `23`. The digits denote positions in the corner list. Place midside nodes at the straight-edge midpoints and include them in all applicable boundary node sets. Use a mesh generator that checks global intersections.

## Modeling assumptions and limits

The solver applies the total force as a constant traction over the selected exterior faces. Tet4 reports one stress tensor per element, using the element’s average temperature for face-prescribed heating. Tet10 evaluates stress at element corners for the reported peaks. Check how stresses, reactions, and displacements change as you refine the mesh.

| Resource | Limit |
| --- | --- |
| CAD upload | 4 MiB, with up to 20,000 surface triangles for STL |
| Mesh JSON | 2 MiB |
| Elements | 6,000 Tet4, 500 Tet10 in **Website** mode, or 2,000 Tet10 with the PC worker |
| Mesh nodes | 5,000 |
| PC worker | 2 MiB per job and up to 60 seconds per solve |

If a model exceeds a limit, try a coarser mesh or the PC worker where applicable. If meshing fails on STL or STEP, first confirm the file contains one closed solid. [Worker setup and result handling](../compute/README.md)

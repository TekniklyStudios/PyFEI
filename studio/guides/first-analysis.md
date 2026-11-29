# First analysis in PyFEA Studio 7.60

[Studio overview and download](../README.md)

## Run the included bracket

1. Launch Studio and choose **Examples → L-bracket**. It opens a prepared model with its mesh, material, load, and support.
2. Open **Setup → Review my experiment…** to inspect the assignments. Select rows to see where each assignment acts on the model.
3. Choose **Run → Run simulation**. When it finishes, open **Results → Results overview**. Inspect displacement, stress, and support reactions before opening graphs or exporting.
4. Use **View → Cross-section** to inspect the interior. Choose **Thin slice** or **Cutaway**, then change the plane and its position. Use **Show whole part** to return to the exterior.

![Von Mises stress contour in megapascals from the bundled Tet4 bracket analysis](../images/studio-bracket-results.webp)

## Set up your own model

| Step | What to do |
| --- | --- |
| Shape and mesh | Choose **File → Open model / assembly…**. For STL, confirm the units and displayed dimensions. For an STL or STEP preview, choose **Model → Build simulation mesh**. Review **Model → Measure element quality…** before using the mesh. |
| Materials | Assign a material to each body. Check the properties and units for your actual part and conditions. |
| Loads and supports | Use **Select** above the viewer, then click the relevant surface. A selected patch appears cyan. Use the **Loads** menu to apply a force or pressure, or to add a support or prescribed motion to the selected patch. |
| Run | Review the analysis settings, load sequence, and restraints before starting. For assemblies, confirm the connections between parts. |
| Results | Inspect deformation, stress, and available force balances. Check the actual deformation scale before interpreting the picture. Use **Results → Export results…** for output. |

**File → Save project…** saves the reusable setup. Save results separately with **Export results…**. After a geometry change or remesh, use **Model → Review mesh changes…** and check transferred assignments before running again.

## Verify a run

- **Simulation will not start.** Read the run message and check the material, boundary assignments, element type, and selected physics. Use **File → Advanced controls…** when you need more granular settings in the same viewer.
- **A dynamic solve makes slow progress.** Check the accepted physical time and the latest attempt in the live diagnostics. Review the step limit and physical time step together. Use **Run → Cancel task** to stop a run safely.
- **Peak stress changes with the mesh.** Compare results at the same physical load or accepted time on a refined mesh. Use **Results → Check result reliability…** for the built-in comparison workflow.

If the graphical window cannot start, use the terminal to check the installation or run the packaged bracket without a viewer.

```sh
python PyFEA_Studio_7_60_Documented.py --diagnose
python PyFEA_Studio_7_60_Documented.py --example workbench_bracket --no-preview --output bracket-results
```

For advanced analysis and assembly instructions, see the bundled manuals listed in the [Studio README](../README.md#source-guides-and-verification).

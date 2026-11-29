# PyFEA Studio 7.60

The full desktop workbench for finite-element analysis. Import parts and assemblies, build and inspect meshes, set up an analysis, and review results in a single 3D workbench. **Standard** uses guided controls, while **Advanced** exposes more detail for the same model and viewer.

**[Download the single-file Python launcher][launcher]** · [First analysis](guides/first-analysis.md) · [Release notes and checksums][release]

![PyFEA Studio 7.60 Standard controls showing the built-in bracket, downward load arrows, and a cross-section plane in the Run step](images/studio-workbench.webp)

## Download and run

Use **64-bit Python 3.10 or newer** and a compatible graphical runtime. Download `PyFEA_Studio_7_60_Documented.py` and run this command in the download folder.

```sh
python PyFEA_Studio_7_60_Documented.py
```

If Windows uses the Python Launcher, run `py -3 PyFEA_Studio_7_60_Documented.py`. Studio extracts its bundled source on first use and can install compatible Python dependencies into a private environment. Keep internet access available for that first dependency setup. `--no-install` uses the libraries already available on your machine.

For your first run, choose **Examples → L-bracket**, review the loaded setup, and select **Run → Run simulation**. The [first-analysis guide](guides/first-analysis.md) covers that example and the steps for importing your own part.

## What Studio supports

| Area | Workflows |
| --- | --- |
| Geometry and mesh | STL and STEP import, supported volume-mesh import, Tet4 and Tet10 meshing, assembly placement, and mesh quality and repair review |
| Analysis | Guided mechanics and supported static, dynamic, modal, buckling, and steady-heat workflows. Supported material, element, and boundary combinations depend on the selected analysis. |
| Results | Deformation and stress, accepted-frame playback, cross-sections and cutaways, graphs, and export |
| Decks and automation | Supported CalculiX-style input cards, headless examples, a searchable command catalog, and project files |

## Source, guides, and verification

The launcher contains the application and its documentation. To read the bundled guides, download the source archive or extract it with `--extract`. [Source archive][source]

```sh
python PyFEA_Studio_7_60_Documented.py --version
python PyFEA_Studio_7_60_Documented.py --extract studio-source
```

- `PUBLIC_BUILD_7_60.md` covers the public package and source attribution.
- `MASTER_7_60.txt` and `RUN_SAFEGUARDS_7_60.txt` describe the shared viewer, run checks, and progress reporting.
- `RESULTS26.md`, `MESH_QUALITY26.md`, and `ASSEMBLY26.md` cover specific workflows. Use the 7.60 notes for current controls when older guides differ.
- `DEVELOPER_GUIDE_7_60.md` covers the code, interfaces, and numerical assumptions.

The GitHub download is a **prerelease**. Verification for these exact assets covered reproducible packaging, 158 focused tests, and the headless cantilever and 3D bracket examples. Consult the [release notes][release] for the verification scope and checksums.

The full Studio release uses [GPLv2](../LICENSE). Its source archive includes CalculiX attribution and notices for external tools. [Repository homepage](../README.md) · [Browser workbench documentation](../streamlit/README.md)

[launcher]: https://github.com/TekniklyStudios/PyFEI/releases/download/pyfea-studio-7.60/PyFEA_Studio_7_60_Documented.py
[source]: https://github.com/TekniklyStudios/PyFEI/releases/download/pyfea-studio-7.60/PyFEA_Studio_7_60_Documented_Source.zip
[release]: https://github.com/TekniklyStudios/PyFEI/releases/tag/pyfea-studio-7.60

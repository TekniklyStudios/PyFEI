# Contributing to PyFEI

## Find the right starting point

- **PyFEI Browser Workbench** lives in `streamlit/`. Follow its setup and test instructions. [Browser README](streamlit/README.md)
- **PyFEA Studio 7.60** ships as a single-file launcher and a matching source archive. The release includes instructions to extract and rebuild it. [Studio README](studio/README.md)
- **Local compute** uses a worker and either a local queue or an optional relay. [Compute setup](compute/README.md)

## Report an issue

Include the workbench name, your operating system and Python version, the Studio build or browser commit if available, and the steps to reproduce the issue. For an analysis issue, include the element type, boundary conditions, and the exact error or unexpected result. Use a built-in example or a shareable minimal mesh when possible. [Open an issue](https://github.com/TekniklyStudios/PyFEI/issues/new)

For a pull request, explain the user-visible change and include the checks you ran. Use the [GPLv2 license](LICENSE) and preserve [attribution](NOTICE) for any material you add.

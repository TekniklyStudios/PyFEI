"""Run the PyFEI Tet4 workspace in a native window."""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import csv
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np


def _add_solver_folder() -> None:
    if importlib.util.find_spec("pyfea_solver") is not None:
        return
    project = Path(__file__).resolve().parent.parent
    for directory in (project / "streamlit", project):
        if (directory / "pyfea_solver.py").is_file():
            sys.path.insert(0, str(directory))
            return
    raise SystemExit("Keep the desktop and Streamlit folders together in the repository.")


_add_solver_folder()
from pyfea_solver import MAX_UPLOAD_BYTES, STRESS_COMPONENTS, Mesh, Result, load_mesh, make_demo, solve


BACKGROUND = "#edf2f7"
PANEL = "#ffffff"
INK = "#13273b"
MUTED = "#486178"
VIEW_BACKGROUND = "#f4f7fb"
ACCENT = "#0c607c"
SUPPORT = "#1b795c"
LOAD = "#c75a1d"
PALETTE = np.array([
    [34, 51, 121], [36, 124, 167], [36, 160, 147], [157, 186, 55], [236, 169, 40],
])


def _projection(points: np.ndarray, azimuth: float, elevation: float) -> np.ndarray:
    sin_a, cos_a = math.sin(azimuth), math.cos(azimuth)
    sin_e, cos_e = math.sin(elevation), math.cos(elevation)
    horizontal = np.array([cos_a, sin_a, 0])
    vertical = np.array([-sin_a * sin_e, cos_a * sin_e, cos_e])
    camera = np.cross(horizontal, vertical)
    return (points - points.mean(axis=0)) @ np.stack((horizontal, vertical, camera), axis=1)


def _colors(values: np.ndarray, maximum: float) -> list[str]:
    normalized = np.zeros_like(values) if maximum <= 0 else np.clip(values / maximum, 0, 1)
    proportion = normalized * (len(PALETTE) - 1)
    lower = np.minimum(proportion.astype(int), len(PALETTE) - 2)
    weight = (proportion - lower)[:, None]
    rgb = (PALETTE[lower] * (1 - weight) + PALETTE[lower + 1] * weight).astype(int)
    return ["#%02x%02x%02x" % tuple(color) for color in rgb]


def _write_fields(path: Path, mesh: Mesh, result: Result) -> None:
    """Write nodal displacement rows and constant element stress rows."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "association", "index", "x_mm", "y_mm", "z_mm",
            "ux_mm", "uy_mm", "uz_mm", "von_mises_mpa",
            *[f"stress_{component}_mpa" for component in STRESS_COMPONENTS],
        ])
        for index, (point, displacement) in enumerate(zip(mesh.nodes, result.displacement_mm)):
            writer.writerow(["node", index, *point, *displacement, *([""] * 7)])
        centers = mesh.nodes[mesh.tetrahedra].mean(axis=1)
        for index, (center, vm, stress) in enumerate(zip(centers, result.von_mises_mpa, result.stress_mpa)):
            writer.writerow(["element", index, *center, "", "", "", vm, *stress])


def _launch_gui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    class Workspace:
        def __init__(self, root: tk.Tk):
            self.root = root
            root.title("PyFEI | Desktop")
            root.geometry("1160x780")
            root.minsize(930, 660)
            root.configure(background=BACKGROUND)
            root.columnconfigure(0, weight=1)
            root.rowconfigure(1, weight=1)
            root.protocol("WM_DELETE_WINDOW", self.close)

            self.mesh = make_demo()
            self.imported_mesh: Mesh | None = None
            self.result: Result | None = None
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pyfei-solve")
            self.future: Future | None = None
            self.camera = (math.radians(28), math.radians(20))
            self.pointer = None
            self.redraw_after = None
            self.model_name = tk.StringVar(value="Bracket")
            self.refinement = tk.StringVar(value="2")
            self.young = tk.StringVar(value="69000")
            self.poisson = tk.StringVar(value="0.33")
            self.force = [tk.StringVar(value=n) for n in ("0", "0", "-150")]
            self.field = tk.StringVar(value="Mesh")
            self.show_deformed = tk.BooleanVar(value=False)
            self.status = tk.StringVar()
            self.mesh_info = tk.StringVar()
            self.field_info = tk.StringVar()
            self.loading_controls = []
            self.configure_styles()
            self.build()
            self.set_mesh(self.mesh)
            for value in (self.young, self.poisson, *self.force):
                value.trace_add("write", self.invalidate)

        def configure_styles(self):
            style = ttk.Style(self.root)
            if "clam" in style.theme_names():
                style.theme_use("clam")
            style.configure(".", background=BACKGROUND, foreground=INK, font=("Segoe UI", 10))
            style.configure("TFrame", background=BACKGROUND)
            style.configure("Panel.TFrame", background=PANEL)
            style.configure("Panel.TLabel", background=PANEL)
            style.configure("Panel.TCheckbutton", background=PANEL)
            style.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
            style.configure("Brand.TLabel", font=("Segoe UI", 23, "bold"))
            style.configure("Section.TLabel", background=PANEL, font=("Segoe UI", 12, "bold"))
            style.configure("TButton", padding=(10, 6))
            style.configure("Primary.TButton", background=ACCENT, foreground="#ffffff", padding=(10, 8))
            style.map("Primary.TButton", background=[("disabled", "#647b87"), ("active", "#104861")])
            style.configure("Treeview", background=PANEL, fieldbackground=PANEL, rowheight=26)
            style.configure("Treeview.Heading", background=BACKGROUND, foreground=INK)

        def build(self):
            header = ttk.Frame(self.root, padding=(22, 18, 22, 8))
            header.grid(row=0, column=0, sticky="ew")
            header.columnconfigure(1, weight=1)
            ttk.Label(header, text="PyFEI Desktop", style="Brand.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Label(header, text="Linear static · Tet4").grid(row=0, column=1, sticky="e")

            page = ttk.Frame(self.root, padding=(22, 4, 22, 8))
            page.grid(row=1, column=0, sticky="nsew")
            page.columnconfigure(1, weight=1)
            page.rowconfigure(0, weight=1)
            controls = ttk.Frame(page, padding=16, style="Panel.TFrame")
            controls.grid(row=0, column=0, sticky="ns", padx=(0, 14))
            controls.columnconfigure(0, weight=1)
            controls.columnconfigure(1, weight=1)
            self.section(controls, "Model", 0)
            sample = ttk.Combobox(
                controls, state="readonly", textvariable=self.model_name,
                values=("Bracket", "Cantilever", "Imported mesh"), width=16,
            )
            sample.grid(row=1, column=0, sticky="ew", padx=(0, 6))
            sample.bind("<<ComboboxSelected>>", self.select_demo)
            detail = ttk.Combobox(
                controls, state="readonly", textvariable=self.refinement, values=("1", "2", "3"), width=5,
            )
            detail.grid(row=1, column=1, sticky="ew")
            detail.bind("<<ComboboxSelected>>", self.set_refinement)
            self.loading_controls.extend([(sample, "readonly"), (detail, "readonly")])
            ttk.Label(controls, text="Demo shape / refinement", style="Muted.TLabel").grid(
                row=2, column=0, columnspan=2, sticky="w", pady=(3, 9),
            )
            self.button(controls, "Open mesh JSON", self.open_mesh, row=3, is_input=True)
            self.section(controls, "Material", 4)
            self.entry(controls, "Young’s modulus (MPa)", self.young, 5)
            self.entry(controls, "Poisson’s ratio", self.poisson, 6)
            self.section(controls, "Total force (N)", 7)
            for offset, (axis, value) in enumerate(zip("XYZ", self.force), start=8):
                self.entry(controls, f"Global {axis}", value, offset)
            self.button(controls, "Run analysis", self.run, row=11, is_input=True, primary=True)
            self.export_button = self.button(controls, "Export field CSV", self.export, row=12)
            self.summary = ttk.Treeview(controls, columns=("quantity", "value"), show="headings", height=4)
            self.summary.heading("quantity", text="Results")
            self.summary.heading("value", text="Value")
            self.summary.column("quantity", width=155, stretch=True)
            self.summary.column("value", width=105, anchor="e", stretch=True)
            self.summary.grid(row=13, column=0, columnspan=2, sticky="ew", pady=(14, 0))

            viewer = ttk.Frame(page, padding=12, style="Panel.TFrame")
            viewer.grid(row=0, column=1, sticky="nsew")
            viewer.columnconfigure(0, weight=1)
            viewer.rowconfigure(2, weight=1)
            ttk.Label(viewer, textvariable=self.mesh_info, style="Section.TLabel").grid(
                row=0, column=0, sticky="w", pady=(0, 6),
            )
            toolbar = ttk.Frame(viewer, style="Panel.TFrame")
            toolbar.grid(row=1, column=0, sticky="ew", pady=(0, 8))
            field = ttk.Combobox(
                toolbar, state="readonly", width=18, textvariable=self.field,
                values=("Mesh", "Displacement", "von Mises stress"),
            )
            field.pack(side="left", padx=(0, 8))
            field.bind("<<ComboboxSelected>>", lambda _event: self.draw())
            ttk.Checkbutton(
                toolbar, text="Deformed shape", variable=self.show_deformed,
                command=self.draw, style="Panel.TCheckbutton",
            ).pack(side="left")
            ttk.Button(toolbar, text="Reset view", command=self.reset_view).pack(side="right")
            self.canvas = tk.Canvas(viewer, background=VIEW_BACKGROUND, highlightthickness=0)
            self.canvas.grid(row=2, column=0, sticky="nsew")
            self.canvas.bind("<Configure>", self.schedule_draw)
            self.canvas.bind("<ButtonPress-1>", self.drag_start)
            self.canvas.bind("<B1-Motion>", self.drag)
            ttk.Label(viewer, textvariable=self.field_info, style="Muted.TLabel").grid(
                row=3, column=0, sticky="w", pady=(8, 0),
            )
            ttk.Label(self.root, textvariable=self.status, padding=(22, 1, 22, 12)).grid(
                row=2, column=0, sticky="ew",
            )

        def section(self, frame, title, row):
            ttk.Label(frame, text=title, style="Section.TLabel").grid(
                row=row, column=0, columnspan=2, sticky="w", pady=(12 if row else 0, 5),
            )

        def entry(self, frame, label, variable, row):
            ttk.Label(frame, text=label, style="Panel.TLabel").grid(row=row, column=0, sticky="w", pady=3)
            field = ttk.Entry(frame, textvariable=variable, width=11)
            field.grid(row=row, column=1, sticky="ew", pady=3)
            self.loading_controls.append((field, "normal"))

        def button(self, frame, label, command, *, row, is_input=False, primary=False):
            button = ttk.Button(frame, text=label, command=command,
                                style="Primary.TButton" if primary else "TButton")
            button.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(9, 0))
            if is_input:
                self.loading_controls.append((button, "normal"))
            return button

        def set_mesh(self, mesh):
            self.mesh = mesh
            self.mesh_info.set(f"{mesh.name}   ·   {len(mesh.nodes):,} nodes   ·   {len(mesh.tetrahedra):,} Tet4")
            self.invalidate()
            self.status.set("Ready to solve.")
            self.draw()

        def invalidate(self, *_):
            self.result = None
            self.field.set("Mesh")
            self.show_deformed.set(False)
            self.export_button.state(["disabled"])
            self.summary.delete(*self.summary.get_children())
            self.status.set("Run analysis to update results.")
            self.schedule_draw()

        def select_demo(self, _event):
            name = self.model_name.get()
            if name == "Imported mesh":
                if self.imported_mesh is None:
                    self.open_mesh()
                else:
                    self.set_mesh(self.imported_mesh)
                return
            self.set_mesh(make_demo(name, int(self.refinement.get())))

        def set_refinement(self, event):
            if self.model_name.get() != "Imported mesh":
                self.select_demo(event)

        def restore_model_selection(self):
            name = "Imported mesh" if self.mesh is self.imported_mesh else self.mesh.name
            self.model_name.set(name)

        def open_mesh(self):
            path = filedialog.askopenfilename(
                parent=self.root, title="Open Tet4 mesh JSON", filetypes=(("JSON mesh", "*.json"),),
            )
            if not path:
                self.restore_model_selection()
                return
            try:
                with Path(path).open("rb") as stream:
                    mesh = load_mesh(stream.read(MAX_UPLOAD_BYTES + 1))
            except (OSError, ValueError) as error:
                messagebox.showerror("Mesh import", str(error), parent=self.root)
                self.restore_model_selection()
                return
            self.model_name.set("Imported mesh")
            self.imported_mesh = mesh
            self.set_mesh(mesh)

        def run(self):
            try:
                material = (float(self.young.get()), float(self.poisson.get()))
                force = [float(axis.get()) for axis in self.force]
            except ValueError:
                messagebox.showerror("Analysis input", "Enter numbers for material properties and force.", parent=self.root)
                return
            for widget, _ in self.loading_controls:
                widget.configure(state="disabled")
            self.status.set("Solving the linear static system…")
            self.future = self.executor.submit(solve, self.mesh, *material, force)
            self.root.after(40, self.poll)

        def poll(self):
            if self.future is None:
                return
            if not self.future.done():
                self.root.after(40, self.poll)
                return
            future, self.future = self.future, None
            for widget, state in self.loading_controls:
                widget.configure(state=state)
            try:
                self.result = future.result()
            except (ValueError, RuntimeError) as error:
                self.status.set("Analysis stopped.")
                messagebox.showerror("Analysis", str(error), parent=self.root)
                return
            self.summary.delete(*self.summary.get_children())
            result = self.result
            for label, value in (
                ("Max. displacement", f"{result.max_displacement_mm:.5g} mm"),
                ("Max. von Mises", f"{result.max_von_mises_mpa:.5g} MPa"),
                ("Support reaction", "(" + ", ".join(f"{v:.4g}" for v in result.reaction_n) + ") N"),
                ("Free DOF residual", f"{result.residual_n:.3g} N"),
            ):
                self.summary.insert("", "end", values=(label, value))
            self.export_button.state(["!disabled"])
            self.field.set("von Mises stress")
            self.status.set("Analysis complete. Reaction components are ordered X, Y, Z.")
            self.draw()

        def export(self):
            if self.result is None:
                return
            name = filedialog.asksaveasfilename(
                parent=self.root, title="Export fields", defaultextension=".csv",
                initialfile="pyfei_fields.csv", filetypes=(("CSV table", "*.csv"),),
            )
            if not name:
                return
            try:
                _write_fields(Path(name), self.mesh, self.result)
            except OSError as error:
                messagebox.showerror("Export results", str(error), parent=self.root)
                return
            self.status.set(f"Exported {Path(name).name}.")

        def reset_view(self):
            self.camera = (math.radians(28), math.radians(20))
            self.draw()

        def drag_start(self, event):
            self.pointer = (event.x, event.y)

        def drag(self, event):
            if self.pointer is None:
                return
            x, y = self.pointer
            azimuth, elevation = self.camera
            self.camera = (
                azimuth + (event.x - x) * 0.01,
                max(-1.5, min(1.5, elevation + (event.y - y) * 0.01)),
            )
            self.pointer = (event.x, event.y)
            self.schedule_draw()

        def schedule_draw(self, _event=None):
            if self.redraw_after is not None:
                self.root.after_cancel(self.redraw_after)
            self.redraw_after = self.root.after(32, self.draw)

        def draw(self):
            if self.redraw_after is not None:
                self.root.after_cancel(self.redraw_after)
                self.redraw_after = None
            width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
            if min(width, height) < 25:
                return
            mesh, result = self.mesh, self.result
            faces = mesh.boundary_faces
            field = self.field.get() if result is not None else "Mesh"
            scale = 0.0
            points = mesh.nodes
            if result is not None and self.show_deformed.get() and result.max_displacement_mm > 0:
                scale = 0.1 * float(np.ptp(mesh.nodes, axis=0).max()) / result.max_displacement_mm
                points = points + scale * result.displacement_mm
            projected = _projection(points, *self.camera)
            extents = np.maximum(np.ptp(projected[:, :2], axis=0), 1e-12)
            margin = 54
            zoom = min(max(width - 2 * margin, 1) / extents[0], max(height - 2 * margin, 1) / extents[1])
            center = (projected[:, :2].max(axis=0) + projected[:, :2].min(axis=0)) / 2
            screen = (projected[:, :2] - center) * [zoom, -zoom] + [width / 2, height / 2]
            self.canvas.delete("all")
            order = np.argsort(projected[faces, 2].mean(axis=1))
            subtitle = "Green fixed surface  ·  Orange loaded surface  ·  Drag to rotate"
            outline = "#d8e3ed"
            if field == "Mesh":
                fix_mask = np.isin(faces, mesh.fixed_nodes).all(axis=1)
                load_mask = np.isin(faces, mesh.load_nodes).all(axis=1)
                colors = np.where(fix_mask, SUPPORT, np.where(load_mask, LOAD, "#708ba4"))
            else:
                if field == "Displacement":
                    values = np.linalg.norm(result.displacement_mm, axis=1)[faces].mean(axis=1)
                    maximum, unit = result.max_displacement_mm, "mm"
                else:
                    values = result.von_mises_mpa[mesh.boundary_cells]
                    maximum, unit = result.max_von_mises_mpa, "MPa"
                colors = _colors(values, maximum)
                outline = ""
                subtitle = f"Color scale 0 to {maximum:.5g} {unit}  ·  Drag to rotate"
                legend = np.linspace(0, maximum, 70)
                for index, color in enumerate(_colors(legend, maximum)):
                    self.canvas.create_rectangle(18 + 3 * index, height - 24,
                                                 21 + 3 * index, height - 17, fill=color, outline="")
            for i in order:
                self.canvas.create_polygon(*screen[faces[i]].ravel().tolist(), fill=colors[i], outline=outline)
            if scale:
                subtitle += f"  ·  Deformation ×{scale:.3g}"
            self.field_info.set(subtitle)

        def close(self):
            self.executor.shutdown(wait=False, cancel_futures=True)
            self.root.destroy()

    root = tk.Tk()
    Workspace(root)
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Check both demos without opening a window.")
    args = parser.parse_args()
    if args.smoke_test:
        for name in ("Bracket", "Cantilever"):
            mesh = make_demo(name)
            result = solve(mesh, 69_000, 0.33, [0, 0, -150])
            np.testing.assert_allclose(result.reaction_n, [0, 0, 150], atol=1e-7)
            assert np.isfinite(_projection(mesh.nodes, 0.45, 0.3)).all()
            print(f"{name} | {len(mesh.tetrahedra)} elements | {result.max_displacement_mm:.6g} mm")
        return
    _launch_gui()


if __name__ == "__main__":
    main()

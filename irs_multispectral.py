import sys
import glob
import os
import re
import json
import traceback
import numpy as np
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QSlider, QFileDialog,
                             QRadioButton, QButtonGroup, QLabel, QSplitter,
                             QMessageBox, QProgressDialog, QLineEdit, QComboBox,
                             QCheckBox)
from PyQt5.QtCore import Qt, QTimer
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, ScalarFormatter

# --- Physical Constants for Planck Inversion ---
C1 = 1.191042e-5
C2 = 1.4387752


def radiance_to_bt(radiance, wavenumber):
    """Converts MTG IRS Radiances (mW/m2/sr/cm-1) to Brightness Temperature (K)."""
    rad_safe = np.maximum(radiance, 1e-10)
    return (C2 * wavenumber) / np.log(1.0 + (C1 * (wavenumber ** 3) / rad_safe))


class IRSViewer(QMainWindow):
    def on_spec_click(self, event):
        valid_axes = [self.ax_spec]
        if hasattr(self, 'ax_spec_twin') and self.ax_spec_twin is not None:
            valid_axes.append(self.ax_spec_twin)

        if event.inaxes not in valid_axes or event.xdata is None or self.wavenumber_array is None:
            return

        clicked_x = event.xdata
        if self.btn_wl.isChecked():
            target_wn = 10000.0 / clicked_x
        else:
            target_wn = clicked_x

        idx = int(np.abs(self.wavenumber_array - target_wn).argmin())

        if self.combo_mode.currentText() == "RGB Composite":
            rgb_target = self.rgb_target_group.checkedId()
            mapping = {
                10: ('R', 0), 11: ('R', 1),
                20: ('G', 0), 21: ('G', 1),
                30: ('B', 0), 31: ('B', 1)
            }
            if rgb_target in mapping:
                gun, slot = mapping[rgb_target]
                self.rgb_indices[gun][slot] = idx
                self._set_custom_recipe()
                self._refresh_rgb_boxes()
                self.draw_map()
                self.update_spectrum()
                self.update_weighting_function()
        else:
            target = self.target_group.checkedId()
            if target == 1:
                self.slider_ch1.setValue(idx)
            elif target == 2:
                self.slider_ch2.setValue(idx)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MTG IRS Level 1b Viewer - Dual-Band PC & WMO RGBs")
        self.resize(1500, 950)

        # State Variables
        self.datasets = []
        self.wavenumber_array = None
        self.n_lwir = 0
        self.has_mwir = False

        self.selected_points = []

        self.wf_data = None
        self.p_grid = None

        self.g_ev_lwir = None
        self.mean_rad_lwir = None
        self.g_ev_mwir = None
        self.mean_rad_mwir = None

        # RGB State: [plus_idx, minus_idx] for each gun
        self.rgb_indices = {'R': [0, None], 'G': [0, None], 'B': [0, None]}
        self.valid_recipes = {}
        self.active_recipe_name = None
        self._applying_recipe = False

        self.user_rad_min, self.user_rad_max = 0.0, 100.0
        self.user_bt_min, self.user_bt_max = 200.0, 300.0

        self.cmap_dict = {
            "Plasma": "plasma",
            "Viridis": "viridis",
            "Turbo": "turbo",
            "Inverse Grayscale": "gray_r",
            "Difference (RdBu)": "RdBu_r"
        }

        self.map_meshes = []
        self.map_markers = []
        self.cbar = None
        self.current_display_mode = None
        self.ax_spec_twin = None

        self.marker_colors = ['black', 'magenta', 'darkorange']

        self.update_timer = QTimer()
        self.update_timer.setSingleShot(True)
        self.update_timer.timeout.connect(self.draw_map)

        self.init_ui()

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)

        # --- Top Bar ---
        top_bar_layout = QHBoxLayout()
        self.btn_load = QPushButton("Load LAC4 PC Directory")
        self.btn_load.clicked.connect(self.load_directory)
        top_bar_layout.addWidget(self.btn_load)

        self.btn_clear_pts = QPushButton("Clear Points")
        self.btn_clear_pts.clicked.connect(self.clear_points)
        top_bar_layout.addWidget(self.btn_clear_pts)

        self.btn_save = QPushButton("Save Snapshot Image")
        self.btn_save.clicked.connect(self.save_snapshot)
        top_bar_layout.addWidget(self.btn_save)
        main_layout.addLayout(top_bar_layout)

        h_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(h_splitter)

        v_splitter = QSplitter(Qt.Vertical)

        # 1. TOP PANEL: Map & Controls
        top_widget = QWidget()
        top_layout = QVBoxLayout(top_widget)

        self.fig_map = Figure(figsize=(8, 4.5))
        self.canvas_map = FigureCanvas(self.fig_map)

        self.geo_proj = ccrs.Geostationary(central_longitude=0.0, satellite_height=35785831)
        self.ax_map = self.fig_map.add_subplot(111, projection=self.geo_proj)
        self.ax_map.coastlines(color='white', linewidth=1)
        self.ax_map.add_feature(cfeature.BORDERS, edgecolor='lightgray', linestyle=':', linewidth=0.5)
        self.canvas_map.mpl_connect('button_press_event', self.on_map_click)
        top_layout.addWidget(self.canvas_map)

        # Map Mode & WMO Recipe Selection
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Display Mode:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Single Channel", "Channel Difference", "Spatial Difference", "RGB Composite"])
        self.combo_mode.currentTextChanged.connect(self.on_mode_change)
        mode_layout.addWidget(self.combo_mode)

        self.lbl_recipe = QLabel("   WMO Recipe:")
        self.combo_recipe = QComboBox()
        self.combo_recipe.addItem("Custom (Manual)")
        self.combo_recipe.currentTextChanged.connect(self.on_recipe_change)
        self.lbl_recipe.hide()
        self.combo_recipe.hide()
        mode_layout.addWidget(self.lbl_recipe)
        mode_layout.addWidget(self.combo_recipe)

        mode_layout.addStretch()
        top_layout.addLayout(mode_layout)

        # Limits & Colormap Control Bar
        limits_layout = QHBoxLayout()
        self.radio_auto = QRadioButton("Auto (Floating) Limits")
        self.radio_fixed = QRadioButton("Fixed Limits")
        self.radio_auto.setChecked(True)
        limit_group = QButtonGroup(self)
        limit_group.addButton(self.radio_auto)
        limit_group.addButton(self.radio_fixed)

        self.txt_min = QLineEdit()
        self.txt_max = QLineEdit()
        self.txt_min.setFixedWidth(70)
        self.txt_max.setFixedWidth(70)
        self.txt_min.setEnabled(False)
        self.txt_max.setEnabled(False)

        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(list(self.cmap_dict.keys()))
        self.cmap_combo.currentTextChanged.connect(self.on_cmap_change)

        limits_layout.addWidget(self.radio_auto)
        limits_layout.addWidget(self.radio_fixed)
        limits_layout.addWidget(QLabel("   Min:"))
        limits_layout.addWidget(self.txt_min)
        limits_layout.addWidget(QLabel("   Max:"))
        limits_layout.addWidget(self.txt_max)
        limits_layout.addWidget(QLabel("   Colormap:"))
        limits_layout.addWidget(self.cmap_combo)
        limits_layout.addStretch()

        self.radio_auto.toggled.connect(self.on_limit_mode_change)
        self.txt_min.editingFinished.connect(self.on_limit_text_change)
        self.txt_max.editingFinished.connect(self.on_limit_text_change)
        top_layout.addLayout(limits_layout)

        # --- Scalar / Difference Sliders ---
        self.target_group = QButtonGroup(self)

        def build_slider_row(ch_num, label_text):
            widget = QWidget()
            layout = QHBoxLayout(widget)
            layout.setContentsMargins(0, 0, 0, 0)
            radio = QRadioButton("")
            if ch_num == 1:
                radio.setChecked(True)
            self.target_group.addButton(radio, ch_num)
            lbl = QLabel(label_text)
            slider = QSlider(Qt.Horizontal)
            slider.setEnabled(False)
            slider.valueChanged.connect(self.on_slider_change)
            layout.addWidget(radio)
            layout.addWidget(lbl)
            layout.addWidget(slider)
            return widget, radio, lbl, slider

        self.widget_ch1, self.radio_sel_ch1, self.lbl_ch1, self.slider_ch1 = build_slider_row(1, "Channel:")
        top_layout.addWidget(self.widget_ch1)
        self.radio_sel_ch1.hide()

        self.widget_ch2, self.radio_sel_ch2, self.lbl_ch2, self.slider_ch2 = build_slider_row(2, "Channel 2 (-):")
        top_layout.addWidget(self.widget_ch2)
        self.widget_ch2.hide()

        # --- Dedicated RGB Control Panel (Boxes for +, -, Min, Max, Gamma) ---
        self.rgb_panel = QWidget()
        rgb_layout = QVBoxLayout(self.rgb_panel)
        rgb_layout.setContentsMargins(0, 0, 0, 0)
        self.rgb_target_group = QButtonGroup(self)
        self.rgb_inputs = {}

        for gun, name, base_id in [('R', 'Red', 10), ('G', 'Green', 20), ('B', 'Blue', 30)]:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)

            rad_p = QRadioButton("")
            if gun == 'R':
                rad_p.setChecked(True)
            self.rgb_target_group.addButton(rad_p, base_id)

            lbl_name = QLabel(f"{name:5s} (+):")
            lbl_name.setFixedWidth(72)
            txt_p = QLineEdit()
            txt_p.setFixedWidth(75)
            txt_p.setPlaceholderText("val")

            rad_m = QRadioButton("")
            self.rgb_target_group.addButton(rad_m, base_id + 1)
            lbl_m = QLabel("(-):")
            txt_m = QLineEdit()
            txt_m.setFixedWidth(75)
            txt_m.setPlaceholderText("optional")

            lbl_min = QLabel("  Min:")
            txt_min = QLineEdit()
            txt_min.setFixedWidth(55)

            lbl_max = QLabel(" Max:")
            txt_max = QLineEdit()
            txt_max.setFixedWidth(55)

            lbl_g = QLabel(" Γ:")
            txt_g = QLineEdit("1.0")
            txt_g.setFixedWidth(40)

            txt_p.editingFinished.connect(lambda g=gun: self.on_rgb_channel_edit(g, 0))
            txt_m.editingFinished.connect(lambda g=gun: self.on_rgb_channel_edit(g, 1))
            for t in [txt_min, txt_max, txt_g]:
                t.editingFinished.connect(self.draw_map)

            row.addWidget(rad_p)
            row.addWidget(lbl_name)
            row.addWidget(txt_p)
            row.addWidget(QLabel("  "))
            row.addWidget(rad_m)
            row.addWidget(lbl_m)
            row.addWidget(txt_m)
            row.addWidget(lbl_min)
            row.addWidget(txt_min)
            row.addWidget(lbl_max)
            row.addWidget(txt_max)
            row.addWidget(lbl_g)
            row.addWidget(txt_g)
            row.addStretch()

            rgb_layout.addLayout(row)
            self.rgb_inputs[gun] = {
                'plus': txt_p, 'minus': txt_m,
                'min': txt_min, 'max': txt_max, 'gamma': txt_g
            }

        self.rgb_panel.hide()
        top_layout.addWidget(self.rgb_panel)

        v_splitter.addWidget(top_widget)

        # 2. BOTTOM PANEL: Spectrum & Unit Controls
        bottom_widget = QWidget()
        bottom_layout = QVBoxLayout(bottom_widget)

        self.fig_spec = Figure(figsize=(8, 3.5))
        self.canvas_spec = FigureCanvas(self.fig_spec)
        self.ax_spec = self.fig_spec.add_subplot(111)
        self.canvas_spec.mpl_connect('button_press_event', self.on_spec_click)
        bottom_layout.addWidget(self.canvas_spec)

        toggles_layout = QHBoxLayout()
        self.btn_wn = QRadioButton("Wavenumber (cm⁻¹)")
        self.btn_wl = QRadioButton("Wavelength (µm)")
        self.btn_wn.setChecked(True)
        self.x_group = QButtonGroup(self)
        self.x_group.addButton(self.btn_wn)
        self.x_group.addButton(self.btn_wl)

        self.btn_rad = QRadioButton("Radiance")
        self.btn_bt = QRadioButton("Brightness Temp (K)")
        self.btn_rad.setChecked(True)
        self.y_group = QButtonGroup(self)
        self.y_group.addButton(self.btn_rad)
        self.y_group.addButton(self.btn_bt)

        for btn in [self.btn_wn, self.btn_wl, self.btn_rad, self.btn_bt]:
            btn.toggled.connect(self.on_unit_toggle)

        self.combo_band_zoom = QComboBox()
        self.combo_band_zoom.addItems(["Both", "LWIR", "MWIR"])
        self.combo_band_zoom.currentTextChanged.connect(self.update_spectrum)

        self.chk_diff_spec = QCheckBox("Show Diff Spectrum (Right Axis)")
        self.chk_diff_spec.setChecked(False)
        self.chk_diff_spec.toggled.connect(self.update_spectrum)
        self.chk_diff_spec.hide()

        toggles_layout.addWidget(self.btn_wn)
        toggles_layout.addWidget(self.btn_wl)
        toggles_layout.addWidget(QLabel(" || "))
        toggles_layout.addWidget(self.btn_rad)
        toggles_layout.addWidget(self.btn_bt)
        toggles_layout.addWidget(QLabel(" || Band Zoom:"))
        toggles_layout.addWidget(self.combo_band_zoom)
        toggles_layout.addWidget(QLabel("   "))
        toggles_layout.addWidget(self.chk_diff_spec)
        toggles_layout.addStretch()
        bottom_layout.addLayout(toggles_layout)
        v_splitter.addWidget(bottom_widget)

        h_splitter.addWidget(v_splitter)

        # --- RIGHT SIDE: Weighting Function ---
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        self.fig_wf = Figure(figsize=(3.5, 8.5))
        self.canvas_wf = FigureCanvas(self.fig_wf)
        self.ax_wf = self.fig_wf.add_subplot(111)
        right_layout.addWidget(self.canvas_wf)
        h_splitter.addWidget(right_widget)

        h_splitter.setSizes([1000, 400])

    def clear_points(self):
        self.selected_points = []
        for m in self.map_markers:
            m.remove()
        self.map_markers = []
        self.canvas_map.draw_idle()

        self.ax_spec.clear()
        if hasattr(self, 'ax_spec_twin') and self.ax_spec_twin is not None:
            self.ax_spec_twin.remove()
            self.ax_spec_twin = None
        self.canvas_spec.draw_idle()

    def _set_custom_recipe(self):
        self.active_recipe_name = None
        self.combo_recipe.blockSignals(True)
        self.combo_recipe.setCurrentIndex(0)
        self.combo_recipe.blockSignals(False)

    def _refresh_rgb_boxes(self):
        """Updates the RGB (+)/(-) text boxes from self.rgb_indices in the current X unit."""
        if self.wavenumber_array is None:
            return
        is_wl = self.btn_wl.isChecked()
        for gun in ['R', 'G', 'B']:
            for slot, key in [(0, 'plus'), (1, 'minus')]:
                idx = self.rgb_indices[gun][slot]
                box = self.rgb_inputs[gun][key]
                box.blockSignals(True)
                if idx is None:
                    box.setText("")
                else:
                    wn = self.wavenumber_array[idx]
                    box.setText(f"{10000.0 / wn:.3f}" if is_wl else f"{wn:.2f}")
                box.blockSignals(False)

    def on_rgb_channel_edit(self, gun, slot):
        if self.wavenumber_array is None or self._applying_recipe:
            return
        key = 'plus' if slot == 0 else 'minus'
        text = self.rgb_inputs[gun][key].text().strip()

        if text == "":
            if slot == 1:
                self.rgb_indices[gun][1] = None
            else:
                self._refresh_rgb_boxes()
                return
        else:
            try:
                val = float(text)
                if val <= 0:
                    raise ValueError
                target_wn = (10000.0 / val) if self.btn_wl.isChecked() else val
                idx = int(np.abs(self.wavenumber_array - target_wn).argmin())
                self.rgb_indices[gun][slot] = idx
            except ValueError:
                self._refresh_rgb_boxes()
                return

        self._set_custom_recipe()
        self._refresh_rgb_boxes()
        self.draw_map()
        self.update_spectrum()
        self.update_weighting_function()

    # --- WMO RGB Recipe Loader & Validator ---
    def load_wmo_recipes(self):
        self.valid_recipes = {}
        self.combo_recipe.blockSignals(True)
        self.combo_recipe.clear()
        self.combo_recipe.addItem("Custom (Manual)")

        if self.wavenumber_array is None:
            self.combo_recipe.blockSignals(False)
            return

        candidate_paths = [
            os.path.join(os.getcwd(), "wmo_rgb_recipes.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "wmo_rgb_recipes.json")
        ]
        recipe_path = next((p for p in candidate_paths if os.path.exists(p)), None)
        if not recipe_path:
            self.combo_recipe.blockSignals(False)
            return

        try:
            with open(recipe_path, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"Failed to read WMO recipes JSON: {e}")
            self.combo_recipe.blockSignals(False)
            return

        def label_to_idx(label):
            if label is None:
                return None
            m = re.match(r'^(?:IR|WV)(\d+(?:\.\d+)?)$', label.strip())
            if not m:
                return -1
            wl_um = float(m.group(1))
            target_wn = 10000.0 / wl_um
            idx = int(np.abs(self.wavenumber_array - target_wn).argmin())
            if abs(self.wavenumber_array[idx] - target_wn) > 25.0:
                return -1
            return idx

        for rec in data.get("recipes", []):
            if rec.get("requires_special_processing", False):
                continue

            parsed_guns = {}
            valid = True
            for gun in ["R", "G", "B"]:
                g_cfg = rec.get(gun, {})
                if g_cfg.get("unit") != "K":
                    valid = False
                    break
                base_idx = label_to_idx(g_cfg.get("base_label"))
                minus_idx = label_to_idx(g_cfg.get("minus_label"))
                if base_idx is None or base_idx == -1 or minus_idx == -1:
                    valid = False
                    break
                parsed_guns[gun] = {
                    "base_idx": base_idx,
                    "minus_idx": minus_idx,
                    "min": g_cfg.get("min"),
                    "max": g_cfg.get("max"),
                    "gamma": g_cfg.get("gamma", 1.0)
                }

            if valid:
                inst_str = ", ".join(rec.get("instruments", []))
                display_name = f"{rec['name']} ({inst_str})"
                self.valid_recipes[display_name] = parsed_guns
                self.combo_recipe.addItem(display_name)

        self.combo_recipe.blockSignals(False)

    def on_recipe_change(self, recipe_name):
        if recipe_name == "Custom (Manual)" or recipe_name not in self.valid_recipes:
            self.active_recipe_name = None
            return

        self._applying_recipe = True
        try:
            rec = self.valid_recipes[recipe_name]
            self.active_recipe_name = recipe_name

            if not self.btn_bt.isChecked():
                self.btn_bt.setChecked(True)

            for gun in ['R', 'G', 'B']:
                self.rgb_indices[gun] = [rec[gun]['base_idx'], rec[gun]['minus_idx']]
                self.rgb_inputs[gun]['min'].setText(str(rec[gun]['min']))
                self.rgb_inputs[gun]['max'].setText(str(rec[gun]['max']))
                self.rgb_inputs[gun]['gamma'].setText(str(rec[gun]['gamma']))

            self._refresh_rgb_boxes()
        finally:
            self._applying_recipe = False

        self.draw_map()
        self.update_spectrum()
        self.update_weighting_function()

    def on_mode_change(self):
        mode = self.combo_mode.currentText()
        is_rgb = (mode == "RGB Composite")

        self.rgb_panel.setVisible(is_rgb)
        self.lbl_recipe.setVisible(is_rgb)
        self.combo_recipe.setVisible(is_rgb)
        self.chk_diff_spec.setVisible(mode == "Channel Difference")

        if mode in ["Single Channel", "Spatial Difference"]:
            self.widget_ch1.show()
            self.widget_ch2.hide()
            self.lbl_ch1.setText("Channel:")
            self.radio_sel_ch1.hide()
            self.target_group.button(1).setChecked(True)
            self.txt_min.setEnabled(self.radio_fixed.isChecked())
            self.txt_max.setEnabled(self.radio_fixed.isChecked())
            self.cmap_combo.setEnabled(True)

            if mode == "Spatial Difference" and len(self.selected_points) > 2:
                self.selected_points = self.selected_points[-2:]
                for m in self.map_markers:
                    m.remove()
                self.map_markers = []
                for pt in self.selected_points:
                    m, = self.ax_map.plot(pt['lon'], pt['lat'], marker='o', markerfacecolor=pt['color'],
                                          markeredgecolor='white', markersize=6, transform=ccrs.PlateCarree())
                    self.map_markers.append(m)
                self.canvas_map.draw_idle()

        elif mode == "Channel Difference":
            self.widget_ch1.show()
            self.widget_ch2.show()
            self.lbl_ch1.setText("Channel 1 (+):")
            self.lbl_ch2.setText("Channel 2 (-):")
            self.radio_sel_ch1.show()
            self.txt_min.setEnabled(self.radio_fixed.isChecked())
            self.txt_max.setEnabled(self.radio_fixed.isChecked())
            self.cmap_combo.setEnabled(True)
            self.cmap_combo.setCurrentText("Difference (RdBu)")
        else:  # RGB Composite
            self.widget_ch1.hide()
            self.widget_ch2.hide()
            self.txt_min.setEnabled(False)
            self.txt_max.setEnabled(False)
            self.cmap_combo.setEnabled(False)
            self._refresh_rgb_boxes()

        self.on_unit_toggle()
        self.update_timer.start(100)

    def load_directory(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select IRS LAC4 Directory")
        if not folder_path:
            return

        current_dir = os.getcwd()
        base_ev_files = glob.glob(f"{current_dir}/*BASEEV*.h5")

        if not base_ev_files:
            QMessageBox.information(self, "Select Base EV File",
                                    "Base Eigenvector file (*BASEEV*.h5) not found in the current working directory.\n\n"
                                    "Please select it manually.")
            ev_file, _ = QFileDialog.getOpenFileName(self, "Select Base Eigenvector File", current_dir,
                                                     "HDF5/NetCDF Files (*.h5 *.nc);;All Files (*)")
            if not ev_file:
                return
        else:
            ev_file = base_ev_files[0]

        try:
            ds_ev_lw = xr.open_dataset(ev_file, group="lwir")
            g_ev_lw = ds_ev_lw['reconstruction_operator'].values * 100000.0
            mean_rad_lw = ds_ev_lw['mean_spectrum'].values * 100000.0
            if g_ev_lw.shape[0] != 150:
                g_ev_lw = g_ev_lw.T
            self.g_ev_lwir = g_ev_lw
            self.mean_rad_lwir = mean_rad_lw

            self.g_ev_mwir = None
            self.mean_rad_mwir = None
            try:
                ds_ev_mw = xr.open_dataset(ev_file, group="mwir")
                g_ev_mw = ds_ev_mw['reconstruction_operator'].values * 100000.0
                mean_rad_mw = ds_ev_mw['mean_spectrum'].values * 100000.0
                if g_ev_mw.shape[0] != 150:
                    g_ev_mw = g_ev_mw.T
                self.g_ev_mwir = g_ev_mw
                self.mean_rad_mwir = mean_rad_mw
            except Exception as mw_e:
                print(f"MWIR group not found in Base EV file (running LWIR-only): {mw_e}")

        except Exception as e:
            QMessageBox.critical(self, "Base EV Load Error",
                                 f"Failed to parse Reconstruction Operator:\n{e}")
            return

        files = glob.glob(f"{folder_path}/*.nc")
        if not files:
            QMessageBox.warning(self, "No PC Files",
                                "No NetCDF files found in the directory.")
            return

        self.btn_load.setText("Loading files...")
        QApplication.processEvents()

        self.datasets = []
        self.wavenumber_array = None
        self.n_lwir = 0
        self.has_mwir = False
        wn_lwir = None
        wn_mwir = None

        progress = QProgressDialog("Loading MTG Dwells...", "Cancel", 0, len(files), self)
        progress.setWindowModality(Qt.WindowModal)

        try:
            for i, file_path in enumerate(files):
                if progress.wasCanceled():
                    break
                try:
                    ds_geo = xr.open_dataset(file_path, group="data")
                    if 'latitude' not in ds_geo.variables:
                        progress.setValue(i + 1)
                        continue

                    if 'dwell_type' in ds_geo.variables:
                        dt = ds_geo.dwell_type.values.item()
                        is_nan = isinstance(dt, float) and np.isnan(dt)
                        if not (is_nan or dt in [0, 'EV', b'EV', '0']):
                            progress.setValue(i + 1)
                            continue

                    raw_lat = ds_geo.latitude.values.astype(float)
                    valid_mask = np.isfinite(raw_lat)

                    lat_da = ds_geo.latitude.ffill(dim='dwell_column').bfill(dim='dwell_column').ffill(dim='dwell_row').bfill(dim='dwell_row')
                    lon_da = ds_geo.longitude.ffill(dim='dwell_column').bfill(dim='dwell_column').ffill(dim='dwell_row').bfill(dim='dwell_row')

                    lat = lat_da.values.astype(float)
                    lon = lon_da.values.astype(float)

                    if wn_lwir is None:
                        ds_wn_lw = xr.open_dataset(file_path, group="data/lwir")
                        wn_lwir = ds_wn_lw.wavenumber.values / 100.0

                    ds_pc_lw = xr.open_dataset(file_path, group="data/lwir/compressed")
                    g_scores_lw = ds_pc_lw['global_pc_scores'].values if 'global_pc_scores' in ds_pc_lw.variables else None
                    if g_scores_lw is None:
                        progress.setValue(i + 1)
                        continue

                    g_scores_mw = None
                    if self.g_ev_mwir is not None:
                        try:
                            if wn_mwir is None:
                                ds_wn_mw = xr.open_dataset(file_path, group="data/mwir")
                                wn_mwir = ds_wn_mw.wavenumber.values / 100.0
                            ds_pc_mw = xr.open_dataset(file_path, group="data/mwir/compressed")
                            if 'global_pc_scores' in ds_pc_mw.variables:
                                g_scores_mw = ds_pc_mw['global_pc_scores'].values
                        except Exception:
                            pass

                    self.datasets.append({
                        'lat': lat,
                        'lon': lon,
                        'valid_mask': valid_mask,
                        'g_scores_lwir': g_scores_lw,
                        'g_scores_mwir': g_scores_mw
                    })
                except Exception:
                    print(f"Error loading {file_path.split('/')[-1]}:")
                    traceback.print_exc()
                progress.setValue(i + 1)

            if not self.datasets:
                raise ValueError("No valid Earth View chunks were found.")

            self.n_lwir = len(wn_lwir)
            if wn_mwir is not None and all(ds['g_scores_mwir'] is not None for ds in self.datasets):
                self.wavenumber_array = np.concatenate([wn_lwir, wn_mwir])
                self.has_mwir = True
            else:
                self.wavenumber_array = wn_lwir
                self.has_mwir = False

            self.btn_load.setText("Calculating Global Limits...")
            QApplication.processEvents()

            w_sub = wn_lwir[::10].reshape(1, 1, -1)
            rad_sample, bt_sample = [], []
            for ds in self.datasets:
                g_scores_sub = ds['g_scores_lwir'][::10, ::10, :]
                r_sub = np.dot(g_scores_sub, self.g_ev_lwir[:, ::10]) + self.mean_rad_lwir[::10]
                b_sub = radiance_to_bt(r_sub, w_sub)

                mask_sub = ds['valid_mask'][::10, ::10]
                rad_sample.append(r_sub[mask_sub].flatten())
                bt_sample.append(b_sub[mask_sub].flatten())

            rad_flat = np.concatenate(rad_sample)
            bt_flat = np.concatenate(bt_sample)

            self.user_rad_min = np.percentile(rad_flat, 0.1)
            self.user_rad_max = np.percentile(rad_flat, 99.9)
            self.user_bt_min = np.percentile(bt_flat, 0.1)
            self.user_bt_max = np.percentile(bt_flat, 99.9)

            wf_path = "/Users/timw/data/irs/wf/irs_t_wf_hamming"
            plev_path = "/Users/timw/data/irs/wf/wf_plevs"
            if os.path.exists(wf_path) and os.path.exists(plev_path):
                self.wf_data = np.loadtxt(wf_path, delimiter=',')
                self.p_grid = np.loadtxt(plev_path, delimiter=',')
                if self.wavenumber_array is not None:
                    self.wf_data = self.wf_data[:len(self.wavenumber_array), :]

            self.load_wmo_recipes()

            band_str = "LWIR+MWIR" if self.has_mwir else "LWIR"
            self.btn_load.setText(f"Loaded: {folder_path.split('/')[-1]} ({len(self.datasets)} dwells, {band_str})")

            max_idx = len(self.wavenumber_array) - 1
            for slider in [self.slider_ch1, self.slider_ch2]:
                slider.setRange(0, max_idx)
                slider.setValue(0)
                slider.setEnabled(True)

            # Default RGB indices to 3 distinct channels
            self.rgb_indices = {
                'R': [0, None],
                'G': [min(max_idx // 3, max_idx), None],
                'B': [min((2 * max_idx) // 3, max_idx), None]
            }
            self._refresh_rgb_boxes()

            self.update_limit_boxes_for_unit()
            self.on_slider_change(0)

        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Failed to load data:\n{str(e)}")
        finally:
            progress.close()

    def on_limit_mode_change(self):
        is_fixed = self.radio_fixed.isChecked()
        mode = self.combo_mode.currentText()
        enable = is_fixed if mode != "RGB Composite" else False
        self.txt_min.setEnabled(enable)
        self.txt_max.setEnabled(enable)
        self.draw_map()
        self.update_spectrum()

    def on_limit_text_change(self):
        try:
            min_val = float(self.txt_min.text())
            max_val = float(self.txt_max.text())
            if self.btn_bt.isChecked():
                self.user_bt_min, self.user_bt_max = min_val, max_val
            else:
                self.user_rad_min, self.user_rad_max = min_val, max_val
            self.draw_map()
            self.update_spectrum()
        except ValueError:
            pass

    def update_limit_boxes_for_unit(self):
        if self.btn_bt.isChecked():
            self.txt_min.setText(f"{self.user_bt_min:.2f}")
            self.txt_max.setText(f"{self.user_bt_max:.2f}")
        else:
            self.txt_min.setText(f"{self.user_rad_min:.2f}")
            self.txt_max.setText(f"{self.user_rad_max:.2f}")

    def on_unit_toggle(self):
        if not self.datasets:
            return

        wns = self.wavenumber_array
        i1, i2 = self.slider_ch1.value(), self.slider_ch2.value()

        def fmt(prefix, idx):
            val = wns[idx]
            return f"{prefix} {10000/val:.3f} µm" if self.btn_wl.isChecked() else f"{prefix} {val:.2f} cm⁻¹"

        mode = self.combo_mode.currentText()
        if mode in ["Single Channel", "Spatial Difference"]:
            self.lbl_ch1.setText(fmt("Channel:", i1))
        elif mode == "Channel Difference":
            self.lbl_ch1.setText(fmt("Ch 1 (+):", i1))
            self.lbl_ch2.setText(fmt("Ch 2 (-):", i2))
        else:
            self._refresh_rgb_boxes()

        self.update_limit_boxes_for_unit()
        self.draw_map()
        self.update_spectrum()
        self.update_weighting_function()

    def on_cmap_change(self):
        if self.combo_mode.currentText() == "RGB Composite" or not self.map_meshes:
            return
        cmap_name = self.cmap_dict[self.cmap_combo.currentText()]
        for mesh in self.map_meshes:
            mesh.set_cmap(cmap_name)
        self.canvas_map.draw_idle()

    def on_slider_change(self, value):
        self.on_unit_toggle()
        self.update_timer.start(100)
        self.update_weighting_function()

    def _extract_map_data(self, idx, is_bt):
        wn_val = self.wavenumber_array[idx]
        if idx < self.n_lwir:
            g_ev_col = self.g_ev_lwir[:, idx]
            mean_val = self.mean_rad_lwir[idx]
            score_key = 'g_scores_lwir'
        else:
            mw_idx = idx - self.n_lwir
            g_ev_col = self.g_ev_mwir[:, mw_idx]
            mean_val = self.mean_rad_mwir[mw_idx]
            score_key = 'g_scores_mwir'

        slices = []
        for ds in self.datasets:
            data = np.dot(ds[score_key], g_ev_col) + mean_val
            data[~ds['valid_mask']] = np.nan
            if is_bt:
                data = radiance_to_bt(data, wn_val)
            slices.append(data)
        return slices

    def _reconstruct_pixel_radiance(self, ds, r_idx, c_idx):
        rad_lw = np.dot(ds['g_scores_lwir'][r_idx, c_idx, :], self.g_ev_lwir) + self.mean_rad_lwir
        if self.has_mwir:
            rad_mw = np.dot(ds['g_scores_mwir'][r_idx, c_idx, :], self.g_ev_mwir) + self.mean_rad_mwir
            return np.concatenate([rad_lw, rad_mw])
        return rad_lw

    def _get_rgb_gun_data(self, is_bt):
        guns = []
        for gun in ['R', 'G', 'B']:
            idx_p, idx_m = self.rgb_indices[gun]
            base_d = self._extract_map_data(idx_p if idx_p is not None else 0, is_bt)
            if idx_m is not None:
                minus_d = self._extract_map_data(idx_m, is_bt)
                guns.append([b - m for b, m in zip(base_d, minus_d)])
            else:
                guns.append(base_d)
        return guns[0], guns[1], guns[2]

    def _build_rgb_composite(self, d1, d2, d3):
        def get_limits_and_gamma(data_list, gun):
            all_data = np.concatenate([d[np.isfinite(d)] for d in data_list])
            try:
                c_min = float(self.rgb_inputs[gun]['min'].text())
            except ValueError:
                c_min = np.nanpercentile(all_data, 2) if len(all_data) > 0 else 0

            try:
                c_max = float(self.rgb_inputs[gun]['max'].text())
            except ValueError:
                c_max = np.nanpercentile(all_data, 98) if len(all_data) > 0 else 1

            try:
                gamma = float(self.rgb_inputs[gun]['gamma'].text())
            except ValueError:
                gamma = 1.0

            if c_max == c_min:
                c_max = c_min + 1e-6

            return c_min, c_max, gamma

        r_min, r_max, r_g = get_limits_and_gamma(d1, 'R')
        g_min, g_max, g_g = get_limits_and_gamma(d2, 'G')
        b_min, b_max, b_g = get_limits_and_gamma(d3, 'B')

        plot_data_list = []
        for i in range(len(self.datasets)):
            r, g, b = d1[i], d2[i], d3[i]

            r_norm = np.clip((r - r_min) / (r_max - r_min), 0, 1)
            g_norm = np.clip((g - g_min) / (g_max - g_min), 0, 1)
            b_norm = np.clip((b - b_min) / (b_max - b_min), 0, 1)

            if r_g != 1.0 and r_g > 0:
                r_norm = r_norm ** (1.0 / r_g)
            if g_g != 1.0 and g_g > 0:
                g_norm = g_norm ** (1.0 / g_g)
            if b_g != 1.0 and b_g > 0:
                b_norm = b_norm ** (1.0 / b_g)

            rgb = np.stack([r_norm, g_norm, b_norm], axis=-1)
            rgb[np.isnan(rgb)] = 0.0
            plot_data_list.append(rgb)

        return plot_data_list

    def draw_map(self):
        if not self.datasets:
            return

        mode = self.combo_mode.currentText()
        is_bt = self.btn_bt.isChecked()
        cmap_name = self.cmap_dict[self.cmap_combo.currentText()]

        if mode != self.current_display_mode:
            self.fig_map.clf()
            self.ax_map = self.fig_map.add_subplot(111, projection=self.geo_proj)
            self.ax_map.coastlines(color='white', linewidth=1)
            self.ax_map.add_feature(cfeature.BORDERS, edgecolor='lightgray', linestyle=':', linewidth=0.5)
            self.map_meshes = []
            self.cbar = None
            self.current_display_mode = mode

            self.map_markers = []
            for pt in self.selected_points:
                m, = self.ax_map.plot(pt['lon'], pt['lat'], marker='o', markerfacecolor=pt['color'],
                                      markeredgecolor='white', markersize=6, transform=ccrs.PlateCarree())
                self.map_markers.append(m)

        plot_data_list = []
        global_min, global_max = 0, 1

        if mode in ["Single Channel", "Spatial Difference"]:
            idx = self.slider_ch1.value()
            plot_data_list = self._extract_map_data(idx, is_bt)

            if self.radio_auto.isChecked():
                global_min, global_max = np.inf, -np.inf
                for d in plot_data_list:
                    v = d[np.isfinite(d)]
                    if len(v) > 0:
                        global_min, global_max = min(global_min, np.nanpercentile(v, 2)), max(global_max, np.nanpercentile(v, 98))
                if np.isinf(global_min): global_min = 0
                if np.isinf(global_max): global_max = 1
                self.txt_min.setText(f"{global_min:.2f}")
                self.txt_max.setText(f"{global_max:.2f}")
            else:
                global_min = self.user_bt_min if is_bt else self.user_rad_min
                global_max = self.user_bt_max if is_bt else self.user_rad_max

            title_str = "Brightness Temp" if is_bt else "Radiance"

        elif mode == "Channel Difference":
            idx1, idx2 = self.slider_ch1.value(), self.slider_ch2.value()
            d1 = self._extract_map_data(idx1, is_bt)
            d2 = self._extract_map_data(idx2, is_bt)

            if self.radio_auto.isChecked():
                global_min, global_max = np.inf, -np.inf
                for v1, v2 in zip(d1, d2):
                    diff = v1 - v2
                    plot_data_list.append(diff)
                    v = diff[np.isfinite(diff)]
                    if len(v) > 0:
                        global_min, global_max = min(global_min, np.nanpercentile(v, 2)), max(global_max, np.nanpercentile(v, 98))

                if np.isinf(global_min): global_min = -1
                if np.isinf(global_max): global_max = 1
                limit = max(abs(global_min), abs(global_max))
                global_min, global_max = -limit, limit
                self.txt_min.setText(f"{global_min:.2f}")
                self.txt_max.setText(f"{global_max:.2f}")
            else:
                global_min = self.user_bt_min if is_bt else self.user_rad_min
                global_max = self.user_bt_max if is_bt else self.user_rad_max
                for v1, v2 in zip(d1, d2):
                    plot_data_list.append(v1 - v2)

            title_str = "Difference (K)" if is_bt else "Difference (Radiance)"

        elif mode == "RGB Composite":
            d1, d2, d3 = self._get_rgb_gun_data(is_bt)
            plot_data_list = self._build_rgb_composite(d1, d2, d3)
            title_str = self.active_recipe_name if self.active_recipe_name else "RGB Composite"

        if mode in ["Single Channel", "Channel Difference", "Spatial Difference"]:
            if not self.map_meshes:
                for ds, map_data in zip(self.datasets, plot_data_list):
                    mesh = self.ax_map.pcolormesh(
                        ds['lon'], ds['lat'], map_data,
                        transform=ccrs.PlateCarree(), cmap=cmap_name,
                        vmin=global_min, vmax=global_max, shading='nearest'
                    )
                    self.map_meshes.append(mesh)
            else:
                for mesh, map_data in zip(self.map_meshes, plot_data_list):
                    mesh.set_array(map_data.ravel())
                    mesh.set_clim(vmin=global_min, vmax=global_max)

            if self.cbar is None and self.map_meshes:
                self.cbar = self.fig_map.colorbar(self.map_meshes[0], ax=self.ax_map, orientation='vertical', fraction=0.03, pad=0.04)
            if self.cbar:
                self.cbar.mappable.set_clim(vmin=global_min, vmax=global_max)
                self.cbar.set_label(title_str)

        elif mode == "RGB Composite":
            for m in self.map_meshes:
                m.remove()
            self.map_meshes = []
            if self.cbar:
                self.cbar.remove()
                self.cbar = None

            for ds, rgb_data in zip(self.datasets, plot_data_list):
                mesh = self.ax_map.pcolormesh(ds['lon'], ds['lat'], rgb_data, transform=ccrs.PlateCarree())
                self.map_meshes.append(mesh)

        self.ax_map.set_title(title_str)
        self.canvas_map.draw_idle()

    def on_map_click(self, event):
        if event.inaxes != self.ax_map or event.xdata is None or event.ydata is None:
            return

        try:
            click_lonlat = ccrs.Geodetic().transform_point(event.xdata, event.ydata, self.geo_proj)
            c_lon, c_lat = click_lonlat[0], click_lonlat[1]
        except Exception:
            return

        min_dist = np.inf
        best_f_idx, best_r_idx, best_c_idx = 0, 0, 0

        for f_idx, ds in enumerate(self.datasets):
            dist = (ds['lat'] - c_lat) ** 2 + (ds['lon'] - c_lon) ** 2
            dist = np.where(np.isnan(dist), np.inf, dist)
            local_min = np.min(dist)

            if local_min < min_dist:
                min_dist = local_min
                best_f_idx = f_idx
                best_r_idx, best_c_idx = np.unravel_index(np.argmin(dist, axis=None), dist.shape)

        nearest_lon = self.datasets[best_f_idx]['lon'][best_r_idx, best_c_idx]
        nearest_lat = self.datasets[best_f_idx]['lat'][best_r_idx, best_c_idx]

        mode = self.combo_mode.currentText()
        max_pts = 2 if mode == "Spatial Difference" else 3

        if len(self.selected_points) >= max_pts:
            self.selected_points.pop(0)

        used_colors = [pt['color'] for pt in self.selected_points]
        available_colors = [c for c in self.marker_colors if c not in used_colors]

        self.selected_points.append({
            'file_idx': best_f_idx,
            'r_idx': best_r_idx,
            'c_idx': best_c_idx,
            'lon': nearest_lon,
            'lat': nearest_lat,
            'color': available_colors[0]
        })

        for m in self.map_markers:
            m.remove()
        self.map_markers = []

        for pt in self.selected_points:
            m, = self.ax_map.plot(pt['lon'], pt['lat'], marker='o', markerfacecolor=pt['color'],
                                  markeredgecolor='white', markersize=6, transform=ccrs.PlateCarree())
            self.map_markers.append(m)

        self.canvas_map.draw_idle()
        self.update_spectrum()
        self.update_weighting_function()

    def _slice_for_band_zoom(self, x_arr, y_arr):
        """Slices arrays to the selected band zoom (Both / LWIR / MWIR) and inserts NaN gap for Both."""
        zoom = self.combo_band_zoom.currentText()
        if zoom == "LWIR" or not self.has_mwir:
            return x_arr[:self.n_lwir], y_arr[:self.n_lwir]
        elif zoom == "MWIR":
            return x_arr[self.n_lwir:], y_arr[self.n_lwir:]
        else:
            if self.n_lwir < len(x_arr):
                return np.insert(x_arr, self.n_lwir, np.nan), np.insert(y_arr, self.n_lwir, np.nan)
            return x_arr, y_arr

    def _draw_spec_vlines(self, ax, wavenumbers, mode, x_min, x_max):
        def add_vline(idx, color, linestyle, label):
            if idx is None:
                return
            v = 10000 / wavenumbers[idx] if self.btn_wl.isChecked() else wavenumbers[idx]
            if x_min <= v <= x_max:
                ax.axvline(x=v, color=color, linestyle=linestyle, linewidth=1.2, label=label)

        if mode in ["Single Channel", "Spatial Difference"]:
            add_vline(self.slider_ch1.value(), 'blue', '--', "Channel")
        elif mode == "Channel Difference":
            add_vline(self.slider_ch1.value(), 'red', '-', "Ch 1 (+)")
            add_vline(self.slider_ch2.value(), 'blue', '--', "Ch 2 (-)")
        else:
            for gun, color, name in [('R', 'red', 'Red'), ('G', 'green', 'Green'), ('B', 'blue', 'Blue')]:
                idx_p, idx_m = self.rgb_indices[gun]
                if idx_m is not None:
                    add_vline(idx_p, color, '-', f"{name} (+)")
                    add_vline(idx_m, color, '--', f"{name} (-)")
                else:
                    add_vline(idx_p, color, '-', name)

    def update_spectrum(self):
        if not self.selected_points:
            return

        self.ax_spec.clear()
        if hasattr(self, 'ax_spec_twin') and self.ax_spec_twin is not None:
            self.ax_spec_twin.remove()
            self.ax_spec_twin = None

        wavenumbers = self.wavenumber_array
        is_bt = self.btn_bt.isChecked()
        mode = self.combo_mode.currentText()
        zoom = self.combo_band_zoom.currentText()

        x_data = 10000 / wavenumbers if self.btn_wl.isChecked() else wavenumbers
        x_label = "Wavelength (µm)" if self.btn_wl.isChecked() else "Wavenumber (cm⁻¹)"

        if mode == "Spatial Difference" and len(self.selected_points) >= 2:
            y_label = "Difference (K)" if is_bt else "Difference (Radiance)"
        else:
            y_label = "Brightness Temperature (K)" if is_bt else "Radiance (mW/m²/sr/(cm⁻¹))"

        xp_ref = None
        if mode == "Spatial Difference":
            if len(self.selected_points) == 1:
                pt = self.selected_points[0]
                ds = self.datasets[pt['file_idx']]
                radiance = self._reconstruct_pixel_radiance(ds, pt['r_idx'], pt['c_idx'])
                y_data = radiance_to_bt(radiance, wavenumbers) if is_bt else radiance
                xp, yp = self._slice_for_band_zoom(x_data, y_data)
                xp_ref = xp
                self.ax_spec.plot(xp, yp, color=pt['color'], linewidth=0.8, label=f"Pt 1 [{pt['lat']:.2f}°N, {pt['lon']:.2f}°E]")
            else:
                pt1 = self.selected_points[-2]
                pt2 = self.selected_points[-1]
                rad1 = self._reconstruct_pixel_radiance(self.datasets[pt1['file_idx']], pt1['r_idx'], pt1['c_idx'])
                rad2 = self._reconstruct_pixel_radiance(self.datasets[pt2['file_idx']], pt2['r_idx'], pt2['c_idx'])
                y1 = radiance_to_bt(rad1, wavenumbers) if is_bt else rad1
                y2 = radiance_to_bt(rad2, wavenumbers) if is_bt else rad2
                y_data = y2 - y1
                xp, yp = self._slice_for_band_zoom(x_data, y_data)
                xp_ref = xp
                self.ax_spec.plot(xp, yp, color='purple', linewidth=0.8, label=f"Diff (Pt {len(self.selected_points)} - Pt {len(self.selected_points)-1})")
                self.ax_spec.axhline(0, color='gray', linestyle=':', alpha=0.5)
        else:
            for i, pt in enumerate(self.selected_points):
                ds = self.datasets[pt['file_idx']]
                radiance = self._reconstruct_pixel_radiance(ds, pt['r_idx'], pt['c_idx'])
                y_data = radiance_to_bt(radiance, wavenumbers) if is_bt else radiance
                xp, yp = self._slice_for_band_zoom(x_data, y_data)
                xp_ref = xp

                self.ax_spec.plot(xp, yp, color=pt['color'], linewidth=0.8, label=f"Pt {i+1} [{pt['lat']:.2f}°N, {pt['lon']:.2f}°E]")

                if mode == "Channel Difference" and self.chk_diff_spec.isChecked():
                    if i == 0:
                        self.ax_spec_twin = self.ax_spec.twinx()
                        self.ax_spec_twin.set_ylabel(f"Difference from Ch 2 ({'K' if is_bt else 'Rad'})")
                        self.ax_spec_twin.axhline(0, color='gray', linestyle=':', alpha=0.5)

                    ref_val = y_data[self.slider_ch2.value()]
                    diff_y = y_data - ref_val
                    xd, yd = self._slice_for_band_zoom(x_data, diff_y)
                    self.ax_spec_twin.plot(xd, yd, color=pt['color'], linestyle='--', linewidth=0.8, alpha=0.7, label=f"Pt {i+1} Diff (R-axis)")

        x_min, x_max = np.nanmin(xp_ref), np.nanmax(xp_ref)
        self._draw_spec_vlines(self.ax_spec, wavenumbers, mode, x_min, x_max)

        handles, labels = self.ax_spec.get_legend_handles_labels()
        if self.ax_spec_twin is not None:
            h2, l2 = self.ax_spec_twin.get_legend_handles_labels()
            handles += h2
            labels += l2

        if zoom == "Both" and self.has_mwir:
            legend_loc = 'upper left' if self.btn_wl.isChecked() else 'upper right'
        else:
            legend_loc = 'best'
        self.ax_spec.legend(handles, labels, loc=legend_loc)

        if self.radio_fixed.isChecked() and mode != "RGB Composite" and zoom == "Both":
            if not (mode == "Spatial Difference" and len(self.selected_points) >= 2):
                y_min = self.user_bt_min if is_bt else self.user_rad_min
                y_max = self.user_bt_max if is_bt else self.user_rad_max
                self.ax_spec.set_ylim(bottom=y_min, top=y_max)

        self.ax_spec.set_xlabel(x_label)
        self.ax_spec.set_ylabel(y_label)
        zoom_title = f" ({zoom})" if zoom != "Both" else ""
        self.ax_spec.set_title(f"Spectral Analysis{zoom_title}")
        self.ax_spec.xaxis.set_minor_locator(AutoMinorLocator())
        self.ax_spec.yaxis.set_minor_locator(AutoMinorLocator())
        self.ax_spec.grid(True, which='major', linestyle='-', alpha=0.4)
        self.ax_spec.grid(True, which='minor', linestyle=':', alpha=0.3)
        self.canvas_spec.draw()

    def _plot_wf_lines(self, ax, mode):
        n_wf = len(self.wf_data)
        if mode in ["Single Channel", "Spatial Difference"]:
            idx1 = self.slider_ch1.value()
            if idx1 < n_wf:
                ax.plot(self.wf_data[idx1], self.p_grid, color='blue', linewidth=2)
        elif mode == "Channel Difference":
            idx1, idx2 = self.slider_ch1.value(), self.slider_ch2.value()
            if idx1 < n_wf:
                ax.plot(self.wf_data[idx1], self.p_grid, color='red', linestyle='-', linewidth=2)
            if idx2 < n_wf:
                ax.plot(self.wf_data[idx2], self.p_grid, color='blue', linestyle='--', linewidth=2)
        else:
            for gun, color in [('R', 'red'), ('G', 'green'), ('B', 'blue')]:
                idx_p, idx_m = self.rgb_indices[gun]
                if idx_p is not None and idx_p < n_wf:
                    ax.plot(self.wf_data[idx_p], self.p_grid, color=color, linestyle='-', linewidth=2)
                if idx_m is not None and idx_m < n_wf:
                    ax.plot(self.wf_data[idx_m], self.p_grid, color=color, linestyle='--', linewidth=2)

    def update_weighting_function(self):
        if self.wf_data is not None and self.p_grid is not None:
            self.ax_wf.clear()
            self.ax_wf.plot(self.wf_data.T, self.p_grid, color='gray', alpha=0.05, linewidth=0.5)

            self._plot_wf_lines(self.ax_wf, self.combo_mode.currentText())

            self.ax_wf.set_yscale('log')
            self.ax_wf.invert_yaxis()
            self.ax_wf.set_ylim(1100, 10)
            self.ax_wf.set_xlim(-0.005, 0.12)

            self.ax_wf.yaxis.set_major_formatter(ScalarFormatter())
            mandatory_levels = [1000, 850, 700, 500, 400, 300, 200, 100, 10]
            self.ax_wf.set_yticks(mandatory_levels)
            self.ax_wf.set_yticklabels([str(lev) for lev in mandatory_levels])

            self.ax_wf.set_xlabel("Weighting Function")
            self.ax_wf.set_ylabel("Pressure (hPa)")
            self.ax_wf.set_title("Clear-sky Weighting Functions")

            self.ax_wf.grid(True, which='major', linestyle='-', alpha=0.4)
            self.ax_wf.grid(True, which='minor', linestyle=':', alpha=0.2)
            self.canvas_wf.draw()

    def save_snapshot(self):
        if not self.datasets:
            QMessageBox.warning(self, "No Data", "Please load a directory before saving a snapshot.")
            return

        suggested_name = "irs_multi_snapshot.png"
        file_path, _ = QFileDialog.getSaveFileName(self, "Save Snapshot", suggested_name, "Images (*.png *.jpg *.pdf)")

        if not file_path:
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            from matplotlib import pyplot as plt
            fig = plt.figure(figsize=(18, 6))

            # --- Panel 1: Map ---
            ax_map = fig.add_subplot(1, 3, 1, projection=self.geo_proj)
            ax_map.coastlines(color='white', linewidth=1)
            ax_map.add_feature(cfeature.BORDERS, edgecolor='lightgray', linestyle=':', linewidth=0.5)

            mode = self.combo_mode.currentText()
            is_bt = self.btn_bt.isChecked()
            zoom = self.combo_band_zoom.currentText()
            cmap_name = self.cmap_dict[self.cmap_combo.currentText()]
            plot_data_list = []

            if mode in ["Single Channel", "Spatial Difference"]:
                idx = self.slider_ch1.value()
                plot_data_list = self._extract_map_data(idx, is_bt)
                global_min = float(self.txt_min.text())
                global_max = float(self.txt_max.text())

            elif mode == "Channel Difference":
                d1 = self._extract_map_data(self.slider_ch1.value(), is_bt)
                d2 = self._extract_map_data(self.slider_ch2.value(), is_bt)
                global_min, global_max = np.inf, -np.inf
                for v1, v2 in zip(d1, d2):
                    diff = v1 - v2
                    plot_data_list.append(diff)
                    if self.radio_auto.isChecked():
                        v = diff[np.isfinite(diff)]
                        if len(v) > 0:
                            global_min, global_max = min(global_min, np.nanpercentile(v, 2)), max(global_max, np.nanpercentile(v, 98))
                if self.radio_auto.isChecked():
                    if np.isinf(global_min): global_min = -1
                    if np.isinf(global_max): global_max = 1
                    limit = max(abs(global_min), abs(global_max))
                    global_min, global_max = -limit, limit
                else:
                    global_min = self.user_bt_min if is_bt else self.user_rad_min
                    global_max = self.user_bt_max if is_bt else self.user_rad_max

            elif mode == "RGB Composite":
                d1, d2, d3 = self._get_rgb_gun_data(is_bt)
                plot_data_list = self._build_rgb_composite(d1, d2, d3)

            meshes = []
            for ds, map_data in zip(self.datasets, plot_data_list):
                if mode == "RGB Composite":
                    mesh = ax_map.pcolormesh(ds['lon'], ds['lat'], map_data, transform=ccrs.PlateCarree())
                else:
                    mesh = ax_map.pcolormesh(
                        ds['lon'], ds['lat'], map_data,
                        transform=ccrs.PlateCarree(), cmap=cmap_name,
                        vmin=global_min, vmax=global_max, shading='nearest'
                    )
                meshes.append(mesh)

            if meshes and mode != "RGB Composite":
                cbar = fig.colorbar(meshes[0], ax=ax_map, orientation='horizontal', fraction=0.046, pad=0.06)
                if mode == "Channel Difference":
                    cbar.set_label("Difference (K)" if is_bt else "Difference (Radiance)")
                else:
                    cbar.set_label("Brightness Temp (K)" if is_bt else "Radiance (mW/m²/sr/(cm⁻¹))")

            for pt in self.selected_points:
                ax_map.plot(pt['lon'], pt['lat'], marker='o', markerfacecolor=pt['color'],
                            markeredgecolor='white', markersize=6, transform=ccrs.PlateCarree())

            map_title = self.active_recipe_name if (mode == "RGB Composite" and self.active_recipe_name) else mode
            ax_map.set_title(map_title)

            # --- Panel 2: Spectrum ---
            ax_spec = fig.add_subplot(1, 3, 2)
            if self.selected_points:
                wavenumbers = self.wavenumber_array
                x_data = 10000 / wavenumbers if self.btn_wl.isChecked() else wavenumbers
                x_label = "Wavelength (µm)" if self.btn_wl.isChecked() else "Wavenumber (cm⁻¹)"

                if mode == "Spatial Difference" and len(self.selected_points) >= 2:
                    y_label = "Difference (K)" if is_bt else "Difference (Radiance)"
                else:
                    y_label = "Brightness Temperature (K)" if is_bt else "Radiance (mW/m²/sr/(cm⁻¹))"

                ax_spec_twin = None
                xp_ref = None

                if mode == "Spatial Difference":
                    if len(self.selected_points) == 1:
                        pt = self.selected_points[0]
                        radiance = self._reconstruct_pixel_radiance(self.datasets[pt['file_idx']], pt['r_idx'], pt['c_idx'])
                        y_data = radiance_to_bt(radiance, wavenumbers) if is_bt else radiance
                        xp, yp = self._slice_for_band_zoom(x_data, y_data)
                        xp_ref = xp
                        ax_spec.plot(xp, yp, color=pt['color'], linewidth=0.8, label=f"Pt 1 [{pt['lat']:.2f}°N, {pt['lon']:.2f}°E]")
                    else:
                        pt1 = self.selected_points[-2]
                        pt2 = self.selected_points[-1]
                        rad1 = self._reconstruct_pixel_radiance(self.datasets[pt1['file_idx']], pt1['r_idx'], pt1['c_idx'])
                        rad2 = self._reconstruct_pixel_radiance(self.datasets[pt2['file_idx']], pt2['r_idx'], pt2['c_idx'])
                        y1 = radiance_to_bt(rad1, wavenumbers) if is_bt else rad1
                        y2 = radiance_to_bt(rad2, wavenumbers) if is_bt else rad2
                        xp, yp = self._slice_for_band_zoom(x_data, y2 - y1)
                        xp_ref = xp
                        ax_spec.plot(xp, yp, color='purple', linewidth=0.8, label=f"Diff (Pt {len(self.selected_points)} - Pt {len(self.selected_points)-1})")
                        ax_spec.axhline(0, color='gray', linestyle=':', alpha=0.5)
                else:
                    for i, pt in enumerate(self.selected_points):
                        radiance = self._reconstruct_pixel_radiance(self.datasets[pt['file_idx']], pt['r_idx'], pt['c_idx'])
                        y_data = radiance_to_bt(radiance, wavenumbers) if is_bt else radiance
                        xp, yp = self._slice_for_band_zoom(x_data, y_data)
                        xp_ref = xp

                        ax_spec.plot(xp, yp, color=pt['color'], linewidth=0.8, label=f"Pt {i+1} [{pt['lat']:.2f}°N, {pt['lon']:.2f}°E]")

                        if mode == "Channel Difference" and self.chk_diff_spec.isChecked():
                            if i == 0:
                                ax_spec_twin = ax_spec.twinx()
                                ax_spec_twin.axhline(0, color='gray', linestyle=':', alpha=0.5)
                            ref_val = y_data[self.slider_ch2.value()]
                            xd, yd = self._slice_for_band_zoom(x_data, y_data - ref_val)
                            ax_spec_twin.plot(xd, yd, color=pt['color'], linestyle='--', linewidth=0.8, alpha=0.7, label=f"Pt {i+1} Diff (R-axis)")

                if mode == "Channel Difference" and ax_spec_twin:
                    ax_spec_twin.set_ylabel(f"Difference from Ch 2 ({'K' if is_bt else 'Rad'})")

                x_min, x_max = np.nanmin(xp_ref), np.nanmax(xp_ref)
                self._draw_spec_vlines(ax_spec, wavenumbers, mode, x_min, x_max)

                handles, labels = ax_spec.get_legend_handles_labels()
                if ax_spec_twin is not None:
                    h2, l2 = ax_spec_twin.get_legend_handles_labels()
                    handles += h2
                    labels += l2

                if zoom == "Both" and self.has_mwir:
                    legend_loc = 'upper left' if self.btn_wl.isChecked() else 'upper right'
                else:
                    legend_loc = 'best'
                ax_spec.legend(handles, labels, loc=legend_loc)

                if self.radio_fixed.isChecked() and mode != "RGB Composite" and zoom == "Both":
                    if not (mode == "Spatial Difference" and len(self.selected_points) >= 2):
                        y_min = self.user_bt_min if is_bt else self.user_rad_min
                        y_max = self.user_bt_max if is_bt else self.user_rad_max
                        ax_spec.set_ylim(bottom=y_min, top=y_max)

                ax_spec.set_xlabel(x_label)
                ax_spec.set_ylabel(y_label)
                zoom_title = f" ({zoom})" if zoom != "Both" else ""
                ax_spec.set_title(f"Spectral Analysis{zoom_title}")
                ax_spec.xaxis.set_minor_locator(AutoMinorLocator())
                ax_spec.yaxis.set_minor_locator(AutoMinorLocator())
                ax_spec.grid(True, which='major', linestyle='-', alpha=0.4)
                ax_spec.grid(True, which='minor', linestyle=':', alpha=0.3)
            else:
                ax_spec.text(0.5, 0.5, 'No map coordinates selected', ha='center', va='center', transform=ax_spec.transAxes)

            # --- Panel 3: Weighting Function ---
            ax_wf_snap = fig.add_subplot(1, 3, 3)
            if self.wf_data is not None and self.p_grid is not None:
                ax_wf_snap.plot(self.wf_data.T, self.p_grid, color='gray', alpha=0.05, linewidth=0.5)
                self._plot_wf_lines(ax_wf_snap, mode)

                ax_wf_snap.set_yscale('log')
                ax_wf_snap.invert_yaxis()
                ax_wf_snap.set_ylim(1100, 10)
                ax_wf_snap.set_xlim(-0.005, 0.12)

                ax_wf_snap.yaxis.set_major_formatter(ScalarFormatter())
                mandatory_levels = [1000, 850, 700, 500, 400, 300, 200, 100, 10]
                ax_wf_snap.set_yticks(mandatory_levels)
                ax_wf_snap.set_yticklabels([str(lev) for lev in mandatory_levels])

                ax_wf_snap.set_xlabel("Weighting Function")
                ax_wf_snap.set_ylabel("Pressure (hPa)")
                ax_wf_snap.set_title("Clear-sky Weighting Functions")
                ax_wf_snap.grid(True, which='major', linestyle='-', alpha=0.4)
                ax_wf_snap.grid(True, which='minor', linestyle=':', alpha=0.2)
            else:
                ax_wf_snap.text(0.5, 0.5, 'WF Data Not Loaded', ha='center', va='center', transform=ax_wf_snap.transAxes)

            fig.tight_layout()
            fig.savefig(file_path, dpi=200, bbox_inches='tight')
            plt.close(fig)

            QMessageBox.information(self, "Success", f"Snapshot saved successfully to:\n{file_path.split('/')[-1]}")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save image:\n{str(e)}")
        finally:
            QApplication.restoreOverrideCursor()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    viewer = IRSViewer()
    viewer.show()
    sys.exit(app.exec_())

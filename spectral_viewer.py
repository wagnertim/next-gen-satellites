import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from scipy.spatial import cKDTree
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSplitter, QComboBox, QFileDialog,
    QMessageBox, QProgressBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

# --- Relative Path Configuration (safe for distribution) ---
SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_subset_dir() -> Path:
    rel_to_script = SCRIPT_DIR / "storm_20261023_subset"
    if rel_to_script.exists():
        return rel_to_script
    rel_to_cwd = Path("storm_20261023_subset")
    if rel_to_cwd.exists():
        return rel_to_cwd.resolve()
    return rel_to_script


SUBSET_DIR = resolve_subset_dir()
INIT_WL_UM = 10.3
INIT_LAT, INIT_LON = 34.66, -22.83
DEFAULT_EXTENT = [-35.0, -5.0, 25.0, 55.0]

# WGS-84 semi-major and semi-minor axes (km)
WGS84_A = 6378.137
WGS84_B = 6356.7523142

# Instrument circular IFOV angular diameters (mrad)
IASI_IFOV_MRAD = 14.65
IASI_NG_IFOV_MRAD = 14.69

# Planck inversion constants in cm^-1 and mW/(m^2 sr cm^-1) (matching irs_multispectral.py)
PLANCK_C1 = 1.191042e-5  #[span_1](start_span)[span_1](end_span)
PLANCK_C2 = 1.4387752    #[span_2](start_span)[span_2](end_span)


# --- Spectral & Unit Utilities ---
def wn_to_cm1(wn: np.ndarray) -> np.ndarray:
    wn = np.asarray(wn, dtype=float)
    return wn / 100.0 if np.nanmax(wn) > 10000.0 else wn


def raw_to_w_cm1(rad: np.ndarray, source: str) -> np.ndarray:
    """Convert each sensor's stored radiance into canonical W / (m^2 sr cm^-1)."""
    r = np.asarray(rad, dtype=float)
    fin = r[np.isfinite(r)]
    mx = float(np.max(np.abs(fin))) if fin.size > 0 else 0.0
    if source == "iasi":
        return r * 1e-3 if mx > 1.0 else r
    if source == "iasi_ng":
        return r * 100.0 if mx < 0.05 else r
    if source == "irs":
        return r * 100.0 if mx < 0.02 else r
    raise ValueError(f"Unknown source: {source}")


def extract_canonical_spectrum(wn_raw: np.ndarray, rad_raw: np.ndarray, source: str):
    """Return (wn_cm1, wl_um, rad_w_cm1) sorted by increasing wavelength."""
    wn_cm1 = wn_to_cm1(wn_raw)
    rad_w_cm1 = raw_to_w_cm1(rad_raw, source)
    wl_um = 10000.0 / wn_cm1
    order = np.argsort(wl_um)
    return wn_cm1[order], wl_um[order], np.take(rad_w_cm1, order, axis=-1)


def format_quantity(wn_cm1: np.ndarray, rad_w_cm1: np.ndarray, quantity_mode: str) -> np.ndarray:
    """Convert canonical W/(m^2 sr cm^-1) to W/(m^2 sr um) or Brightness Temperature (K)."""
    wn = np.asarray(wn_cm1, dtype=float)
    r_w_cm1 = np.asarray(rad_w_cm1, dtype=float)
    if quantity_mode == "Brightness Temp (K)":
        rad_mw_cm1 = np.maximum(r_w_cm1 * 1000.0, 1e-10)
        return (PLANCK_C2 * wn) / np.log(1.0 + (PLANCK_C1 * (wn ** 3)) / rad_mw_cm1)  #[span_3](start_span)[span_3](end_span)
    return r_w_cm1 * ((wn ** 2) / 10000.0)


def geo_vza_deg(lat: float, lon: float, sat_lon: float = 0.0) -> float:
    re, h = 6371.0, 42164.0
    cos_g = np.clip(np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(lon - sat_lon)), -1.0, 1.0)
    sin_g = np.sqrt(max(0.0, 1.0 - cos_g ** 2))
    return float(np.rad2deg(np.arctan2(h * sin_g, h * cos_g - re)))


# --- Exact 3D WGS-84 Geodesy & Cone-Ellipsoid Ray Tracing ---
def geodetic_to_ecef(lat_deg: np.ndarray, lon_deg: np.ndarray, h_km: float = 0.0) -> np.ndarray:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    e2 = 1.0 - (WGS84_B ** 2 / WGS84_A ** 2)
    N = WGS84_A / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    x = (N + h_km) * np.cos(lat) * np.cos(lon)
    y = (N + h_km) * np.cos(lat) * np.sin(lon)
    z = (N * (1.0 - e2) + h_km) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def ecef_to_geodetic(xyz: np.ndarray):
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    e2 = 1.0 - (WGS84_B ** 2 / WGS84_A ** 2)
    ep2 = (WGS84_A ** 2 - WGS84_B ** 2) / (WGS84_B ** 2)
    p = np.hypot(x, y)
    th = np.arctan2(WGS84_A * z, WGS84_B * p)
    lon = np.arctan2(y, x)
    lat = np.arctan2(z + ep2 * WGS84_B * np.sin(th) ** 3, p - e2 * WGS84_A * np.cos(th) ** 3)
    return np.rad2deg(lat), np.rad2deg(lon)


def enu_basis(lat_deg: np.ndarray, lon_deg: np.ndarray):
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    zeros = np.zeros_like(lat)
    east = np.stack([-np.sin(lon), np.cos(lon), zeros], axis=-1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1)
    up = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    return east, north, up


def triangulate_for_satellite_ecef(lats_gk, lons_gk, vzas_gk, saas_gk, fallback_r_km=7195.0):
    P = geodetic_to_ecef(lats_gk, lons_gk)
    east, north, up = enu_basis(lats_gk, lons_gk)
    vr = np.deg2rad(np.abs(vzas_gk))[..., None]
    sr = np.deg2rad(saas_gk)[..., None]

    u_sat = np.cos(vr) * up + np.sin(vr) * (np.sin(sr) * east + np.cos(sr) * north)

    valid = (
        np.isfinite(P).all(axis=-1) &
        np.isfinite(u_sat).all(axis=-1) &
        (np.abs(lats_gk) <= 90.0)
    )

    eye3 = np.eye(3)[None, None, :, :]
    M = eye3 - u_sat[:, :, :, None] * u_sat[:, :, None, :]
    M = np.where(valid[:, :, None, None], M, 0.0)
    rhs = np.einsum("gkij,gkj->gki", M, np.where(valid[:, :, None], P, 0.0))

    A = np.sum(M, axis=1)
    b = np.sum(rhs, axis=1)

    S_for = np.full((lats_gk.shape[0], 3), np.nan, dtype=float)
    can_solve = np.sum(valid, axis=1) >= 2
    if np.any(can_solve):
        cond_ok = np.linalg.det(A[can_solve]) > 1e-9
        idx_solve = np.flatnonzero(can_solve)[cond_ok]
        if len(idx_solve) > 0:
            S_sol = np.linalg.solve(A[idx_solve], b[idx_solve][..., None])[..., 0]
            r_sol = np.linalg.norm(S_sol, axis=-1)
            plausible = (r_sol > 6800.0) & (r_sol < 7600.0)
            S_for[idx_solve[plausible]] = S_sol[plausible]

    need_fb = ~np.isfinite(S_for).all(axis=-1) & np.any(valid, axis=1)
    if np.any(need_fb):
        for g in np.flatnonzero(need_fb):
            k0 = int(np.flatnonzero(valid[g])[0])
            P0, u0 = P[g, k0], u_sat[g, k0]
            pu = float(np.dot(P0, u0))
            p2 = float(np.dot(P0, P0))
            disc = max(pu ** 2 - (p2 - fallback_r_km ** 2), 0.0)
            D0 = -pu + np.sqrt(disc)
            S_for[g] = P0 + D0 * u0

    S_all = np.broadcast_to(S_for[:, None, :], P.shape).copy()
    return S_all, P


def trace_wgs84_ifov_polygons(lats_gk, lons_gk, vals_gk, vzas_gk, saas_gk, ifov_mrad, extent, fallback_r_km=7195.0, n_verts=24):
    S_all, P_all = triangulate_for_satellite_ecef(
        lats_gk, lons_gk, vzas_gk, saas_gk, fallback_r_km=fallback_r_km
    )

    lats = lats_gk.ravel()
    lons = lons_gk.ravel()
    vals = vals_gk.ravel()
    S = S_all.reshape(-1, 3)
    P = P_all.reshape(-1, 3)

    w0, w1 = extent[0] - 2.0, extent[1] + 2.0
    s0, s1 = extent[2] - 2.0, extent[3] + 2.0
    keep = (
        np.isfinite(lats) & np.isfinite(lons) & np.isfinite(vals) &
        np.isfinite(S).all(axis=-1) &
        (lons >= w0) & (lons <= w1) & (lats >= s0) & (lats <= s1)
    )
    if not np.any(keep):
        return [], np.array([])

    lats, lons, vals = lats[keep], lons[keep], vals[keep]
    S, P = S[keep], P[keep]

    V = P - S
    D = np.linalg.norm(V, axis=-1, keepdims=True)
    d0 = V / D

    east, _, up = enu_basis(lats, lons)
    e1 = np.cross(d0, up)
    e1_norm = np.linalg.norm(e1, axis=-1, keepdims=True)
    e1 = np.where(e1_norm > 1e-6, e1 / np.maximum(e1_norm, 1e-12), east)
    e2 = np.cross(d0, e1)

    gamma = 0.5 * (ifov_mrad * 1e-3)
    phi = np.linspace(0.0, 2.0 * np.pi, n_verts, endpoint=False)
    d_rays = (
        np.cos(gamma) * d0[:, None, :] +
        np.sin(gamma) * (np.cos(phi)[None, :, None] * e1[:, None, :] +
                         np.sin(phi)[None, :, None] * e2[:, None, :])
    )

    inv_axes = np.array([1.0 / WGS84_A, 1.0 / WGS84_A, 1.0 / WGS84_B])
    S_sc = S[:, None, :] * inv_axes
    d_sc = d_rays * inv_axes

    A = np.sum(d_sc * d_sc, axis=-1)
    B = np.sum(S_sc * d_sc, axis=-1)
    C = np.sum(S_sc * S_sc, axis=-1) - 1.0
    disc = B ** 2 - A * C

    hit = np.all(disc > 0.0, axis=-1)
    S_h, d_h, A_h, B_h, disc_h = S[hit], d_rays[hit], A[hit], B[hit], disc[hit]
    vals_h = vals[hit]

    t = (-B_h - np.sqrt(disc_h)) / A_h
    X = S_h[:, None, :] + t[..., None] * d_h
    v_lat, v_lon = ecef_to_geodetic(X)
    v_lon = v_lon[:, [0]] + ((v_lon - v_lon[:, [0]] + 180.0) % 360.0 - 180.0)

    coords = np.stack([v_lon, v_lat], axis=-1)
    patches = [Polygon(c, closed=True) for c in coords]
    return patches, vals_h


# --- Subset-Backed Sensor Datasets ---
class SubsetSounderDataset:
    def __init__(self, key: str, label: str, color: str, lw: float, extent):
        self.key = key
        self.label = label
        self.color = color
        self.lw = lw
        self.extent = list(extent)
        self.pts_lat = np.array([])
        self.pts_lon = np.array([])
        self.vza_flat = np.array([])
        self.tree = None
        self._canonical_map_cache = {}

    def finalize_index(self):
        if len(self.pts_lat) > 0:
            self.tree = cKDTree(np.column_stack([self.pts_lat, self.pts_lon]))

    def get_map_data(self, target_wl: float, quantity_mode: str):
        wl_key = round(float(target_wl), 4)
        if wl_key not in self._canonical_map_cache:
            self._canonical_map_cache[wl_key] = self._compute_canonical_map(float(target_wl))
        entry = self._canonical_map_cache[wl_key]
        vals_disp = format_quantity(entry["wn_cm1"], entry["vals_w_cm1"], quantity_mode)
        meshes_disp = None
        if entry.get("meshes"):
            meshes_disp = []
            for m_kind, mx, my, mval_w_cm1 in entry["meshes"]:
                mval_disp = format_quantity(entry["wn_cm1"], mval_w_cm1, quantity_mode)
                meshes_disp.append((m_kind, mx, my, np.ma.masked_invalid(mval_disp)))
        return {
            "kind": entry["kind"],
            "patches": entry.get("patches"),
            "meshes": meshes_disp,
            "vals": vals_disp,
            "actual_wl": entry["actual_wl"],
            "actual_wn": entry["wn_cm1"],
            "in_gap": entry.get("in_gap", False),
        }

    def query_nearest(self, lat: float, lon: float):
        if self.tree is None or len(self.pts_lat) == 0:
            return None
        dist, idx = self.tree.query([lat, lon])
        idx = int(idx)
        wn_cm1, wl_um, rad_w_cm1 = self._get_spectrum_by_flat_index(idx)
        return {
            "lat": float(self.pts_lat[idx]),
            "lon": float(self.pts_lon[idx]),
            "dist_deg": float(dist),
            "vza": float(self.vza_flat[idx]) if len(self.vza_flat) > idx else np.nan,
            "wn": wn_cm1,
            "wl": wl_um,
            "rad_w_cm1": rad_w_cm1,
        }

    def _band_wl_bounds(self, band: str):
        bounds = []
        for d in self.dwells:
            b = d["bands"].get(band)
            if b is None:
                continue
            wl_b = 10000.0 / wn_to_cm1(b["wn"])
            wl_b = wl_b[np.isfinite(wl_b)]
            if wl_b.size > 0:
                bounds.append((float(np.min(wl_b)), float(np.max(wl_b))))
        if not bounds:
            return None
        return (min(x[0] for x in bounds), max(x[1] for x in bounds))

    def _compute_canonical_map(self, target_wl: float, pad_um: float = 0.02):
        lw_bounds = self._band_wl_bounds("lwir")
        mw_bounds = self._band_wl_bounds("mwir")

        chosen_band = None
        if lw_bounds is not None and (lw_bounds[0] - pad_um) <= target_wl <= (lw_bounds[1] + pad_um):
            chosen_band = "lwir"
        elif mw_bounds is not None and (mw_bounds[0] - pad_um) <= target_wl <= (mw_bounds[1] + pad_um):
            chosen_band = "mwir"

        if chosen_band is None or chosen_band not in self.eig or not self.dwells:
            nan_meshes = [
                ("quad", d["lon_clean"], d["lat_clean"], np.full_like(d["lat"], np.nan, dtype=float))
                for d in self.dwells
                if d["lat_clean"] is not None and d["lon_clean"] is not None
            ]
            return {
                "kind": "meshes",
                "meshes": nan_meshes,
                "vals_w_cm1": np.array([], dtype=float),
                "actual_wl": target_wl,
                "wn_cm1": 10000.0 / max(target_wl, 1e-6),
                "in_gap": True,
            }

        mean_b, r_glob_b = self.eig[chosen_band]
        meshes, all_vals = [], []
        actual_wl = target_wl
        actual_wn = 10000.0 / max(target_wl, 1e-6)

        for d in self.dwells:
            b = d["bands"].get(chosen_band)
            if b is None:
                continue
            wn_cm1 = wn_to_cm1(b["wn"])
            wl_g = 10000.0 / wn_cm1
            ch = int(np.argmin(np.abs(wl_g - target_wl)))
            actual_wl = float(wl_g[ch])
            actual_wn = float(wn_cm1[ch])

            pg, pl, rl = b["pg"], b["pl"], b["rl"]
            rad_2d = (
                mean_b[ch]
                + np.tensordot(pg, r_glob_b[ch, :pg.shape[-1]], axes=([-1], [0]))
                + np.tensordot(pl, rl[ch, :pl.shape[-1]], axes=([-1], [0]))
            )
            _, _, val_w_2d = extract_canonical_spectrum(np.array([actual_wn]), rad_2d[..., None], "irs")
            val_2d = val_w_2d[..., 0]
            val_2d[~(np.isfinite(d["lat"]) & np.isfinite(d["lon"]))] = np.nan

            if d["lat_clean"] is not None and d["lon_clean"] is not None:
                meshes.append(("quad", d["lon_clean"], d["lat_clean"], val_2d))

            in_ext = (
                np.isfinite(d["lat"]) & np.isfinite(d["lon"]) &
                (d["lon"] >= self.extent[0]) & (d["lon"] <= self.extent[1]) &
                (d["lat"] >= self.extent[2]) & (d["lat"] <= self.extent[3])
            )
            v_sub = val_2d[in_ext & np.isfinite(val_2d)]
            if len(v_sub) > 0:
                all_vals.append(v_sub)

        vals_cat = np.concatenate(all_vals) if all_vals else np.array([], dtype=float)
        return {
            "kind": "meshes",
            "meshes": meshes,
            "vals_w_cm1": vals_cat,
            "actual_wl": actual_wl,
            "wn_cm1": actual_wn,
            "in_gap": False,
        }


    def _get_spectrum_by_flat_index(self, idx: int):
        raise NotImplementedError


class IasiSubsetDataset(SubsetSounderDataset):
    def __init__(self, npz_path: Path, extent):
        super().__init__("iasi", "IASI (0.25 cm⁻¹)", "#ff7f0e", 1.1, extent)
        with np.load(npz_path) as data:
            self.wn = np.asarray(data["wn"], dtype=float)
            self.wl = 10000.0 / wn_to_cm1(self.wn)
            self.lat = np.asarray(data["lat"], dtype=float)
            self.lon = np.asarray(data["lon"], dtype=float)
            self.vza = np.asarray(data["vza"], dtype=float)
            self.saa = np.asarray(data["saa"], dtype=float)
            self.radiance = np.asarray(data["radiance"], dtype=np.float32)

        self.pts_lat = self.lat.ravel()
        self.pts_lon = self.lon.ravel()
        self.vza_flat = np.abs(self.vza.ravel())
        self.finalize_index()

    def _compute_canonical_map(self, target_wl: float):
        ch = int(np.argmin(np.abs(self.wl - target_wl)))
        actual_wl = float(self.wl[ch])
        actual_wn = float(wn_to_cm1(self.wn)[ch])
        _, _, vals_w = extract_canonical_spectrum(np.array([actual_wn]), self.radiance[..., ch][..., None], "iasi")
        patches, vals_h = trace_wgs84_ifov_polygons(
            self.lat, self.lon, vals_w[..., 0], self.vza, self.saa,
            ifov_mrad=IASI_IFOV_MRAD, extent=self.extent, fallback_r_km=WGS84_A + 817.0
        )
        return {
            "kind": "patches", "patches": patches, "vals_w_cm1": vals_h,
            "actual_wl": actual_wl, "wn_cm1": actual_wn, "in_gap": False,
        }

    def _get_spectrum_by_flat_index(self, idx: int):
        rad_1d = self.radiance.reshape(-1, self.radiance.shape[-1])[idx]
        return extract_canonical_spectrum(self.wn, rad_1d, "iasi")


class IasiNgSubsetDataset(SubsetSounderDataset):
    def __init__(self, npz_path: Path, extent):
        super().__init__("iasi_ng", "IASI-NG (0.125 cm⁻¹)", "#1f77b4", 0.9, extent)
        with np.load(npz_path) as data:
            self.wn = np.asarray(data["wn"], dtype=float)
            self.wl = 10000.0 / wn_to_cm1(self.wn)
            self.lat = np.asarray(data["lat"], dtype=float)
            self.lon = np.asarray(data["lon"], dtype=float)
            self.vza = np.asarray(data["vza"], dtype=float)
            self.saa = np.asarray(data["saa"], dtype=float)
            self.r_sat_km = np.asarray(data["r_sat_km"], dtype=float) if "r_sat_km" in data else None
            self.radiance = np.asarray(data["radiance"], dtype=np.float32)

        self.pts_lat = self.lat.ravel()
        self.pts_lon = self.lon.ravel()
        self.vza_flat = np.abs(self.vza.ravel())
        self.finalize_index()

    def _compute_canonical_map(self, target_wl: float):
        ch = int(np.argmin(np.abs(self.wl - target_wl)))
        actual_wl = float(self.wl[ch])
        actual_wn = float(wn_to_cm1(self.wn)[ch])
        _, _, vals_w = extract_canonical_spectrum(np.array([actual_wn]), self.radiance[..., ch][..., None], "iasi_ng")
        r_fb = (
            float(np.nanmedian(self.r_sat_km))
            if self.r_sat_km is not None and np.any(np.isfinite(self.r_sat_km))
            else (WGS84_A + 832.0)
        )
        patches, vals_h = trace_wgs84_ifov_polygons(
            self.lat, self.lon, vals_w[..., 0], self.vza, self.saa,
            ifov_mrad=IASI_NG_IFOV_MRAD, extent=self.extent, fallback_r_km=r_fb
        )
        return {
            "kind": "patches", "patches": patches, "vals_w_cm1": vals_h,
            "actual_wl": actual_wl, "wn_cm1": actual_wn, "in_gap": False,
        }

    def _get_spectrum_by_flat_index(self, idx: int):
        rad_1d = self.radiance.reshape(-1, self.radiance.shape[-1])[idx]
        return extract_canonical_spectrum(self.wn, rad_1d, "iasi_ng")


class IrsSubsetDataset(SubsetSounderDataset):
    def __init__(self, npz_path: Path, extent):
        super().__init__("irs", "MTG-S1 IRS (0.625 cm⁻¹, PC)", "#2ca02c", 1.3, extent)
        with np.load(npz_path) as data:
            n_dwells = int(data["n_dwells"][0]) if "n_dwells" in data else 0
            self.eig = {}
            for band in ["lwir", "mwir"]:
                if f"{band}_mean" in data and f"{band}_r_global" in data:
                    self.eig[band] = (
                        np.asarray(data[f"{band}_mean"], dtype=float),
                        np.asarray(data[f"{band}_r_global"], dtype=float),
                    )

            self.dwells = []
            self._pixel_lookup = []
            lats_all, lons_all, vzas_all = [], [], []

            for i in range(n_dwells):
                lat_c = np.asarray(data[f"dwell_{i}_lat"], dtype=float)
                lon_c = np.asarray(data[f"dwell_{i}_lon"], dtype=float)
                ok_r, ok_c = np.where(np.isfinite(lat_c) & np.isfinite(lon_c))
                lat_clean, lon_clean = None, None
                if ok_r.size > 0:
                    lat_clean = lat_c.copy()
                    lon_clean = lon_c.copy()
                    bad_r, bad_c = np.where(~(np.isfinite(lat_clean) & np.isfinite(lon_clean)))
                    if bad_r.size > 0:
                        tree_rc = cKDTree(np.column_stack([ok_r, ok_c]))
                        _, nn = tree_rc.query(np.column_stack([bad_r, bad_c]))
                        lat_clean[bad_r, bad_c] = lat_clean[ok_r[nn], ok_c[nn]]
                        lon_clean[bad_r, bad_c] = lon_clean[ok_r[nn], ok_c[nn]]

                bands = {}
                for band in ["lwir", "mwir"]:
                    k_wn = f"dwell_{i}_{band}_wn"
                    if k_wn in data:
                        bands[band] = {
                            "wn": np.asarray(data[k_wn], dtype=float),
                            "pg": np.asarray(data[f"dwell_{i}_{band}_pg"], dtype=np.float32),
                            "pl": np.asarray(data[f"dwell_{i}_{band}_pl"], dtype=np.float32),
                            "rl": np.asarray(data[f"dwell_{i}_{band}_rl"], dtype=np.float32),
                        }
                if "lwir" not in bands:
                    continue

                d_idx = len(self.dwells)
                self.dwells.append({
                    "lat": lat_c, "lon": lon_c,
                    "lat_clean": lat_clean, "lon_clean": lon_clean,
                    "bands": bands,
                })

                valid = np.isfinite(lat_c) & np.isfinite(lon_c)
                rr, cc = np.where(valid)
                for r_i, c_i in zip(rr, cc):
                    self._pixel_lookup.append((d_idx, int(r_i), int(c_i)))
                lats_all.append(lat_c[valid])
                lons_all.append(lon_c[valid])
                vzas_all.append(np.array([geo_vza_deg(float(la), float(lo)) for la, lo in zip(lat_c[valid], lon_c[valid])]))

        if lats_all:
            self.pts_lat = np.concatenate(lats_all)
            self.pts_lon = np.concatenate(lons_all)
            self.vza_flat = np.concatenate(vzas_all)
            self.finalize_index()

        lw_wn = self.dwells[0]["bands"]["lwir"]["wn"] if self.dwells else np.linspace(700.0, 1200.0, 10)
        self.wl = 10000.0 / wn_to_cm1(lw_wn)

    def _compute_canonical_map(self, target_wl: float, max_gap_um: float = 0.25):
        if "lwir" not in self.eig or not self.dwells:
            return {
                "kind": "meshes", "meshes": [], "vals_w_cm1": np.array([]),
                "actual_wl": target_wl, "wn_cm1": 10000.0 / max(target_wl, 1e-6), "in_gap": True,
            }

        candidates = []
        for band in ("lwir", "mwir"):
            if band not in self.eig:
                continue
            for d_idx, d in enumerate(self.dwells):
                if band not in d["bands"]:
                    continue
                wn_cm1 = wn_to_cm1(d["bands"][band]["wn"])
                wl_g = 10000.0 / wn_cm1
                ch = int(np.argmin(np.abs(wl_g - target_wl)))
                dist = float(abs(wl_g[ch] - target_wl))
                candidates.append((dist, band, d_idx, ch, float(wl_g[ch]), float(wn_cm1[ch])))

        if not candidates:
            return {
                "kind": "meshes", "meshes": [], "vals_w_cm1": np.array([]),
                "actual_wl": target_wl, "wn_cm1": 10000.0 / max(target_wl, 1e-6), "in_gap": True,
            }

        best_dist, best_band, _, _, best_wl, best_wn = min(candidates, key=lambda item: item[0])
        if best_dist > max_gap_um:
            return {
                "kind": "meshes", "meshes": [], "vals_w_cm1": np.array([]),
                "actual_wl": target_wl, "wn_cm1": 10000.0 / max(target_wl, 1e-6), "in_gap": True,
            }

        mean_b, r_glob_b = self.eig[best_band]
        meshes, all_vals = [], []

        for d in self.dwells:
            if best_band not in d["bands"]:
                continue
            b = d["bands"][best_band]
            wn_cm1 = wn_to_cm1(b["wn"])
            wl_g = 10000.0 / wn_cm1
            ch = int(np.argmin(np.abs(wl_g - target_wl)))

            pg, pl, rl = b["pg"], b["pl"], b["rl"]
            rad_2d = (
                mean_b[ch]
                + np.tensordot(pg, r_glob_b[ch, :pg.shape[-1]], axes=([-1], [0]))
                + np.tensordot(pl, rl[ch, :pl.shape[-1]], axes=([-1], [0]))
            )
            _, _, val_w_2d = extract_canonical_spectrum(np.array([float(wn_cm1[ch])]), rad_2d[..., None], "irs")
            val_2d = val_w_2d[..., 0]
            val_2d[~(np.isfinite(d["lat"]) & np.isfinite(d["lon"]))] = np.nan

            if d["lat_clean"] is not None and d["lon_clean"] is not None:
                meshes.append(("quad", d["lon_clean"], d["lat_clean"], val_2d))

            in_ext = (
                np.isfinite(d["lat"]) & np.isfinite(d["lon"]) &
                (d["lon"] >= self.extent[0]) & (d["lon"] <= self.extent[1]) &
                (d["lat"] >= self.extent[2]) & (d["lat"] <= self.extent[3])
            )
            v_sub = val_2d[in_ext & np.isfinite(val_2d)]
            if len(v_sub) > 0:
                all_vals.append(v_sub)

        vals_cat = np.concatenate(all_vals) if all_vals else np.array([])
        return {
            "kind": "meshes", "meshes": meshes, "vals_w_cm1": vals_cat,
            "actual_wl": best_wl, "wn_cm1": best_wn, "in_gap": False,
        }

    def _get_spectrum_by_flat_index(self, idx: int):
        d_idx, r_i, c_i = self._pixel_lookup[idx]
        d = self.dwells[d_idx]
        wn_parts, wl_parts, rad_parts = [], [], []
        for band in ["mwir", "lwir"]:
            if band not in d["bands"] or band not in self.eig:
                continue
            mean, r_glob = self.eig[band]
            b = d["bands"][band]
            pg = b["pg"][r_i, c_i]
            pl = b["pl"][r_i, c_i]
            rl = b["rl"]
            rad_1d = mean + (r_glob[:, :len(pg)] @ pg) + (rl[:, :len(pl)] @ pl)
            wn_b, wl_b, rad_b = extract_canonical_spectrum(b["wn"], rad_1d, "irs")
            wn_parts.extend([wn_b, np.array([np.nan])])
            wl_parts.extend([wl_b, np.array([np.nan])])
            rad_parts.extend([rad_b, np.array([np.nan])])
        return np.concatenate(wn_parts), np.concatenate(wl_parts), np.concatenate(rad_parts)


# --- Background Subset Loader ---
class SubsetLoaderThread(QThread):
    progress = pyqtSignal(str, int)
    loaded = pyqtSignal(object, object, object, list)
    failed = pyqtSignal(str)

    def __init__(self, subset_dir: Path):
        super().__init__()
        self.subset_dir = subset_dir

    def run(self):
        try:
            iasi_p = self.subset_dir / "iasi_subset.npz"
            ng_p = self.subset_dir / "iasi_ng_subset.npz"
            irs_p = self.subset_dir / "irs_subset.npz"
            for p in (iasi_p, ng_p, irs_p):
                if not p.exists():
                    raise FileNotFoundError(f"Missing subset file: {p}")

            extent = list(DEFAULT_EXTENT)
            with np.load(irs_p) as irs_data:
                if "extent" in irs_data and irs_data["extent"].size == 4:
                    extent = [float(x) for x in irs_data["extent"]]

            self.progress.emit("Loading IASI subset...", 15)
            ds_iasi = IasiSubsetDataset(iasi_p, extent)

            self.progress.emit("Loading IASI-NG subset...", 50)
            ds_ng = IasiNgSubsetDataset(ng_p, extent)

            self.progress.emit("Loading MTG-S1 IRS subset...", 85)
            ds_irs = IrsSubsetDataset(irs_p, extent)

            self.loaded.emit(ds_iasi, ds_ng, ds_irs, extent)
        except Exception as exc:
            self.failed.emit(str(exc))


# --- Dual-Stroke Geography ---
def add_dual_stroke_geography(ax):
    halo = [pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()]
    coast = cfeature.NaturalEarthFeature("physical", "coastline", "50m", edgecolor="black", facecolor="none")
    bords = cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "50m", edgecolor="black", facecolor="none")
    c_art = ax.add_feature(coast, linewidth=0.9, zorder=7)
    c_art.set_path_effects(halo)
    b_art = ax.add_feature(bords, linewidth=0.55, zorder=7)
    b_art.set_path_effects([pe.Stroke(linewidth=1.6, foreground="white"), pe.Normal()])


# --- PyQt5 Main Window ---
class SounderExplorerWindow(QMainWindow):
    def __init__(self, subset_dir: Path):
        super().__init__()
        self.setWindowTitle("IASI / IASI-NG / MTG-S1 IRS — Subset Sounder Explorer")
        self.resize(1600, 1020)

        self.subset_dir = subset_dir
        self.extent = list(DEFAULT_EXTENT)
        self.sensors = []
        self.selected_wl = INIT_WL_UM
        self.query_lat = INIT_LAT
        self.query_lon = INIT_LON
        self._last_cached_spectra = []
        self._syncing_map_lims = False
        self._loader_thread = None

        self.cmap_dict = {"Inferno": "inferno", "Plasma": "plasma", "Viridis": "viridis", "Turbo": "turbo"}
        self.map_axes = []
        self.shared_cax = None
        self.shared_cbar = None
        self.map_data_layers = [None, None, None]
        self.match_markers = []
        self.spec_lines = []
        self.wl_vline = None

        self._init_ui()
        self._start_load(self.subset_dir)
        self.map_data_layers = [[], [], []]

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        top_bar = QHBoxLayout()
        self.btn_open_dir = QPushButton("Load Subset")
        self.btn_open_dir.clicked.connect(self._choose_subset_dir)
        top_bar.addWidget(self.btn_open_dir)

        self.lbl_wl_status = QLabel("Channel: 10.300 µm")
        self.lbl_wl_status.setStyleSheet("font-weight: bold;")
        top_bar.addWidget(self.lbl_wl_status)

        top_bar.addWidget(QLabel("   X Axis:"))
        self.combo_xaxis = QComboBox()
        self.combo_xaxis.addItems(["Wavelength (µm)", "Wavenumber (cm⁻¹)"])
        self.combo_xaxis.currentTextChanged.connect(self.on_xaxis_changed)
        top_bar.addWidget(self.combo_xaxis)

        top_bar.addWidget(QLabel("   Quantity:"))
        self.combo_quantity = QComboBox()
        self.combo_quantity.addItems(["Radiance", "Brightness Temp (K)"])
        self.combo_quantity.currentTextChanged.connect(self.on_quantity_changed)
        top_bar.addWidget(self.combo_quantity)

        top_bar.addWidget(QLabel("   Colormap:"))
        self.combo_cmap = QComboBox()
        self.combo_cmap.addItems(list(self.cmap_dict.keys()))
        self.combo_cmap.currentTextChanged.connect(self._redraw_maps_only)
        top_bar.addWidget(self.combo_cmap)

        top_bar.addStretch()

        self.btn_clear = QPushButton("Clear Markers")
        self.btn_clear.clicked.connect(self.clear_markers)
        top_bar.addWidget(self.btn_clear)

        self.btn_save = QPushButton("Save Snapshot")
        self.btn_save.clicked.connect(self.save_snapshot)
        top_bar.addWidget(self.btn_save)

        main_layout.addLayout(top_bar)

        v_splitter = QSplitter(Qt.Vertical)
        main_layout.addWidget(v_splitter)

        top_widget = QWidget()
        top_layout = QVBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)

        self.fig_maps = plt.figure(figsize=(18, 5.6))
        self.canvas_maps = FigureCanvas(self.fig_maps)
        self.toolbar_maps = NavigationToolbar(self.canvas_maps, self)
        top_layout.addWidget(self.toolbar_maps)
        top_layout.addWidget(self.canvas_maps)

        sensor_defs = [
            ("IASI (0.25 cm⁻¹)", "#ff7f0e", 1.1),
            ("IASI-NG (0.125 cm⁻¹)", "#1f77b4", 0.9),
            ("MTG-S1 IRS (0.625 cm⁻¹, PC)", "#2ca02c", 1.3),
        ]
        panel_w = 0.265
        panel_lefts = [0.055, 0.385, 0.715]
        for left_x, (s_label, s_color, _) in zip(panel_lefts, sensor_defs):
            ax = self.fig_maps.add_axes([left_x, 0.22, panel_w, 0.62], projection=ccrs.PlateCarree())
            ax.set_facecolor("#f2f2f2")
            ax.set_extent(self.extent, crs=ccrs.PlateCarree())
            add_dual_stroke_geography(ax)
            gl = ax.gridlines(draw_labels=True, alpha=0.4, linestyle="--", color="#555555", zorder=6)
            gl.top_labels = gl.right_labels = False
            ax.set_title(s_label, fontsize=10.5)

            mm, = ax.plot(
                [], [], marker="o", markersize=8.5,
                markerfacecolor=s_color, markeredgecolor="white",
                markeredgewidth=1.4, zorder=12, transform=ccrs.PlateCarree()
            )
            self.match_markers.append(mm)
            ax.callbacks.connect("xlim_changed", self._on_map_xlim_changed)
            ax.callbacks.connect("ylim_changed", self._on_map_ylim_changed)
            self.map_axes.append(ax)

        self.shared_cax = self.fig_maps.add_axes([0.22, 0.08, 0.56, 0.028])

        self.canvas_maps.mpl_connect("button_press_event", self.on_map_click)
        self.canvas_maps.mpl_connect("scroll_event", self.on_map_scroll)
        v_splitter.addWidget(top_widget)

        bot_widget = QWidget()
        bot_layout = QVBoxLayout(bot_widget)
        bot_layout.setContentsMargins(0, 0, 0, 0)

        self.fig_spec = plt.figure(figsize=(18, 4.6))
        self.canvas_spec = FigureCanvas(self.fig_spec)
        self.toolbar_spec = NavigationToolbar(self.canvas_spec, self)
        bot_layout.addWidget(self.toolbar_spec)
        bot_layout.addWidget(self.canvas_spec)

        self.ax_spec = self.fig_spec.add_subplot(111)
        self.fig_spec.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.14)

        for s_label, s_color, s_lw in sensor_defs:
            ln, = self.ax_spec.plot([], [], label=s_label, color=s_color, lw=s_lw, alpha=0.92)
            self.spec_lines.append(ln)

        self.wl_vline = self.ax_spec.axvline(
            self._wl_to_xaxis(self.selected_wl), color="#333333", linestyle="--", linewidth=1.3, alpha=0.9, label="Selected Channel"
        )
        self.ax_spec.set_xlim(4.0, 15.5)
        self.ax_spec.set_ylim(0.0, 10.0)
        self.ax_spec.set_xlabel("Wavelength (µm)")
        self.ax_spec.set_ylabel("Radiance (W m⁻² sr⁻¹ µm⁻¹)")
        self.ax_spec.grid(True, alpha=0.3)
        self.ax_spec.legend(loc="upper right")
        self.spec_title = self.ax_spec.set_title("Loading subset files...", fontsize=11)

        self.canvas_spec.mpl_connect("button_press_event", self.on_spec_click)
        self.canvas_spec.mpl_connect("scroll_event", self.on_spec_scroll)

        v_splitter.addWidget(bot_widget)
        v_splitter.setSizes([520, 440])

        self.lbl_status = QLabel("Initializing...")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFixedWidth(240)
        self.statusBar().addWidget(self.lbl_status, 1)
        self.statusBar().addPermanentWidget(self.progress_bar)

    def _set_status(self, text: str, pct: int = None):
        self.lbl_status.setText(text)
        if pct is not None:
            self.progress_bar.setValue(max(0, min(100, int(pct))))
        QApplication.processEvents()

    def _choose_subset_dir(self):
        chosen = QFileDialog.getExistingDirectory(self, "Select Subset Directory", str(self.subset_dir))
        if chosen:
            self._start_load(Path(chosen))

    def _start_load(self, folder: Path):
        self.subset_dir = folder
        self._set_status(f"Loading subsets from {folder.name}/...", 5)
        self._loader_thread = SubsetLoaderThread(folder)
        self._loader_thread.progress.connect(self._set_status)
        self._loader_thread.loaded.connect(self._on_subsets_loaded)
        self._loader_thread.failed.connect(self._on_load_failed)
        self._loader_thread.start()

    def _on_subsets_loaded(self, ds_iasi, ds_ng, ds_irs, extent):
        self.sensors = [ds_iasi, ds_ng, ds_irs]
        self.extent = list(extent)
        self._syncing_map_lims = True
        try:
            for ax in self.map_axes:
                ax.set_extent(self.extent, crs=ccrs.PlateCarree())
        finally:
            self._syncing_map_lims = False
        self.set_wavelength_and_refresh(INIT_WL_UM, query_lat=INIT_LAT, query_lon=INIT_LON)
        self._set_status(
            f"Ready ({self.subset_dir.name}/) — IASI: {len(ds_iasi.pts_lat):,} | IASI-NG: {len(ds_ng.pts_lat):,} | IRS: {len(ds_irs.pts_lat):,}",
            100
        )

    def _on_load_failed(self, err_msg: str):
        self._set_status(f"Subset load error: {err_msg}", 0)
        QMessageBox.critical(self, "Subset Load Error", err_msg)

    # --- Synchronized Map Zoom / Pan ---
    def _on_map_xlim_changed(self, changed_ax):
        if self._syncing_map_lims:
            return
        self._syncing_map_lims = True
        try:
            new_xlim = changed_ax.get_xlim()
            for ax in self.map_axes:
                if ax is not changed_ax:
                    ax.set_xlim(new_xlim)
            self.canvas_maps.draw_idle()
        finally:
            self._syncing_map_lims = False

    def _on_map_ylim_changed(self, changed_ax):
        if self._syncing_map_lims:
            return
        self._syncing_map_lims = True
        try:
            new_ylim = changed_ax.get_ylim()
            for ax in self.map_axes:
                if ax is not changed_ax:
                    ax.set_ylim(new_ylim)
            self.canvas_maps.draw_idle()
        finally:
            self._syncing_map_lims = False

    def on_map_scroll(self, event):
        if event.inaxes not in self.map_axes or event.xdata is None or event.ydata is None:
            return
        scale = 0.72 if event.step > 0 else 1.38
        x0, x1 = event.inaxes.get_xlim()
        y0, y1 = event.inaxes.get_ylim()
        cx, cy = float(event.xdata), float(event.ydata)
        nx0, nx1 = max(-180.0, cx + (x0 - cx) * scale), min(180.0, cx + (x1 - cx) * scale)
        ny0, ny1 = max(-90.0, cy + (y0 - cy) * scale), min(90.0, cy + (y1 - cy) * scale)
        if abs(nx1 - nx0) > 1e-3 and abs(ny1 - ny0) > 1e-3:
            self._syncing_map_lims = True
            try:
                for ax in self.map_axes:
                    ax.set_xlim(nx0, nx1)
                    ax.set_ylim(ny0, ny1)
            finally:
                self._syncing_map_lims = False
            self.canvas_maps.draw_idle()

    # --- Axis & Quantity Helpers ---
    def _is_wavenumber_xaxis(self) -> bool:
        return self.combo_xaxis.currentText() == "Wavenumber (cm⁻¹)"

    def _quantity_mode(self) -> str:
        return self.combo_quantity.currentText()

    def _wl_to_xaxis(self, wl_um: float) -> float:
        return (10000.0 / wl_um) if self._is_wavenumber_xaxis() else wl_um

    def _xaxis_to_wl(self, x_val: float) -> float:
        return (10000.0 / max(x_val, 1e-6)) if self._is_wavenumber_xaxis() else x_val

    def _default_xaxis_limits(self):
        return (645.0, 2500.0) if self._is_wavenumber_xaxis() else (4.0, 15.5)

    def _update_channel_label(self, actual_wl: float = None):
        wl = self.selected_wl if actual_wl is None else actual_wl
        wn = 10000.0 / max(wl, 1e-6)
        self.lbl_wl_status.setText(
            f"Channel: {wn:.2f} cm⁻¹ ({wl:.3f} µm)" if self._is_wavenumber_xaxis() else f"Channel: {wl:.3f} µm ({wn:.2f} cm⁻¹)"
        )

    def _get_cmap_name(self):
        return self.cmap_dict.get(self.combo_cmap.currentText(), "inferno")

    def _quantity_unit_label(self) -> str:
        return "K" if self._quantity_mode() == "Brightness Temp (K)" else "W m⁻² sr⁻¹ µm⁻¹"

    def _compute_global_norm(self, map_infos: list[dict]) -> Normalize:
        pooled = []
        for info in map_infos:
            if info.get("in_gap", False):
                continue
            v = np.asarray(np.ma.filled(info["vals"], np.nan), dtype=float)
            fin = v[np.isfinite(v)]
            if fin.size > 0:
                pooled.append(fin)
        if pooled:
            all_v = np.concatenate(pooled)
            vmin, vmax = np.percentile(all_v, [2, 98])
            if np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin:
                return Normalize(vmin=float(vmin), vmax=float(vmax))
            return Normalize(vmin=float(np.min(all_v)), vmax=float(np.max(all_v)) + 1e-6)
        return Normalize(vmin=240.0, vmax=300.0) if self._quantity_mode() == "Brightness Temp (K)" else Normalize(vmin=4.0, vmax=9.0)

    def _autoscale_spec_ylim(self):
        x0, x1 = sorted(self.ax_spec.get_xlim())
        is_bt = self._quantity_mode() == "Brightness Temp (K)"
        ymin_val, ymax_val = np.inf, -np.inf
        for ln in self.spec_lines:
            xd = np.asarray(ln.get_xdata(), dtype=float)
            yd = np.asarray(ln.get_ydata(), dtype=float)
            if xd.size == 0 or yd.size == 0:
                continue
            m = np.isfinite(xd) & np.isfinite(yd) & (xd >= x0) & (xd <= x1)
            if np.any(m):
                sub = yd[m]
                ymin_val = min(ymin_val, float(np.nanmin(sub)))
                ymax_val = max(ymax_val, float(np.nanmax(sub)))
        if np.isfinite(ymin_val) and np.isfinite(ymax_val) and ymax_val > ymin_val:
            pad = max(0.05 * (ymax_val - ymin_val), 0.25 if not is_bt else 2.0)
            low = 0.0 if (not is_bt and ymin_val >= 0.0) else (ymin_val - pad)
            self.ax_spec.set_ylim(low, ymax_val + pad)
        else:
            self.ax_spec.set_ylim(200.0, 310.0) if is_bt else self.ax_spec.set_ylim(0.0, 10.0)

    # --- Rendering ---
    def _render_all_maps(self, map_infos: list[dict]):
        cmap = plt.get_cmap(self._get_cmap_name())
        norm = self._compute_global_norm(map_infos)
        primary_mappable = None

        # In SounderExplorerWindow._render_all_maps:
        for idx, (ax, sensor, map_info) in enumerate(zip(self.map_axes, self.sensors, map_infos)):
            cur_xlim, cur_ylim = ax.get_xlim(), ax.get_ylim()

            for artist in self.map_data_layers[idx]:
                try:
                    artist.remove()
                except Exception:
                    pass
            self.map_data_layers[idx] = []

            mappable = None
            in_gap = bool(map_info.get("in_gap", False))
            if not in_gap:
                if map_info["kind"] == "patches" and map_info["patches"]:
                    pc = PatchCollection(
                        map_info["patches"], cmap=cmap, norm=norm,
                        edgecolors="none", alpha=1.0, zorder=3, transform=ccrs.PlateCarree()
                    )
                    pc.set_array(np.asarray(map_info["vals"], dtype=float))
                    pc.set_norm(norm)
                    pc.set_clim(norm.vmin, norm.vmax)
                    ax.add_collection(pc)
                    self.map_data_layers[idx].append(pc)
                    mappable = pc
                elif map_info["kind"] == "meshes" and map_info["meshes"]:
                    for kind, x_g, y_g, v_g in map_info["meshes"]:
                        if kind == "quad":
                            v_masked = np.ma.masked_invalid(np.asarray(np.ma.filled(v_g, np.nan), dtype=float))
                            mesh = ax.pcolormesh(
                                x_g, y_g, v_masked, cmap=cmap, norm=norm,
                                shading="nearest", zorder=3, transform=ccrs.PlateCarree()
                            )
                            mesh.set_norm(norm)
                            mesh.set_clim(norm.vmin, norm.vmax)
                            self.map_data_layers[idx].append(mesh)
                            if mappable is None:
                                mappable = mesh

        if primary_mappable is not None and self.shared_cax is not None:
            self.shared_cax.clear()
            self.shared_cbar = self.fig_maps.colorbar(primary_mappable, cax=self.shared_cax, orientation="horizontal")
            self.shared_cbar.ax.tick_params(labelsize=8.5)
            self.shared_cbar.set_label(f"Global {self._quantity_mode()} ({self._quantity_unit_label()})", fontsize=9)

    def _redraw_maps_only(self):
        if not self.sensors:
            return
        map_infos = [s.get_map_data(self.selected_wl, self._quantity_mode()) for s in self.sensors]
        self._render_all_maps(map_infos)
        self.canvas_maps.draw()
        self.canvas_maps.flush_events()

    def on_xaxis_changed(self):
        self._redraw_maps_only()
        self._refresh_spectra_display(xlim=self._default_xaxis_limits())
        self._update_channel_label()

    def on_quantity_changed(self):
        cur_xlim = tuple(sorted(self.ax_spec.get_xlim()))
        self._redraw_maps_only()
        self._refresh_spectra_display(xlim=cur_xlim)
        self._update_channel_label()

    def set_wavelength_and_refresh(self, new_wl: float, query_lat: float = None, query_lon: float = None):
        if not self.sensors:
            return
        self.selected_wl = float(new_wl)
        self._update_channel_label(self.selected_wl)

        map_infos = []
        for idx, sensor in enumerate(self.sensors):
            self._set_status(f"Updating {sensor.label} map at {self.selected_wl:.3f} µm...", 90 + idx * 3)
            map_infos.append(sensor.get_map_data(self.selected_wl, self._quantity_mode()))

        self._render_all_maps(map_infos)
        if self.wl_vline is not None:
            x_pos = self._wl_to_xaxis(self.selected_wl)
            self.wl_vline.set_xdata([x_pos, x_pos])

        if query_lat is not None and query_lon is not None:
            self.update_spectra_at_location(query_lat, query_lon)
        elif self.query_lat is not None and self.query_lon is not None:
            self._refresh_spectra_display(xlim=tuple(sorted(self.ax_spec.get_xlim())))

        self.canvas_maps.draw()
        self.canvas_maps.flush_events()
        self.canvas_spec.draw()
        self.canvas_spec.flush_events()
        self._set_status("Ready", 100)

    def _refresh_spectra_display(self, xlim=None):
        qmode = self._quantity_mode()
        is_wn = self._is_wavenumber_xaxis()
        for entry, ln in zip(self._last_cached_spectra, self.spec_lines):
            if entry is None:
                ln.set_data([], [])
                continue
            ln.set_data(entry["wn"] if is_wn else entry["wl"], format_quantity(entry["wn"], entry["rad_w_cm1"], qmode))
        if self.wl_vline is not None:
            x_pos = self._wl_to_xaxis(self.selected_wl)
            self.wl_vline.set_xdata([x_pos, x_pos])
        self.ax_spec.set_xlabel("Wavenumber (cm⁻¹)" if is_wn else "Wavelength (µm)")
        self.ax_spec.set_ylabel("Brightness Temp (K)" if qmode == "Brightness Temp (K)" else "Radiance (W m⁻² sr⁻¹ µm⁻¹)")
        target_xlim = xlim if xlim is not None else self._default_xaxis_limits()
        self.ax_spec.set_xlim(min(target_xlim), max(target_xlim))
        self._autoscale_spec_ylim()
        self.canvas_spec.draw()
        self.canvas_spec.flush_events()

    def update_spectra_at_location(self, lat: float, lon: float):
        if not self.sensors:
            return
        self.query_lat, self.query_lon = float(lat), float(lon)
        parts = [f"Query ({lat:.2f}°N, {lon:.2f}°E)"]
        self._last_cached_spectra = []
        for sensor, mm in zip(self.sensors, self.match_markers):
            res = sensor.query_nearest(lat, lon)
            if res is None:
                mm.set_data([], [])
                self._last_cached_spectra.append(None)
                continue
            mm.set_data([res["lon"]], [res["lat"]])
            self._last_cached_spectra.append(res)
            vza_str = f", VZA {res['vza']:.1f}°" if np.isfinite(res["vza"]) else ""
            parts.append(f"{sensor.key.upper()} ({res['lat']:.2f}°N, {res['lon']:.2f}°E{vza_str})")
        self._refresh_spectra_display(xlim=tuple(sorted(self.ax_spec.get_xlim())))
        self.spec_title.set_text("  |  ".join(parts))
        self.canvas_maps.draw()
        self.canvas_spec.draw()

    def on_map_click(self, event):
        if not self.sensors or event.inaxes not in self.map_axes or event.xdata is None or event.ydata is None:
            return
        if getattr(self.toolbar_maps, "mode", "") != "":
            return
        lon_lat = ccrs.PlateCarree().transform_point(event.xdata, event.ydata, event.inaxes.projection)
        if np.isfinite(lon_lat[0]) and np.isfinite(lon_lat[1]):
            self.update_spectra_at_location(float(lon_lat[1]), float(lon_lat[0]))

    def on_spec_click(self, event):
        if not self.sensors or event.inaxes != self.ax_spec or event.xdata is None:
            return
        if getattr(self.toolbar_spec, "mode", "") != "" or event.button != 1:
            return
        if event.dblclick:
            self._refresh_spectra_display(xlim=self._default_xaxis_limits())
            return
        x_val = float(event.xdata)
        if np.isfinite(x_val) and x_val > 0.0:
            self.set_wavelength_and_refresh(self._xaxis_to_wl(x_val))

    def on_spec_scroll(self, event):
        if event.inaxes != self.ax_spec or event.xdata is None:
            return
        scale = 0.7 if event.step > 0 else 1.4
        x0, x1 = self.ax_spec.get_xlim()
        cx = float(event.xdata)
        nx0, nx1 = cx + (x0 - cx) * scale, cx + (x1 - cx) * scale
        if abs(nx1 - nx0) > 1e-4:
            self.ax_spec.set_xlim(nx0, nx1)
        self._autoscale_spec_ylim()
        self.canvas_spec.draw_idle()

    def clear_markers(self):
        self.query_lat = self.query_lon = None
        self._last_cached_spectra = []
        for mm, ln in zip(self.match_markers, self.spec_lines):
            mm.set_data([], [])
            ln.set_data([], [])
        self.spec_title.set_text("Markers cleared — click any map to select a location")
        self.canvas_maps.draw()
        self.canvas_spec.draw()

    def save_snapshot(self):
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Explorer Snapshot", "sounder_explorer_snapshot.png", "Images (*.png *.jpg *.pdf)"
        )
        if not out_path:
            return
        try:
            self.fig_maps.savefig(str(Path(out_path).with_name(Path(out_path).stem + "_maps.png")), dpi=200, bbox_inches="tight")
            self.fig_spec.savefig(out_path, dpi=200, bbox_inches="tight")
            QMessageBox.information(self, "Saved", f"Saved snapshot to:\n{out_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))


def main():
    app = QApplication(sys.argv)
    win = SounderExplorerWindow(SUBSET_DIR)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

"""Real 2D Shallow-Water Wave + Vorticity-Advection Ink Dispersion Fluid Simulator
& Deformable Capillary Cellulose Sponge Physics (`真实浅水波与墨汁入水涡旋扩散流体物理仿真`).

Designed as a fast (< 2 ms/frame in pure NumPy + OpenCV), standalone, reusable physics module
for both MuJoCo dynamic textures/meshes and Isaac Sim 5.1 RTX PathTracing animated USD stages
(`UsdGeom.Mesh` `points.timeSamples` + `normals.timeSamples` + `UsdUVTexture`).

Key physical components:
1. `BowlFluidSimulator`:
   - Coupled 2D Shallow-Water Gravity-Capillary Wave PDE (`eta`, `w`) on an `N x N` (`112 x 112`)
     grid masked to the circular stainless-steel bowl (`R = 0.0625 m`, rest surface `z = 0.035 m`)
     with exact conservative 9-point isotropic Neumann reflective wall boundary conditions.
   - Strictly contact-gated underwater forcing (`z_tip < z_water_surface`): vertical plunge/tap
     displacement (`dz_tip/dt`) and horizontal shaft wake (`vx_brush, vy_brush`) excite genuine
     traveling circular ripples, bow-wave/meniscus wakes, and curved wall reflections (`c_wave ~ 0.38 m/s`).
   - Coupled 2D Incompressible Navier-Stokes swirl solver (`u`, `v`) with spectral Brinkman-Neumann
     pressure projection, Fedkiw-Stam-Jensen vorticity confinement, and flux-limited MacCormack
     semi-Lagrangian advection + physical diffusion of multi-color Beer-Lambert ink (`c_rgb`, `rho`),
     producing authentic curling calligraphy ink ribbons and vortex clouds (`墨汁入水云雾状涡旋扩散`).
2. `build_water_mesh_topology` / `BowlFluidSimulator.sample_water_mesh_state` / `render_water_rgba_texture`:
   - Smooth polar-disk 3D deformable water surface mesh (`1,793` vertices for `28 x 64`) with
     analytical smooth heightfield normals and Beer-Lambert RGBA textures (`256 x 256` uint8).
3. `SpongePhysicsState`:
   - Viscoelastic Kelvin-Voigt + porous-relaxation 2D top-surface indentation (`1.5..3.0 mm` press dent
     with realistic rebound), 3D deformable rounded-sponge USD mesh exporter, and porous Lucas-Washburn
     capillary watercolor moisture/pigment ring spreading on a `256 x 256` cellulose sponge texture.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

try:
    from scipy.fft import irfft2 as _irfft2, rfft2 as _rfft2
except ImportError:  # pragma: no cover
    from numpy.fft import irfft2 as _irfft2, rfft2 as _rfft2


# 9-point Oono-Puri isotropic stencil (O(dx^4) rotational isotropy for circular ripples & wall reflections)
_W9_NEIGHBORS = np.array(
    [
        [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0],
        [4.0 / 6.0, 0.0, 4.0 / 6.0],
        [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0],
    ],
    dtype=np.float32,
)

_MORPH_3X3 = np.ones((3, 3), dtype=np.uint8)


def _normalize_rgb01(rgb: np.ndarray | tuple[float, float, float] | list[float] | None) -> np.ndarray:
    """Convert an RGB color in either [0, 1] float or [0, 255] float/uint8 into [0, 1] float32."""
    if rgb is None:
        return np.array([0.10, 0.10, 0.11], dtype=np.float32)
    arr = np.asarray(rgb, dtype=np.float32).reshape(3)
    if getattr(rgb, "dtype", None) == np.uint8 or float(arr.max()) > 1.001:
        arr = arr * np.float32(1.0 / 255.0)
    return np.clip(arr, 0.0, 1.0)


def build_water_mesh_topology(
    radius: float = 0.0625,
    n_rings: int = 28,
    n_sectors: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a smooth circular polar-disk mesh for USD `UsdGeom.Mesh` & MuJoCo flex/mesh.

    Default `(n_rings=28, n_sectors=64)` yields `1 + 28 * 64 = 1,793` vertices and `3,520`
    counter-clockwise (+Z upward normal) triangles.

    UV convention (`st` in `[0, 1]^2`):
      `s = 0.5 + 0.5 * (x / radius)` (`-X -> 0`, `+X -> 1`)
      `t = 0.5 + 0.5 * (y / radius)` (`-Y -> 0`, `+Y -> 1`)
    which matches `render_water_rgba_texture(..., flip_y=True)` under OpenGL / USD `UsdUVTexture`
    (where image row 0 corresponds to `t = 1`, i.e. `+Y`).

    Returns:
        rest_xy: `(V, 2)` float32 vertex positions in bowl local XY meters.
        uvs: `(V, 2)` float32 texture coordinates in `[0, 1]`.
        face_indices: `(3 * F,)` int32 flat triangle vertex indices (`faceVertexIndices`).
        face_counts: `(F,)` int32 polygon vertex counts (`faceVertexCounts`, all `3`).
    """
    n_rings = max(2, int(n_rings))
    n_sectors = max(8, int(n_sectors))
    r_max = float(radius)

    n_verts = 1 + n_rings * n_sectors
    rest_xy = np.zeros((n_verts, 2), dtype=np.float32)
    uvs = np.empty((n_verts, 2), dtype=np.float32)
    uvs[0] = (0.5, 0.5)

    angles = np.linspace(0.0, 2.0 * math.pi, n_sectors, endpoint=False, dtype=np.float32)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Slight radial refinement near outer meniscus while keeping uniform smoothness in interior
    ring_frac = np.linspace(1.0 / n_rings, 1.0, n_rings, dtype=np.float32)
    ring_radii = r_max * (0.92 * ring_frac + 0.08 * np.sin(0.5 * math.pi * ring_frac))

    for k_idx, rk in enumerate(ring_radii):
        v0 = 1 + k_idx * n_sectors
        v1 = v0 + n_sectors
        xs = rk * cos_a
        ys = rk * sin_a
        rest_xy[v0:v1, 0] = xs
        rest_xy[v0:v1, 1] = ys
        uvs[v0:v1, 0] = 0.5 + 0.5 * (xs / r_max)
        uvs[v0:v1, 1] = 0.5 + 0.5 * (ys / r_max)

    tris: list[tuple[int, int, int]] = []
    for s in range(n_sectors):
        sn = (s + 1) % n_sectors
        tris.append((0, 1 + s, 1 + sn))

    for k in range(1, n_rings):
        inner_base = 1 + (k - 1) * n_sectors
        outer_base = 1 + k * n_sectors
        for s in range(n_sectors):
            sn = (s + 1) % n_sectors
            i0 = inner_base + s
            i1 = inner_base + sn
            o0 = outer_base + s
            o1 = outer_base + sn
            tris.append((i0, o0, o1))
            tris.append((i0, o1, i1))

    face_indices = np.asarray(tris, dtype=np.int32).reshape(-1)
    face_counts = np.full(len(tris), 3, dtype=np.int32)
    return rest_xy, uvs, face_indices, face_counts


def sample_water_mesh_from_grid(
    eta_grid: np.ndarray,
    rest_xy: np.ndarray,
    radius: float = 0.0625,
    water_rest_z: float = 0.035,
    height_scale: float = 1.0,
    normal_gain: float = 1.15,
    rim_meniscus_m: float = 0.00028,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `(vertices_3d, vertex_normals_3d)` on a circular disk mesh from an `N x N` wave heightfield."""
    eta = np.asarray(eta_grid, dtype=np.float32)
    n_grid = eta.shape[0]
    r_max = float(radius)
    dx = (2.0 * r_max) / float(n_grid - 1)

    scale_idx = np.float32(float(n_grid - 1) / (2.0 * r_max))
    map_x = ((rest_xy[:, 0] + np.float32(r_max)) * scale_idx).reshape(-1, 1)
    map_y = ((rest_xy[:, 1] + np.float32(r_max)) * scale_idx).reshape(-1, 1)

    eta_scaled = eta * np.float32(height_scale)
    dz_dx_grid = cv2.Sobel(eta_scaled, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / (8.0 * dx), borderType=cv2.BORDER_REPLICATE)
    dz_dy_grid = cv2.Sobel(eta_scaled, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / (8.0 * dx), borderType=cv2.BORDER_REPLICATE)

    eta_v = cv2.remap(eta_scaled, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
    gx_v = cv2.remap(dz_dx_grid, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
    gy_v = cv2.remap(dz_dy_grid, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]

    r_v = np.hypot(rest_xy[:, 0], rest_xy[:, 1])
    if rim_meniscus_m > 0.0:
        decay_len = np.float32(0.0020)
        exp_rim = np.exp(-np.maximum(np.float32(0.0), np.float32(r_max) - r_v) / decay_len)
        meniscus = np.float32(rim_meniscus_m) * exp_rim
        dmen_dr = np.float32(rim_meniscus_m / 0.0020) * exp_rim
        inv_r = np.float32(1.0) / np.maximum(r_v, np.float32(1e-5))
        inv_r = np.where(r_v > 1e-5, inv_r, np.float32(0.0))
        gx_v = gx_v + dmen_dr * rest_xy[:, 0] * inv_r
        gy_v = gy_v + dmen_dr * rest_xy[:, 1] * inv_r
    else:
        meniscus = np.float32(0.0)

    verts = np.empty((len(rest_xy), 3), dtype=np.float32)
    verts[:, 0] = rest_xy[:, 0]
    verts[:, 1] = rest_xy[:, 1]
    verts[:, 2] = np.float32(water_rest_z) + eta_v + meniscus

    ng = np.float32(normal_gain)
    nx = -ng * gx_v
    ny = -ng * gy_v
    inv_norm = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + np.float32(1.0))
    normals = np.empty((len(rest_xy), 3), dtype=np.float32)
    normals[:, 0] = nx * inv_norm
    normals[:, 1] = ny * inv_norm
    normals[:, 2] = inv_norm
    return verts, normals


class BowlFluidSimulator:
    """Coupled 2D Shallow-Water Wave + Incompressible Vorticity-Advection Ink Dispersion Simulator.

    Grid coordinates (`N = 112` default):
      `x` along axis 1 (`col = 0 .. N-1` -> `-R .. +R`)
      `y` along axis 0 (`row = 0 .. N-1` -> `-R .. +R`)
    """

    def __init__(
        self,
        radius: float = 0.0625,
        water_rest_z: float = 0.035,
        grid_size: int = 112,
        c_wave: float = 0.38,
        wave_damping: float = 1.55,
        wave_smoothing: float = 0.025,
        swirl_damping: float = 0.62,
        vorticity_confinement: float = 3.2,
        ink_diffusivity: float = 1.15e-6,
        mesh_rings: int = 28,
        mesh_sectors: int = 64,
    ) -> None:
        self.radius = float(radius)
        self.water_rest_z = float(water_rest_z)
        self.N = int(grid_size)
        self.grid_size = self.N
        self.dx = (2.0 * self.radius) / float(self.N - 1)

        self.c_wave = float(c_wave)
        self.wave_damping = float(wave_damping)
        self.wave_smoothing = float(wave_smoothing)
        self.swirl_damping = float(swirl_damping)
        self.vorticity_confinement = float(vorticity_confinement)
        self.ink_diffusivity = float(ink_diffusivity)

        # Grid coordinate arrays (strictly float32 throughout for SIMD speed)
        coords = np.linspace(-self.radius, self.radius, self.N, dtype=np.float32)
        self.x_grid, self.y_grid = np.meshgrid(coords, coords)
        self.r_grid = np.hypot(self.x_grid, self.y_grid).astype(np.float32)

        # Circular bowl masks & outward unit wall normal
        self.fluid_mask = (self.r_grid <= self.radius).astype(np.float32)
        self._fluid_count = np.float32(np.sum(self.fluid_mask))
        self._inv_fluid_count = np.float32(1.0 / max(float(self._fluid_count), 1.0))
        self.smooth_mask = np.clip((self.radius - self.r_grid) / (1.6 * self.dx), 0.0, 1.0).astype(np.float32)
        self.wall_collar = (
            np.clip((self.r_grid - (self.radius - 2.6 * self.dx)) / (2.6 * self.dx), 0.0, 1.0) * self.fluid_mask
        ).astype(np.float32)
        self._vc_fade = np.clip((self.radius - 3.2 * self.dx - self.r_grid) / (3.0 * self.dx), 0.0, 1.0).astype(np.float32)

        inv_r = np.float32(1.0) / np.maximum(self.r_grid, np.float32(1e-6))
        self.wall_nx = (self.x_grid * inv_r).astype(np.float32)
        self.wall_ny = (self.y_grid * inv_r).astype(np.float32)

        # Precompute static neighbor weight sum & inverse for exact conservative Neumann Laplacian
        self._wm9 = cv2.filter2D(self.fluid_mask, cv2.CV_32F, _W9_NEIGHBORS, borderType=cv2.BORDER_CONSTANT)
        self._inv_wm9 = np.where(self._wm9 > 1e-4, 1.0 / np.maximum(self._wm9, 1e-4), 0.0).astype(np.float32) * self.fluid_mask
        self._inv_dx2 = np.float32(1.0 / (self.dx * self.dx))
        self._inv_2dx = np.float32(0.5 / self.dx)
        self._dx2 = np.float32(self.dx * self.dx)

        # Precompute base pixel index grids for cv2.remap semi-Lagrangian / MacCormack advection
        idx_1d = np.arange(self.N, dtype=np.float32)
        self._ix_grid, self._iy_grid = np.meshgrid(idx_1d, idx_1d)
        self._max_trace_r2_px = np.float32(((self.radius - 0.65 * self.dx) / self.dx) ** 2)
        self._max_trace_r_px = np.float32((self.radius - 0.65 * self.dx) / self.dx)
        self._center_px = np.float32(0.5 * float(self.N - 1))

        # Precompute rfft2 modified-wavenumber inverse Laplacian for instant global pressure projection
        kx = 2.0 * math.pi * np.fft.rfftfreq(self.N, d=self.dx)
        ky = 2.0 * math.pi * np.fft.fftfreq(self.N, d=self.dx)
        kx2d, ky2d = np.meshgrid(kx, ky)
        eig_lap = (2.0 * np.cos(kx2d * self.dx) - 2.0 + 2.0 * np.cos(ky2d * self.dx) - 2.0) / (self.dx * self.dx)
        eig_lap[0, 0] = -1.0
        self._fft_inv_lap = (1.0 / eig_lap).astype(np.float32)
        self._fft_inv_lap[0, 0] = 0.0

        # Prebuild default deformable water surface mesh topology & precomputed vertex sample maps
        self.mesh_rings = int(mesh_rings)
        self.mesh_sectors = int(mesh_sectors)
        self.rest_xy, self.uvs, self.face_indices, self.face_counts = build_water_mesh_topology(
            radius=self.radius,
            n_rings=self.mesh_rings,
            n_sectors=self.mesh_sectors,
        )
        scale_idx = np.float32(float(self.N - 1) / (2.0 * self.radius))
        self._mesh_map_x = ((self.rest_xy[:, 0] + np.float32(self.radius)) * scale_idx).reshape(-1, 1)
        self._mesh_map_y = ((self.rest_xy[:, 1] + np.float32(self.radius)) * scale_idx).reshape(-1, 1)
        r_v = np.hypot(self.rest_xy[:, 0], self.rest_xy[:, 1])
        exp_rim = np.exp(-np.maximum(np.float32(0.0), np.float32(self.radius) - r_v) / np.float32(0.0020))
        self._mesh_meniscus = (np.float32(0.00028) * exp_rim).astype(np.float32)
        inv_rv = np.where(r_v > 1e-5, np.float32(1.0) / np.maximum(r_v, np.float32(1e-5)), np.float32(0.0))
        dmen_dr = np.float32(0.00028 / 0.0020) * exp_rim * inv_rv
        self._mesh_men_gx = (dmen_dr * self.rest_xy[:, 0]).astype(np.float32)
        self._mesh_men_gy = (dmen_dr * self.rest_xy[:, 1]).astype(np.float32)

        # Precompute 112x112 radial rim-clamp map so exterior grid corners sample clean interior rim values
        r_clamp_112 = self.radius - 0.85 * self.dx
        scale_112 = np.where(self.r_grid > r_clamp_112, r_clamp_112 / np.maximum(self.r_grid, 1e-6), 1.0).astype(np.float32)
        self._rim_mx112 = ((self.x_grid * scale_112 + np.float32(self.radius)) * scale_idx).astype(np.float32)
        self._rim_my112 = ((self.y_grid * scale_112 + np.float32(self.radius)) * scale_idx).astype(np.float32)
        self._r_norm112 = (self.r_grid / np.float32(self.radius)).astype(np.float32)

        # Physical state arrays (all contiguous float32)
        self.eta = np.zeros((self.N, self.N), dtype=np.float32)
        self.w = np.zeros((self.N, self.N), dtype=np.float32)
        self.u = np.zeros((self.N, self.N), dtype=np.float32)
        self.v = np.zeros((self.N, self.N), dtype=np.float32)
        # 4-channel premultiplied dye buffer: [M_R, M_G, M_B, rho]
        self._dye4 = np.zeros((self.N, self.N, 4), dtype=np.float32)
        # Scratch buffers to avoid per-step heap allocations
        self._f_wave = np.zeros((self.N, self.N), dtype=np.float32)
        self._div = np.zeros((self.N, self.N), dtype=np.float32)
        self._dp_dx = np.zeros((self.N, self.N), dtype=np.float32)
        self._dp_dy = np.zeros((self.N, self.N), dtype=np.float32)

        self._prev_tip_xyz: np.ndarray | None = None
        self._sim_time: float = 0.0
        self.step_count: int = 0

    def reset(self) -> None:
        """Reset fluid surface, swirl velocity, and dissolved ink to crystal-clear rest state."""
        self.eta.fill(0.0)
        self.w.fill(0.0)
        self.u.fill(0.0)
        self.v.fill(0.0)
        self._dye4.fill(0.0)
        self._prev_tip_xyz = None
        self._sim_time = 0.0
        self.step_count = 0

    @property
    def rho(self) -> np.ndarray:
        """Optical density field `rho(x, y, t) >= 0`, shape `(N, N)` float32."""
        return self._dye4[:, :, 3]

    @property
    def ink_mass_rgb(self) -> np.ndarray:
        """Premultiplied RGB pigment mass `rho * C_RGB`, shape `(N, N, 3)` float32."""
        return self._dye4[:, :, :3]

    @property
    def c_rgb(self) -> np.ndarray:
        """Local RGB ink chromaticity `C_RGB(x, y, t)` in `[0, 1]`, shape `(N, N, 3)` float32."""
        denom = np.maximum(self._dye4[:, :, 3:4], np.float32(1e-6))
        return np.clip(self._dye4[:, :, :3] / denom, 0.0, 1.0)

    def build_water_mesh_topology(
        self,
        n_rings: int | None = None,
        n_sectors: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(rest_xy, uvs, face_indices, face_counts)` for this bowl's water disk."""
        if (n_rings is None or n_rings == self.mesh_rings) and (n_sectors is None or n_sectors == self.mesh_sectors):
            return self.rest_xy, self.uvs, self.face_indices, self.face_counts
        return build_water_mesh_topology(
            radius=self.radius,
            n_rings=self.mesh_rings if n_rings is None else int(n_rings),
            n_sectors=self.mesh_sectors if n_sectors is None else int(n_sectors),
        )

    def sample_water_mesh_state(
        self,
        eta_grid: np.ndarray | None = None,
        base_z: float | None = None,
        height_scale: float = 1.0,
        normal_gain: float = 1.15,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample `(vertices_3d, vertex_normals_3d)` in the bowl's local frame (`~0.08 ms`)."""
        eta = self.eta if eta_grid is None else np.asarray(eta_grid, dtype=np.float32)
        if eta.shape[0] != self.N:
            return sample_water_mesh_from_grid(
                eta_grid=eta,
                rest_xy=self.rest_xy,
                radius=self.radius,
                water_rest_z=self.water_rest_z if base_z is None else float(base_z),
                height_scale=height_scale,
                normal_gain=normal_gain,
            )

        eta_s = eta if height_scale == 1.0 else (eta * np.float32(height_scale))
        s_grad = 1.0 / (8.0 * self.dx)
        dz_dx = cv2.Sobel(eta_s, cv2.CV_32F, 1, 0, ksize=3, scale=s_grad, borderType=cv2.BORDER_REPLICATE)
        dz_dy = cv2.Sobel(eta_s, cv2.CV_32F, 0, 1, ksize=3, scale=s_grad, borderType=cv2.BORDER_REPLICATE)

        eta_v = cv2.remap(eta_s, self._mesh_map_x, self._mesh_map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
        gx_v = cv2.remap(dz_dx, self._mesh_map_x, self._mesh_map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0] + self._mesh_men_gx
        gy_v = cv2.remap(dz_dy, self._mesh_map_x, self._mesh_map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0] + self._mesh_men_gy

        z0 = np.float32(self.water_rest_z if base_z is None else base_z)
        verts = np.empty((len(self.rest_xy), 3), dtype=np.float32)
        verts[:, 0] = self.rest_xy[:, 0]
        verts[:, 1] = self.rest_xy[:, 1]
        verts[:, 2] = z0 + eta_v + self._mesh_meniscus

        ng = np.float32(normal_gain)
        nx = -ng * gx_v
        ny = -ng * gy_v
        inv_n = np.float32(1.0) / np.sqrt(nx * nx + ny * ny + np.float32(1.0))
        normals = np.empty_like(verts)
        normals[:, 0] = nx * inv_n
        normals[:, 1] = ny * inv_n
        normals[:, 2] = inv_n
        return verts, normals

    def _clamp_backtrace_coords(self, src_x: np.ndarray, src_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fast branch-lean clamp of semi-Lagrangian departure points inside the circular bowl."""
        dx_px = src_x - self._center_px
        dy_px = src_y - self._center_px
        r2 = dx_px * dx_px + dy_px * dy_px
        if float(r2.max()) <= float(self._max_trace_r2_px):
            return src_x, src_y
        inv_r = self._max_trace_r_px / np.sqrt(np.maximum(r2, self._max_trace_r2_px))
        return self._center_px + dx_px * inv_r, self._center_px + dy_px * inv_r

    def _maccormack_advect(self, field: np.ndarray, u: np.ndarray, v: np.ndarray, dt: float) -> np.ndarray:
        """2nd-order flux-limited MacCormack semi-Lagrangian advection on 4-channel float32 dye."""
        inv_dtx = np.float32(dt / self.dx)
        shift_x = u * inv_dtx
        shift_y = v * inv_dtx

        bx, by = self._clamp_backtrace_coords(self._ix_grid - shift_x, self._iy_grid - shift_y)
        phi_hat = cv2.remap(field, bx, by, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        fx, fy = self._clamp_backtrace_coords(self._ix_grid + shift_x, self._iy_grid + shift_y)
        phi_check = cv2.remap(phi_hat, fx, fy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        phi_mc = phi_hat + np.float32(0.5) * (field - phi_check)

        f_min = cv2.remap(cv2.erode(field, _MORPH_3X3), bx, by, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        f_max = cv2.remap(cv2.dilate(field, _MORPH_3X3), bx, by, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.clip(phi_mc, f_min, f_max)

    def _project_incompressible(self, u_star: np.ndarray, v_star: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Enforce divergence-free swirl velocity + no-penetration slip/reflection on circular wall."""
        u_p = u_star * self.smooth_mask
        v_p = v_star * self.smooth_mask

        div = self._div
        div.fill(0.0)
        div[1:-1, 1:-1] = (
            (u_p[1:-1, 2:] - u_p[1:-1, :-2]) + (v_p[2:, 1:-1] - v_p[:-2, 1:-1])
        ) * self._inv_2dx
        div *= self.fluid_mask

        # One-shot float32 spectral Poisson solve + 1 fast Neumann wall polish
        p_hat = _rfft2(div) * self._fft_inv_lap
        p = _irfft2(p_hat, s=(self.N, self.N)).astype(np.float32, copy=False) * self.fluid_mask
        conv_p = cv2.filter2D(p, cv2.CV_32F, _W9_NEIGHBORS, borderType=cv2.BORDER_CONSTANT)
        p = (conv_p - div * self._dx2) * self._inv_wm9

        dp_dx = self._dp_dx
        dp_dy = self._dp_dy
        dp_dx.fill(0.0)
        dp_dy.fill(0.0)
        dp_dx[:, 1:-1] = (p[:, 2:] - p[:, :-2]) * self._inv_2dx
        dp_dy[1:-1, :] = (p[2:, :] - p[:-2, :]) * self._inv_2dx

        u_proj = (u_p - dp_dx) * self.fluid_mask
        v_proj = (v_p - dp_dy) * self.fluid_mask

        # Free-slip circular boundary tangential turning
        u_norm = u_proj * self.wall_nx + v_proj * self.wall_ny
        wc = self.wall_collar * u_norm
        u_proj = (u_proj - wc * self.wall_nx) * self.smooth_mask
        v_proj = (v_proj - wc * self.wall_ny) * self.smooth_mask
        return u_proj, v_proj

    def _apply_vorticity_confinement(self, u: np.ndarray, v: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Fedkiw-Stam-Jensen vorticity confinement for Kelvin-Helmholtz curling ink eddies."""
        if self.vorticity_confinement <= 0.0:
            return u, v
        s_grad = 0.5 / self.dx
        dv_dx = cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=3, scale=s_grad * 0.25, borderType=cv2.BORDER_CONSTANT)
        du_dy = cv2.Sobel(u, cv2.CV_32F, 0, 1, ksize=3, scale=s_grad * 0.25, borderType=cv2.BORDER_CONSTANT)
        omega = (dv_dx - du_dy) * self.smooth_mask
        abs_om = np.abs(omega)

        dom_dx = cv2.Sobel(abs_om, cv2.CV_32F, 1, 0, ksize=3, scale=0.25, borderType=cv2.BORDER_CONSTANT)
        dom_dy = cv2.Sobel(abs_om, cv2.CV_32F, 0, 1, ksize=3, scale=0.25, borderType=cv2.BORDER_CONSTANT)
        inv_mag = np.float32(1.0) / np.sqrt(dom_dx * dom_dx + dom_dy * dom_dy + np.float32(1e-8))

        scale = np.float32(self.vorticity_confinement * self.dx * dt) * self._vc_fade * omega * inv_mag
        # Clamp per-step confinement delta so vortices roll smoothly without high-k chatter
        du_vc = np.clip(scale * dom_dy, np.float32(-0.08), np.float32(0.08))
        dv_vc = np.clip(-scale * dom_dx, np.float32(-0.08), np.float32(0.08))
        return u + du_vc, v + dv_vc

    def _local_water_surface_z(self, bx: float, by: float) -> float:
        """Sample instantaneous water surface elevation `z_rest + eta(bx, by)` at `(bx, by)`."""
        if bx * bx + by * by > self.radius * self.radius:
            return self.water_rest_z
        ix = int(np.clip(round((bx + self.radius) / (2.0 * self.radius) * (self.N - 1)), 0, self.N - 1))
        iy = int(np.clip(round((by + self.radius) / (2.0 * self.radius) * (self.N - 1)), 0, self.N - 1))
        return float(self.water_rest_z + float(self.eta[iy, ix]))

    def step_world(
        self,
        tip_world_xyz: np.ndarray | tuple[float, float, float],
        dt: float,
        bowl_world_pos: np.ndarray | tuple[float, float, float] = (0.415, -0.205, 0.0),
        brush_vel_xyz: np.ndarray | tuple[float, float, float] | None = None,
        pigment_rgb: np.ndarray | tuple[float, float, float] | None = None,
        pigment_load: float = 0.0,
        brush_radius: float = 0.0036,
    ) -> dict[str, Any]:
        """Convenience wrapper stepping the simulator from world-frame brush coordinates."""
        tw = np.asarray(tip_world_xyz, dtype=np.float64).reshape(3)
        bw = np.asarray(bowl_world_pos, dtype=np.float64).reshape(3)
        return self.step(
            brush_pos_xyz=tw - bw,
            dt=dt,
            brush_vel_xyz=brush_vel_xyz,
            pigment_rgb=pigment_rgb,
            pigment_load=pigment_load,
            brush_radius=brush_radius,
        )

    def step(
        self,
        brush_pos_xyz: np.ndarray | tuple[float, float, float],
        dt: float,
        brush_vel_xyz: np.ndarray | tuple[float, float, float] | None = None,
        pigment_rgb: np.ndarray | tuple[float, float, float] | None = None,
        pigment_load: float = 0.0,
        brush_radius: float = 0.0036,
    ) -> dict[str, Any]:
        """Advance coupled shallow-water waves + vortex swirl + ink dispersion by `dt` seconds (`~0.8 ms`)."""
        dt = float(np.clip(dt, 1e-5, 0.10))
        cur_xyz = np.asarray(brush_pos_xyz, dtype=np.float64).reshape(3)
        prev_xyz = cur_xyz if self._prev_tip_xyz is None else self._prev_tip_xyz

        if brush_vel_xyz is None:
            if self._prev_tip_xyz is None:
                vx, vy, vz = 0.0, 0.0, 0.0
            else:
                inv_dt = 1.0 / dt
                vx = float((cur_xyz[0] - prev_xyz[0]) * inv_dt)
                vy = float((cur_xyz[1] - prev_xyz[1]) * inv_dt)
                vz = float((cur_xyz[2] - prev_xyz[2]) * inv_dt)
        else:
            vel_arr = np.asarray(brush_vel_xyz, dtype=np.float64).reshape(3)
            vx, vy, vz = float(vel_arr[0]), float(vel_arr[1]), float(vel_arr[2])

        speed_3d = math.sqrt(vx * vx + vy * vy + vz * vz)
        if speed_3d > 1.35:
            s_clamp = 1.35 / speed_3d
            vx *= s_clamp
            vy *= s_clamp
            vz *= s_clamp

        bx, by, bz = float(cur_xyz[0]), float(cur_xyz[1]), float(cur_xyz[2])
        r_radial = math.hypot(bx, by)
        z_surf = self._local_water_surface_z(bx, by)

        # STRICT PHYSICAL GATE: brush drives fluid & sheds ink ONLY when submerged below water surface!
        in_bowl_xy = r_radial < (self.radius - 2.2 * self.dx)
        submerged = bool(in_bowl_xy and (bz < z_surf))
        submerged_depth = float(max(0.0, z_surf - bz)) if submerged else 0.0

        f_wave = self._f_wave
        f_wave.fill(0.0)
        pigment_shed = 0.0
        cur_load = float(np.clip(pigment_load, 0.0, 1.0))

        if submerged:
            if prev_xyz[2] > z_surf and bz < z_surf:
                alpha_pierce = float(np.clip((prev_xyz[2] - z_surf) / max(prev_xyz[2] - bz, 1e-6), 0.0, 1.0))
                p0x = float(prev_xyz[0] + alpha_pierce * (bx - prev_xyz[0]))
                p0y = float(prev_xyz[1] + alpha_pierce * (by - prev_xyz[1]))
                active_frac = max(0.22, 1.0 - alpha_pierce)
            else:
                p0x, p0y = float(prev_xyz[0]), float(prev_xyz[1])
                active_frac = 1.0

            p1x, p1y = bx, by
            r_lim = self.radius - 2.5 * self.dx
            r0 = math.hypot(p0x, p0y)
            if r0 > r_lim:
                p0x *= r_lim / r0
                p0y *= r_lim / r0
            r1 = math.hypot(p1x, p1y)
            if r1 > r_lim:
                p1x *= r_lim / r1
                p1y *= r_lim / r1

            v_horiz = math.hypot(vx, vy)
            depth_frac = float(np.clip(submerged_depth / 0.013, 0.12, 1.0))
            eff_r = float(brush_radius) * (0.74 + 0.42 * depth_frac)

            pad = max(0.016, 4.2 * eff_r)
            j0 = max(0, int((min(p0x, p1x) - pad + self.radius) / self.dx))
            j1 = min(self.N, int((max(p0x, p1x) + pad + self.radius) / self.dx) + 2)
            i0 = max(0, int((min(p0y, p1y) - pad + self.radius) / self.dx))
            i1 = min(self.N, int((max(p0y, p1y) + pad + self.radius) / self.dx) + 2)

            if i1 > i0 and j1 > j0:
                xs = self.x_grid[i0:i1, j0:j1]
                ys = self.y_grid[i0:i1, j0:j1]
                mask_sub = self.fluid_mask[i0:i1, j0:j1]

                svx = np.float32(p1x - p0x)
                svy = np.float32(p1y - p0y)
                seg_len2 = float(svx * svx + svy * svy)
                if seg_len2 > 1e-9:
                    t_proj = np.clip(
                        ((xs - np.float32(p0x)) * svx + (ys - np.float32(p0y)) * svy) * np.float32(1.0 / seg_len2),
                        np.float32(0.0),
                        np.float32(1.0),
                    )
                    rx_seg = xs - (np.float32(p0x) + t_proj * svx)
                    ry_seg = ys - (np.float32(p0y) + t_proj * svy)
                else:
                    rx_seg = xs - np.float32(p1x)
                    ry_seg = ys - np.float32(p1y)
                r2_seg = rx_seg * rx_seg + ry_seg * ry_seg

                rx_tip = xs - np.float32(p1x)
                ry_tip = ys - np.float32(p1y)
                r2_tip = rx_tip * rx_tip + ry_tip * ry_tip

                # 1. Shallow-Water Gravity-Capillary Wave Forcing (m/s^2 -> realistic 1.5..3.5 mm ripples)
                sig_w = max(0.0042, 1.25 * eff_r)
                inv_sigw2 = np.float32(1.0 / (sig_w * sig_w))
                gauss_w = np.exp(-np.float32(0.5) * r2_tip * inv_sigw2)
                mexican_hat = (np.float32(1.0) - r2_tip * inv_sigw2) * gauss_w
                vz_clamped = float(np.clip(vz, -0.55, 0.45))
                f_local = np.float32(36.0 * vz_clamped * depth_frac) * mexican_hat

                if v_horiz > 0.005:
                    v_dot_r = rx_tip * np.float32(vx) + ry_tip * np.float32(vy)
                    f_local = f_local + np.float32(46.0 * depth_frac / sig_w) * v_dot_r * gauss_w

                f_local = (f_local - np.float32(4.2 * depth_frac * min(1.0, (v_horiz + abs(vz)) * 3.5)) * mexican_hat) * mask_sub
                m_sum = float(mask_sub.sum())
                if m_sum > 0.0:
                    f_local = (f_local - np.float32(float(f_local.sum()) / m_sum)) * mask_sub
                f_wave[i0:i1, j0:j1] = f_local

                # 2. Submerged Swirl Momentum Drag + Tap Toroidal Vortex Plume + Kármán Shedding
                sig_u = max(0.0035, 1.05 * eff_r)
                kern_u = np.exp(r2_seg * np.float32(-0.5 / (sig_u * sig_u))) * mask_sub
                drag_gain = np.float32(min(0.84, 19.0 * dt * active_frac * depth_frac))

                u_patch = self.u[i0:i1, j0:j1]
                v_patch = self.v[i0:i1, j0:j1]
                u_patch = u_patch + drag_gain * kern_u * (np.float32(vx) - u_patch)
                v_patch = v_patch + drag_gain * kern_u * (np.float32(vy) - v_patch)

                ang_phase_c = np.float32(math.cos(7.0 * (self._sim_time + dt)))
                ang_phase_s = np.float32(math.sin(7.0 * (self._sim_time + dt)))
                inv_r2_s = np.float32(1.0) / (r2_tip + np.float32(2e-5))
                # Pure algebraic 4-lobe bristle-tuft azimuthal modulation (avoids slow 2D arctan2/sin/cos)
                quad_a = (rx_tip * rx_tip - ry_tip * ry_tip) * inv_r2_s
                quad_b = np.float32(2.0) * rx_tip * ry_tip * inv_r2_s
                lobe4 = ang_phase_c * (quad_a * quad_a - quad_b * quad_b) + np.float32(2.0) * ang_phase_s * quad_a * quad_b

                if vz < -0.012:
                    plume_k = (
                        np.float32(0.52 * min(0.45, -vz) * depth_frac * min(1.0, dt * 24.0) / sig_u)
                        * np.exp(r2_tip * np.float32(-1.0 / (2.2 * sig_u * sig_u)))
                        * (np.float32(1.0) + np.float32(0.34) * lobe4)
                        * mask_sub
                    )
                    u_patch = u_patch + plume_k * rx_tip
                    v_patch = v_patch + plume_k * ry_tip

                if v_horiz > 0.012:
                    perp_x = np.float32(-vy / v_horiz)
                    perp_y = np.float32(vx / v_horiz)
                    karman = np.float32(
                        0.22 * v_horiz * math.sin(28.0 * (self._sim_time + dt)) * min(1.0, dt * 20.0)
                    ) * np.exp(r2_tip * np.float32(-1.0 / (1.8 * sig_u * sig_u))) * mask_sub
                    u_patch = u_patch + karman * perp_x
                    v_patch = v_patch + karman * perp_y

                self.u[i0:i1, j0:j1] = u_patch
                self.v[i0:i1, j0:j1] = v_patch

                # 3. Concentrated Calligraphy Ink Shedding from Bristles into `(M_RGB, rho)`
                if cur_load > 1e-4:
                    col01 = _normalize_rgb01(pigment_rgb)
                    agitation = 0.32 + 4.4 * v_horiz + 2.6 * abs(vz)
                    shed_frac = float(1.0 - math.exp(-1.55 * agitation * depth_frac * active_frac * dt))
                    pigment_shed = cur_load * shed_frac
                    cur_load = max(0.0, cur_load - pigment_shed)

                    sig_ink = max(0.0024, 0.76 * eff_r)
                    flute = np.float32(1.0) + np.float32(0.20) * lobe4
                    ink_kern = np.exp(r2_seg * np.float32(-0.5 / (sig_ink * sig_ink))) * flute * mask_sub
                    kern_norm = float(ink_kern.max())
                    if kern_norm > 1e-6:
                        delta_rho = np.float32((5.2 * pigment_shed + 0.38 * cur_load * min(1.0, dt * 8.0)) / kern_norm) * ink_kern
                        dye_patch = self._dye4[i0:i1, j0:j1]
                        dye_patch[:, :, 3] += delta_rho
                        dye_patch[:, :, 0] += delta_rho * col01[0]
                        dye_patch[:, :, 1] += delta_rho * col01[1]
                        dye_patch[:, :, 2] += delta_rho * col01[2]

        self._prev_tip_xyz = cur_xyz.copy()
        self._sim_time += dt
        self.step_count += 1

        # ---------------- Step A: Fast Symplectic Shallow-Water Wave Sub-stepping ----------------
        # Exact 9-pt Neumann stability limit: dt_crit = 0.866 * dx / c_wave (~0.00256s); use 0.76 * dx / c_wave
        wave_active = submerged or (float(np.abs(self.eta).max()) > 1e-6) or (float(np.abs(self.w).max()) > 1e-5)
        if wave_active:
            dt_cfl = 0.76 * self.dx / max(self.c_wave, 0.05)
            n_wave = max(1, int(math.ceil(dt / dt_cfl)))
            dt_w = np.float32(dt / n_wave)
            k_wave = np.float32((self.c_wave * self.c_wave) * float(dt_w) / (self.dx * self.dx))
            kw_wm9 = self._wm9 * k_wave
            dt_fwave = f_wave * dt_w
            damp_mask = np.float32(1.0 / (1.0 + self.wave_damping * float(dt_w))) * self.fluid_mask

            eta = self.eta
            w = self.w
            conv_e = self._dp_dx  # reuse preallocated scratch buffer
            for _ in range(n_wave):
                cv2.filter2D(eta, cv2.CV_32F, _W9_NEIGHBORS, dst=conv_e, borderType=cv2.BORDER_CONSTANT)
                w = (w + conv_e * k_wave - kw_wm9 * eta + dt_fwave) * damp_mask
                eta = eta + dt_w * w

            if self.wave_smoothing > 0.0:
                beta_s = np.float32(min(0.12, self.wave_smoothing * (dt / 0.02)))
                conv_w = cv2.filter2D(w, cv2.CV_32F, _W9_NEIGHBORS, borderType=cv2.BORDER_CONSTANT)
                w = ((np.float32(1.0) - beta_s) * w + beta_s * (conv_w * self._inv_wm9)) * self.fluid_mask

            mean_eta = np.float32(float(eta.sum()) * float(self._inv_fluid_count))
            eta = (eta - mean_eta) * self.fluid_mask
            self.w = np.clip(w, np.float32(-0.45), np.float32(0.45)) * self.fluid_mask
            self.eta = (np.float32(0.0036) * np.tanh(eta * np.float32(1.0 / 0.0036))) * self.fluid_mask

        # ---------------- Step B: 2D Incompressible Vorticity-Advection + Ink Dispersion ----------------
        ke_max = max(float(np.abs(self.u).max()), float(np.abs(self.v).max()))
        dye_max = float(self._dye4[:, :, 3].max())
        if ke_max > 1e-5 or dye_max > 1e-5:
            n_ns = 2 if (dt > 0.036 and ke_max * dt > 4.5 * self.dx) else 1
            dt_ns = float(dt / n_ns)
            vel_decay = np.float32(math.exp(-self.swirl_damping * dt_ns))
            diff_alpha = float(np.clip(self.ink_diffusivity * dt_ns / (self.dx * self.dx), 0.0, 0.16))

            for _ in range(n_ns):
                if ke_max > 1e-5:
                    # Stam Stable-Fluids cycle: self-advect -> vorticity confinement -> single exact projection
                    inv_dtx = np.float32(dt_ns / self.dx)
                    bx_u, by_u = self._clamp_backtrace_coords(self._ix_grid - self.u * inv_dtx, self._iy_grid - self.v * inv_dtx)
                    uv_cat = np.dstack((self.u, self.v))
                    uv_adv = cv2.remap(uv_cat, bx_u, by_u, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) * vel_decay
                    u_vc, v_vc = self._apply_vorticity_confinement(uv_adv[:, :, 0], uv_adv[:, :, 1], dt_ns)
                    self.u, self.v = self._project_incompressible(u_vc, v_vc)

                if dye_max > 1e-5:
                    adv_dye = self._maccormack_advect(self._dye4, self.u, self.v, dt_ns) if ke_max > 1e-5 else self._dye4
                    if diff_alpha > 0.0:
                        conv_d = cv2.filter2D(adv_dye, cv2.CV_32F, _W9_NEIGHBORS, borderType=cv2.BORDER_CONSTANT)
                        adv_dye = adv_dye + np.float32(diff_alpha) * (conv_d - self._wm9[:, :, None] * adv_dye)
                    self._dye4 = np.clip(adv_dye, np.float32(0.0), np.float32(24.0)) * self.fluid_mask[:, :, None]

        speed_sq_sum = float((self.u * self.u + self.v * self.v).sum())
        rms_swirl = math.sqrt(max(0.0, speed_sq_sum * float(self._inv_fluid_count)))

        return {
            "submerged": submerged,
            "submerged_depth": submerged_depth,
            "pigment_shed": float(pigment_shed),
            "new_pigment_load": float(cur_load),
            "max_wave_mm": float(np.abs(self.eta).max()) * 1000.0,
            "mean_swirl_speed": rms_swirl,
            "mean_water_rgba": self.mean_water_rgba_f32(),
        }

    def mean_water_rgba_f32(self) -> np.ndarray:
        """Fast copy-free spatial average `(R, G, B, A)` float32 summary across the circular bowl."""
        sums = self._dye4.sum(axis=(0, 1))
        rho_sum = float(sums[3])
        mean_rho = rho_sum * float(self._inv_fluid_count)
        clear_r, clear_g, clear_b = 0.46, 0.58, 0.64
        if mean_rho <= 1e-4:
            return np.array([clear_r, clear_g, clear_b, 0.36], dtype=np.float32)
        inv_rho = 1.0 / (rho_sum + 1e-6)
        pr = min(1.0, max(0.0, float(sums[0]) * inv_rho))
        pg = min(1.0, max(0.0, float(sums[1]) * inv_rho))
        pb = min(1.0, max(0.0, float(sums[2]) * inv_rho))
        w_ink = 1.0 - math.exp(-1.8 * mean_rho)
        om = 1.0 - w_ink
        alpha = min(0.92, max(0.36, 0.36 + 0.54 * (1.0 - math.exp(-1.2 * mean_rho))))
        return np.array(
            [om * clear_r + w_ink * pr, om * clear_g + w_ink * pg, om * clear_b + w_ink * pb, alpha],
            dtype=np.float32,
        )

    def render_water_rgba_texture(self, size: int = 256, flip_y: bool = True) -> np.ndarray:
        """Render `(size, size, 4)` `uint8` RGBA Beer-Lambert water + swirling calligraphy ink texture (`~0.35 ms`)."""
        size = max(32, int(size))
        dye_c = cv2.remap(self._dye4, self._rim_mx112, self._rim_my112, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        eta_c = cv2.remap(self.eta, self._rim_mx112, self._rim_my112, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        rho_c = np.maximum(np.float32(0.0), dye_c[:, :, 3])
        mass_c = np.maximum(np.float32(0.0), dye_c[:, :, :3])
        pig_rgb = np.clip(mass_c / np.maximum(rho_c[:, :, None], np.float32(1e-5)), np.float32(0.0), np.float32(1.0))

        # Fast rational Beer-Lambert self-deepening in concentrated ink ribbon cores (avoids slow per-pixel powf)
        deep_k = np.float32(0.32) * np.minimum(rho_c[:, :, None], np.float32(2.0))
        ink_rgb = pig_rgb * (np.float32(1.0) - deep_k * (np.float32(1.0) - pig_rgb))

        gx = cv2.Sobel(eta_c, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / (8.0 * self.dx), borderType=cv2.BORDER_REPLICATE)
        gy = cv2.Sobel(eta_c, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / (8.0 * self.dx), borderType=cv2.BORDER_REPLICATE)
        lap = cv2.Laplacian(eta_c, cv2.CV_32F, ksize=3, scale=1.0 / (self.dx * self.dx), borderType=cv2.BORDER_REPLICATE)

        slope_hl = np.clip(np.float32(0.95) * (np.float32(0.65) * gx + np.float32(0.55) * gy), np.float32(-0.09), np.float32(0.16))
        caustic = np.clip(np.float32(-0.00022) * lap, np.float32(-0.05), np.float32(0.08))
        rim_shade = np.float32(-0.04) * np.clip((self._r_norm112 - np.float32(0.86)) * np.float32(1.0 / 0.14), np.float32(0.0), np.float32(1.0))

        clear_base = np.array([0.74, 0.84, 0.88], dtype=np.float32)[None, None, :]
        clear_rgb = np.clip(clear_base + (slope_hl + caustic + rim_shade)[:, :, None], np.float32(0.0), np.float32(1.0))

        w_color = (np.float32(1.0) - np.exp(np.float32(-2.4) * rho_c))[:, :, None]
        out_rgb = np.clip(
            (np.float32(1.0) - w_color) * clear_rgb + w_color * ink_rgb + np.float32(0.35) * np.maximum(np.float32(0.0), slope_hl)[:, :, None],
            np.float32(0.0),
            np.float32(1.0),
        )

        alpha_clear = np.float32(0.18) + np.float32(0.09) * np.clip(np.hypot(gx, gy) * np.float32(2.4), np.float32(0.0), np.float32(1.0))
        out_alpha = np.clip(
            alpha_clear + (np.float32(0.93) - alpha_clear) * (np.float32(1.0) - np.exp(np.float32(-1.45) * rho_c)),
            np.float32(0.0),
            np.float32(0.96),
        )

        rgba112 = np.empty((self.N, self.N, 4), dtype=np.uint8)
        rgba112[:, :, :3] = (out_rgb * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
        rgba112[:, :, 3] = (out_alpha * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
        if flip_y:
            rgba112 = np.ascontiguousarray(rgba112[::-1, :, :])
        if size == self.N:
            return rgba112
        return cv2.resize(rgba112, (size, size), interpolation=cv2.INTER_CUBIC)


def build_sponge_mesh_topology(
    size_xyz: tuple[float, float, float] = (0.070, 0.048, 0.022),
    nx: int = 28,
    ny: int = 20,
    nz: int = 4,
    center_z: float = 0.011,
    corner_fillet: float = 0.0045,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a closed, smooth-beveled 3D deformable cellulose sponge mesh (`~1,500` vertices)."""
    sx, sy, sz = 0.5 * float(size_xyz[0]), 0.5 * float(size_xyz[1]), 0.5 * float(size_xyz[2])
    z_bot = float(center_z) - sz
    z_top = float(center_z) + sz
    nx = max(6, int(nx))
    ny = max(6, int(ny))
    nz = max(2, int(nz))

    xs = np.linspace(-sx, sx, nx + 1, dtype=np.float32)
    ys = np.linspace(-sy, sy, ny + 1, dtype=np.float32)

    verts_list: list[tuple[float, float, float]] = []
    uvs_list: list[tuple[float, float]] = []
    tris: list[tuple[int, int, int]] = []

    def _round_xy(x: float, y: float) -> tuple[float, float]:
        r_f = min(float(corner_fillet), 0.4 * sx, 0.4 * sy)
        ix = max(-sx + r_f, min(sx - r_f, x))
        iy = max(-sy + r_f, min(sy - r_f, y))
        dx_c, dy_c = x - ix, y - iy
        dc = math.hypot(dx_c, dy_c)
        if dc > 1e-7:
            max_c = max(abs(dx_c), abs(dy_c))
            scale_r = (max_c / dc) * 0.15 + 0.85
            return ix + (dx_c / dc) * max_c * scale_r, iy + (dy_c / dc) * max_c * scale_r
        return x, y

    top_offset = 0
    for j in range(ny + 1):
        for i in range(nx + 1):
            rx, ry = _round_xy(float(xs[i]), float(ys[j]))
            edge_d = min(sx - abs(float(xs[i])), sy - abs(float(ys[j])))
            bevel_drop = 0.00055 * max(0.0, 1.0 - edge_d / 0.0040) ** 2
            verts_list.append((rx, ry, z_top - bevel_drop))
            uvs_list.append((0.5 + 0.5 * (float(xs[i]) / sx), 0.5 + 0.5 * (float(ys[j]) / sy)))

    for j in range(ny):
        for i in range(nx):
            v00 = top_offset + j * (nx + 1) + i
            v10 = v00 + 1
            v01 = v00 + (nx + 1)
            v11 = v01 + 1
            tris.append((v00, v10, v11))
            tris.append((v00, v11, v01))

    perim_ij: list[tuple[int, int]] = []
    for i in range(nx):
        perim_ij.append((i, 0))
    for j in range(ny):
        perim_ij.append((nx, j))
    for i in range(nx, 0, -1):
        perim_ij.append((i, ny))
    for j in range(ny, 0, -1):
        perim_ij.append((0, j))
    n_perim = len(perim_ij)

    side_offset = len(verts_list)
    for kz in range(nz + 1):
        frac_z = 1.0 - float(kz) / float(nz)
        z_cur = z_bot + frac_z * (z_top - z_bot)
        for i, j in perim_ij:
            rx, ry = _round_xy(float(xs[i]), float(ys[j]))
            if kz == 0:
                edge_d = min(sx - abs(float(xs[i])), sy - abs(float(ys[j])))
                z_v = z_top - 0.00055 * max(0.0, 1.0 - edge_d / 0.0040) ** 2
            else:
                z_v = z_cur
            verts_list.append((rx, ry, z_v))
            uvs_list.append((0.5 + 0.48 * (float(xs[i]) / sx), 0.5 + 0.48 * (float(ys[j]) / sy)))

    for kz in range(nz):
        r0 = side_offset + kz * n_perim
        r1 = r0 + n_perim
        for p in range(n_perim):
            pn = (p + 1) % n_perim
            tris.append((r0 + p, r1 + p, r1 + pn))
            tris.append((r0 + p, r1 + pn, r0 + pn))

    bot_center_idx = len(verts_list)
    verts_list.append((0.0, 0.0, z_bot))
    uvs_list.append((0.5, 0.5))
    bot_ring_base = side_offset + nz * n_perim
    for p in range(n_perim):
        pn = (p + 1) % n_perim
        tris.append((bot_center_idx, bot_ring_base + pn, bot_ring_base + p))

    return (
        np.asarray(verts_list, dtype=np.float32),
        np.asarray(uvs_list, dtype=np.float32),
        np.asarray(tris, dtype=np.int32).reshape(-1),
        np.full(len(tris), 3, dtype=np.int32),
    )


class SpongePhysicsState:
    """Deformable Yellow Cellulose Sponge with Viscoelastic Indentation & Capillary Watercolor Spreading."""

    def __init__(
        self,
        size_xyz: tuple[float, float, float] = (0.070, 0.048, 0.022),
        sponge_top_z: float = 0.022,
        tex_size: int = 256,
        dep_grid_shape: tuple[int, int] = (48, 64),
        seed: int = 202612,
    ) -> None:
        self.size_xyz = (float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2]))
        self.hx = 0.5 * self.size_xyz[0]
        self.hy = 0.5 * self.size_xyz[1]
        self.hz = 0.5 * self.size_xyz[2]
        self.sponge_top_z = float(sponge_top_z)
        self.tex_size = int(tex_size)

        # 2D viscoelastic surface depression grid (meters >= 0)
        self.dep_ny, self.dep_nx = int(dep_grid_shape[0]), int(dep_grid_shape[1])
        xs = np.linspace(-self.hx, self.hx, self.dep_nx, dtype=np.float32)
        ys = np.linspace(-self.hy, self.hy, self.dep_ny, dtype=np.float32)
        self.dep_x, self.dep_y = np.meshgrid(xs, ys)
        self._fast_dent = np.zeros((self.dep_ny, self.dep_nx), dtype=np.float32)
        self._slow_dent = np.zeros((self.dep_ny, self.dep_nx), dtype=np.float32)
        self.depression_grid = np.zeros((self.dep_ny, self.dep_nx), dtype=np.float32)

        # High-res 256x256 open-cell cellulose sponge dry albedo texture
        rng = np.random.default_rng(seed)
        ts = self.tex_size
        base = np.full((ts, ts, 3), (228.0, 185.0, 40.0), dtype=np.float32)
        coarse = cv2.GaussianBlur(rng.normal(0.0, 10.5, (ts, ts)).astype(np.float32), (11, 11), 3.0)
        medium = cv2.GaussianBlur(rng.normal(0.0, 9.5, (ts, ts)).astype(np.float32), (5, 5), 1.1)
        pores_raw = rng.uniform(0.0, 1.0, (ts, ts)).astype(np.float32)
        pore_pits = cv2.GaussianBlur((pores_raw > 0.90).astype(np.float32), (3, 3), 0.65)
        shade = (coarse + medium - 26.0 * pore_pits)[:, :, None]
        self._dry_sponge_rgb = np.clip(
            base + shade * np.array([1.0, 0.88, 0.55], dtype=np.float32)[None, None, :],
            96.0,
            248.0,
        ).astype(np.float32)

        perm = 1.0 + 0.28 * (coarse / (float(np.std(coarse)) + 1e-6)) + 0.18 * pore_pits
        perm_full = np.clip(perm, 0.52, 1.48).astype(np.float32)

        # Simulate capillary diffusion on fast 128x128 grid & upsample onto 256x256 pores on render
        cs = max(64, ts // 2)
        self._cap_size = cs
        self._permeability = cv2.resize(perm_full, (cs, cs), interpolation=cv2.INTER_AREA)

        tx_1d = np.linspace(-self.hx, self.hx, cs, dtype=np.float32)
        ty_1d = np.linspace(-self.hy, self.hy, cs, dtype=np.float32)
        self._tex_x, self._tex_y = np.meshgrid(tx_1d, ty_1d)
        self._dx_tex = self.size_xyz[0] / float(cs - 1)
        self._dy_tex = self.size_xyz[1] / float(cs - 1)

        # Capillary moisture & 4-channel absorbed pigment [M_R, M_G, M_B, density] on 128x128
        self.moisture = np.zeros((cs, cs), dtype=np.float32)
        self._pig4 = np.zeros((cs, cs, 4), dtype=np.float32)
        self._mobile_water = np.zeros((cs, cs), dtype=np.float32)

        self.rest_xyz, self.uvs, self.face_indices, self.face_counts = build_sponge_mesh_topology(
            size_xyz=self.size_xyz,
            center_z=self.sponge_top_z - self.hz,
        )
        self.blot_contacts: int = 0

    @property
    def pigment_density(self) -> np.ndarray:
        return self._pig4[:, :, 3]

    @property
    def pigment_mass_rgb(self) -> np.ndarray:
        return self._pig4[:, :, :3]

    def reset(self) -> None:
        """Reset sponge indentation and moisture back to clean dry state."""
        self._fast_dent.fill(0.0)
        self._slow_dent.fill(0.0)
        self.depression_grid.fill(0.0)
        self.moisture.fill(0.0)
        self._pig4.fill(0.0)
        self._mobile_water.fill(0.0)
        self.blot_contacts = 0

    def step_world(
        self,
        tip_world_xyz: np.ndarray | tuple[float, float, float],
        dt: float,
        sponge_pos_xyz: np.ndarray | tuple[float, float, float] = (0.290, -0.135, 0.0),
        sponge_yaw_deg: float = 14.0,
        pigment_rgb: np.ndarray | tuple[float, float, float] | None = None,
        pigment_load: float = 0.0,
        brush_wetness: float = 1.0,
    ) -> dict[str, Any]:
        """Transform world-space brush tip into rotated sponge frame and advance viscoelastic/capillary state."""
        tw = np.asarray(tip_world_xyz, dtype=np.float64).reshape(3)
        sp = np.asarray(sponge_pos_xyz, dtype=np.float64).reshape(3)
        dx_w = float(tw[0] - sp[0])
        dy_w = float(tw[1] - sp[1])
        ang = math.radians(float(sponge_yaw_deg))
        ca, sa = math.cos(ang), math.sin(ang)
        lx = ca * dx_w + sa * dy_w
        ly = -sa * dx_w + ca * dy_w
        lz = float(tw[2] - sp[2])
        return self.step(
            local_x=lx,
            local_y=ly,
            z_tip=lz,
            dt=dt,
            pigment_rgb=pigment_rgb,
            pigment_load=pigment_load,
            brush_wetness=brush_wetness,
        )

    def step(
        self,
        local_x: float,
        local_y: float,
        z_tip: float,
        dt: float,
        pigment_rgb: np.ndarray | tuple[float, float, float] | None = None,
        pigment_load: float = 0.0,
        brush_wetness: float = 1.0,
    ) -> dict[str, Any]:
        """Advance viscoelastic surface depression & porous capillary ring spreading (`~0.18 ms`)."""
        dt = float(np.clip(dt, 1e-5, 0.10))
        lx, ly, lz = float(local_x), float(local_y), float(z_tip)

        # Two-timescale viscoelastic recovery (Kelvin-Voigt elastic rebound + slow porous foam creep)
        self._fast_dent *= np.float32(math.exp(-dt / 0.16))
        self._slow_dent *= np.float32(math.exp(-dt / 0.78))

        in_footprint = (abs(lx) <= self.hx - 0.002) and (abs(ly) <= self.hy - 0.002)
        pressed = bool(in_footprint and (lz < self.sponge_top_z))
        cur_load = float(np.clip(pigment_load, 0.0, 1.0))
        wetness = float(np.clip(brush_wetness, 0.0, 1.0))

        if pressed:
            raw_pen = self.sponge_top_z - lz
            target_dent = float(np.clip(0.0014 + 0.62 * raw_pen, 0.0015, 0.0031))
            sig_d = 0.0068 + 0.45 * target_dent
            dx_d = self.dep_x - np.float32(lx)
            dy_d = self.dep_y - np.float32(ly)
            dent_profile = np.float32(target_dent) * np.exp((dx_d * dx_d + dy_d * dy_d) * np.float32(-0.5 / (sig_d * sig_d)))

            self._fast_dent = np.maximum(self._fast_dent, np.float32(0.72) * dent_profile)
            self._slow_dent = np.maximum(self._slow_dent, np.float32(0.28) * dent_profile)

            # Fast localized ROI patch update on capillary grid
            if wetness > 0.02 or cur_load > 0.01:
                sig_m = 0.0046 + 0.85 * target_dent
                pad_m = 3.5 * sig_m
                cs = self._cap_size
                j0 = max(0, int((lx - pad_m + self.hx) / self._dx_tex))
                j1 = min(cs, int((lx + pad_m + self.hx) / self._dx_tex) + 2)
                i0 = max(0, int((ly - pad_m + self.hy) / self._dy_tex))
                i1 = min(cs, int((ly + pad_m + self.hy) / self._dy_tex) + 2)

                if i1 > i0 and j1 > j0:
                    dxt = self._tex_x[i0:i1, j0:j1] - np.float32(lx)
                    dyt = self._tex_y[i0:i1, j0:j1] - np.float32(ly)
                    r2_t = dxt * dxt + dyt * dyt
                    perm_sub = self._permeability[i0:i1, j0:j1]
                    blot_kern = np.exp(r2_t * np.float32(-0.5 / (sig_m * sig_m))) * perm_sub

                    dep_rate = float(1.0 - math.exp(-11.0 * dt))
                    water_amt = np.float32((0.55 + 0.45 * wetness) * dep_rate)
                    self._mobile_water[i0:i1, j0:j1] = np.minimum(
                        np.float32(1.4), self._mobile_water[i0:i1, j0:j1] + np.float32(0.85) * water_amt * blot_kern
                    )
                    self.moisture[i0:i1, j0:j1] = np.minimum(
                        np.float32(1.25), self.moisture[i0:i1, j0:j1] + np.float32(0.65) * water_amt * blot_kern
                    )

                    if cur_load > 0.005:
                        col01 = _normalize_rgb01(pigment_rgb)
                        pig_kern = np.exp(r2_t * np.float32(-0.5 / ((0.82 * sig_m) ** 2))) * perm_sub
                        shed_p = cur_load * float(1.0 - math.exp(-7.5 * dt))
                        cur_load = max(0.0, cur_load - shed_p)
                        add_p = np.float32(2.4 * shed_p + 0.18 * cur_load * dep_rate) * pig_kern
                        p_sub = self._pig4[i0:i1, j0:j1]
                        p_sub[:, :, 3] += add_p
                        p_sub[:, :, 0] += add_p * col01[0]
                        p_sub[:, :, 1] += add_p * col01[1]
                        p_sub[:, :, 2] += add_p * col01[2]

                self.blot_contacts += 1

        self.depression_grid = np.minimum(np.float32(0.0033), self._fast_dent + self._slow_dent)

        # Lucas-Washburn porous capillary lateral spreading (single SIMD blur on 4-channel / float32)
        if float(self._mobile_water.max()) > 2e-3:
            wick_frac = np.float32(np.clip(3.2 * dt, 0.02, 0.32))
            spread_w = cv2.GaussianBlur(self._mobile_water * self._permeability, (5, 5), 1.35)
            self._mobile_water = (np.float32(1.0) - wick_frac) * self._mobile_water + np.float32(0.86) * wick_frac * spread_w
            self.moisture = np.minimum(
                np.float32(1.25),
                np.maximum(self.moisture, np.float32(0.92) * self._mobile_water) * np.float32(math.exp(-0.008 * dt)),
            )

            if float(self._pig4[:, :, 3].max()) > 2e-3:
                pig_wick = np.float32(0.24) * wick_frac
                self._pig4 = (np.float32(1.0) - pig_wick) * self._pig4 + pig_wick * cv2.GaussianBlur(self._pig4, (5, 5), 1.05)

        return {
            "pressed": pressed,
            "max_depression_mm": float(self.depression_grid.max()) * 1000.0,
            "new_pigment_load": float(cur_load),
            "max_moisture": float(self.moisture.max()),
        }

    def build_sponge_mesh_topology(
        self,
        nx: int = 28,
        ny: int = 20,
        nz: int = 4,
        center_z: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(rest_xyz, uvs, face_indices, face_counts)` for the 3D deformable sponge."""
        cz = (self.sponge_top_z - self.hz) if center_z is None else float(center_z)
        if nx == 28 and ny == 20 and nz == 4 and abs(cz - (self.sponge_top_z - self.hz)) < 1e-6:
            return self.rest_xyz, self.uvs, self.face_indices, self.face_counts
        return build_sponge_mesh_topology(size_xyz=self.size_xyz, nx=nx, ny=ny, nz=nz, center_z=cz)

    def sample_sponge_mesh_state(self, center_z: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Sample deformed `(vertices_3d, vertex_normals_3d)` with viscoelastic top-surface indentation."""
        verts = self.rest_xyz.copy()
        default_cz = self.sponge_top_z - self.hz
        if center_z is not None:
            verts[:, 2] += np.float32(float(center_z) - default_cz)

        z_bot = np.float32((default_cz if center_z is None else float(center_z)) - self.hz)
        height_frac = np.clip((verts[:, 2] - z_bot) * np.float32(1.0 / max(self.size_xyz[2], 1e-6)), np.float32(0.0), np.float32(1.0))

        mx = ((verts[:, 0] + np.float32(self.hx)) * np.float32(float(self.dep_nx - 1) / max(self.size_xyz[0], 1e-6))).reshape(-1, 1)
        my = ((verts[:, 1] + np.float32(self.hy)) * np.float32(float(self.dep_ny - 1) / max(self.size_xyz[1], 1e-6))).reshape(-1, 1)
        dent_v = cv2.remap(self.depression_grid, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[:, 0]

        verts[:, 2] -= dent_v * (height_frac * height_frac)

        tris = self.face_indices.reshape(-1, 3)
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)

        v_norms = np.zeros_like(verts)
        np.add.at(v_norms, tris[:, 0], fn)
        np.add.at(v_norms, tris[:, 1], fn)
        np.add.at(v_norms, tris[:, 2], fn)
        n_len = np.linalg.norm(v_norms, axis=1, keepdims=True) + np.float32(1e-12)
        return verts, (v_norms / n_len).astype(np.float32)

    def render_sponge_rgb_texture(self, size: int = 256, flip_y: bool = True) -> np.ndarray:
        """Render `(size, size, 3)` `uint8` RGB cellulose sponge texture with wet capillary rings."""
        ts = self.tex_size
        m_lo = np.clip(self.moisture, np.float32(0.0), np.float32(1.0))
        m = cv2.resize(m_lo, (ts, ts), interpolation=cv2.INTER_LINEAR)
        gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)
        capillary_ring = np.clip(np.hypot(gx, gy) * np.float32(1.15), np.float32(0.0), np.float32(0.35)) * (m > 0.04)

        wet_darken = np.float32(1.0) - np.float32(0.30) * m - np.float32(0.14) * capillary_ring
        rgb = self._dry_sponge_rgb * np.stack(
            (wet_darken, wet_darken * (np.float32(1.0) - np.float32(0.04) * m), wet_darken * (np.float32(1.0) - np.float32(0.14) * m)),
            axis=-1,
        )

        if float(self._pig4[:, :, 3].max()) > 1e-4:
            pig_hi = cv2.resize(self._pig4, (ts, ts), interpolation=cv2.INTER_LINEAR)
            p_den = np.maximum(np.float32(0.0), pig_hi[:, :, 3])
            p_col01 = np.clip(pig_hi[:, :, :3] / np.maximum(p_den[:, :, None], np.float32(1e-5)), np.float32(0.0), np.float32(1.0))
            w_pig = np.clip(np.float32(1.0) - np.exp(np.float32(-0.95) * p_den), np.float32(0.0), np.float32(0.68))[:, :, None]
            tinted = np.float32(0.55 * 255.0) * p_col01 + np.float32(0.45) * (rgb * (np.float32(0.28) + np.float32(0.72) * p_col01))
            rgb = (np.float32(1.0) - w_pig) * rgb + w_pig * tinted

        if float(self.depression_grid.max()) > 1e-5:
            dent_hi = cv2.resize(self.depression_grid, (self.tex_size, self.tex_size), interpolation=cv2.INTER_LINEAR)
            ao = np.float32(1.0) - np.float32(0.15) * np.clip(dent_hi * np.float32(1.0 / 0.0030), np.float32(0.0), np.float32(1.0))
            rgb *= ao[:, :, None]

        out = (np.clip(rgb, np.float32(0.0), np.float32(255.0)) + np.float32(0.5)).astype(np.uint8)
        if flip_y:
            out = np.ascontiguousarray(out[::-1, :, :])
        if int(size) != self.tex_size:
            out = cv2.resize(out, (int(size), int(size)), interpolation=cv2.INTER_AREA)
        return out

    def render_sponge_rgba_texture(self, size: int = 256, flip_y: bool = True) -> np.ndarray:
        """Render `(size, size, 4)` `uint8` RGBA sponge texture."""
        rgb = self.render_sponge_rgb_texture(size=size, flip_y=flip_y)
        alpha = np.full((rgb.shape[0], rgb.shape[1], 1), 255, dtype=np.uint8)
        return np.concatenate((rgb, alpha), axis=2)


__all__ = [
    "BowlFluidSimulator",
    "SpongePhysicsState",
    "build_water_mesh_topology",
    "sample_water_mesh_from_grid",
    "build_sponge_mesh_topology",
]

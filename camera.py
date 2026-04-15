"""
camera.py — Synthetic camera for PyBullet simulation.

Supports:
  - Overhead (fixed world pose) and wrist-mounted (follows robot EE) cameras
  - RGB + Depth image capture
  - Segmentation mask capture
  - Full pixel-to-world back-projection:
      P_world = T_cam2world · K⁻¹ · [u, v, 1]ᵀ · d
"""

import numpy as np
import pybullet as p
from dataclasses import dataclass
from enum import Enum, auto


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class CameraType(Enum):
    OVERHEAD = auto()
    WRIST    = auto()


@dataclass
class CameraConfig:
    width:  int   = 640
    height: int   = 480
    fov:    float = 60.0      # vertical field of view in degrees
    near:   float = 0.01
    far:    float = 5.0


# Default configs (can be overridden)
OVERHEAD_CFG = CameraConfig(width=640, height=480, fov=60.0, near=0.01, far=5.0)
WRIST_CFG    = CameraConfig(width=320, height=240, fov=70.0, near=0.01, far=2.0)


# ---------------------------------------------------------------------------
# Camera class
# ---------------------------------------------------------------------------

class Camera:
    """
    A synthetic PyBullet camera.

    Intrinsics (K) are derived from image size + FoV.
    Extrinsics (T_cam2world) are computed from the PyBullet view matrix.

    Back-projection formula:
        P_cam   = K⁻¹ · [u, v, 1]ᵀ · d
        P_world = T_cam2world · [P_cam, 1]ᵀ
    """

    def __init__(self, client: int, cam_type: CameraType,
                 cfg: CameraConfig = None,
                 robot_id: int = None, ee_link: int = 11):
        """
        Args:
            client:   PyBullet physics client ID
            cam_type: OVERHEAD or WRIST
            cfg:      CameraConfig (defaults applied per type if None)
            robot_id: Required for WRIST camera
            ee_link:  End-effector link index (default 11 for Panda)
        """
        self.client   = client
        self.cam_type = cam_type
        self.cfg      = cfg or (WRIST_CFG if cam_type == CameraType.WRIST else OVERHEAD_CFG)
        self.robot_id = robot_id
        self.ee_link  = ee_link

        # Compute and cache intrinsic matrix K
        self.K = self._build_intrinsics()
        self.K_inv = np.linalg.inv(self.K)

    # ------------------------------------------------------------------
    # Intrinsics
    # ------------------------------------------------------------------

    def _build_intrinsics(self) -> np.ndarray:
        """
        Build the 3x3 camera intrinsic matrix from FoV and image dimensions.

        fx = (W/2) / tan(fov_x/2),  derived from fov_y via aspect ratio
        fy = (H/2) / tan(fov_y/2)
        cx = W/2,  cy = H/2  (principal point at image center)

        K = [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
        """
        W, H  = self.cfg.width, self.cfg.height
        fov_y = np.deg2rad(self.cfg.fov)
        fov_x = 2 * np.arctan(np.tan(fov_y / 2) * W / H)

        fx = (W / 2) / np.tan(fov_x / 2)
        fy = (H / 2) / np.tan(fov_y / 2)
        cx = W / 2
        cy = H / 2

        return np.array([[fx,  0, cx],
                         [ 0, fy, cy],
                         [ 0,  0,  1]], dtype=np.float64)

    # ------------------------------------------------------------------
    # Extrinsics — view matrix → T_cam2world (4x4)
    # ------------------------------------------------------------------

    def _get_view_matrix(self):
        """
        Build the OpenGL view matrix for this camera.

        OVERHEAD: fixed position above table looking down.
        WRIST:    attached to EE link, offset slightly downward.
        """
        if self.cam_type == CameraType.OVERHEAD:
            eye    = [0.5,  0.0, 1.8]   # above table center
            target = [0.5,  0.0, 0.6]   # table surface
            up     = [0.0,  1.0, 0.0]

        else:  # WRIST
            # Get EE pose from PyBullet
            state = p.getLinkState(self.robot_id, self.ee_link,
                                   computeForwardKinematics=True,
                                   physicsClientId=self.client)
            ee_pos  = np.array(state[4])   # world position
            ee_orn  = state[5]             # world orientation (quaternion)

            # Rotation matrix from EE quaternion
            R_ee = np.array(p.getMatrixFromQuaternion(ee_orn,
                            physicsClientId=self.client)).reshape(3, 3)

            # Camera is offset 0.05m below EE, looking down EE's -Z axis
            offset_local = np.array([0.0, 0.0, -0.05])
            cam_pos      = ee_pos + R_ee @ offset_local

            # Looking direction: EE -Z axis; up: EE Y axis
            look_dir = R_ee @ np.array([0.0, 0.0, -1.0])
            up_dir   = R_ee @ np.array([0.0,  1.0,  0.0])
            target   = cam_pos + look_dir

            eye = cam_pos.tolist()
            target = target.tolist()
            up = up_dir.tolist()

        return p.computeViewMatrix(eye, target, up, physicsClientId=self.client)

    def _view_matrix_to_T_cam2world(self, view_matrix) -> np.ndarray:
        """
        Convert PyBullet's column-major 4x4 OpenGL view matrix (world→cam)
        to T_cam2world (cam→world) by inverting it.

        PyBullet returns view matrix in column-major order.
        OpenGL view matrix = [R | t] where t = -R·cam_pos
        """
        # PyBullet gives column-major → reshape to (4,4) then transpose
        V = np.array(view_matrix).reshape(4, 4).T   # now row-major world2cam

        # T_cam2world = V⁻¹
        T_cam2world = np.linalg.inv(V)
        return T_cam2world

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    def get_projection_matrix(self):
        return p.computeProjectionMatrixFOV(
            fov=self.cfg.fov,
            aspect=self.cfg.width / self.cfg.height,
            nearVal=self.cfg.near,
            farVal=self.cfg.far,
            physicsClientId=self.client,
        )

    def capture(self) -> dict:
        """
        Capture RGB, raw depth buffer, metric depth, and segmentation mask.

        Returns dict with keys:
            rgb         : (H, W, 3)  uint8
            depth_raw   : (H, W)     float32  — OpenGL depth buffer [0,1]
            depth_metric: (H, W)     float32  — true depth in metres
            segmentation: (H, W)     int32    — body unique IDs
            view_matrix : tuple(16,) — raw PyBullet view matrix
            T_cam2world : (4,4)      np.ndarray
            K           : (3,3)      np.ndarray
        """
        view_matrix = self._get_view_matrix()
        proj_matrix = self.get_projection_matrix()

        W, H = self.cfg.width, self.cfg.height
        _, _, rgba, depth_raw, seg = p.getCameraImage(
            width=W, height=H,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.client,
        )

        rgb          = np.array(rgba,      dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
        depth_raw    = np.array(depth_raw, dtype=np.float32).reshape(H, W)
        segmentation = np.array(seg,       dtype=np.int32).reshape(H, W)

        # Convert OpenGL depth buffer → metric depth (metres)
        # z_ndc = 2*depth_raw - 1  (from [0,1] to [-1,1])
        # z_eye = 2*near*far / (far + near - z_ndc*(far - near))
        near, far    = self.cfg.near, self.cfg.far
        depth_metric = (2.0 * near * far /
                        (far + near - (2.0 * depth_raw - 1.0) * (far - near)))

        T_cam2world = self._view_matrix_to_T_cam2world(view_matrix)

        return {
            "rgb":          rgb,
            "depth_raw":    depth_raw,
            "depth_metric": depth_metric,
            "segmentation": segmentation,
            "view_matrix":  view_matrix,
            "T_cam2world":  T_cam2world,
            "K":            self.K,
        }

    # ------------------------------------------------------------------
    # Back-projection: pixel (u,v,d) → 3D world point
    # ------------------------------------------------------------------

    def pixel_to_world(self, u: float, v: float, depth: float,
                       T_cam2world: np.ndarray = None) -> np.ndarray:
        """
        Back-project a single pixel (u, v) with metric depth d to world coords.

        Formula:
            P_cam   = K⁻¹ · [u, v, 1]ᵀ · d
            P_world = T_cam2world · [P_cam; 1]

        Args:
            u, v  : pixel coordinates (column, row)
            depth : metric depth at (u, v) in metres
            T_cam2world: optional override; if None, recomputed from current pose

        Returns:
            np.ndarray shape (3,) — (X, Y, Z) in world frame
        """
        if T_cam2world is None:
            view_matrix = self._get_view_matrix()
            T_cam2world = self._view_matrix_to_T_cam2world(view_matrix)

        # Step 1: pixel → normalised camera ray
        p_pixel = np.array([u, v, 1.0])

        # Step 2: scale by depth → 3D point in camera frame
        P_cam = self.K_inv @ p_pixel * depth            # shape (3,)

        # Step 3: homogeneous → world frame
        P_cam_h  = np.append(P_cam, 1.0)                # shape (4,)
        P_world  = T_cam2world @ P_cam_h                # shape (4,)

        return P_world[:3]

    def depth_image_to_pointcloud(self, frame: dict,
                                  mask: np.ndarray = None) -> np.ndarray:
        """
        Back-project every pixel in a captured frame to a point cloud.

        Args:
            frame : dict returned by capture()
            mask  : optional (H,W) bool array — only project True pixels

        Returns:
            np.ndarray shape (N, 3) — world-frame point cloud
        """
        H, W       = self.cfg.height, self.cfg.width
        depth      = frame["depth_metric"]
        T          = frame["T_cam2world"]

        # Build pixel coordinate grids
        us, vs = np.meshgrid(np.arange(W), np.arange(H))   # (H,W) each

        # Flatten
        u_flat = us.flatten().astype(np.float64)
        v_flat = vs.flatten().astype(np.float64)
        d_flat = depth.flatten().astype(np.float64)

        if mask is not None:
            m = mask.flatten()
            u_flat, v_flat, d_flat = u_flat[m], v_flat[m], d_flat[m]

        # Vectorised back-projection
        # pixels: (3, N)
        pixels = np.vstack([u_flat, v_flat, np.ones_like(u_flat)])  # (3,N)

        # Camera-frame points: K⁻¹ · pixels, then scale each column by depth
        P_cam = (self.K_inv @ pixels) * d_flat   # (3, N)

        # Homogeneous: (4, N)
        ones   = np.ones((1, P_cam.shape[1]))
        P_cam_h = np.vstack([P_cam, ones])

        # World-frame: (4, N)
        P_world_h = T @ P_cam_h

        return P_world_h[:3].T   # (N, 3)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def print_params(self):
        """Print intrinsic and current extrinsic parameters."""
        print(f"\n{'='*50}")
        print(f"Camera: {self.cam_type.name}  |  {self.cfg.width}x{self.cfg.height}  FoV={self.cfg.fov}°")
        print(f"\nIntrinsic matrix K:\n{np.round(self.K, 2)}")
        view_matrix = self._get_view_matrix()
        T = self._view_matrix_to_T_cam2world(view_matrix)
        print(f"\nExtrinsic T_cam2world (4x4):\n{np.round(T, 4)}")
        print(f"Camera position in world: {np.round(T[:3, 3], 4)}")
        print('='*50)
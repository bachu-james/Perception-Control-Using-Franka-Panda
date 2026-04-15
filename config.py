import numpy as np

# --- Simulation ---
GRAVITY = -9.81
TIME_STEP = 1.0 / 240.0
REAL_TIME = False

# --- Robot ---
ROBOT_URDF = "franka_panda/panda.urdf"  # from pybullet_data
#ROBOT_BASE_POS = [0.0, 0.0, 0.63]       # mounted on top of table
ROBOT_BASE_POS = [0.25, 0.0, 0.63]  # back edge, more reach over cubes
ROBOT_BASE_ORN = [0, 0, 0, 1]           # no rotation (quaternion)

PANDA_NUM_JOINTS = 12
PANDA_ARM_JOINTS = list(range(7))        # joints 0-6 are arm DOFs
PANDA_FINGER_JOINTS = [9, 10]

# Home configuration (joint angles for a neutral ready pose)
PANDA_HOME_CONFIG = [0, -np.pi/4, 0, -3*np.pi/4, 0, np.pi/2, np.pi/4]
FINGER_OPEN = 0.04

# --- Table ---
TABLE_POS = [0.5, 0.0, 0.3]             # x, y, half-height
TABLE_HALF_EXTENTS = [0.4, 0.4, 0.3]    # half-extents
TABLE_COLOR = [0.76, 0.60, 0.42, 1.0]   # wood-ish brown

# --- Cubes ---
NUM_CUBES = 5
CUBE_HALF_EXTENT = 0.025
CUBE_MASS = 0.1
CUBE_SPAWN_AREA = {
    "x": (0.25, 0.75),
    "y": (-0.3, 0.3),
    "z":  0.63,                          # table surface z
}
CUBE_COLORS = [
    [1.0, 0.2, 0.2, 1.0],  # red
    [0.2, 0.8, 0.2, 1.0],  # green
    [0.2, 0.4, 1.0, 1.0],  # blue
    [1.0, 0.8, 0.0, 1.0],  # yellow
    [0.8, 0.2, 0.8, 1.0],  # purple
    [0.0, 0.9, 0.9, 1.0],  # cyan
    [1.0, 0.5, 0.0, 1.0],  # orange
]
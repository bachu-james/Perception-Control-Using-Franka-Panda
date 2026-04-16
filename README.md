# Franka Panda Pick-and-Place Simulation

A modular PyBullet simulation of a Franka Panda robot performing vision-guided pick-and-place. The robot uses a synthetic overhead camera to detect objects in 3D, computes their world coordinates via back-projection, and picks them up using inverse kinematics.

![Python](https://img.shields.io/badge/Python-3.8+-blue) ![PyBullet](https://img.shields.io/badge/PyBullet-3.x-green) ![NumPy](https://img.shields.io/badge/NumPy-1.x-orange)

---

## Features

- **Physics Simulation** — PyBullet with gravity, collision, and real-time rendering
- **GUI & Headless modes** — GUI for visualization, headless for automated testing
- **Synthetic Cameras** — Overhead (fixed) and wrist-mounted (follows EE) cameras
- **3D Back-Projection** — Pixel + depth → world coordinates using camera intrinsics and extrinsics
- **IK-based Motion Control** — PyBullet IK solver drives the 7-DOF arm
- **Grasp Pipeline** — Approach → Descend → Grasp → Lift sequence

---
## Demo
![alt text](pick.gif)


## Project Structure

```
├── config.py     # All constants (gravity, robot pose, camera, cube spawn area)
├── scene.py      # Environment, Table, PandaRobot, CubeSpawner
├── camera.py     # Synthetic camera, intrinsics, extrinsics, back-projection
├── gripper.py    # IK motion control and grasp pipeline
└── main.py       # Entry point with CLI arguments
```

---

## Installation

```bash
pip install pybullet numpy
```

---

## Usage

```bash
# GUI mode — watch the robot pick a cube
python main.py

# Spawn more cubes
python main.py --cubes 8

# Skip grasp, just view the scene
python main.py --no-grasp

# Headless mode for testing
python main.py --headless --steps 1000

# Save overhead RGB and depth images
python main.py --save-images
```

---

## How It Works

### 1. Scene Setup
The simulation spawns a static table, mounts the Franka Panda on top, and randomly places colored cubes on the table surface.

### 2. Vision & 3D Perception
An overhead synthetic camera captures RGB, depth, and segmentation data. Each cube's centroid pixel is located using the segmentation mask, and its 3D world position is recovered via back-projection:

```
P_cam   = K⁻¹ · [u, v, 1]ᵀ · d
P_world = T_cam2world · [P_cam; 1]
```

Where `K` is the camera intrinsic matrix and `T_cam2world` is the extrinsic transform.

### 3. Grasp Pipeline
The recovered world position is passed to `grasp_point_world()` which executes:

| Phase | Action |
|-------|--------|
| 1 | Open gripper |
| 2 | Approach — move EE above cube |
| 3 | Descend — lower to cube centroid |
| 4 | Close gripper |
| 5 | Lift — raise to target height |

Each phase uses PyBullet's IK solver to compute joint angles for the desired end-effector pose, then drives the arm with position control.

---

## Camera Parameters

| Parameter | Overhead | Wrist |
|-----------|----------|-------|
| Resolution | 640 × 480 | 320 × 240 |
| FoV | 60° | 70° |
| Position | Fixed above table | Attached to EE link 11 |

---

## Configuration

All parameters are in `config.py`. Key values:

```python
ROBOT_BASE_POS   = [0.5, 0.0, 0.63]   # Robot mounted on table
NUM_CUBES        = 5
PRE_GRASP_HEIGHT = 0.15                # Approach height (metres)
LIFT_HEIGHT      = 0.25                # Lift height (metres)
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `pybullet` | Physics engine and rendering |
| `pybullet_data` | Franka Panda URDF and plane assets |
| `numpy` | Matrix operations for back-projection |
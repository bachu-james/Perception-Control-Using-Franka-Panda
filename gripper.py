"""
gripper.py — IK-based motion control and grasp pipeline for Franka Panda.
"""

import numpy as np
import pybullet as p


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ARM_JOINTS       = list(range(7))
FINGER_JOINTS    = [9, 10]
EE_LINK          = 11



FINGER_OPEN      = 0.04
FINGER_CLOSED    = 0.01

MAX_FORCE        = 240.0
FINGER_FORCE     = 80.0

SETTLE_STEPS     = 150
PRE_GRASP_HEIGHT = 0.15
LIFT_HEIGHT      = 0.25

IK_MAX_ITER          = 100
IK_RESIDUAL_THRESH   = 1e-5

GRIPPER_DOWN_ORN = p.getQuaternionFromEuler([np.pi, 0, 0])


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def open_gripper(robot_id: int, client: int):
    p.setJointMotorControlArray(
        robot_id,
        jointIndices=FINGER_JOINTS,
        controlMode=p.POSITION_CONTROL,
        targetPositions=[FINGER_OPEN, FINGER_OPEN],
        forces=[FINGER_FORCE, FINGER_FORCE],
        physicsClientId=client,
    )


def close_gripper(robot_id: int, client: int):
    p.setJointMotorControlArray(
        robot_id,
        jointIndices=FINGER_JOINTS,
        controlMode=p.POSITION_CONTROL,
        targetPositions=[FINGER_CLOSED, FINGER_CLOSED],
        forces=[FINGER_FORCE, FINGER_FORCE],
        physicsClientId=client,
    )


def solve_ik(robot_id: int, target_pos: list, target_orn: list, client: int) -> list:
    joint_angles = p.calculateInverseKinematics(
        robot_id,
        endEffectorLinkIndex=EE_LINK,
        targetPosition=target_pos,
        targetOrientation=target_orn,
        maxNumIterations=IK_MAX_ITER,
        residualThreshold=IK_RESIDUAL_THRESH,
        physicsClientId=client,
    )
    return list(joint_angles[:7])


def move_to_ee_pose(robot_id: int, target_pos: list, target_orn: list,
                    client: int, settle_steps: int = SETTLE_STEPS, label: str = ""):
    joint_angles = solve_ik(robot_id, target_pos, target_orn, client)

    p.setJointMotorControlArray(
        robot_id,
        jointIndices=ARM_JOINTS,
        controlMode=p.POSITION_CONTROL,
        targetPositions=joint_angles,
        forces=[MAX_FORCE] * 7,
        physicsClientId=client,
    )

    if label:
        print(f"  [{label}] target=({target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f})")

    for _ in range(settle_steps):
        p.stepSimulation(physicsClientId=client)


# ---------------------------------------------------------------------------
# Grasp pipeline
# ---------------------------------------------------------------------------

def grasp_point_world(robot_id: int, target_world: list, client: int,
                      pre_grasp_height: float = PRE_GRASP_HEIGHT,
                      lift_height: float = LIFT_HEIGHT,
                      settle_steps: int = SETTLE_STEPS) -> bool:
    """
    Full grasp pipeline for a world-frame target point.

    Sequence:
        1. Open gripper
        2. Approach  — move EE above object
        3. Descend   — lower EE to object centroid
        4. Grasp     — close fingers
        5. Lift      — raise object
    """
    tx, ty, tz = target_world
    orn = GRIPPER_DOWN_ORN

    print(f"\n[grasp] Starting grasp at world point ({tx:.3f}, {ty:.3f}, {tz:.3f})")

    # Phase 1: Open gripper
    print("  [grasp] Phase 1: Open gripper")
    open_gripper(robot_id, client)
    for _ in range(100):
        p.stepSimulation(physicsClientId=client)

    # Phase 2: Approach
    pre_grasp_pos = [tx, ty, tz + pre_grasp_height]
    move_to_ee_pose(robot_id, pre_grasp_pos, orn, client,
                    settle_steps=settle_steps, label="approach")

    # Phase 3: Descend
    grasp_pos = [tx, ty, tz - 0.01]
    move_to_ee_pose(robot_id, grasp_pos, orn, client,
                    settle_steps=settle_steps, label="descend")

    # Phase 4: Close gripper
    print("  [grasp] Phase 4: Close gripper")
    close_gripper(robot_id, client)
    for _ in range(200):
        p.stepSimulation(physicsClientId=client)

    # Phase 5: Lift
    lift_pos = [tx, ty, tz + lift_height]
    move_to_ee_pose(robot_id, lift_pos, orn, client,
                    settle_steps=settle_steps, label="lift")

    # Verify
    ee_state = p.getLinkState(robot_id, EE_LINK, physicsClientId=client)
    ee_z = ee_state[4][2]
    success = ee_z > (tz + lift_height * 0.5)
    print(f"[grasp] {'SUCCESS' if success else 'FAILED'} — EE at z={ee_z:.3f}")
    return success
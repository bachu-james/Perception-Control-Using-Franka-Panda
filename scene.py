import pybullet as p
import pybullet_data
import numpy as np
import random
import config


class Environment:
    """Manages the PyBullet physics server, gravity, and timestep."""

    def __init__(self, gui: bool = True):
        self.gui = gui
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, config.GRAVITY, physicsClientId=self.client)
        p.setTimeStep(config.TIME_STEP, physicsClientId=self.client)
        p.setRealTimeSimulation(int(config.REAL_TIME), physicsClientId=self.client)

        if gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=1.5,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=[0.5, 0.0, 0.5],
                physicsClientId=self.client,
            )

        p.loadURDF("plane.urdf", physicsClientId=self.client)

    def step(self):
        try:
            p.stepSimulation(physicsClientId=self.client)
        except p.error:
            pass

    def disconnect(self):
        try:
            p.disconnect(self.client)
        except p.error:
            pass


class Table:
    """A simple box table built from a collision/visual shape."""

    def __init__(self, env: Environment):
        pos  = config.TABLE_POS
        half = config.TABLE_HALF_EXTENTS

        col_id = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=half, physicsClientId=env.client
        )
        vis_id = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half,
            rgbaColor=config.TABLE_COLOR, physicsClientId=env.client
        )
        self.body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=pos,
            physicsClientId=env.client,
        )
        self.surface_z = pos[2] + half[2]


class PandaRobot:
    """Loads the Franka Panda URDF and drives it to a home configuration."""

    def __init__(self, env: Environment):
        self.client = env.client
        self.id = p.loadURDF(
            config.ROBOT_URDF,
            basePosition=config.ROBOT_BASE_POS,
            baseOrientation=config.ROBOT_BASE_ORN,
            useFixedBase=True,
            physicsClientId=self.client,
        )
        self._num_joints = p.getNumJoints(self.id, physicsClientId=self.client)
        self.reset_to_home()

    def reset_to_home(self):
        for i, angle in enumerate(config.PANDA_HOME_CONFIG):
            p.resetJointState(self.id, i, angle, physicsClientId=self.client)
        for finger_joint in config.PANDA_FINGER_JOINTS:
            p.resetJointState(self.id, finger_joint, config.FINGER_OPEN,
                              physicsClientId=self.client)

    def move_to_config(self, joint_angles: list, max_force: float = 240.0):
        p.setJointMotorControlArray(
            self.id,
            jointIndices=config.PANDA_ARM_JOINTS,
            controlMode=p.POSITION_CONTROL,
            targetPositions=joint_angles,
            forces=[max_force] * len(config.PANDA_ARM_JOINTS),
            physicsClientId=self.client,
        )

    def get_ee_pose(self):
        state = p.getLinkState(self.id, 11, physicsClientId=self.client)
        return state[4], state[5]

    def get_joint_states(self):
        states = p.getJointStates(self.id, config.PANDA_ARM_JOINTS,
                                  physicsClientId=self.client)
        return [(s[0], s[1]) for s in states]

    def compute_ik(self, target_pos, target_orn=None):
        kwargs = dict(
            bodyUniqueId=self.id,
            endEffectorLinkIndex=11,
            targetPosition=target_pos,
            physicsClientId=self.client,
        )
        if target_orn is not None:
            kwargs["targetOrientation"] = target_orn
        return p.calculateInverseKinematics(**kwargs)


class CubeSpawner:
    """Spawns randomly colored cubes on the table surface."""

    def __init__(self, env: Environment, table: Table):
        self.client = env.client
        self.table  = table
        self.cubes  = []

    def spawn(self, num_cubes: int = None):
        n    = num_cubes if num_cubes is not None else config.NUM_CUBES
        half = config.CUBE_HALF_EXTENT
        area = config.CUBE_SPAWN_AREA

        col_id = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[half, half, half],
            physicsClientId=self.client
        )

        for _ in range(n):
            x = random.uniform(*area["x"])
            y = random.uniform(*area["y"])
            z = self.table.surface_z + half + 0.001

            color  = random.choice(config.CUBE_COLORS)
            vis_id = p.createVisualShape(
                p.GEOM_BOX, halfExtents=[half, half, half],
                rgbaColor=color, physicsClientId=self.client
            )
            body_id = p.createMultiBody(
                baseMass=config.CUBE_MASS,
                baseCollisionShapeIndex=col_id,
                baseVisualShapeIndex=vis_id,
                basePosition=[x, y, z],
                physicsClientId=self.client,
            )
            self.cubes.append(body_id)

        return self.cubes

    def get_cube_poses(self):
        poses = []
        for cid in self.cubes:
            pos, orn = p.getBasePositionAndOrientation(cid, physicsClientId=self.client)
            poses.append((pos, orn))
        return poses

    def remove_all(self):
        for cid in self.cubes:
            p.removeBody(cid, physicsClientId=self.client)
        self.cubes.clear()
import argparse
import time
import numpy as np
import pybullet as p

from scene   import Environment, Table, PandaRobot, CubeSpawner
from camera  import Camera, CameraType
from gripper import grasp_point_world, open_gripper
import config


def parse_args():
    parser = argparse.ArgumentParser(description="Franka Panda PyBullet Simulation")
    parser.add_argument("--headless",    action="store_true")
    parser.add_argument("--cubes",       type=int, default=config.NUM_CUBES)
    parser.add_argument("--steps",       type=int, default=None)
    parser.add_argument("--no-grasp",    action="store_true",
                        help="Skip grasp pipeline, just show scene")
    parser.add_argument("--save-images", action="store_true")
    return parser.parse_args()


def detect_cube_positions(overhead_cam: Camera, cubes: list, client: int) -> dict:
    """
    Get cube world positions directly from PyBullet (ground truth).
    Perception-based back-projection can be swapped in once camera is calibrated.
    """
    positions = {}
    print("\n[perception] Cube positions (ground truth):")
    for cube_id in cubes:
        pos, _ = p.getBasePositionAndOrientation(cube_id, physicsClientId=client)
        print(f"  Cube {cube_id}: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
        positions[cube_id] = list(pos)
    return positions


def run(gui: bool, num_cubes: int, max_steps: int = None,
        do_grasp: bool = True, save_images: bool = False):

    # --- Scene ---
    env     = Environment(gui=gui)
    table   = Table(env)
    robot   = PandaRobot(env)
    spawner = CubeSpawner(env, table)
    cubes   = spawner.spawn(num_cubes)

    print("[sim] Letting cubes settle...")
    for _ in range(200):
        env.step()

    # --- Cameras ---
    overhead_cam = Camera(env.client, CameraType.OVERHEAD)
    wrist_cam    = Camera(env.client, CameraType.WRIST,
                          robot_id=robot.id, ee_link=11)
    overhead_cam.print_params()

    # --- Perception ---
    cube_positions = detect_cube_positions(overhead_cam, cubes, env.client)

    if save_images:
        frame = overhead_cam.capture()
        np.save("overhead_rgb.npy",   frame["rgb"])
        np.save("overhead_depth.npy", frame["depth_metric"])
        print("[io] Saved overhead_rgb.npy, overhead_depth.npy")

    # --- Grasp ---
    if do_grasp and cube_positions:
        target_id  = list(cube_positions.keys())[0]
        target_pos = cube_positions[target_id]

        print(f"\n[main] Grasping cube {target_id} "
              f"at ({target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f})")

        success = grasp_point_world(
            robot_id=robot.id,
            target_world=target_pos,
            client=env.client,
        )

        if success:
            print("[main] Grasp succeeded!")
        else:
            print("[main] Grasp may have failed — check simulation.")
    else:
        open_gripper(robot.id, env.client)

   # --- Main loop ---
    step = 0
    try:
        while True:
            env.step()
            step += 1

            # Refresh camera panels every 60 steps
            if step % 60 == 0:
                try:
                    overhead_cam.capture()
                    wrist_cam.capture()
                except Exception:
                    pass

            if not gui and max_steps and step >= max_steps:
                print(f"[sim] Completed {step} steps.")
                break
            if gui and not config.REAL_TIME:
                time.sleep(config.TIME_STEP)
    except KeyboardInterrupt:
        print("\n[sim] Interrupted.")
    finally:
        env.disconnect()


if __name__ == "__main__":
    args = parse_args()
    run(
        gui=not args.headless,
        num_cubes=args.cubes,
        max_steps=args.steps,
        do_grasp=not args.no_grasp,
        save_images=args.save_images,
    )
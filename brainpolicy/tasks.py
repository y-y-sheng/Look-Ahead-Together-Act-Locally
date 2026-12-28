"""The six RoboFactory evaluation tasks.

``config`` is relative to the RoboFactory package root. ThreeRobotsStackCube
uses ``three_robots_stack_cube_v2.yaml`` (four distinct camera viewpoints) --
the configuration its released demonstrations were collected with. The stock
``three_robots_stack_cube.yaml`` places all four cameras at the same pose and
does NOT match the data.
"""

import os

from brainpolicy.third_party import ROBOFACTORY_ROOT

TASKS = {
    #  name                   config yaml                                   arms  max env steps
    "LiftBarrier":          ("configs/table/lift_barrier.yaml",              2, 150),
    "PlaceFood":            ("configs/table/place_food.yaml",                2, 500),
    "TakePhoto":            ("configs/table/take_photo.yaml",                4, 500),
    "ThreeRobotsStackCube": ("configs/table/three_robots_stack_cube_v2.yaml", 3, 880),
    "TwoRobotsStackCube":   ("configs/table/two_robots_stack_cube.yaml",     2, 500),
    "CameraAlignment":      ("configs/table/camera_alignment.yaml",          3, 250),
}

# Single-robot tasks used only to pretrain the shared Stage-A Action Expert.
SOURCE_TASKS = ("PickMeat", "StackCube", "StrikeCube")


def config_path(task: str) -> str:
    return os.path.join(ROBOFACTORY_ROOT, "robofactory", TASKS[task][0])


def num_arms(task: str) -> int:
    return TASKS[task][1]


def max_steps(task: str) -> int:
    return TASKS[task][2]

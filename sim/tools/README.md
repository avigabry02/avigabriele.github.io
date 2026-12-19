# Go2-W playground: tools

How the files in `sim/model/` were made, and how the controller was tested.

1. `prep_model.py <unitree go2w folder> <out folder> 0.2`
   Reads Unitree's `go2w.xml` and meshes (BSD-3, github.com/unitreerobotics/unitree_mujoco),
   simplifies the meshes to about 20 % (30 % for the body shells), writes binary STL and `go2w_web.xml`.
   Wheel contact becomes a sphere with low rolling friction; the visual wheel mesh no longer collides.
2. `make_scene.py` writes `scene_web.xml`: heightfield with a banked lane (about 11°) and a hill,
   speed bumps, cones and a ball.
3. `ctrl2.py` is the Python twin of the controller in `playground.js`. Run it for the scenario table
   (fast run, turn, lean, banked lane with leveling on and off, hill, bumps).
4. `mash2.py <scene.xml> <seconds>` drives with random key presses and counts falls.

Needs `mujoco`, `numpy`, `fast-simplification`.

- `brake_test.py`: offline brake test (accelerate, cruise, brake at a set deceleration) with the same controller, leveling on and off.

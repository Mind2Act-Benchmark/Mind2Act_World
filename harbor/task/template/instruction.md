{{INSTRUCTION}}

## How you control the robot

The robot is simulated. You control it with one shell command, `m2a`; it reads the server's address and your token from the environment.

1. Run `m2a spec` once and read all of it. It holds the task's recipe with its scoring table (`task_recipe`), the robot manual (`robot_manual`), the actions with their descriptions, and the simulated-time budget, and reports the current state of both arms.
2. Look with `m2a observe`. It prints one JSON object and saves the camera images under `$M2A_DIR`; open the image files to see them.
3. Act with `m2a move_eef '{"left_z": 0.9}'` or `m2a wait 120`. Every command prints the new state and saves new images. Read the `message` field: it says whether the action ran and how close the arm got.
4. Look again and decide the next action.

Simulated time passes only while an action runs. There is one episode and no reset. When you are finished, stop: the final state is what gets scored.

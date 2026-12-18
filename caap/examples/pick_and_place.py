"""Pick the cube up from its spot and put it in the bowl, with time to spare on every move."""

PARAMS = {"over_m": 0.08, "grasp_m": 0.015, "first_s": 8.0, "far_s": 6.0, "near_s": 3.0}


def run(s):
    p = PARAMS
    s.look()
    x, y, z = s.spot("cube")
    if not s.move_to(x, y, z + p["over_m"], 0.0, p["first_s"]):
        return "failed: no way over the cube"
    if not s.move_to(x, y, z + p["grasp_m"], 0.0, p["near_s"]):
        return "failed: no way down to the cube"
    s.close_gripper()
    if not s.is_holding():
        return "failed: the jaws hold nothing"
    if not s.move_to(x, y, z + p["over_m"], 0.0, p["near_s"]):
        return "failed: no way up with the cube"
    bx, by, bz = s.spot("bowl")
    if not s.move_to(bx, by, bz + p["over_m"], 0.0, p["far_s"]):
        return "failed: no way over the bowl"
    s.open_gripper()
    s.go_home()
    return "done"

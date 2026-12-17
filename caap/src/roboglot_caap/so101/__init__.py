"""The SO-101 arm as a program sees it: `skills`, the only calls a program may make, `types`,
`backend_base`, the one interface to a robot, `senses`, what the skills learn of the table beyond
the arm's joints, `holding`, the arm's own rule for whether the jaws hold something,
`kinematics`, the planner, on `chain`, the arm's kinematic chain as numbers read off its
description, and the arm's configuration in `config/`.

It imports nothing: the sandbox's child imports this package for the skills' names, and
`kinematics` would bring numpy into it."""

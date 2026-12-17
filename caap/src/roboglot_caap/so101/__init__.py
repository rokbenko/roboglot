"""The SO-101 arm as a program sees it: `skills`, the only calls a program may make, `types`,
`backend_base`, the one interface to a robot, `kinematics`, and the arm's configuration in
`config/`.

It imports nothing: the sandbox's child imports this package for the skills' names, and
`kinematics` would bring MuJoCo into it."""

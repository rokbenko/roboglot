# ADR-0084: Code an LLM wrote runs only in a sandboxed child process, never in the core or the arm's process

**Status:** accepted, amended · **Date:** 2026-12-17 · Follows [ADR-0048](0048-policies-are-the-arms-executor.md) (a checkpoint, which is code, never loads in the process that owns the arm's bus) · Not yet implemented: the sandbox, its host and its caps land in stage 1 of the merge ([ADR-0081](0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md)), and no released Roboglot runs a program an LLM wrote · Documented in [SECURITY.md](../../SECURITY.md#programs-for-the-arm)

**Amended 2026-12-17, later the same day:** programs run on Windows only for now. The caps on
Linux and macOS are paused with the rest of what the merge no longer builds now
([ADR-0081](0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md)), so
on those two systems the host refuses to start any program, and a test shows it. On Windows the
red-team suite passes on CI with none of its attacks skipped. Every program runs in the sandbox
whoever wrote it, since the server cannot tell who did: most will be a person's, and the decision
below, made for code an LLM wrote, holds for all of them. The rest of the decision stands, and so
does each system's proof on CI before a program runs there.

## Context

In this record, code an LLM wrote means a program an LLM writes for a task on a robot, for
Roboglot to run: above all the drafts the write loop tests and the program it ends with. It does
not mean Roboglot's own source, though that is written with an LLM's help too.

No released Roboglot runs such code. A pilot picks a verb and its arguments. A task file
executes no code ([SECURITY.md](../../SECURITY.md#verbs-task-files-and-torque)). A checkpoint,
which is code, is loaded only by the policy server, in a process of its own and never in the arm's
([ADR-0048](0048-policies-are-the-arms-executor.md)). The one audit hook in Roboglot's code keeps
the paths of the temporary files a checkpoint's config makes while it loads, and is no sandbox
(`policy/pipeline.py` in the arm's package).

CaaP runs code an LLM wrote, and runs most of it in its write loop: drafts nobody has tested,
episode after episode, with nobody watching. Its sandbox at its commit `733c0ba`
(`caap/sandbox.py` and `caap/policy_host.py`) has these walls:

- **an allow-list,** checked on the program's syntax tree before any child starts. `math` is the
  only import. The builtins are a short list, such as `abs`, `min`, `range` and `print`. Every
  attribute is on a closed list, such as a number's, a string's, a container's, `math`'s or a
  skill's, and none starts with an underscore. `while`, `yield`, classes and `with`, among others,
  are refused.
- **a child process of its own,** with no API key and no token in its environment, that reaches
  the skills through a proxy while the skills run in the parent. What the program prints is held
  in a bounded buffer and passed back to the parent.
- **an audit hook in the child** that refuses writing a file, reading one that is not Python's own
  code or CaaP's, a socket, a new process and running code built from a string
- **a wall-clock deadline,** after which the parent kills the child
- **on Windows, a job object** that caps the child's committed memory at 512 MB and its CPU time
  at 600 s, allows it no other process and turns crash dialogs off. If a call that sets it up
  fails, the child runs on without the caps: the function that sets them returns false, and
  nothing reads what it returns.

Off Windows there are no caps: the function that sets them returns at once on any other system,
and CaaP's red-team suite skips its seven Windows-only attacks and its test of the CPU cap there,
so a pass off Windows proves no cap. CaaP has no CI of its own. Roboglot's CI runs its suite on
Linux, macOS and Windows, which CONTRIBUTING.md calls all first-class.

## Decision

**Where it runs.** Code an LLM wrote runs only in a sandboxed child process, in three places: the
loop that writes programs, the test bench and the policy server. Never in the core: no module of
the core runs it. Never in the process that owns the arm's bus.

**What the sandbox is.** An AST check against an allow-list, an audit hook, a wall-clock kill, and
caps on the memory and CPU time of the child process. Under the allow-list a program may import
`math` and nothing else, and the skills are all it may call that reaches the arm or the world. Its
other calls compute: a short list of builtins, `math`'s functions, the methods of numbers, strings
and containers, and functions it defines itself. One builtin, `print`, writes into a bounded
buffer that the parent reads.

**Caps on three systems, proven before a program runs there.** The caps are a Windows job object
today. They must hold on Linux, macOS and Windows, and be proven on CI on each, before any program
an LLM wrote runs on that system. SECURITY.md says, per system, what holds.

**The host fails closed.** It refuses to start a program on any system where a cap cannot be set.
That closes the gap in CaaP 0.1, whose job object fails open. Every program is held to it, CaaP's
seed program included.

**A pack is named by its hash,** as a checkpoint is named by its revision, a whole commit or a tag
and never a branch. A hash cannot come to mean other code between two runs.

**A task file still executes nothing,** a program's included.

## What was not chosen

- **A program in the arm's process,** beside the bus, for the reason ADR-0048 keeps a checkpoint
  out of it.
- **Caps on Windows alone.** Roboglot runs on all three systems, and today a pass of CaaP's suite
  off Windows proves nothing about a cap.
- **CaaP's in-process host,** which runs a program in its caller's process with no process
  isolation and no wall-clock kill, for a debugger. CaaP marks it as for development only.

## Consequences

- CaaP's red-team suite comes with the sandbox. A run of it that skips the attacks a cap answers
  proves nothing about that system.
- Until a system's caps are proven on CI, no program an LLM wrote runs on it: not in the write
  loop, the bench or the suite, and not on the arm.
- Whether macOS can hold a memory cap on a process has not been checked. Until one holds there and
  is proven on CI, no program an LLM wrote runs on macOS.
- A program inside every wall is still a policy the arm plays under its step cap and its loop's
  guards. The sandbox keeps a program from the machine, and what keeps it from moving the arm badly
  is what keeps any policy from that.
- [SECURITY.md](../../SECURITY.md#programs-for-the-arm) has a section on programs for the arm
  before any ships, and each stage keeps it true.
- The decisions here are Rok's, made on 2026-12-17 or in the plan he approved that day, and are
  his to change. That the host fails closed, for every program, was added later that day, before
  any of it was built.

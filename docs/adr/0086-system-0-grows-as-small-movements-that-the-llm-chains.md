# ADR-0086: System 0 grows as small general movements that the LLM chains, not as a program for each job

**Status:** accepted · **Date:** 2026-12-23 · Follows [ADR-0081](0081-caap-joins-as-a-tenth-package-and-a-program-reaches-the-arm-as-a-policy.md) (System 0 as a program that reaches the arm as a policy) and [ADR-0085](0085-a-benchmarks-simulated-arm-joins-outside-the-catalogue.md) (the simulated arm the movements begin on) · Nothing in it has run on a real arm or on RoboLab's simulator · Documented in [docs/guides/robolab/README.md](../guides/robolab/README.md#the-movements)

## Context

System 0 is code that calls no LLM while it runs. Until now that was a whole program for one job:
[Code as a Policy](../guides/caap/README.md), a pick and place that a person wrote and a dry run
checked. Such a program does its job and no other. The next job needs the next program, and somebody
to write it.

System 2, the LLM, takes on a job that nobody prepared. But it moves the arm one call at a time, and
in practice flights each of its answers took about ten seconds. What has to be judged while the arm
moves is out of its reach: to stop in the step in which something is touched, to press evenly all
along an arc, to stop where the thing in the hand is gone. It sends a move and learns afterwards what
came of it.

On 2026-12-22 Rok set the direction: many small general movements that a supervising LLM chains, so
that System 0 as a whole becomes the generalist, and not a policy that does one full flow.

## Decision

**System 0 grows as a library of movements.** A movement is a small policy for one thing an arm does:
feel for a surface, go round an edge, push something along. It takes what the LLM chose, runs a loop
of its own at the control rate, stops by its own rule and says what happened. It does not know what
job it is part of. A job is a chain of them that the LLM makes up as it goes, and no chain is kept
for a job.

**The LLM decides and the movement carries out.** Where, which way, how far and how hard come from
the call, or are a default that the movement's card names. A movement picks no target, changes no
number it was given and never tries again. It may stop early, and then it says where, why and what
it felt. The LLM has the pictures and the words of the job, and a movement has neither. Apple's
[AMP1](https://arxiv.org/abs/2611.09892) measured the other way on RoboLab-120: with a routine that
picked things up by itself, strong LLMs did up to 7.5 points worse than with plain moves.

**It is general.** No job, no thing and no scene is in its name, in its card or in its code.
`tests/test_robolab_task_words.py` holds that against the words of the benchmark.

**It chains.** It starts from wherever the arm is. It ends at rest, and where something stopped it
it presses no more. Its answer has what the next call needs. `robot_run_verbs` takes a chain in one
call and ends at the first step that does not do what it was asked, so nothing that was planned on
the steps before it is played after one that failed ([guides/mcp.md](../guides/mcp.md)).

**It earns its place by count.** It comes in where it does what plain moves cannot, or where it
beats the best chain of them over the same scenes, in twenty tries or more. One that does no better
stays out, however sensible it sounds.

**It feels by the joints.** A drive is a spring: how far the arm is from where it is due by now says
how hard something pushes on it, with no sensor for it. `body.py` does that reckoning and is all a
movement knows of the arm.

**What stands behind a card is open.** All of them are code today, which somebody can read before the
arm moves. A learned policy (System 1) can stand there under the same rules, and to the LLM it is one
verb more.

**They begin beside the arm they are counted on,** in `robolab/src/roboglot_robolab/movements/`, one
file each. The library moves to where every arm can have it once a second arm has a `Body`.

## What was not chosen

- **A program for each job.** Code as a Policy stays for a job that is done many times in the same
  way. It is no way to a robot that does what it is asked, since each new job waits for a program.
- **One big movement for a whole step of a job,** a pick for instance. To be one call it has to choose
  the grip, and that is what the LLM does better, by the count above.
- **More options on a few movements.** A card is read in every session, and an option nobody needs
  costs as much as one somebody does. One more small movement is the way to go.
- **A movement that tries again by itself.** It would hide from the LLM that the first try failed, and
  RoboLab's form does not take "recovery or retry motions triggered by hand-written rules".

## What is not proven

- The counts are from a stand-in for the simulator, set as strict as others' recordings of RoboLab's
  own hand. Neither RoboLab's simulator nor a real arm has been asked.
- That an LLM chains them better than it chains plain moves. That is counted in flights, the same
  jobs with and without them.
- That `Body` can be had from an arm of five joints and hobby servos, such as the SO-101.

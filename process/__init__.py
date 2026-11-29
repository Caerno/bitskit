"""An agent walking a BPMN process: the code moves along the graph, the model only picks each step's outcome.

    from bitskitten.process import load, Run, run_process
    defs = load("bug-fix.bpmn")                 # files or folders; call activities resolve across them
    run = Run(defs)
    run.active(), run.options, run.complete(...), run.state() / Run.from_state(...)

Examples: `bitskitten/process/examples/*.bpmn` (`examples_dir()`). Supported BPMN profile: README, section "Agent on a BPMN process".
"""
import os

from .bpmn import load, Definitions, Run, ProcessTools, Toolbox, run_process, ProcessError


def examples_dir():
    """folder with the shipped example processes"""
    return os.path.join(os.path.dirname(__file__), "examples")


__all__ = ["load", "Definitions", "Run", "ProcessTools", "Toolbox", "run_process", "ProcessError", "examples_dir"]

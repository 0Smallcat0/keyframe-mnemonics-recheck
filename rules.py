"""Memory rules compared here. All of them run the released queue classes; the two new ones
only decide when `last_priority`, the value the released no-repeat test compares with, is forgotten."""
import torch
from keyframe_mnemonics.buffers import InferencePriorityQueue, TrainingPriorityQueue


class ForgetAfterGap(InferencePriorityQueue):
    """A frame the selector does not want ends the repeat."""

    def push(self, value, priority):
        if priority < self.rejection_threshold:
            self.last_priority = 0
        super().push(value, priority)


class ForgetOnChange(InferencePriorityQueue):
    """A frame that differs from the frame before it ends the repeat."""

    previous = None

    def push(self, value, priority):
        if self.previous is None or not torch.equal(value, self.previous):
            self.last_priority = 0
        self.previous = value
        super().push(value, priority)


RULES = {
    "fifo": TrainingPriorityQueue,                                              # released, used by the synthetic eval scripts
    "norepeat": InferencePriorityQueue,                                         # released, used by the grid and robot eval scripts
    "lifo": lambda **kw: InferencePriorityQueue(no_repeat_threshold=0, **kw),   # released class, no-repeat test off
    "gap": ForgetAfterGap,
    "change": ForgetOnChange,
}

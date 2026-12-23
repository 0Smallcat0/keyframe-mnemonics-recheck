"""Memory rules compared here. All of them run the released queue classes. `gap` and `change` only decide
when `last_priority`, the value the released no-repeat test compares with, is forgotten. `copies` is the
released training queue until the memory is full; then copies of a frame go first.
`view` is `copies` with one more step."""
from collections import OrderedDict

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


class CopiesFirst(TrainingPriorityQueue):
    """The released training queue, with one step before it: when the memory is full, stored copies of a
    frame go before anything else, and from then on copies are not stored. A copy is a frame that differs
    from the frame before it by no more than `tol` in every value."""

    tol = 0.05

    def __init__(self, **kw):
        super().__init__(**kw)
        self.reset()

    def reset(self):
        super().reset()
        self.previous, self.copies, self.held = None, set(), False

    def push(self, value, priority):
        copy = self.previous is not None and bool((value - self.previous).abs().max() <= self.tol)
        self.previous = value
        if priority >= 0.5 and len(self.queue) == self.maxsize and (copy or self.copies):
            self.held = True
            for k in self.copies & self.queue.keys():
                del self.queue[k]
            self.copies.clear()
        if copy and self.held:
            priority = 0                                                        # not stored, but still the current frame
        before = set(self.queue)
        super().push(value, priority)
        if copy:
            self.copies |= set(self.queue) - before


class CountViews(CopiesFirst):
    """`copies`, but the policy does not get to see the stored copies as long as every frame so far stayed
    in view for more than one step: then a copy is the same frame still in view, not a second key frame."""

    def reset(self):
        super().reset()
        self.run, self.single = 0, False            # length of the current run of copies; a run of one frame has ended

    def push(self, value, priority):
        if self.previous is not None and (value - self.previous).abs().max() <= self.tol:
            self.run += 1
        else:
            self.single = self.single or self.run == 1
            self.run = 1
        super().push(value, priority)

    def get(self):
        if self.single or not self.copies:
            return super().get()
        stored = self.queue
        self.queue = OrderedDict((k, v) for k, v in stored.items() if k not in self.copies)
        try:
            return super().get()
        finally:
            self.queue = stored


RULES = {
    "fifo": TrainingPriorityQueue,                                              # released, used by the synthetic eval scripts
    "norepeat": InferencePriorityQueue,                                         # released, used by the grid and robot eval scripts
    "lifo": lambda **kw: InferencePriorityQueue(no_repeat_threshold=0, **kw),   # released class, no-repeat test off
    "gap": ForgetAfterGap,
    "change": ForgetOnChange,
    "copies": CopiesFirst,
    "view": CountViews,
}

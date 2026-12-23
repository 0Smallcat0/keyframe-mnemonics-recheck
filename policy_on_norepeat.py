"""Stage 3 of the released pipeline, with the policy trained on buffers filled by the released
inference queue instead of the training queue. Run from the lab repository."""
import sys

from keyframe_mnemonics import buffers

buffers.queue_dict["evict_past"] = buffers.InferencePriorityQueue

if __name__ == "__main__":
    from keyframe_mnemonics import train_policy
    train_policy.train(sys.argv[1], seed=int(sys.argv[3]), selector_checkpoint=sys.argv[2])

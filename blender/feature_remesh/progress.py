"""Stage updates from the solver. The background job installs its own receiver."""

receiver = None
world_basis = None
cage_cache = None


def report(fraction, label):
    if receiver is not None:
        receiver(fraction, label)

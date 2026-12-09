"""Stage updates from the solver. The background job installs its own receiver."""

receiver = None
world_basis = None


def report(fraction, label):
    if receiver is not None:
        receiver(fraction, label)

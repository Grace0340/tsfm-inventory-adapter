"""Revisions of the foundation models on the Hugging Face Hub. A local folder can be given instead of a name."""
REVISIONS = {
    "amazon/chronos-2": "29ec3766d36d6f73f0696f85560a422f50e8498c",
    "google/timesfm-2.5-200m-pytorch": "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
    "NX-AI/TiRex": "63c740922493f5fbe60b277609ec62babfba2762",
}


def pinned(name):
    """Keyword arguments that select the revision; empty for other models and local folders."""
    return {"revision": REVISIONS[name]} if name in REVISIONS else {}

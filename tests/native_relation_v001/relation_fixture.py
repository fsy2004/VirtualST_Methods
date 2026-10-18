"""Invented fixtures; immutable old fixture is explicitly reused, no actual base."""
from fixture import BASE_REFERENCE, backbone_factory, make_batch, make_cases


def make_preprocessing():
    from virtualst.native_relation_v001.preprocessing import fit_preprocessing
    return fit_preprocessing(make_cases(), panel_size=4)

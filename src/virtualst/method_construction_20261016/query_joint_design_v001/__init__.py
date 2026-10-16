"""Joint endpoint design; numerical modules load only when explicitly requested."""

__all__ = ["JointPopulation", "compile_joint_population"]


def __getattr__(name):
    if name in __all__:
        from . import population
        return getattr(population,name)
    raise AttributeError(name)

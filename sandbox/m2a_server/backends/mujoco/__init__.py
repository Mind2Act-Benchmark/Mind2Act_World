"""Experimental MuJoCo 4.2 physics and Cycles RGB backend for Harbor."""


def create(config):
    from .backend import Backend

    return Backend(**config)

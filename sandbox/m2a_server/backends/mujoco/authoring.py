"""Run the SDK's USD prop authors on OpenUSD without a PhysX runtime."""

from contextlib import contextmanager
from types import SimpleNamespace

import pxr
from pxr import Gf, Sdf, Usd


class Properties:
    """Record solver metadata in USD only. MuJoCo dynamics come from the compiled model."""

    def __init__(self, prim, prefix):
        self.prim = prim
        self.prefix = prefix

    def __getattr__(self, method):
        if not method.startswith(("Create", "Get")) or not method.endswith("Attr"):
            raise AttributeError(method)
        key = method.removeprefix("Create").removeprefix("Get")[:-4]
        name = self.prefix + ":" + key[0].lower() + key[1:]
        if method.startswith("Get"):
            return lambda: self.prim.GetAttribute(name)

        def write(value=None):
            dtype = {
                bool: Sdf.ValueTypeNames.Bool,
                int: Sdf.ValueTypeNames.Int,
                Gf.Vec3f: Sdf.ValueTypeNames.Float3,
                str: Sdf.ValueTypeNames.Token,
            }.get(type(value), Sdf.ValueTypeNames.Float)
            attr = self.prim.CreateAttribute(name, dtype, custom=True)
            if value is not None:
                attr.Set(value)
            return attr

        return write


class Schema(str):
    def __init__(self, key):
        self.key = key

    def Apply(self, prim):
        prim.AddAppliedSchema(self.key)
        return self(prim)

    def __call__(self, prim):
        return Properties(prim, self.key[0].lower() + self.key[1:-3])


@contextmanager
def author(stage):
    """Use the in-memory root for SDK Sdf.CopySpec calls, never save it."""
    missing = not hasattr(pxr, "PhysxSchema")
    if missing:
        names = (
            "RigidBody",
            "Collision",
            "ContactReport",
            "SurfaceVelocity",
            "ConvexHullCollision",
            "Scene",
            "Articulation",
        )
        keys = ["Physx" + name + "API" for name in names]
        pxr.PhysxSchema = SimpleNamespace(**{key: Schema(key) for key in keys})
    try:
        with Usd.EditContext(stage, stage.GetRootLayer()):
            yield
    finally:
        if missing:
            del pxr.PhysxSchema

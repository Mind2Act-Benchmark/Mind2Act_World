"""Read the station in its USD session layer. Send only plain arrays to Blender."""

import hashlib
from pathlib import Path
import zipfile

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade


def texture(value, cache):
    if not isinstance(value, Sdf.AssetPath) or not value.resolvedPath:
        raise ValueError(f"Unresolved texture: {value}")
    path = value.resolvedPath
    if "[" not in path:
        return path
    archive, member = path[:-1].split("[", 1)
    target = cache / (hashlib.sha256(path.encode()).hexdigest() + Path(member).suffix)
    if not target.exists():
        with zipfile.ZipFile(archive) as source:
            target.write_bytes(source.read(member))
    return str(target)


COLORS = {"diffuseColor": "Base Color", "base_color_factor": "Base Color", "emissiveColor": "Emission Color"}
MAPS = {
    "base_color_texture": "Base Color",
    "normal": "Normal",
    "opacity": "Alpha",
    "roughness": "Roughness",
    "metallic": "Metallic",
    **COLORS,
}


def material(prim, cache):
    spec = {"Base Color": (0.08, 0.08, 0.08), "Metallic": 0.0, "Roughness": 0.6, "textures": {}}
    if not prim:
        return spec
    stage = prim.GetStage()
    links = [
        link for a in prim.GetAuthoredAttributes() if a.GetName().endswith(":surface") for link in a.GetConnections()
    ]
    if not links:
        return spec
    shader = stage.GetPrimAtPath(links[0].GetPrimPath())
    for attr in shader.GetAuthoredAttributes():
        key = attr.GetName().split(":")[-1]
        role = MAPS.get(key.removesuffix("_factor")) or MAPS.get(key)
        if not role:
            continue
        val = attr.Get()
        if attr.GetConnections():
            link = attr.GetConnections()[0]
            node = stage.GetPrimAtPath(link.GetPrimPath())
            image = node.GetAttribute("inputs:file").Get() or node.GetAttribute("inputs:texture").Get()
            if image:
                spec["textures"][role] = (texture(image, cache), link.name.split(":")[-1])
        elif key == "base_color_texture" and val:
            spec["textures"][role] = (texture(val, cache), "rgb")
        elif val is not None:
            spec[role] = tuple(map(float, val[:3])) if key in COLORS else float(val)
    return spec


def geometry(prim, materials):
    kind = prim.GetTypeName()
    if kind == "BasisCurves":
        counts = prim.GetAttribute("curveVertexCounts").Get()
        widths = prim.GetAttribute("widths").Get()
        points = np.array(prim.GetAttribute("points").Get(), dtype=np.float32)
        if len(widths) == 1:
            widths = np.full(len(points), widths[0])
        elif len(widths) == len(counts):
            widths = np.repeat(widths, counts)
        if len(widths) != len(points) or sum(counts) != len(points):
            raise ValueError(f"Invalid curve data {prim.GetPath()}")
        return kind, (points, np.asarray(widths), list(counts))
    if kind == "Mesh":
        mesh = UsdGeom.Mesh(prim)
        vertices = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        slots = np.zeros(len(counts), np.int32)
        for i, sub in enumerate(materials[1:], 1):
            slots[np.asarray(sub.GetAttribute("indices").Get(), dtype=int)] = i
        uv = None
        for name in ("pr7_brand_st", "st", "uv", "UVMap"):
            pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar(name)
            if pv and pv.HasValue():
                uv = np.asarray(pv.ComputeFlattened(), dtype=np.float32)
                if pv.GetInterpolation() in ("vertex", "varying"):
                    uv = uv[indices]
                if uv.shape != (len(indices), 2):
                    raise ValueError(f"Invalid UV layout on {prim.GetPath()}")
                break
        normals = None
        if mesh.GetNormalsInterpolation() in ("vertex", "faceVarying"):
            n = mesh.GetNormalsAttr().Get()
            if n:
                normals = np.asarray(n, dtype=np.float32)
                if mesh.GetNormalsInterpolation() == "vertex":
                    normals = normals[indices]
        if mesh.GetOrientationAttr().Get() == "leftHanded":
            ends = np.cumsum(counts)
            order = np.repeat(2 * ends - counts - 1, counts) - np.arange(len(indices))
            indices = indices[order]
            uv = None if uv is None else uv[order]
            normals = None if normals is None else normals[order]
        return kind, (vertices, indices, counts, slots, uv, normals)
    if kind in ("Cube", "Sphere", "Cylinder", "Capsule"):
        return kind, {
            k: prim.GetAttribute(k).Get() for k in ("size", "height", "radius", "axis") if prim.HasAttribute(k)
        }
    raise ValueError(f"Unsupported visible primitive {prim.GetPath()} ({kind})")


class Visuals:
    def __init__(self, sim, cache):
        self.sim = sim
        self.cache = cache
        self.bindings = {}
        self.cursor = {}
        self.markers = {}
        self.dynamic_materials = {}
        self.ink_colors = {}
        self.empty = set()
        self.seen = set()
        self.roots = sorted(sim.paths, key=len, reverse=True)

    def materials(self):
        states = {name: material(prim, self.cache) for name, prim in self.bindings.items()}
        for name, prim in self.dynamic_materials.items():
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            states[name] = material(bound.GetPrim() if bound else None, self.cache)
        states.update(self.ink_colors)
        return states

    def objects(self, root_prim=None):
        stage = self.sim.stage
        xf = UsdGeom.XformCache()
        prims = (
            Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies())
            if root_prim
            else Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        )
        for prim in prims:
            if not prim.IsA(UsdGeom.Gprim):
                continue
            path = str(prim.GetPath())
            if path.startswith("/World/CameraStand/") or (
                path.startswith("/World/Robot") and "/visuals/" not in path and not path.endswith("/CP09RubberPad")
            ):
                continue
            im = UsdGeom.Imageable(prim)
            if path.startswith(self.sim.redraw):
                if not prim.GetAttribute("points").Get():
                    self.empty.add(path)
                    continue
                self.empty.discard(path)
                self.seen.discard(path)
            if path in self.seen:
                continue
            dynamic = path.startswith(self.sim.dynamic_roots)
            if dynamic or path.startswith("/World/Memory/Paired"):
                self.markers[path] = im
            if (im.ComputeVisibility() == "invisible" and path not in self.markers) or im.ComputePurpose() in (
                "guide",
                "proxy",
            ):
                continue
            parts = [prim] + [
                c for c in prim.GetChildren() if c.IsA(UsdGeom.Subset) and c.GetAttribute("elementType").Get() == "face"
            ]
            names = []
            for part in [] if path.endswith("/ActualInk") else parts:
                mat = UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial()[0]
                name = str(mat.GetPath()) if mat else "default"
                if (
                    path.startswith(
                        ("/World/Task/Board/cell_", "/World/CP12/Keyboard/Keys/White", "/World/CP12/StatusLamp")
                    )
                    and mat
                ) or (dynamic and mat and len(parts) == 1):
                    name = path
                    self.dynamic_materials[name] = prim
                else:
                    self.bindings[name] = mat.GetPrim() if mat else None
                names.append(name)
            root = next((p for p in self.roots if path == p or path.startswith(p + "/")), None)
            if path.startswith(self.sim.usd_motion):
                root = None
            bid = self.sim.model.body(self.sim.paths[root]).id if root else 0
            base = self.sim.initial[bid]
            if root and root.startswith("/World/Robot"):
                base = np.array(xf.GetLocalToWorldTransform(stage.GetPrimAtPath(root))).T
            offset = np.linalg.inv(base) @ np.array(xf.GetLocalToWorldTransform(prim)).T
            if "/LCD/Cursor" in path or dynamic:
                self.cursor[path] = (prim, np.linalg.inv(base))
            self.seen.add(path)
            kind, data = geometry(prim, parts)
            if path.endswith("/ActualInk"):
                colors = np.asarray(prim.GetAttribute("primvars:displayColor").Get(), float)
                palette, slots = np.unique(colors, axis=0, return_inverse=True)
                if len(slots) != len(data[2]):
                    raise ValueError("CP09 ink color count mismatch")
                data[3][:] = slots
                names = []
                for color in palette:
                    key = "ink" + str(color.tolist())
                    names.append(key)
                    self.ink_colors[key] = material(None, self.cache) | {"Base Color": tuple(map(float, color))}
            yield path, bid, offset, names, (kind, data)

    def lighting(self):
        stage = self.sim.stage
        sky = stage.GetPrimAtPath("/World/Studio")
        key = stage.GetPrimAtPath("/World/Softbox")
        sky_map = sky.GetAttribute("inputs:texture:file").Get()
        return dict(
            hdr=texture(sky_map, self.cache) if sky_map and sky_map.path else None,
            color=tuple(sky.GetAttribute("inputs:color").Get()),
            dome=sky.GetAttribute("inputs:intensity").Get() * 0.72 / 700,
            energy=key.GetAttribute("inputs:intensity").Get() * 23.265737594585 / 1800,
            matrix=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(key)).T,
            width=key.GetAttribute("inputs:width").Get(),
            height=key.GetAttribute("inputs:height").Get(),
        )

    def frame(self):
        xf = UsdGeom.XformCache()
        overrides = {
            name: base @ np.array(xf.GetLocalToWorldTransform(prim)).T for name, (prim, base) in self.cursor.items()
        }
        hidden = {path for path, im in self.markers.items() if im.ComputeVisibility() == "invisible"}
        additions = []
        for root in (*self.sim.additions, *self.sim.redraw):
            prim = self.sim.stage.GetPrimAtPath(root)
            if prim:
                additions.extend(self.objects(prim))
        return self.sim.transforms(), overrides, self.materials(), hidden | self.empty, additions, self.sim.deform

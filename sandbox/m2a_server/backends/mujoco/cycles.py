"""Blender-only side of the renderer. CPU path tracing at the protocol resolution."""

import math
from pathlib import Path

import bpy
from mathutils import Matrix
import numpy as np
from PIL import Image
import trimesh


def mesh(geometry):
    kind, data = geometry
    if kind == "BasisCurves":
        points, widths, counts = data
        curve = bpy.data.curves.new("Goal", "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = 0.5
        i = 0
        for count in counts:
            poly = curve.splines.new("POLY")
            poly.points.add(count - 1)
            for vertex in poly.points:
                vertex.co = (*points[i], 1)
                vertex.radius = float(widths[i])
                i += 1
        return curve
    if kind == "Mesh":
        vertices, indices, counts, slots, uv, normals = data
    else:
        if kind == "Cube":
            shape = trimesh.creation.box(extents=[data["size"]] * 3)
        elif kind == "Sphere":
            shape = trimesh.creation.icosphere(radius=data["radius"])
        else:
            create = trimesh.creation.cylinder if kind == "Cylinder" else trimesh.creation.capsule
            shape = create(radius=data["radius"], height=data["height"])
            shape.vertices = np.roll(shape.vertices, "XYZ".index(data["axis"]) - 2, axis=1)
        vertices = np.asarray(shape.vertices, dtype=np.float32)
        indices = np.asarray(shape.faces, dtype=np.int32).ravel()
        counts = np.full(len(shape.faces), 3, dtype=np.int32)
        slots = np.zeros(len(counts), np.int32)
        uv = normals = None
    obj = bpy.data.meshes.new("USD")
    obj.vertices.add(len(vertices))
    obj.vertices.foreach_set("co", vertices.ravel())
    obj.loops.add(len(indices))
    obj.loops.foreach_set("vertex_index", indices)
    obj.polygons.add(len(counts))
    obj.polygons.foreach_set("loop_start", np.cumsum(counts, dtype=np.int32) - counts)
    obj.polygons.foreach_set("material_index", slots)
    obj.update(calc_edges=True)
    if uv is not None:
        obj.uv_layers.new().data.foreach_set("uv", uv.ravel())
    if normals is not None:
        obj.polygons.foreach_set("use_smooth", np.ones(len(counts), dtype=bool))
        obj.normals_split_custom_set(normals.tolist())
    return obj


def shade(mat, state):
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(shader.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs[0])
    for key in ("Base Color", "Emission Color"):
        if key in state:
            shader.inputs[key].default_value = (*state[key], 1.0)
    if "Emission Color" in state or "Emission Color" in state["textures"]:
        shader.inputs["Emission Strength"].default_value = 1.0
    for key in ("Metallic", "Roughness"):
        shader.inputs[key].default_value = state[key]
    for key, (path, channel) in state["textures"].items():
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(path, check_existing=True)
        value = tex.outputs["Alpha" if channel == "a" else "Color"]
        if key in ("Normal", "Metallic", "Roughness"):
            tex.image.colorspace_settings.name = "Non-Color"
        if key == "Normal":
            normal = nodes.new("ShaderNodeNormalMap")
            links.new(value, normal.inputs["Color"])
            value = normal.outputs[0]
        elif channel in ("r", "g", "b"):
            separate = nodes.new("ShaderNodeSeparateColor")
            links.new(value, separate.inputs[0])
            value = separate.outputs["rgb".index(channel)]
        links.new(value, shader.inputs[key])


class Cycles:
    def __init__(self, folder, samples, threads, light):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.path = str(Path(folder) / "capture.png")
        self.materials, self.previous, self.objects = {}, {}, {}
        scene = self.scene = bpy.context.scene
        render = scene.render
        render.engine = "CYCLES"
        render.threads_mode = "FIXED"
        render.threads = threads
        render.use_persistent_data = True
        render.resolution_percentage = 100
        render.image_settings.file_format = "PNG"
        render.image_settings.color_mode = "RGB"
        render.filepath = self.path
        cycles = scene.cycles
        cycles.device = "CPU"
        cycles.samples = samples
        cycles.use_adaptive_sampling = False
        cycles.use_denoising = True
        cycles.denoiser = "OPENIMAGEDENOISE"
        cycles.denoising_use_gpu = False
        cycles.max_bounces = 5
        cycles.diffuse_bounces = 2
        cycles.glossy_bounces = 3
        cycles.sample_clamp_indirect = 6
        camera = bpy.data.cameras.new("RGB")
        camera.sensor_fit = "HORIZONTAL"
        camera.sensor_width = 36
        scene.camera = self.link(camera)
        world = scene.world = bpy.data.worlds.new("Studio")
        world.use_nodes = True
        tree = world.node_tree
        if light["hdr"]:
            env = tree.nodes.new("ShaderNodeTexEnvironment")
            env.image = bpy.data.images.load(light["hdr"])
            mapping = tree.nodes.new("ShaderNodeMapping")
            mapping.inputs["Rotation"].default_value[2] = math.pi
            tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"], mapping.inputs[0])
            tree.links.new(mapping.outputs[0], env.inputs[0])
            tree.links.new(env.outputs[0], tree.nodes["Background"].inputs[0])
        else:
            tree.nodes["Background"].inputs[0].default_value = (*light["color"], 1.0)
        tree.nodes["Background"].inputs[1].default_value = light["dome"]
        area = bpy.data.lights.new("Softbox", "AREA")
        area.shape = "RECTANGLE"
        area.size, area.size_y, area.energy = light["width"], light["height"], light["energy"]
        self.link(area).matrix_world = Matrix(light["matrix"])

    def link(self, data):
        obj = bpy.data.objects.new(data.name, data)
        self.scene.collection.objects.link(obj)
        return obj

    def add(self, path, bid, offset, names, geometry):
        if path in self.objects:
            old = self.objects.pop(path)[0]
            data = old.data
            bpy.data.objects.remove(old, do_unlink=True)
            (bpy.data.curves if isinstance(data, bpy.types.Curve) else bpy.data.meshes).remove(data)
        data = mesh(geometry)
        for name in names:
            if name not in self.materials:
                self.materials[name] = bpy.data.materials.new(name[-60:])
            data.materials.append(self.materials[name])
        self.objects[path] = (self.link(data), bid, offset)

    def render(self, frame, calibration):
        transforms, overrides, states, hidden, additions, deform = frame
        for info in additions:
            self.add(*info)
        for path, vertices in deform.items():
            mesh = self.objects[path][0].data
            mesh.vertices.foreach_set("co", np.asarray(vertices, np.float32).ravel())
            mesh.update()
        for name, state in states.items():
            if self.previous.get(name) != state:
                shade(self.materials[name], state)
        self.previous = states
        for name, (obj, bid, offset) in self.objects.items():
            obj.hide_render = name in hidden
            obj.matrix_world = Matrix(transforms[bid] @ overrides.get(name, offset))
        result = {}
        camera = self.scene.camera
        render = self.scene.render
        for name, entry in calibration.items():
            width, height = entry["resolution"]
            render.resolution_x, render.resolution_y = width, height
            k = entry["intrinsic_cv"]
            camera.data.lens = k[0][0] * camera.data.sensor_width / width
            camera.data.shift_x = (0.5 * width - k[0][2]) / width
            camera.data.shift_y = (k[1][2] - 0.5 * height) / width
            camera.data.clip_start = 0.05 if name == "head" else 0.0001
            camera.matrix_world = Matrix(entry["cam2world_gl"])
            if "FINISHED" not in bpy.ops.render.render(write_still=True):
                raise RuntimeError("Cycles failed to capture " + name)
            with Image.open(self.path) as im:
                result[name] = np.array(im.convert("RGB"))
        return result

"""Run with blender -b -P reconstruct_workbench_blender.py in the output directory.
System Python with Pillow and NumPy supplies the raster display artwork.
Set WB_PREVIEW=1 for a short lighting proof.
"""

import os, sys, subprocess, random
from math import cos, sin, pi, tau, exp, radians
from pathlib import Path


def dashboard():
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    import numpy as np

    im = Image.new("RGB", (2400, 1440), "#0d1822")
    d = ImageDraw.Draw(im)

    def panel(x, y, w, h, c="#1c2b38"):
        d.rounded_rectangle((x, y, x + w, y + h), 18, c)

    def label(x, y, s, size=24, c="#92a8b8"):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default()
        d.text((x, y), s, c, font)

    panel(0, 0, 300, 1440, "#14212d")
    panel(0, 0, 2400, 96, "#293c50")
    for i, c in enumerate(["#ff8975", "#ffcf80", "#74db9c"]):
        d.ellipse((35 + i * 43, 34, 62 + i * 43, 61), fill=c)
    panel(16, 257, 268, 68, "#244265")
    for i, s in enumerate("Overview Reports Activity Audience Analytics Campaigns Settings".split()):
        y = 274 + i * 85
        d.ellipse((38, y, 65, y + 27), outline="#7ca2c4", width=5)
        label(87, y, s)
    label(355, 127, "Overview       Trends       History", 28)
    d.line((350, 188, 510, 188), "#67adf6", 6)
    panel(2150, 121, 200, 56, "#306199")
    label(2180, 132, "Last month")

    def chart(x, y, w, h, title, series):
        panel(x, y, w, h)
        label(x + 36, y + 28, title, 29)
        x += 42
        y += 112
        w -= 84
        h -= 155
        for j in range(7):
            d.line((x, y + h * j / 6, x + w, y + h * j / 6), "#344655", 2)
        for j in range(9):
            d.line((x + w * j / 8, y, x + w * j / 8, y + h), "#30414e", 2)
        for k, values in enumerate(series):
            t = np.linspace(0, len(values) - 1, w)
            i = np.minimum(t.astype(int), len(values) - 2)
            u = t - i
            a = np.pad(np.array(values) / 100, (1, 1), mode="edge")
            v = a[i + 1] + 0.5 * u * (
                a[i + 2]
                - a[i]
                + u
                * (
                    2 * a[i]
                    - 5 * a[i + 1]
                    + 4 * a[i + 2]
                    - a[i + 3]
                    + u * (3 * (a[i + 1] - a[i + 2]) + a[i + 3] - a[i])
                )
            )
            pts = list(zip(range(x, x + w), np.round(y + h * (1 - v)).astype(int).tolist()))
            if k == 0:
                mask = Image.fromarray(
                    np.uint8((np.arange(h)[:, None] / h > 1 - v) * np.linspace(120, 2, h)[:, None])
                )
                im.paste("#538ccc", (x, y, x + w, y + h), mask)
            d.line(pts, ["#77beff", "#498ce4"][k], 5)

    chart(
        340, 230, 1390, 680, "Performance", [[10, 39, 24, 68, 43, 84, 99], [5, 22, 15, 43, 32, 57, 71]]
    )
    chart(
        1760,
        230,
        600,
        435,
        "Activity",
        [[9, 53, 28, 87, 58, 96, 66, 99], [2, 32, 13, 53, 29, 46, 72, 56]],
    )
    chart(340, 943, 660, 450, "Growth", [[8, 39, 22, 68, 49, 94], [1, 17, 8, 39, 28, 57]])
    chart(1030, 943, 700, 450, "Conversion", [[18, 42, 25, 71, 89]])
    chart(1760, 972, 600, 421, "Revenue", [[8, 36, 26, 65, 44, 90, 98]])
    panel(1760, 692, 600, 247)
    label(1800, 720, "Traffic sources")
    for i in range(2):
        panel(1800, 803 + i * 64, 508, 15, "#344555")
        panel(1800, 803 + i * 64, 362 - i * 112, 15, "#619de5")
    Image.blend(im, im.filter(ImageFilter.GaussianBlur(7)), 0.14).save("dashboard.png")


if __name__ == "__main__" and "--dashboard" in sys.argv:
    dashboard()
    sys.exit()

import bpy
from mathutils import Vector

subprocess.run(
    [os.getenv("WB_PYTHON", "/usr/bin/python3"), str(Path(__file__).resolve()), "--dashboard"],
    check=True,
)
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.device = "CPU"
s.cycles.use_denoising = True
s.cycles.samples = 96
s.cycles.use_adaptive_sampling = False
s.cycles.max_bounces = 6
s.cycles.diffuse_bounces = 3
s.cycles.sample_clamp_indirect = 6
s.render.resolution_x = 960
s.render.resolution_y = 540
s.render.resolution_percentage = 100
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGB"
s.view_settings.view_transform = "AgX"
s.view_settings.look = "AgX - Medium High Contrast"
s.world = bpy.data.worlds.new("Skylight")
s.world.color = (0.06, 0.085, 0.14)
random.seed(35)


def rgb(c):
    return tuple(((int(c[i : i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 for i in (0, 2, 4)) + (1,)


def node(m, t, x, y):
    n = m.node_tree.nodes.new("ShaderNode" + t)
    n.location = x, y
    return n


def link(m, out, inp):
    m.node_tree.links.new(out, inp)


def mat(name, c, r=0.45, metal=0, emit=0):
    m = bpy.data.materials.new(name)

    m.diffuse_color = rgb(c)
    b = m.node_tree.nodes.get("Principled BSDF")
    for k, v in [
        ("Base Color", rgb(c)),
        ("Roughness", r),
        ("Metallic", metal),
        ("Emission Color", rgb(c)),
        ("Emission Strength", emit),
    ]:
        b.inputs[k].default_value = v
    return m


def texture(m, scale, depth, colors=None, dist=0, coord="Object", offset=0):
    b = m.node_tree.nodes.get("Principled BSDF")
    a = node(m, "TexCoord", -1350, offset)
    v = node(m, "VectorMath", -1150, offset)
    v.operation = "MULTIPLY"
    v.inputs[1].default_value = scale
    link(m, a.outputs[coord], v.inputs[0])
    n = node(m, "TexNoise", -920, offset)
    link(m, v.outputs[0], n.inputs[0])
    n.inputs["Scale"].default_value = 1
    n.inputs["Detail"].default_value = 4
    n.inputs["Distortion"].default_value = dist
    if colors:
        ramp = node(m, "ValToRGB", -635, offset + 180)
        e = ramp.color_ramp.elements
        for j, c in enumerate(colors):
            p = 0.26 + 0.48 * j / (len(colors) - 1)
            item = e[j] if j < 2 else e.new(p)
            item.position = p
            item.color = rgb(c)
        link(m, n.outputs[0], ramp.inputs[0])
        link(m, ramp.outputs[0], b.inputs[0])
    if depth:
        bump = node(m, "Bump", -335, offset - 210)
        bump.inputs["Strength"].default_value = 0.38
        bump.inputs["Distance"].default_value = depth
        link(m, n.outputs[0], bump.inputs["Height"])
        link(m, bump.outputs[0], b.inputs["Normal"])
    rem = node(m, "MapRange", -620, offset - 185)
    r = b.inputs["Roughness"].default_value
    rem.inputs[3].default_value = r - 0.14
    rem.inputs[4].default_value = r + 0.14
    link(m, n.outputs[0], rem.inputs[0])
    link(m, rem.outputs[0], b.inputs["Roughness"])
    return m


def group(name, p=(0, 0, 0), angle=0):
    global root, col
    col = bpy.data.collections.new(name)
    s.collection.children.link(col)
    root = bpy.data.objects.new(name, None)
    col.objects.link(root)
    root.location = p
    root.rotation_euler.z = radians(angle)
    root.empty_display_size = 0.025
    return root


def obj(name, data, p, m=None, parent=None):
    o = bpy.data.objects.new(name, data)
    col.objects.link(o)
    o.parent = parent or root
    o.location = p
    if m:
        data.materials.append(m)
    return o


def mesh(name, p, V, F, m, smooth=True, bev=0, parent=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(V, [], F)
    data.update()
    o = obj(name, data, p, m, parent)
    for f in data.polygons:
        f.use_smooth = smooth
    if bev:
        b = o.modifiers.new("Edge radius", "BEVEL")
        b.width = bev
        b.segments = 4
        b.harden_normals = True
        o.modifiers.new("Face normals", "WEIGHTED_NORMAL")
    return o


def loft(name, p, rings, m, bev=0, parent=None, caps=True):
    N = len(rings[0])
    F = [
        (j * N + i, j * N + (i + 1) % N, (j + 1) * N + (i + 1) % N, (j + 1) * N + i)
        for j in range(len(rings) - 1)
        for i in range(N)
    ]
    if caps:
        F.extend([tuple(reversed(range(N))), tuple(range((len(rings) - 1) * N, len(rings) * N))])
    o = mesh(name, p, sum(rings, []), F, m, True, bev, parent)
    if caps:
        for f in list(o.data.polygons)[-2:]:
            f.use_smooth = False
    return o


def rr(w, d, r, z, n=8):
    if not r:
        return [(i * w / 2, j * d / 2, z) for i, j in [(1, 1), (-1, 1), (-1, -1), (1, -1)]]
    return [
        (i * (w / 2 - r) + r * cos(a), j * (d / 2 - r) + r * sin(a), z)
        for k, (i, j) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)])
        for a in [(k + t / n) * pi / 2 for t in range(n + 1)]
    ]


def box(name, p, size, m, b=0.001, r=0, parent=None):
    w, d, h = size
    return loft(name, p, [rr(w, d, r, z) for z in (-h / 2, h / 2)], m, b, parent)


def lathe(name, p, profile, m, b=0, parent=None, N=96):
    return loft(
        name,
        p,
        [[(r * cos(t * tau / N), r * sin(t * tau / N), z) for t in range(N)] for r, z in profile],
        m,
        b,
        parent,
    )


def tube(name, P, r, m, parent=None, poly=False, loop=False):
    c = bpy.data.curves.new(name, "CURVE")
    c.dimensions = "3D"
    c.resolution_u = 20
    c.bevel_depth = r
    c.bevel_resolution = 5
    c.use_fill_caps = True
    a = c.splines.new("POLY" if poly else "BEZIER")
    if poly:
        a.points.add(len(P) - 1)
        for q, v in zip(a.points, P):
            q.co = (*v, 1)
    else:
        a.bezier_points.add(len(P) - 1)
        for q, v in zip(a.bezier_points, P):
            q.co = v
            q.handle_left_type = q.handle_right_type = "AUTO"
    a.use_cyclic_u = loop
    return obj(name, c, (0, 0, 0), m, parent)


def light(name, p, target, power, color, size, typ="AREA", parent=None):
    a = bpy.data.lights.new(name, typ)
    a.energy = power
    a.color = color
    if typ == "AREA":
        a.size = size
    elif typ == "SUN":
        a.angle = size
    else:
        a.shadow_soft_size = size
    o = obj(name, a, p, None, parent)
    o.rotation_euler = (Vector(target) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    return o


ink = mat("Graphite", "181a20", 0.33, 0.25)
rubber = mat("Rubber", "111216", 0.58)
silver = texture(mat("Satin aluminium", "c6c7c7", 0.31, 0.8), (800, 25, 1300), 0.000012)
ivory = mat("Porcelain white", "f6f4ea", 0.31)
clay = mat("Maquette", "c6bfb4", 0.68)
group("01 | Joinery")
oak = texture(
    mat("Quarter sawn oak", "c89460", 0.42),
    (12, 126, 177),
    0.00023,
    ["875432", "ac7446", "c68e58", "d9a971", "e7b880"],
    0.64,
)
# Bend longitudinal fibres around scattered elliptical knots.
v = next(n for n in oak.node_tree.nodes if n.type == "VECT_MATH")
a = next(n for n in oak.node_tree.nodes if n.type == "TEX_COORD")


def vector(op, x, y, left, right):
    t = node(oak, "VectorMath", x, y)
    t.operation = op
    for i, data in enumerate([left, right]):
        if isinstance(data, tuple):
            t.inputs[i].default_value = data
        else:
            link(oak, data, t.inputs[i])
    return t.outputs[0]


pos = a.outputs["Object"]
scaled = vector("MULTIPLY", -1850, 630, pos, (2.7, 6, 1))
cells = node(oak, "TexVoronoi", -1620, 620)
cells.voronoi_dimensions = "2D"
cells.inputs["Scale"].default_value = 1
link(oak, scaled, cells.inputs[0])
delta = vector("SUBTRACT", -1370, 660, scaled, cells.outputs["Position"])
falloff = node(oak, "Math", -1360, 950)
falloff.operation = "MULTIPLY"
falloff.inputs[1].default_value = -13
link(oak, cells.outputs["Distance"], falloff.inputs[0])
weight = node(oak, "Math", -1130, 950)
weight.operation = "EXPONENT"
link(oak, falloff.outputs[0], weight.inputs[0])
warp = vector("MULTIPLY", -1110, 650, delta, weight.outputs[0])
warp = vector("MULTIPLY", -880, 650, warp, (0.26, 0.7, 0.02))
link(oak, vector("ADD", -650, 650, pos, warp), v.inputs[0])
box("Solid oak • 42 mm", (0.065, -0.3, -0.021), (1.61, 0.84, 0.042), oak, 0.004)
for x in [-0.64, 0.77]:
    for y in [-0.61, 0.016]:
        box("Powder coated leg", (x, y, -0.39), (0.052, 0.052, 0.7), ink, 0.003)
    box("Cross rail", (x, -0.3, -0.063), (0.06, 0.72, 0.042), ink, 0.002)
group("02 | Window bay")
wall = texture(mat("Limewash", "e3dfd6", 0.86), (510, 510, 510), 0.00038, ["d6d1c9", "eeeae3"])
box("Back plaster", (0, 0.29, 0.8), (6, 0.1, 3.3), wall)
box("Floor", (0, 0, -0.78), (8, 8, 0.08), wall)
for y, w in [(0.16, 0.32), (-2.25, 1.5)]:
    box("Reveal", (-1.018, y, 0.8), (0.2, w, 3.3), wall, 0.003)
for z, h in [(-0.39, 0.876), (1.81, 1.7)]:
    box("Window masonry", (-1.018, -0.75, z), (0.2, 1.5, h), wall, 0.002)
box("Sill", (-1.012, -0.75, 0.049), (0.285, 1.55, 0.036), ivory, 0.007)
for y in [-0.05, -1.26, -1.46]:
    box("Sash", (-1.066, y, 0.516), (0.067, 0.075, 0.9), ivory, 0.004)
for i in range(37):
    box("Radiator fin", (-0.864, -0.04 - i * 0.037, -0.34), (0.092, 0.031, 0.63), ivory, 0.011)
sky = box("Daylight beyond", (-1.48, -0.75, 0.56), (0.01, 3, 2.4), mat("Daylight", "daeaff", 0.6, 0, 4))
sky.visible_shadow = False
sky.visible_diffuse = False
sky.visible_glossy = False
group("03 | Reading light", (-0.59, -0.386, 0))
gold = texture(mat("Brushed brass", "e6b97a", 0.3, 0.91), (52, 52, 950), 0.000011, ["bd9659", "ebcd9f"])
lathe(
    "Weighted base",
    (0, 0, 0),
    [
        (0.076, 0),
        (0.081, 0.002),
        (0.082, 0.005),
        (0.082, 0.023),
        (0.081, 0.026),
        (0.078, 0.028),
        (0.025, 0.031),
        (0.014, 0.032),
        (0.013, 0.0315),
    ],
    gold,
)
tube(
    "Stem",
    [(-0.031, 0, 0.03), (-0.031, 0, 0.24), (-0.03, 0, 0.322), (-0.012, 0, 0.374), (0.058, 0, 0.417)],
    0.008,
    gold,
)
lathe("Ferrule", (-0.031, 0, 0.03), [(0.014, 0), (0.014, 0.008), (0.01, 0.012)], gold, 0.001)
tube(
    "Braided cord",
    [
        (-0.072, 0.019, 0.013),
        (-0.102, 0.061, 0.003),
        (-0.082, 0.185, 0.003),
        (-0.103, 0.48, 0.003),
        (-0.102, 0.504, 0.003),
        (-0.102, 0.514, -0.004),
        (-0.102, 0.519, -0.035),
        (-0.102, 0.54, -0.45),
    ],
    0.0029,
    rubber,
)
bell = obj("Swivel", None, (0.08, 0, 0.419))
bell.empty_display_size = 0.01
bell.rotation_euler.y = -0.44
lathe(
    "Spun bell",
    (0, 0, 0),
    [
        (0.071, -0.13),
        (0.071, -0.127),
        (0.058, -0.039),
        (0.055, -0.034),
        (0.033, -0.032),
        (0.031, 0.026),
        (0.028, 0.03),
        (0.008, 0.03),
        (0.008, 0.038),
    ],
    gold,
    0.0015,
    bell,
)
lathe(
    "Opal lining",
    (0, 0, 0),
    [(0.069, -0.1303), (0.069, -0.129)],
    mat("Reflector", "ffda87", 0.4, 0, 4),
    0,
    bell,
)
lathe(
    "Frosted globe",
    (0, 0, -0.128),
    [(0.019 * cos(i * pi / 32), 0.012 * sin(i * pi / 32)) for i in range(-15, 1)],
    mat("Tungsten", "ffe4aa", 0.3, 0, 15),
    0,
    bell,
)
light("Reading pool", (0, 0, -0.152), (0, 0, -0.4), 1.6, (1, 0.61, 0.26), 0.094, parent=bell)
group("04 | Display", (-0.218, -0.082, 0), 6)
box("Stand foot", (0, 0, 0.005), (0.186, 0.17, 0.01), silver, 0.002, 0.018)
profile = (
    [(0.044, 0.005), (0.052, 0.005)]
    + [
        (0.052 + 0.023 * cos(t), 0.028 + 0.023 * sin(t))
        for t in [-pi / 2 + i * pi / 32 for i in range(1, 17)]
    ]
    + [(0.11, 0.27)]
)
loft(
    "Rolled support",
    (0, 0, 0),
    [
        [
            (x, y - 0.005 * sin(t) * k, z + 0.00495 * cos(t) * k)
            for x, k in [(-0.079, -1), (0.079, -1), (0.079, 1), (-0.079, 1)]
        ]
        for j, (y, z) in enumerate(profile)
        for t in [max(0, j - 1) * pi / 32 if j < 18 else pi / 2 + 0.14]
    ],
    silver,
    0.001,
)
box("VESA hinge", (0, 0.059, 0.258), (0.135, 0.099, 0.086), silver, 0.01)
tube(
    "Power lead",
    [
        (0.029, 0.06, 0.23),
        (0.068, 0.094, 0.069),
        (0.095, 0.17, 0.012),
        (0.097, 0.19, 0.0036),
        (0.098, 0.203, 0.0036),
        (0.098, 0.213, -0.003),
        (0.098, 0.214, -0.028),
        (0.098, 0.214, -0.12),
        (0.092, 0.221, -0.4),
    ],
    0.0035,
    rubber,
)
display = obj("Tilt", None, (0, -0.002, 0.303))
display.rotation_euler.x = -0.048
display.empty_display_size = 0.03
box("Rear shell", (0, 0.015, 0), (0.596, 0.03, 0.344), ink, 0.012, 0, display)
box("Anodised perimeter", (0, 0, 0), (0.617, 0.016, 0.378), silver, 0.005, 0, display)
box("Bezel", (0, -0.008, 0), (0.613, 0.006, 0.376), ink, 0.0027, 0, display)
for j in range(46):
    box(
        "Cooling slot",
        ((j - 22.5) * 0.009, 0.03, -0.119),
        (0.003, 0.001, 0.024),
        rubber,
        0.0004,
        0,
        display,
    )
screen = mat("Retina • dashboard", "ffffff", 0.31)
b = screen.node_tree.nodes.get("Principled BSDF")
b.inputs["Specular IOR Level"].default_value = 0.18
a = node(screen, "TexImage", -510, 50)
a.image = bpy.data.images.load(str(Path("dashboard.png").resolve()))
a.image.pack()
for i in ["Base Color", "Emission Color"]:
    link(screen, a.outputs[0], b.inputs[i])
b.inputs["Emission Strength"].default_value = 0.21
lcd = mesh(
    "Active area",
    (0, -0.0112, 0.003),
    [(-0.296, 0, -0.17), (0.296, 0, -0.17), (0.296, 0, 0.17), (-0.296, 0, 0.17)],
    [(0, 1, 2, 3)],
    screen,
    False,
    0,
    display,
)
uv = lcd.data.uv_layers.new()
for q, v in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)]):
    q.uv = v
group("05 | Wool", (0.078, -0.482, 0))
felt = texture(
    mat("Heather felt", "37363a", 0.83), (485, 485, 485), 0.0012, ["0c0b0d", "262529", "626267"]
)
box("Felt mat", (0, 0, 0.003), (0.75, 0.351, 0.006), felt, 0.002, 0.022)
tube(
    "Bound edge",
    rr(0.741, 0.342, 0.019, 0.0059, 24),
    0.00058,
    mat("Stitch", "585553"),
    poly=True,
    loop=True,
)
group("06 | Keyboard", (0.029, -0.51, 0.006))
box("Foot pad", (0, 0, 0.0015), (0.342, 0.116, 0.003), rubber, 0.001, 0.007)
box("Milled lower shell", (0, 0, 0.008), (0.372, 0.141, 0.011), silver, 0.002, 0.008)
box("Enamel surround", (0, 0, 0.015), (0.373, 0.142, 0.008), ivory, 0.0017, 0.008)
box("Switch plate", (0, 0, 0.019), (0.362, 0.132, 0.002), ink, 0.0007, 0.005)
gray = mat("Slate PBT", "545961", 0.55)
white = mat("Bone PBT", "edece6", 0.51)
rows = [
    "Esc F1 F2 F3 F4 F5 F6 F7 F8 F9 F10 F11 F12 Print Ins Del",
    "~ 1 2 3 4 5 6 7 8 9 0 - = Back:2 Home",
    "Tab:1.5 Q W E R T Y U I O P [ ] Slash:1.5 PgUp",
    "Caps:1.75 A S D F G H J K L ; Quote Enter:2.25 PgDn",
    "Shift:2.25 Z X C V B N M , . / Shift:1.75 Up End",
    "Ctrl:1.25 Alt:1.25 Cmd:1.25 Space:6.25 Cmd Fn Ctrl Left Down Right",
]
for j, row in enumerate(rows):
    x = -0.175
    for i, tok in enumerate(row.split()):
        key, _, units = tok.partition(":")
        w = float(units or 1) * (0.0215 if j == 0 else 0.0219)
        if j == 0 and i in (1, 5, 9, 13):
            x += 0.0013

        dark = (len(key) > 1 and key != "Space") if j else i == 0 or 5 <= i <= 8 or i >= 13
        rings = []
        for z, inset in [
            (0, 0.001),
            (0.001, 0.0006),
            (0.009, 0.0022),
            (0.010, 0.0025),
            (0.0105, 0.0031),
            (0.0104, 0.004),
            (0.0099, 0.006),
        ]:
            rings.append(
                [
                    (a, b, h + b * (j - 3) * 0.039)
                    for a, b, h in rr(w - 2 * inset, 0.0205 - 2 * inset, 0.0016, z, 4)
                ]
            )
        loft("Key • " + key, (x + w / 2, 0.054 - j * 0.021, 0.0195), rings, gray if dark else white)
        x += w
group("07 | Mouse", (0.337, -0.521, 0.006), -18)
shell = mat("Soft touch basalt", "48494b", 0.4, 0.12)


def mouse_ring(f, z, h):
    return [
        (
            0.041 * f * cos(a) * (1 - 0.12 * f * sin(a)),
            0.062 * f * sin(a),
            z + h * (1 - 0.43 * f * sin(a)),
        )
        for a in [tau * i / 72 for i in range(72)]
    ]


loft(
    "Glide",
    (0, 0, 0),
    [mouse_ring(f, z, 0) for f, z in [(0.79, 0), (0.92, 0.002), (0.99, 0.009), (1, 0.012)]],
    rubber,
)
loft("Champagne trim", (0, 0, 0), [mouse_ring(1, z, 0) for z in [0.0118, 0.013]], silver)
loft(
    "Palm arch",
    (0, 0, 0),
    [mouse_ring(cos(i * 0.049), 0.013, 0.032 * sin(i * 0.049)) for i in range(32)],
    shell,
)
tube("Split", [(0, 0.062, 0.014), (0, 0.055, 0.022), (0, 0.04, 0.031), (0, 0.017, 0.040)], 0.00059, ink)
wheel = lathe("Scroll", (-0.004, 0.033, 0.031), [(0.008, 0), (0.008, 0.008)], gray, 0.001)
wheel.rotation_euler.y = pi / 2
group("08 | Coffee", (0.234, -0.214, 0), 8)
cer = texture(
    mat("Stoneware", "f5f1e5", 0.32), (520, 520, 520), 0.00006, ["ded7c8", "fffaf0", "fffdf6"]
)
lathe(
    "Cup",
    (0, 0, 0),
    [
        (0.037, 0),
        (0.043, 0.001),
        (0.047, 0.004),
        (0.05, 0.012),
        (0.052, 0.034),
        (0.053, 0.121),
        (0.052, 0.125),
        (0.049, 0.125),
        (0.048, 0.12),
        (0.047, 0.023),
        (0.042, 0.012),
        (0.032, 0.009),
    ],
    cer,
)
lathe(
    "Cobalt lip",
    (0, 0, 0),
    [(0.0506 + 0.0025 * cos(a), 0.124 + 0.0022 * sin(a)) for a in [tau * i / 24 for i in range(25)]],
    mat("Datawhale glaze", "246CB4", 0.21),
)
lip = bpy.data.objects["Cobalt lip"]
import bmesh

bm = bmesh.new()
bm.from_mesh(lip.data)
bmesh.ops.delete(bm, geom=[f for f in bm.faces if len(f.verts) > 4], context="FACES_ONLY")
bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
bm.to_mesh(lip.data)
bm.free()
tube(
    "D handle",
    [
        (0.049, 0, 0.098),
        (0.071, 0, 0.096),
        (0.086, 0, 0.082),
        (0.087, 0, 0.053),
        (0.072, 0, 0.032),
        (0.049, 0, 0.028),
    ],
    0.0065,
    cer,
)
lathe(
    "Espresso",
    (0, 0, 0),
    [(0.048, 0.092), (0.048, 0.106), (0.047, 0.1045), (0.043, 0.104)],
    mat("Roast", "30150b", 0.16),
)
paper = texture(mat("Ivory stock", "ebd4ac", 0.7), (5, 5, 680), 0.0001, ["aa8157", "f3d7af", "fff2d9"])
for i, (c, ang) in enumerate([("283b58", 1), ("bb6947", 4)]):
    group("09 | Volume " + str(i + 1), (0.461 - i * 0.004, -0.042, 0.042 * i), ang)
    cloth = texture(mat("Bookcloth " + str(i), c, 0.63), (920, 920, 920), 0.00018)
    for z in [0.002, 0.04]:
        box("Hardcover", (0, 0, z), (0.277 - i * 0.012, 0.18, 0.004), cloth, 0.0014, 0.004)
    box("Page block", (0.001, 0, 0.021), (0.266 - i * 0.012, 0.17, 0.034), paper, 0.0014, 0.002)
    box("Rounded spine", (0, -0.082, 0.021), (0.277 - i * 0.012, 0.022, 0.0419), cloth, 0.009)
    for z in [0.006, 0.036]:
        tube("Headband", [(-0.131, -0.076, z), (0.131 - i * 0.008, -0.076, z)], 0.001, cloth)
for (x, y), c, ang in [
    ((0.535, -0.285), "ed6657", -13),
    ((0.61, -0.349), "246CB4", -8),
    ((0.673, -0.241), "f4ac32", -9),
]:
    group("10 | " + c, (x, y, 0), ang)
    paint = texture(mat("Pigmented ash " + c, c, 0.44), (460, 490, 27), 0.00022, None, 0.64)
    tint = rgb(c)
    grain = next(n for n in paint.node_tree.nodes if n.type == "TEX_NOISE")
    ramp = node(paint, "ValToRGB", -580, 210)
    for elem, factor in zip(ramp.color_ramp.elements, [0.62, 1.38]):
        elem.color = tuple(q * factor for q in tint[:3]) + (1,)
    link(paint, grain.outputs[0], ramp.inputs[0])
    link(paint, ramp.outputs[0], paint.node_tree.nodes.get("Principled BSDF").inputs[0])
    box("Block", (0, 0, 0.028), (0.056,) * 3, paint, 0.0022)
group("11 | Echeveria", (0.705, -0.042, 0))
terra = texture(
    mat("Fired clay", "bf6944", 0.71), (750, 750, 750), 0.00036, ["954c32", "c07952", "df9876"]
)
profile = [(0.043, 0), (0.05, 0.001), (0.056, 0.005), (0.062, 0.014)]
for i in range(193):
    z = 0.014 + i / 192 * 0.108
    profile.append((0.071 - 0.009 * exp(-40 * (z - 0.014)) + 0.00115 * sin(tau * i / 12), z))
lathe(
    "Fluted planter",
    (0, 0, 0),
    profile
    + [(0.071, 0.125), (0.069, 0.127), (0.064, 0.127), (0.062, 0.124), (0.059, 0.026), (0.041, 0.016)],
    terra,
)
soil = texture(mat("Loam", "271813", 0.89), (200, 200, 200), 0.003, ["150c08", "503324"])
lathe("Soil", (0, 0, 0), [(0.062, 0.109), (0.062, 0.121), (0.042, 0.126)], soil)
for i in range(75):
    t = random.random() * tau
    r = random.uniform(0.035, 0.059)
    lathe(
        "Granule",
        (r * cos(t), r * sin(t), 0.121),
        [(0.003, 0), (0.002, random.uniform(0.001, 0.005))],
        soil,
        N=6,
    )
for k, (count, length, theta, width, color) in enumerate(
    [
        (13, 0.075, 10, 0.018, "456531"),
        (11, 0.07, 28, 0.017, "54763e"),
        (9, 0.061, 46, 0.016, "648748"),
        (7, 0.052, 63, 0.013, "789855"),
        (5, 0.042, 78, 0.011, "90a75c"),
    ]
):
    leaf = mat("Glaucous " + str(k), color, 0.46)
    b = leaf.node_tree.nodes.get("Principled BSDF")
    a = node(leaf, "Attribute", -800, 0)
    a.attribute_name = "Growth"
    g = node(leaf, "ValToRGB", -550, 0)
    e = g.color_ramp.elements
    e[0].color = rgb("233c17")
    e[1].color = rgb("a57048")
    e.new(0.51).color = rgb(color)
    e.new(0.95).color = rgb("96ac70")
    link(leaf, a.outputs["Fac"], g.inputs[0])
    link(leaf, g.outputs[0], b.inputs[0])
    for j in range(count):
        angle = tau * j / count + k * 2.4 + random.uniform(-0.065, 0.065)
        t = radians(theta + random.uniform(-6, 6))
        rings = []
        for h in range(25):
            u = h / 24
            w = width * (0.014 + sin(pi * u) ** 0.8 * (0.55 + u))
            rings.append(
                [
                    (
                        length * u * cos(t) - w * 0.46 * sin(a) * sin(t),
                        w * cos(a),
                        length * (u * sin(t) + 0.16 * u**4 - 0.059 * sin(pi * u))
                        + w * (0.46 * sin(a) + 0.21 * cos(a) ** 2) * cos(t),
                    )
                    for a in [tau * l / 20 for l in range(20)]
                ]
            )
        o = loft("Leaf", (0, 0, 0.119 + 0.004 * k), rings, leaf)
        o.rotation_euler.z = angle
        attr = o.data.attributes.new("Growth", "FLOAT", "POINT")
        for i, q in enumerate(attr.data):
            q.value = (i // 20) / 24
group("12 | Photography")
light("West sun", (-1, -0.49, 0.495), (0, 0, 0), 5.55, (1, 0.828, 0.61), 0.043, "SUN")
light("Cool sky", (-0.94, -0.74, 0.52), (0, 0, 0.22), 14, (0.72, 0.85, 1), 1.04)
light("Bounce card", (0.6, -1.65, 1.5), (0, 0, 0.15), 15, (1, 0.93, 0.84), 1.8)
light("Page bounce", (1.26, -0.29, 0.54), (0.44, -0.05, 0.09), 1.1, (1, 0.91, 0.81), 0.78)


def camera(name, p, target, lens):
    data = bpy.data.cameras.new(name)
    data.lens = lens
    o = obj(name, data, p)
    o.rotation_euler = (Vector(target) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    return o


hero = camera("Desk portrait", (0.87674, -1.79759, 0.61), (0, 0, 0.11134), 40.18)
wide = camera("Axonometric study", (1.61, -2.19, 1.54), (0.045, -0.28, 0.07), 44)
s.camera = hero
Path("renders").mkdir(exist_ok=True)


def render(view):
    s.render.filepath = str(Path("renders/blender_" + view + ".png").resolve())
    bpy.ops.render.render(write_still=True)


print(
    "SCENE",
    len(s.objects),
    "objects",
    sum(len(o.data.polygons) for o in s.objects if o.type == "MESH"),
    "base faces",
    flush=True,
)
if os.getenv("WB_PREVIEW"):
    s.cycles.samples = 12
    render("proof")
    s.camera = wide
    render("wideproof")
else:
    s.render.filepath = "//renders/blender_cycles.png"
    s.render.use_file_extension = True
    bpy.context.preferences.filepaths.save_version = 0
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_perspective = "CAMERA"
            area.spaces.active.overlay.show_overlays = False
            area.spaces.active.shading.color_type = "MATERIAL"
    bpy.ops.wm.save_as_mainfile(filepath=str(Path("workbench_real2sim.blend").resolve()), compress=True)
    render("cycles")
    s.camera = wide
    render("overview")
    s.camera = hero
    # Keep the window open to soft studio light for the maquette.
    bpy.data.objects["West sun"].data.energy = 1.6
    bpy.data.objects["Cool sky"].data.energy = 25
    bpy.data.objects["Bounce card"].data.energy = 19
    bpy.data.objects["Reading pool"].data.energy = 0.18
    bpy.context.view_layer.material_override = clay
    render("clay")

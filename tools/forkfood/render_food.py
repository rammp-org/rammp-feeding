"""Blender (4.2, headless Cycles): the wrist camera's view of the fjork's tines with 0/1/2 food cubes or a scrap.
Scene in OpenCV camera coords (x right, y down, z forward, metres) under a parent that maps them to Blender's camera
(at the origin, looking -Z). Each sample: <out>/rgba_<i>.png (fork + block + food, transparent background),
food_<i>.png / tine_<i>.png (ID masks) and meta_<i>.json.
  blender -b -P render_food.py -- --out DIR --start 0 --n 200 --seed 1 [--samples 48]"""
import bpy, bmesh, sys, os, json, math, random
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
A = dict(zip(argv[0::2], argv[1::2]))
OUT = A["--out"]; START = int(A.get("--start", 0)); N = int(A.get("--n", 10)); SEED = int(A.get("--seed", 0))
SAMPLES = int(A.get("--samples", 48)); CAD = A.get("--cad", os.path.expanduser("~/forkfood-nn/cad"))
HDRI_DIR = A.get("--hdri", os.path.expanduser("~/forkfood-nn/hdri"))
os.makedirs(OUT, exist_ok=True)
FX, FY, CX, CY, W, H = 398.443, 398.350, 337.992, 203.154, 640, 400
TIP_UV = (331.0, 345.0)          # the tines' tips' centre in the 2026-12-05 meals (tip_px 328.5, 340: the touch's)
TIP_Z = 0.2096                   # 0.222 m from the optical origin along the ray

# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type in ("OPTIX",)
sc.cycles.device = "GPU"
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.render.film_transparent = True
sc.render.use_border = True
sc.render.use_crop_to_border = False
sc.render.border_min_x, sc.render.border_max_x = 200 / W, 460 / W
sc.render.border_min_y, sc.render.border_max_y = 0.0, 1 - 200 / H
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
sc.view_layers[0].use_pass_object_index = True

cam_data = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam
SENSOR_W = 6.17                                       # mm (IMX378-class); lens from fx
cam_data.sensor_fit = "HORIZONTAL"
cam_data.sensor_width = SENSOR_W
cam_data.lens = FX * SENSOR_W / W
cam_data.shift_x = -(CX - W / 2) / W
cam_data.shift_y = (CY - H / 2) / W
cam_data.clip_start = 0.01
cam.location = (0, 0, 0)

cv = bpy.data.objects.new("CV", None)                 # OpenCV camera coords -> Blender camera coords
sc.collection.objects.link(cv)
cv.matrix_world = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))


def srgb(c):
    return tuple(((v / 255) ** 2.2) for v in c) + (1.0,)


def mat(name, base=None, rough=0.5, metal=0.0, sss=0.0, noise=None, noise_scale=80.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.008, 0.005, 0.0025)
        b.inputs["Subsurface Scale"].default_value = 0.5
    if noise is None:
        b.inputs["Base Color"].default_value = srgb(base)
    else:
        tx = nt.nodes.new("ShaderNodeTexNoise")
        tx.inputs["Scale"].default_value = noise_scale
        tx.inputs["Detail"].default_value = 6
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Object"], tx.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.35
        ramp.color_ramp.elements[1].position = 0.65
        ramp.color_ramp.elements[0].color = srgb(noise[0])
        ramp.color_ramp.elements[1].color = srgb(noise[1])
        nt.links.new(tx.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    return m


def read_ply(fn):
    L = open(fn, "rb").read()
    i = L.index(b"end_header\n") + 11
    h = L[:i].decode()
    nv = int([l for l in h.splitlines() if l.startswith("element vertex")][0].split()[-1])
    nf = int([l for l in h.splitlines() if l.startswith("element face")][0].split()[-1])
    import struct
    V = [struct.unpack_from("<3f", L, i + 12 * k) for k in range(nv)]
    p = i + 12 * nv
    F = []
    for _ in range(nf):
        n = L[p]; p += 1
        F.append(struct.unpack_from("<%dI" % n, L, p)); p += 4 * n
    return V, F


def mesh_obj(name, V, F, material, index):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V, [], F)
    me.update()
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    ob.parent = cv
    ob.data.materials.append(material)
    ob.pass_index = index
    return ob


M_BLOCK = mat("block", (12, 12, 13), rough=0.9)
M_BLOCK.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.08
block = [mesh_obj(n, *read_ply(os.path.join(CAD, "cv_%s.ply" % n)), M_BLOCK, 2) for n in ("block", "tipL", "tipR")]
M_FORK = mat("fork", (150, 150, 155), rough=0.3, metal=1.0)

# ------------------------------------------------------------------ lighting
world = bpy.data.worlds.new("w")
sc.world = world
world.use_nodes = True
wn = world.node_tree
bg = wn.nodes["Background"]
env = wn.nodes.new("ShaderNodeTexEnvironment")
mapn = wn.nodes.new("ShaderNodeMapping")
tco = wn.nodes.new("ShaderNodeTexCoord")
wn.links.new(tco.outputs["Generated"], mapn.inputs["Vector"])
wn.links.new(mapn.outputs["Vector"], env.inputs["Vector"])
hdris = sorted(os.path.join(HDRI_DIR, f) for f in os.listdir(HDRI_DIR)) if os.path.isdir(HDRI_DIR) else []
hdri_imgs = [bpy.data.images.load(f) for f in hdris]
lights = []
for k in range(2):
    ld = bpy.data.lights.new("L%d" % k, "AREA")
    ld.size = 0.3
    lo = bpy.data.objects.new("L%d" % k, ld)
    sc.collection.objects.link(lo)
    lights.append(lo)

# ------------------------------------------------------------------ compositor: rgba, food and tine masks
sc.use_nodes = True
ct = sc.node_tree
for n in list(ct.nodes):
    ct.nodes.remove(n)
rl = ct.nodes.new("CompositorNodeRLayers")
comp = ct.nodes.new("CompositorNodeComposite")
ct.links.new(rl.outputs["Image"], comp.inputs["Image"])
fo = ct.nodes.new("CompositorNodeOutputFile")
fo.base_path = OUT
fo.format.file_format = "PNG"
fo.format.color_mode = "RGBA"
fo.file_slots.clear()
fo.file_slots.new("rgba_")
ct.links.new(rl.outputs["Image"], fo.inputs["rgba_"])
for nm, idx in (("food_", 3), ("tine_", 1), ("block_", 2)):
    idm = ct.nodes.new("CompositorNodeIDMask")
    idm.index = idx
    idm.use_antialiasing = True
    ct.links.new(rl.outputs["IndexOB"], idm.inputs["ID value"])
    fo.file_slots.new(nm)
    ct.links.new(idm.outputs["Alpha"], fo.inputs[nm])
for s in fo.file_slots:
    s.use_node_format = False
    s.format.file_format = "PNG"
    s.format.color_mode = "RGBA" if s.path == "rgba_" else "BW"


# ------------------------------------------------------------------ per-sample objects
def clear(tag):
    for ob in [o for o in sc.objects if o.get("tag") == tag]:
        me = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if me is not None and me.users == 0:
            bpy.data.meshes.remove(me)


def tines(r, tip):
    """Four flattened, tapered tines along +z (CV) ending at tip (their centre), pitch ~6.9 mm, and the head behind."""
    pitch = r.uniform(6.5, 7.3) / 1000
    roll = math.radians(r.uniform(-4, 4))
    tilt_x, tilt_y = math.radians(r.uniform(-3, 3)), math.radians(r.uniform(-3, 3))
    R = Matrix.Rotation(tilt_x, 4, "X") @ Matrix.Rotation(tilt_y, 4, "Y") @ Matrix.Rotation(roll, 4, "Z")
    Lt = 0.040
    tw = r.uniform(1.7, 2.4)
    out = []
    for k in range(4):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.0013 * tw, radius2=0.0008 * tw, depth=Lt)
        for v in bm.verts:                    # flattened across (y) ; the cone along z, tip at +Lt/2
            v.co.y *= 0.75
            if v.co.z > Lt / 2 - 1e-6:
                v.co.x *= 0.7
        me = bpy.data.meshes.new("tine")
        bm.to_mesh(me); bm.free()
        ob = bpy.data.objects.new("tine", me)
        sc.collection.objects.link(ob)
        ob.parent = cv
        off = Vector(((k - 1.5) * pitch, 0, -Lt / 2))
        ob.matrix_parent_inverse = Matrix.Identity(4)
        ob.matrix_basis = Matrix.Translation(Vector(tip)) @ R @ Matrix.Translation(off)
        mod = ob.modifiers.new("s", "SUBSURF"); mod.levels = 1; mod.render_levels = 1
        ob.data.materials.append(M_FORK)
        ob.pass_index = 1
        ob["tag"] = "s"
        out.append(ob)
    bm = bmesh.new()                          # the head joining the tines (mostly behind the block)
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= 4 * pitch; v.co.y *= 0.002; v.co.z *= 0.03
    me = bpy.data.meshes.new("head"); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("head", me); sc.collection.objects.link(ob); ob.parent = cv
    ob.matrix_basis = Matrix.Translation(Vector(tip)) @ R @ Matrix.Translation(Vector((0, 0, -Lt - 0.015)))
    ob.data.materials.append(M_FORK); ob.pass_index = 1; ob["tag"] = "s"
    return R, pitch


FOODS = {
    "cheese": [((228, 140, 60), (214, 120, 48)), ((236, 160, 90), (220, 138, 70)), ((236, 168, 92), (226, 150, 70)), ((240, 205, 120), (228, 186, 100)), ((246, 226, 170), (236, 210, 150)),
               ((232, 180, 120), (220, 160, 105))],
    "chicken": [((228, 214, 190), (205, 182, 150)), ((215, 196, 165), (190, 165, 130)), ((236, 226, 206), (214, 198, 172))],
    "apple": [((242, 234, 196), (230, 216, 170)), ((236, 222, 178), (214, 190, 140)), ((246, 240, 214), (232, 222, 186))],
}


def food_piece(r, kind, size, scrap=False):
    bm = bmesh.new()
    if scrap:
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=size / 2)
    else:
        bmesh.ops.create_cube(bm, size=size)
    me = bpy.data.meshes.new("food"); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("food", me); sc.collection.objects.link(ob); ob.parent = cv
    sx, sy, sz = (r.uniform(0.8, 1.25) for _ in range(3))
    if not scrap and r.random() < 0.35:                 # a slab: one side thin, another long
        ax_ = [sx, sy, sz]; k = r.randrange(3); ax_[k] *= r.uniform(0.35, 0.6); ax_[(k + 1) % 3] *= r.uniform(1.1, 1.5)
        sx, sy, sz = ax_
    if scrap:
        sx, sy, sz = r.uniform(0.6, 1.4), r.uniform(0.5, 1.2), r.uniform(0.5, 1.4)
    ob.scale = (sx, sy, sz)
    if not scrap:
        bv = ob.modifiers.new("b", "BEVEL"); bv.width = r.uniform(0.0005, 0.0025); bv.segments = 3
    sub = ob.modifiers.new("s", "SUBSURF"); sub.subdivision_type = "SIMPLE"; sub.levels = sub.render_levels = 3
    tex = bpy.data.textures.new("n", "CLOUDS"); tex.noise_scale = r.uniform(0.004, 0.012)
    dp = ob.modifiers.new("d", "DISPLACE"); dp.texture = tex; dp.texture_coords = "OBJECT"
    dp.strength = r.uniform(0.0004, 0.0018) * (0.6 if scrap else 1.0); dp.mid_level = 0.5
    cols = r.choice(FOODS[kind])
    if scrap and r.random() < 0.6:
        cols = r.choice([((150, 100, 60), (120, 80, 50)), ((180, 130, 80), (150, 105, 65)), ((200, 160, 110), (170, 130, 90))])
    j = lambda c: tuple(max(0, min(255, v + r.uniform(-12, 12))) for v in c)
    m = mat("f", noise=(j(cols[0]), j(cols[1])), rough=r.uniform(0.35, 0.75),
            sss={"cheese": r.uniform(0.1, 0.5), "chicken": r.uniform(0.03, 0.15), "apple": r.uniform(0.1, 0.4)}[kind], noise_scale=r.uniform(40, 160))
    if kind == "apple" and r.random() < 0.3 and not scrap:      # skin on one face
        skin = mat("skin", r.choice([(150, 30, 30), (170, 60, 40), (150, 190, 70)]), rough=0.3)
        ob.data.materials.append(m); ob.data.materials.append(skin)
        f = max(ob.data.polygons, key=lambda p: p.normal.x)
        f.material_index = 1
    else:
        ob.data.materials.append(m)
    ob.pass_index = 3
    ob["tag"] = "s"
    return ob


def place(ob, center, R, rng):
    rot = R @ Matrix.Rotation(math.radians(rng.uniform(-15, 15)), 4, "X") @ \
        Matrix.Rotation(math.radians(rng.uniform(-15, 15)), 4, "Y") @ Matrix.Rotation(math.radians(rng.uniform(0, 90)), 4, "Z")
    ob.matrix_basis = Matrix.Translation(Vector(center)) @ rot @ Matrix.Diagonal(Vector(tuple(ob.scale) + (1,)))


# ------------------------------------------------------------------ samples
for i in range(START, START + N):
    r = random.Random(SEED * 1000003 + i)
    clear("s")
    du, dv = r.uniform(-16, 16), r.uniform(-6, 8)
    u0, v0 = TIP_UV[0] + du, TIP_UV[1] + dv
    z0 = TIP_Z + r.uniform(-0.005, 0.005)
    tip = ((u0 - CX) / FX * z0, (v0 - CY) / FY * z0, z0)
    R, pitch = tines(r, tip)
    M_FORK.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = r.uniform(0.35, 0.7)
    g = r.uniform(18, 60)
    M_FORK.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = r.uniform(0.5, 1.0)
    M_FORK.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = srgb((g, g, g + r.uniform(-5, 8)))
    M_BLOCK.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = srgb((r.uniform(3, 14),) * 3)
    for b in block:                               # the block sits a pixel or two off between picks
        b.matrix_basis = Matrix.Translation(Vector((r.uniform(-0.0006, 0.0006), r.uniform(-0.0004, 0.0004), 0)))
    x = r.random()
    kind = r.choices(["cheese", "chicken", "apple"], [0.4, 0.35, 0.25])[0]
    n_food, scrap = (0, False) if x < 0.42 else (1, False) if x < 0.77 else (2, False) if x < 0.87 else (1, True)
    pieces = []
    axis = R @ Vector((0, 0, 1))
    tipv = Vector(tip)
    if n_food and not scrap:
        pen = r.uniform(3, 16) / 1000
        side = r.random() < 0.6                                        # two pieces side by side, else stacked
        for k in range(n_food):
            s = r.uniform(16, 34) / 1000
            if k == 0 or side:
                near = pen
                lat = 0.0 if k == 0 else r.choice([-1, 1]) * r.uniform(0.6, 0.9) * s
                if k == 0 and n_food == 2 and side:
                    lat = r.uniform(-0.4, 0.4) * s
            else:
                near = pen + pieces[0]["size"] + 0.001                  # the first one pushed up the tines
                lat = 0.0
            yoff = -r.uniform(0.05, 0.6) * s if r.random() < 0.8 else r.uniform(-0.1, 0.2) * s
            c = tipv - axis * (near - s / 2) + R @ Vector((lat + r.uniform(-4, 4) / 1000, yoff, 0))
            ob = food_piece(r, kind if k == 0 or r.random() < 0.7 else r.choice(list(FOODS)), s)
            place(ob, c, R, r)
            pieces.append(dict(kind=kind, size=s, pen=near, lat=lat, yoff=yoff))
    elif scrap:
        s = r.uniform(3, 9) / 1000
        k = r.randrange(4)
        c = tipv + R @ Vector(((k - 1.5) * pitch, r.uniform(-1.5, 1.5) / 1000, -r.uniform(2, 14) / 1000))
        ob = food_piece(r, kind, s, scrap=True)
        place(ob, c, R, r)
        pieces.append(dict(kind=kind, size=s, scrap=True))
    loose = []
    if r.random() < 0.3:                      # loose pieces farther out (in a bowl behind): not on the fork
        for k in range(r.randint(1, 4)):
            zz = r.uniform(0.30, 0.45)
            uu, vv = r.uniform(220, 440), r.uniform(200, 350)
            c = Vector(((uu - CX) / FX * zz, (vv - CY) / FY * zz, zz))
            ob = food_piece(r, r.choice(list(FOODS)), r.uniform(15, 25) / 1000)
            ob.pass_index = 4
            place(ob, c, Matrix.Identity(4), r)
            loose.append([uu, vv, zz])
    # light: an HDRI (rotated, scaled) or a plain world, plus two area lights
    if hdri_imgs and r.random() < 0.8:
        env.image = r.choice(hdri_imgs)
        wn.links.new(env.outputs["Color"], bg.inputs["Color"])
        mapn.inputs["Rotation"].default_value = (r.uniform(0, 6.28), r.uniform(-0.5, 0.5), r.uniform(0, 6.28))
        bg.inputs["Strength"].default_value = r.uniform(0.3, 1.6)
    else:
        for l in list(bg.inputs["Color"].links):
            wn.links.remove(l)
        t = r.uniform(0.8, 1.0)
        bg.inputs["Color"].default_value = (t, t * r.uniform(0.85, 1.0), t * r.uniform(0.7, 1.0), 1)
        bg.inputs["Strength"].default_value = r.uniform(0.3, 1.5)
    for lo in lights:
        lo.data.energy = r.uniform(0, 25)
        lo.data.color = (1, r.uniform(0.8, 1), r.uniform(0.6, 1))
        d = Vector((r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-1, 0.6))).normalized() * r.uniform(0.4, 1.2)
        lo.location = d
        lo.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    cam_data.dof.use_dof = r.random() < 0.7
    cam_data.dof.focus_distance = r.uniform(0.2, 0.6)
    cam_data.dof.aperture_fstop = r.uniform(1.8, 4.0)
    sc.view_settings.exposure = r.uniform(-0.5, 0.5)
    sc.frame_set(i)
    bpy.ops.render.render(write_still=False)
    label = "empty" if n_food == 0 else "scrap" if scrap else "food"
    json.dump(dict(i=i, seed=SEED, label=label, n=n_food, kind=kind if n_food else None, pieces=pieces,
                   tip_uv=[u0, v0], tip_z=z0, loose=loose, pitch_mm=pitch * 1000), open(os.path.join(OUT, "meta_%04d.json" % i), "w"))
print("RENDERED", START, N)

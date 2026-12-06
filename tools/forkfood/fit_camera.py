import sys, numpy as np
sys.path.insert(0, '/Users/alxchunlin/orca/workspaces/rammp-feeding/forkfood-croplog')
from PIL import Image, ImageDraw
from plyio import read_ply
from scipy.spatial.transform import Rotation as Rot
K = np.array([[398.443, 0, 337.992], [0, 398.350, 203.154], [0, 0, 1]])
P = '/tmp/ffcad/ply/'
fork = read_ply(P + 'BUY_fork.ply'); body = read_ply(P + 'PRT_fjork_body.ply')
tipL = read_ply(P + 'BUY_tip_L.ply'); tipR = read_ply(P + 'BUY_tip_R.ply')

def cam_pose(p):
    # p: tx, ty (mm, camera centre in assembly XY), tz, rx, ry, rz (deg) ; camera looks down -Z
    tx, ty, tz, rx, ry, rz, flip = p
    # base: camera z = -Z_asm ; camera x = flip*X_asm ; camera y = cross
    zc = np.array([0, 0, -1.0]); xc = np.array([flip, 0, 0.0]); yc = np.cross(zc, xc)
    R0 = np.stack([xc, yc, zc])          # rows: camera axes in assembly
    R = Rot.from_euler('xyz', [rx, ry, rz], degrees=True).as_matrix() @ R0
    C = np.array([tx, ty, tz])
    return R, C

def project(V, R, C):
    Xc = (V - C) @ R.T
    uv = Xc[:, :2] / Xc[:, 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2]
    return uv, Xc[:, 2]

def raster(mesh, R, C, img=None, val=255, zmax=None, size=(640, 400)):
    V, F = mesh
    uv, z = project(V, R, C)
    im = img or Image.new('L', size, 0)
    d = ImageDraw.Draw(im)
    for f in F:
        if (z[f] <= 1).any(): continue
        if zmax is not None and V[f, 2].min() > zmax: continue
        d.polygon([tuple(uv[i]) for i in f], fill=val)
    return im

def render_mask(p, fork_zmax=74.0):
    R, C = cam_pose(p)
    im = Image.new('L', (640, 400), 0)
    for m in (body, tipL, tipR):
        raster(m, R, C, im, 128)
    raster(fork, R, C, im, 255, zmax=fork_zmax)
    return np.array(im)

def render_labels(p, fork_dz=0.0, size=(640, 400)):
    """0 bg, 1 tines/fork (visible), 2 body/fingers. Painter's order: fork (farthest) then body then tips."""
    R, C = cam_pose(p)
    im = Image.new('L', size, 0)
    V, F = fork
    raster((V + [0, 0, fork_dz], F), R, C, im, 1, zmax=74.0)
    for m in (body, tipL, tipR):
        raster(m, R, C, im, 2)
    return np.array(im)

def real_labels(rgb, tip_px=(328.5, 340.0)):
    from rammp_feeding.food_check import tine_mask
    tm = tine_mask(rgb, tip_px, 25.0, 120, 14)
    lab = np.zeros(rgb.shape[:2], np.uint8)
    L = rgb.astype(float).mean(2)
    lab[(L < 45)] = 2
    lab[:250] = 0
    if tm is not None:
        lab[tm[0]] = 1
        lab[tm[2]:][L[tm[2]:] < 60] = 2
    return lab, tm

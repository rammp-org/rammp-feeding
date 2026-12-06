import numpy as np
def read_ply(f):
    L = open(f, 'rb').read()
    i = L.index(b'end_header\n') + 11
    h = L[:i].decode()
    nv = int([l for l in h.splitlines() if l.startswith('element vertex')][0].split()[-1])
    nf = int([l for l in h.splitlines() if l.startswith('element face')][0].split()[-1])
    V = np.frombuffer(L[i:i + nv * 12], '<f4').reshape(nv, 3).astype(np.float64)
    p = i + nv * 12
    F = []
    for _ in range(nf):
        n = L[p]; p += 1
        idx = np.frombuffer(L[p:p + 4 * n], '<u4'); p += 4 * n
        for k in range(1, n - 1):
            F.append((idx[0], idx[k], idx[k + 1]))
    return V, np.array(F)

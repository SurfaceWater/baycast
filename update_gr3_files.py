#!/usr/bin/env python3
"""
Generate SCHISM accessory .gr3 files


Files created/overwritten:
  - albedo.gr3
  - diffmin.gr3
  - diffmax.gr3
  - drag.gr3
  - manning.gr3
  - shapiro.gr3        (simple slope-based)
  - watertype.gr3
  - windrot_geo2proj.gr3
  - xlsc.gr3
  - SAL_nudge.gr3      (simple coastal buffer)
  - TEM_nudge.gr3      (copy of SAL_nudge.gr3)
  - tvd.prop

"""

import os
import shutil
import numpy as np


run_dir = './run270e'

def read_hgrid(fname):
    """Read hgrid.gr3 → ne, nn, x, y, depth, i34, conn (list-of-lists)."""
    if not os.path.exists(fname):
        raise FileNotFoundError(f"{fname} not found")

    with open(fname, "r") as f:
        lines = f.readlines()

    # header
    ne, nn = map(int, lines[1].split()[:2])

    # node lines
    x = np.zeros(nn, dtype=float)
    y = np.zeros(nn, dtype=float)
    depth = np.zeros(nn, dtype=float)
    for i, line in enumerate(lines[2:2 + nn]):
        parts = line.split()
        x[i] = float(parts[1])
        y[i] = float(parts[2])
        depth[i] = float(parts[3])

    # element lines — keep list-of-lists (tri/quads allowed)
    elem_lines = lines[2 + nn:2 + nn + ne]
    i34 = np.zeros(ne, dtype=int)
    conn = []     # <-- keep as list, do NOT make it a NumPy array

    for e, line in enumerate(elem_lines):
        parts = line.split()
        i34[e] = int(parts[1])
        # store node IDs exactly as in file
        nodes = list(map(int, parts[2:]))
        conn.append(nodes)

    return ne, nn, x, y, depth, i34, conn



def write_gr3(fname, ne, nn, x, y, values, i34, conn, title=None):
    """Write a generic node‑based .gr3 to fname using geometry and values."""
    if values.shape[0] != nn:
        raise ValueError(f"values length {values.shape[0]} != nn {nn}")
    if title is None:
        title = os.path.basename(fname)

    with open(fname, "w") as f:
        f.write(f"{title}\n")
        f.write(f"{ne} {nn}\n")
        # node lines
        for i in range(nn):
            f.write(f"{i+1} {x[i]:.8f} {y[i]:.8f} {values[i]:.8f}\n")
        # element lines
        for e in range(ne):
            n_needed = i34[e]
            nodes = list(conn[e][:n_needed])
            while len(nodes) < n_needed:
                nodes.append(-1)
            f.write(f"{e+1} {i34[e]} {' '.join(str(n) for n in nodes)}\n")


def write_tvd_prop(fname, ne, value=1):
    """Write tvd.prop with a constant integer value per element."""
    with open(fname, "w") as f:
        f.write("tvd.prop\n")
        f.write(f"{ne}\n")
        for e in range(1, ne + 1):
            f.write(f"{e} {int(value)}\n")


# ---------- Main script ----------

def main():
    print(f"Top-level working directory: {os.getcwd()}")
    if not os.path.isdir(run_dir):
        raise SystemExit(f"run_dir '{run_dir}' does not exist")

    hgrid_path = os.path.join(run_dir, "hgrid.gr3")
    print(f"Reading hgrid from: {hgrid_path}")
    ne, nn, x, y, depth, i34, conn = read_hgrid(hgrid_path)
    print(f"  ne = {ne}, nn = {nn}")

    # 1) Constant .gr3 fields (contractor-like defaults)
    const_fields = {
        "albedo.gr3":          0.15,
        "diffmin.gr3":         1.0e-5,
        "diffmax.gr3":         1.0e-2,
        "drag.gr3":            2.5e-3,
        "manning.gr3":         1.6e-2,
        "watertype.gr3":       1.0,
        "windrot_geo2proj.gr3": 0.0,
        "xlsc.gr3":            5.0e-1,
    }

    for fname, val in const_fields.items():
        out_path = os.path.join(run_dir, fname)
        print(f"Writing {out_path} with constant value {val} ...")
        vals = np.full(nn, float(val), dtype=float)
        write_gr3(out_path, ne, nn, x, y, vals, i34, conn, title=fname)

    # 2) Simple slope-based shapiro.gr3 approximation
    print("Computing simple slope proxy for shapiro.gr3 ...")

    # node → list of connected elements
    node_to_elems = [[] for _ in range(nn)]
    for e in range(ne):
        for nid in conn[e]:
            if nid <= 0:
                continue
            node_to_elems[nid - 1].append(e)

    # element-centered depth
    elem_depth = np.zeros(ne, dtype=float)
    for e in range(ne):
        nids = [nid for nid in conn[e] if nid > 0]
        elem_depth[e] = depth[np.array(nids) - 1].mean()

    # node-centered slope proxy: std of neighboring elem depths
    slope = np.zeros(nn, dtype=float)
    for i in range(nn):
        els = node_to_elems[i]
        if len(els) == 0:
            slope[i] = 0.0
        else:
            slope[i] = np.std(elem_depth[els])

    sh_min = 0.3
    sh_max = 0.5
    thr   = 0.5

    sh = (sh_max - sh_min) * np.tanh(2 * slope / thr) + sh_min
    # treat land as 0.5 if depth<0
    sh[depth < 0] = 0.5

    sh_path = os.path.join(run_dir, "shapiro.gr3")
    print(f"Writing {sh_path} ...")
    write_gr3(sh_path, ne, nn, x, y, sh, i34, conn, title="shapiro")

    # 3) SAL_nudge.gr3 and TEM_nudge.gr3 (simple coastal buffer proxy)
    print("Writing SAL_nudge.gr3 and TEM_nudge.gr3 ...")
    miny = y.min()
    maxx = x.max()
    # simple proxy: distance to (maxx, miny)
    dx = maxx - x
    dy = y - miny
    dis = np.minimum(dx, dy)
    pvi = 2.1e-5 * (0.5 - dis) / 0.5
    pvi[pvi < 0] = 0.0

    sal_path = os.path.join(run_dir, "SAL_nudge.gr3")
    write_gr3(sal_path, ne, nn, x, y, pvi, i34, conn, title="SAL_nudge")

    tem_path = os.path.join(run_dir, "TEM_nudge.gr3")
    if os.path.exists(tem_path) or os.path.islink(tem_path):
        os.remove(tem_path)
    shutil.copyfile(sal_path, tem_path)

    # 4) tvd.prop
    tvd_path = os.path.join(run_dir, "tvd.prop")
    print(f"Writing {tvd_path} ...")
    write_tvd_prop(tvd_path, ne, value=1)

    print("Done. All property .gr3 files and tvd.prop regenerated in", run_dir)


if __name__ == "__main__":
    main()

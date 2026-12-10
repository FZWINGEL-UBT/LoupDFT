"""Emit compact radial shells and shared Lebedev nodes for CHNO PySCF level 3."""
from pathlib import Path
import numpy as np
from pyscf.dft import gen_grid as g

def num(x): return format(float(x),'.17g')
out=['#pragma once','namespace ldft::molecular::level3 {',
     'struct Shell { double radius,weight; int directions; };']
for z in (1,6,7,8):
    nr=g._default_rad(z,3)
    r,dr=g.Grids.radi_method(nr,z)
    ang=g.Grids.prune(z,r,g._default_ang(z,3))
    out.append(f'inline constexpr Shell shells{z}[]={{')
    out.extend('{'+','.join((num(x),num(w),str(n)))+'},' for x,w,n in zip(r,4*np.pi*r*r*dr,ang))
    out.append('};')
for n in (50,86,266,302):
    out.append(f'inline constexpr double dirs{n}[][4]={{')
    out.extend('{'+','.join(map(num,row))+'},' for row in g.MakeAngularGrid(n))
    out.append('};')
out.append('}')
Path('src/crystal/molecular_level3_tables.hpp').write_text('\n'.join(out)+'\n')

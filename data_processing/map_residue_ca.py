#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""溶菌酶铰链 CV：α域(1-39)/β域(40-85)/α域C端(86-129) 的 Cα 质心距离 -> cv_file。"""
import parmed as pmd
import numpy as np

parm = pmd.load_file('prmtop', xyz='inpcrd')
res2ca = {}
for a in parm.atoms:
    if a.name == 'CA':
        res2ca[a.residue.number] = a.idx + 1

def ca_list(lo, hi):
    return [res2ca[r] for r in range(lo, hi+1) if r in res2ca]

def com(idx1):
    return parm.coordinates[[i-1 for i in idx1]].mean(axis=0)

A1 = ca_list(1, 39)     # α域 N 端
B  = ca_list(40, 85)    # β域
A2 = ca_list(86, 129)   # α域 C 端

# CV1 = α域(1-39) - β域(40-85)；CV2 = β域(40-85) - α域C端(86-129)
cv1_n, cv1_c = A1, B
cv2_n, cv2_c = B, A2

d1 = float(np.linalg.norm(com(cv1_n) - com(cv1_c)))
d2 = float(np.linalg.norm(com(cv2_n) - com(cv2_c)))
print('CV1 (α域-β域) = %.2f Å' % d1)
print('CV2 (β域-α域C端) = %.2f Å' % d2)

with open('cv_lys.in', 'w') as f:
    f.write('! 溶菌酶: 2D metadynamics 铰链开合 (α域-β域 / β域-α域C端 Cα 质心距离)\n')
    f.write('&colvar\n  cv_type = \'COM_DISTANCE\'\n')
    f.write('  cv_ni = %d\n' % (len(cv1_n) + 1 + len(cv1_c)))
    f.write('  cv_i = ' + ', '.join(map(str, cv1_n)) + ', 0, ' + ', '.join(map(str, cv1_c)) + '\n')
    f.write('  cv_min = 8.0\n  cv_max = 32.0\n  resolution = 0.5\n/\n')
    f.write('&colvar\n  cv_type = \'COM_DISTANCE\'\n')
    f.write('  cv_ni = %d\n' % (len(cv2_n) + 1 + len(cv2_c)))
    f.write('  cv_i = ' + ', '.join(map(str, cv2_n)) + ', 0, ' + ', '.join(map(str, cv2_c)) + '\n')
    f.write('  cv_min = 7.0\n  cv_max = 30.0\n  resolution = 0.5\n/\n')
print('已写 cv_lys.in')

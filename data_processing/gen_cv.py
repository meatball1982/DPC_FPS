#!/usr/bin/env python3
"""生成 4 个体系的 cv.in (填好原子序号)"""

# ---- Trp-cage ----
trp_ca = [5, 19, 38, 59, 78, 95, 119, 138, 160, 172, 179, 194, 200, 211, 222, 229, 261, 275, 289, 295]
cv_trp = f"""! Trp-cage: 2D metadynamics Rg(Ca) + Trp6-笼接触距离
&colvar
  cv_type = 'R_OF_GYRATION'
  cv_ni = 20
  cv_i = {', '.join(map(str, trp_ca))}
  cv_min = 6.0
  cv_max = 16.0
  resolution = 0.3
/
&colvar
  cv_type = 'DISTANCE'
  cv_ni = 2
  cv_i = 103, 188    ! Trp6 NE1 - Pro12 CG (疏水笼接触)
  cv_min = 3.0
  cv_max = 20.0
  resolution = 0.2
/
"""
open('04_trp_cage/cv.in', 'w').write(cv_trp)

# ---- HP35 ----
hp_ca = [5, 24, 35, 47, 62, 74, 94, 116, 126, 142, 162, 169, 186, 200, 224, 235, 245, 265, 275, 289, 316, 322, 341, 365, 387, 404, 421, 438, 457, 479, 501, 516, 538, 545, 564]
cv_hp = f"""! HP35: 2D metadynamics Rg(Ca) + 端到端距离
&colvar
  cv_type = 'R_OF_GYRATION'
  cv_ni = 35
  cv_i = {', '.join(map(str, hp_ca))}
  cv_min = 8.0
  cv_max = 22.0
  resolution = 0.3
/
&colvar
  cv_type = 'DISTANCE'
  cv_ni = 2
  cv_i = 1, 580      ! N端 LEU1 N - C端 PHE35 C
  cv_min = 5.0
  cv_max = 45.0
  resolution = 0.3
/
"""
open('02_hp35_villin/cv.in', 'w').write(cv_hp)

# ---- BPTI ----
bpti_ca = [5, 37, 43, 55, 75, 86, 105, 128, 142, 148, 169, 183, 198, 204, 215, 237, 247, 271, 290, 309, 333, 354, 374, 395, 409, 419, 441, 451, 458, 477, 488, 505, 519, 539, 555, 576, 583, 590, 601, 625, 635, 657, 681, 695, 709, 729, 751, 762, 772, 787, 799, 810, 827, 851, 865, 876, 883, 890]
cv_bpti = f"""! BPTI: 2D metadynamics Rg(Ca) + RMSD(Ca) 到天然态
&colvar
  cv_type = 'R_OF_GYRATION'
  cv_ni = 58
  cv_i = {', '.join(map(str, bpti_ca))}
  cv_min = 8.0
  cv_max = 20.0
  resolution = 0.3
/
&colvar
  cv_type = 'MULTI_RMSD'
  cv_ni = 58
  cv_nr = 174
  cv_i = {', '.join(map(str, bpti_ca))}
  cv_r = <NATIVE_CA_XYZ_58x3>   ! 用 make_rmsd_ref.py 生成
  cv_min = 0.0
  cv_max = 8.0
  resolution = 0.1
/
"""
open('03_bpti/cv.in', 'w').write(cv_bpti)

# ---- AdK ----
nmp_ca = [454, 465, 479, 486, 498, 515, 534, 558, 568, 578, 594, 616, 627, 634, 645, 660, 679, 686, 708, 725, 735, 757, 769, 788, 805, 817, 827, 834, 856, 875]
lid_ca = [1869, 1876, 1900, 1924, 1940, 1957, 1975, 1981, 1992, 1999, 2023, 2039, 2060, 2077, 2093, 2115, 2135, 2157, 2171, 2177, 2199, 2215, 2230, 2237, 2259, 2271, 2283, 2299, 2313, 2320, 2335, 2350, 2369, 2383, 2397, 2421, 2443, 2455]
core_ca = [5, 22, 46, 65, 84, 103, 122, 129, 147, 153, 160, 170, 177, 199, 206, 220, 237, 247, 264, 284, 303, 320, 335, 357, 378, 385, 412, 418, 435, 891, 905, 917, 932, 951, 967, 986, 996, 1015, 1031, 1053, 1068, 1092, 1111, 1121, 1138, 1153, 1165, 1176, 1200, 1214, 1221, 1241, 1260, 1279, 1291, 1298, 1326, 1332, 1356, 1370, 1397, 1403, 1420, 1430, 1442, 1452, 1469, 1491, 1506, 1516, 1523, 1542, 1556, 1572, 1584, 1605, 1621, 1640, 1655, 1675, 1687, 1711, 1717, 1729, 1744, 1763, 1782, 1798, 1810, 1834, 1853, 2467, 2484, 2499, 2514, 2528, 2544, 2568, 2590, 2614, 2633, 2649, 2664, 2685, 2702, 2719, 2736, 2750, 2768, 2774, 2793, 2812, 2819, 2840, 2861, 2872, 2894, 2909, 2919, 2934, 2944, 2951, 2965, 2979, 3001, 3022, 3032, 3054, 3070, 3082, 3089, 3103, 3133, 3139, 3155, 3165, 3180, 3196, 3220, 3230, 3242, 3261, 3276, 3298, 3317, 3336]
cv_adk = f"""! AdK: 2D metadynamics LID-CORE + NMP-CORE 距离 (用 Cα 质心)
&colvar
  cv_type = 'COM_DISTANCE'
  cv_ni = {len(lid_ca) + 1 + len(core_ca)}
  cv_i = {', '.join(map(str, lid_ca))}, 0, {', '.join(map(str, core_ca))}
  cv_min = 10.0
  cv_max = 45.0
  resolution = 0.5
/
&colvar
  cv_type = 'COM_DISTANCE'
  cv_ni = {len(nmp_ca) + 1 + len(core_ca)}
  cv_i = {', '.join(map(str, nmp_ca))}, 0, {', '.join(map(str, core_ca))}
  cv_min = 10.0
  cv_max = 45.0
  resolution = 0.5
/
"""
open('06_adk/cv.in', 'w').write(cv_adk)

print("4 个 cv.in 已生成")
print(f"  Trp-cage: Rg(20Ca) + Trp6NE1-Pro12CG")
print(f"  HP35: Rg(35Ca) + N1-C580")
print(f"  BPTI: Rg(58Ca) + RMSD(58Ca) [cv_r 待填]")
print(f"  AdK: LID({len(lid_ca)}Ca)-CORE + NMP({len(nmp_ca)}Ca)-CORE")

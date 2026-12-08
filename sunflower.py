import sys, os, math
import numpy as np
import pygame

W, H = 720, 1280
FPS = 60
T_STEM = 4.0
T_B0, T_B1 = 5.0, 15.0
LOOP_AT = 0
BG = (6, 4, 14)
S = W / 720.0

rng = np.random.default_rng(11)
gx, gy = W / 2, H * 0.84
HS = 470 * S

GOLDEN = 2.39996323  # golden angle (radians)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return a + (b - a) * t


def midrib(L, a0, curl, K=40):
    us = np.linspace(0, 1, K + 1)
    al = a0 + curl * us ** 1.6
    ds = L / K
    r = np.concatenate([[0], np.cumsum(np.sin(al[1:])) * ds])
    h = np.concatenate([[0], np.cumsum(np.cos(al[1:])) * ds])
    return us, r, h


# ---------------------------------------------------------------- petals
RD = 100 * S          # disc radius
rings = []
for ring, (n_p, L, Wm, off) in enumerate([(21, 150, 34, 0.0), (21, 135, 32, 0.5)]):
    plist = []
    for k in range(n_p):
        NPp = 2200
        pu = rng.random(NPp) ** 0.85
        pv = rng.uniform(-1, 1, NPp)
        prof = np.sin(np.pi * np.minimum(pu, 1) ** 0.55) ** 0.75
        stops = np.array([0, .3, .7, 1])
        base = np.stack([
            np.interp(pu, stops, [235, 255, 255, 255]),
            np.interp(pu, stops, [140, 190, 215, 225]),
            np.interp(pu, stops, [0, 10, 25, 50]),
        ], axis=1)
        # fine lengthwise veins
        base *= (0.88 + 0.12 * np.cos(pv * 14))[:, None]
        mid = np.abs(pv) < 0.05
        base[mid] = base[mid] * 0.82
        base *= (0.85 + 0.30 * rng.random((NPp, 1)))
        plist.append(dict(
            phi=(k + off) * 2 * math.pi / n_p + rng.normal(0, 0.03),
            Lj=1 + rng.normal(0, 0.06), Wj=1 + rng.normal(0, 0.08),
            aj=rng.normal(0, 0.08), twist=rng.normal(0, 0.12),
            L=L * S, Wm=Wm * S, pu=pu, pv=pv, prof=prof, base=base))
    rings.append(dict(ring=ring, petals=plist))

# ---------------------------------------------------------------- seeds (disc)
NSD = 8000
n_idx = np.arange(NSD)
sd_r = np.sqrt((n_idx + 0.5) / NSD)                # 0..1
sd_th = n_idx * GOLDEN
sd_jit = rng.normal(0, 0.012, (NSD, 2))
tr = sd_r[:, None]
sd_col = np.where(
    tr < 0.55,
    np.stack([lerp(40, 105, tr[:, 0] / 0.55), lerp(20, 58, tr[:, 0] / 0.55), lerp(6, 14, tr[:, 0] / 0.55)], 1),
    np.stack([lerp(105, 215, (tr[:, 0] - 0.55) / 0.45), lerp(58, 150, (tr[:, 0] - 0.55) / 0.45),
              lerp(14, 28, (tr[:, 0] - 0.55) / 0.45)], 1))
sd_col = sd_col.astype(float)
spiral = (n_idx % 21 == 0) | (n_idx % 34 == 0)       # fibonacci spiral highlights
sd_col[spiral] *= 1.45
sd_col *= 1.25
sd_col *= (0.75 + 0.5 * rng.random((NSD, 1)))

# ---------------------------------------------------------------- sepals / bracts
bracts = []
for k in range(14):
    NB = 260
    u = rng.random(NB) ** 0.9
    v = rng.uniform(-1, 1, NB)
    prof = np.sin(np.pi * np.minimum(u, 1) ** 0.5) ** 0.8
    col = np.stack([lerp(45, 130, u), lerp(110, 190, u), lerp(40, 70, u)], 1) * (0.8 + 0.4 * rng.random((NB, 1)))
    bracts.append(dict(phi=k * 2 * math.pi / 14 + rng.normal(0, 0.05), u=u, v=v, prof=prof, col=col,
                       Lj=1 + rng.normal(0, 0.1)))

# ---------------------------------------------------------------- stem
NS = 4200
st_s = rng.random(NS)
st_dx = rng.normal(0, 1, NS) * (5.0 * S) * (1 - 0.35 * st_s)
st_col = np.stack([lerp(40, 105, st_s), lerp(110, 175, st_s), lerp(35, 60, st_s)], axis=1)
st_col *= (0.8 + 0.4 * rng.random((NS, 1)))
# tiny pale hairs
hair = rng.random(NS) < 0.08
st_col[hair] = (190, 215, 150)

# ---------------------------------------------------------------- leaves (big, heart-shaped, drooping)
leaves = []
for i, (s0, Lf, side) in enumerate([(0.08, 230, 1), (0.22, 215, -1), (0.38, 185, 1), (0.54, 150, -1)]):
    n = 1500
    u = rng.random(n) ** 0.9
    v = rng.uniform(-1, 1, n)
    prof = np.sin(np.pi * u ** 0.6) ** 0.9
    col = np.stack([lerp(35, 120, u), lerp(120, 200, u), lerp(35, 70, u)], axis=1)
    col[np.abs(v) < 0.06] = (175, 220, 120)
    veins = (np.abs(np.sin(v * 9 + u * 6)) < 0.06) & (np.abs(v) >= 0.06)
    col[veins] *= 1.3
    col *= (0.8 + 0.4 * rng.random((n, 1)))
    leaves.append(dict(s0=s0, L=Lf * S, side=side, u=u, v=v, prof=prof, col=col))

# ---------------------------------------------------------------- ground
NG = 5000
so_dx = rng.uniform(-340, 340, NG) * S
mound = (1 - (so_dx / (340 * S)) ** 2) * 55 * S
so_y = gy - mound * rng.random(NG) ** 0.5 + rng.normal(0, 1.5, NG)
so_col = np.stack([lerp(70, 130, rng.random(NG)), lerp(50, 90, rng.random(NG)), lerp(30, 60, rng.random(NG))], axis=1)

# ---------------------------------------------------------------- ambience
ND = 450
d_x = rng.random(ND) * W; d_y = rng.random(ND) * H
d_sp = rng.uniform(6, 22, ND) * S; d_ph = rng.random(ND) * 6.28; d_f = rng.uniform(1, 4, ND)

ang_ring = rng.random(1100) * 6.28
ang_c = [rng.random(260) * 6.28 for _ in range(6)]

NF = 140
f_off = rng.random(NF); f_ph = rng.random(NF) * 6.28
f_dr = rng.uniform(-80, 80, NF) * S; f_sp = rng.uniform(0.05, 0.12, NF)


def stem_x(s, t):
    sway = 10 * S * math.sin(0.9 * t)
    return gx + 24 * S * np.sin(2.2 * s) + sway * s ** 2


def stem_y(s):
    return gy - s * HS


def render(t, buf):
    P, Zs, C = [], [], []

    def add(x, y, z, col):
        P.append(np.stack([x, y], 1)); Zs.append(np.broadcast_to(z, x.shape).astype(float)); C.append(col)

    g = smooth(t / T_STEM)
    e = smooth((t - T_B0) / (T_B1 - T_B0))
    rev = float(smooth((t - T_STEM + 0.3) / 1.6))

    hx, hy = float(stem_x(1.0, t)), float(stem_y(1.0))

    # twinkling warm dust
    tw = 0.35 + 0.65 * (np.sin(t * d_f + d_ph) > 0.2)
    yy = (d_y - t * d_sp) % H
    add(d_x, yy, -1000, np.stack([255 * tw, 225 * tw, 150 * tw], 1) * 0.55)

    # golden halo rings
    ha = float(smooth((t - T_B0 + 1.5) / 4.0)) * 0.9
    if ha > 0.01:
        cx0, cy0 = hx, hy
        R = 330 * S
        rot = t * 0.12
        a = ang_ring + rot
        add(cx0 + R * np.cos(a), cy0 + R * np.sin(a), -900,
            np.broadcast_to(np.array([255, 205, 70]) * ha * 0.7, (len(a), 3)))
        for k, ac in enumerate(ang_c):
            ca = rot * 1.3 + k * math.pi / 3
            ox, oy = cx0 + R * math.cos(ca), cy0 + R * math.sin(ca)
            a = ac + rot
            add(ox + R * 0.5 * np.cos(a), oy + R * 0.5 * np.sin(a), -900,
                np.broadcast_to(np.array([255, 170, 40]) * ha * 0.4, (len(a), 3)))

    add(so_dx + gx, so_y, -500, so_col * 0.8)

    # stem
    m = st_s <= g * 0.82
    if m.any():
        s = st_s[m]
        add(stem_x(s, t) + st_dx[m], stem_y(s), -300, st_col[m])

    # leaves
    for lf in leaves:
        lg = float(np.clip((g - lf['s0']) * 2.5, 0, 1))
        if lg <= 0.01:
            continue
        L = lf['L'] * lg
        us, r, h = midrib(L, 0.95, 1.25)
        u, v = lf['u'], lf['v']
        rr, hh = np.interp(u, us, r), np.interp(u, us, h)
        wid = 34 * S * lf['prof'] * lg
        bx, by = float(stem_x(lf['s0'], t)), float(stem_y(lf['s0']))
        sway = math.sin(t * 1.2 + lf['s0'] * 5) * 0.03
        x = bx + lf['side'] * (rr + v * wid * 0.35) + sway * hh * lf['side']
        y = by - hh + v * wid
        add(x, y, -90, lf['col'])

    # ------------------------------------------------------------ flower head
    if rev > 0.01:
        ya = 0.35 * math.sin(0.45 * t) + 0.18          # slow yaw
        pt = lerp(0.55, 0.20, e) + 0.04 * math.sin(0.7 * t)   # nodding pitch
        cy_, sy_ = math.cos(ya), math.sin(ya)
        cp_, sp_ = math.cos(pt), math.sin(pt)
        sway_t = math.sin(t * 0.8) * 0.02

        def proj(a, b, c):
            xp = a * cy_ + c * sy_
            zp = -a * sy_ + c * cy_
            yv = b * cp_ - zp * sp_
            zd = zp * cp_ + b * sp_
            return hx + xp + sway_t * yv, hy - yv, zd

        grow = (0.35 + 0.65 * rev)

        # bracts (green sepals behind / hugging the bud)
        b_ang = lerp(1.25, -0.35, e)
        for br in bracts:
            Lb = 125 * S * grow * br['Lj'] * (0.9 + 0.2 * e)
            u, v, pr = br['u'], br['v'], br['prof']
            r0 = RD * 0.55 * grow
            r = r0 + Lb * u * math.cos(b_ang)
            c = Lb * u * math.sin(b_ang) - 14 * S - 20 * S * (u ** 2) * e
            wid = 17 * S * pr * grow
            ph = br['phi']
            a = r * math.cos(ph) - v * wid * math.sin(ph)
            b = r * math.sin(ph) + v * wid * math.cos(ph)
            x, y, z = proj(a, b, c)
            add(x, y, z - 6, br['col'])

        # petals (two rings, back ring drawn first by z)
        for rg in rings:
            ring = rg['ring']
            for p in rg['petals']:
                Ls = p['L'] * p['Lj'] * (0.5 + 0.5 * e) * grow
                ang = lerp(1.30, 0.04 + ring * 0.10, e) + p['aj'] * e
                droop = 0.30 * e * (1 + 0.5 * ring)
                pu, pv = p['pu'], p['pv']
                u, v, pr = pu, pv, p['prof']
                mk = pu <= rev
                u, v, pr = u[mk], v[mk], pr[mk]
                r0 = RD * 0.82 * (0.6 + 0.4 * e) * grow
                r = r0 + Ls * u * math.cos(ang)
                c = Ls * u * math.sin(ang) - droop * (u ** 2) * Ls * 0.6 - ring * 6 * S
                wid = p['Wm'] * p['Wj'] * (0.7 + 0.3 * e) * pr * grow
                c = c + (v ** 2) * wid * 0.25 * (1 - e) + p['twist'] * v * wid * 0.4 * e
                ph = p['phi']
                a = r * math.cos(ph) - v * wid * math.sin(ph)
                b = r * math.sin(ph) + v * wid * math.cos(ph)
                x, y, z = proj(a, b, c)
                zs = np.clip(z / (RD * 2.5) * 0.5 + 0.8, 0.6, 1.15)
                col = p['base'][mk].copy()
                # bud: petals are paler/greener before opening
                tint = ((1 - e) * np.clip(u * 1.2, 0, 1) * 0.35)[:, None]
                col = col * (1 - tint) + np.array([150, 190, 60]) * tint
                add(x, y, z, col * zs[:, None])

        # seed disc (phyllotaxis)
        if e > 0.04:
            da = float(smooth((e - 0.04) / 0.3))
            rd = RD * (0.55 + 0.45 * e) * grow * da
            rr = sd_r * rd
            th = sd_th + t * 0.02
            a = rr * np.cos(th) + sd_jit[:, 0] * rd
            b = rr * np.sin(th) + sd_jit[:, 1] * rd
            c = rd * 0.20 * (1 - sd_r ** 2) + rd * 0.06
            x, y, z = proj(a, b, c)
            add(x, y, z + 10, sd_col * (0.6 + 0.4 * da))

            # glowing pollen florets ring on the disc rim as it opens
            if e > 0.5:
                pa = float(smooth((e - 0.5) / 0.4))
                rr2 = rd * (0.82 + 0.1 * rng.random(160))
                th2 = rng.random(160) * 6.28
                x2, y2, z2 = proj(rr2 * np.cos(th2), rr2 * np.sin(th2), rd * 0.10)
                pc = np.broadcast_to(np.array([255, 215, 80]) * pa, (160, 3)).astype(float) * (0.7 + 0.5 * rng.random((160, 1)))
                add(x2, y2, z2 + 12, pc)

    # drifting pollen / falling petals
    if e > 0.6:
        fa = float(smooth((e - 0.6) / 0.4))
        q = (t * f_sp + f_off) % 1.0
        fx = hx + f_dr * q + np.sin(q * 7 + f_ph) * 25 * S
        fy = (hy - 20 * S) + q * (gy - hy + 20 * S)
        fade = (1 - q) * fa
        pc = np.where((f_ph > 3.1)[:, None], np.array([255, 215, 70]), np.array([255, 170, 30])) * fade[:, None]
        add(fx, fy, 300, pc)

    x = np.concatenate([p[:, 0] for p in P]); y = np.concatenate([p[:, 1] for p in P])
    z = np.concatenate(Zs); c = np.concatenate(C)
    o = np.argsort(z, kind='stable')
    x, y, c = x[o], y[o], np.clip(c[o], 0, 255).astype(np.uint8)
    ix, iy = x.astype(int), y.astype(int)
    ok = (ix >= 0) & (ix < W - 2) & (iy >= 0) & (iy < H - 2)
    ix, iy, c = ix[ok], iy[ok], c[ok]
    buf[:] = BG
    buf[ix, iy] = c
    buf[ix + 1, iy] = c
    buf[ix, iy + 1] = c


def glow(screen):
    small = pygame.transform.smoothscale(screen, (W // 10, H // 10))
    big = pygame.transform.smoothscale(small, (W, H))
    screen.blit(big, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


def main():
    pygame.init()

    if len(sys.argv) >= 4 and sys.argv[1] == '--frame':
        os.environ['SDL_VIDEODRIVER'] = 'dummy'
        pygame.display.init()
        screen = pygame.display.set_mode((W, H))
        buf = np.zeros((W, H, 3), np.uint8)
        render(float(sys.argv[2]), buf)
        pygame.surfarray.blit_array(screen, buf)
        glow(screen)
        pygame.image.save(screen, sys.argv[3])
        return
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Pointillism Sunflower")
    clock = pygame.time.Clock()
    buf = np.zeros((W, H, 3), np.uint8)
    t, paused = 0.0, False
    while True:
        dt = clock.tick(FPS) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                pygame.quit(); return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_r: t = 0.0
                if ev.key == pygame.K_SPACE: paused = not paused
        if not paused:
            t += dt
            if LOOP_AT and t > LOOP_AT: t = 0.0
        render(t, buf)
        pygame.surfarray.blit_array(screen, buf)
        glow(screen)
        pygame.display.flip()


if __name__ == "__main__":
    main()

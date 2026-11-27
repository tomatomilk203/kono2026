"""ダイパンロンパ サイト用のオリジナル BGM と効果音を合成するスクリプト。

既存曲（ダンガンロンパ公式など）の音源やメロディは一切使っていない。
作曲・音色はすべてこのファイル内のコードで生成する。

使い方:  python3 daipanronpa/tools/make_audio.py
出力:    daipanronpa/media/audio/*.mp3 と loops.json（ループ位置）
必要:    numpy, scipy, ffmpeg (libmp3lame)
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy import signal as ss
from scipy.io import wavfile

SR = 44100
RNG = np.random.default_rng(2027)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'media', 'audio')

# ---------------------------------------------------------------- 基本部品
def mtof(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=float) - 69) / 12)


def t_of(n):
    return np.arange(n) / SR


def polyblep(t, dt):
    out = np.zeros_like(t)
    m = t < dt
    x = t[m] / dt[m]
    out[m] = x + x - x * x - 1
    m2 = t > 1 - dt
    x = (t[m2] - 1) / dt[m2]
    out[m2] = x * x + x + x + 1
    return out


def saw(freq, n, phase0=None):
    f = np.broadcast_to(np.asarray(freq, dtype=float), (n,)).copy()
    dt = f / SR
    ph = (np.cumsum(dt) + (RNG.random() if phase0 is None else phase0)) % 1.0
    return 2 * ph - 1 - polyblep(ph, dt)


def square(freq, n, width=0.5):
    f = np.broadcast_to(np.asarray(freq, dtype=float), (n,)).copy()
    dt = f / SR
    ph = (np.cumsum(dt) + RNG.random()) % 1.0
    a = 2 * ph - 1 - polyblep(ph, dt)
    ph2 = (ph + width) % 1.0
    b = 2 * ph2 - 1 - polyblep(ph2, dt)
    return (a - b) * 0.5


def sine(freq, n, phase0=0.0):
    f = np.broadcast_to(np.asarray(freq, dtype=float), (n,)).copy()
    return np.sin(2 * np.pi * (np.cumsum(f) / SR) + phase0)


def noise(n):
    return RNG.uniform(-1, 1, n)


def lp(x, fc, order=2):
    sos = ss.butter(order, min(fc, SR * 0.45), 'low', fs=SR, output='sos')
    return ss.sosfilt(sos, x)


def hp(x, fc, order=2):
    sos = ss.butter(order, fc, 'high', fs=SR, output='sos')
    return ss.sosfilt(sos, x)


def bp(x, lo, hi, order=2):
    sos = ss.butter(order, [lo, min(hi, SR * 0.45)], 'band', fs=SR, output='sos')
    return ss.sosfilt(sos, x)


def adsr(n, a=0.005, d=0.1, s=0.7, r=0.08, gate=None):
    """gate 秒で離鍵、その後 r 秒で減衰。n はリリース込みの長さ。"""
    t = t_of(n)
    gate = n / SR - r if gate is None else gate
    e = np.where(t < a, t / max(a, 1e-6), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-6)))
    rel = t >= gate
    if rel.any():
        g0 = e[np.argmax(rel)] if rel.any() else s
        e[rel] = g0 * np.exp(-(t[rel] - gate) / max(r / 4, 1e-6))
    return e


def expdec(n, tau, a=0.002):
    t = t_of(n)
    return np.minimum(t / a, 1.0) * np.exp(-t / tau)


def pan(x, p):
    """p: -1(左)〜1(右)。等パワー。"""
    th = (p + 1) * np.pi / 4
    return np.stack([x * np.cos(th), x * np.sin(th)], axis=1)


def add(buf, x, start):
    s = int(round(start * SR))
    if s >= len(buf):
        return
    e = min(len(buf), s + len(x))
    buf[s:e] += x[: e - s]


def reverb_ir(seconds=1.6, tone=5000, seed=1):
    r = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = t_of(n)
    env = np.exp(-t / (seconds / 6.5))
    ir = np.stack([r.standard_normal(n) * env, r.standard_normal(n) * env], axis=1)
    ir = np.stack([lp(ir[:, 0], tone), lp(ir[:, 1], tone)], axis=1)
    ir[: int(0.012 * SR)] *= np.linspace(0, 1, int(0.012 * SR))[:, None]
    return ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))


def reverb(st, seconds=1.6, mix=0.25, tone=5000, seed=1):
    ir = reverb_ir(seconds, tone, seed)
    wet = np.stack([ss.fftconvolve(st[:, c], ir[:, c])[: len(st)] for c in range(2)], axis=1)
    return st + wet * mix


def delay(st, t, fb=0.35, mix=0.3, n=5, pingpong=True):
    out = st.copy()
    d = int(t * SR)
    g = mix
    for k in range(1, n + 1):
        sh = np.zeros_like(st)
        if d * k < len(st):
            sh[d * k:] = st[: len(st) - d * k]
        if pingpong and k % 2 == 1:
            sh = sh[:, ::-1]
        out += sh * g
        g *= fb
    return out


def norm_rms(x, db):
    r = np.sqrt(np.mean(x ** 2)) + 1e-12
    return x * (10 ** (db / 20) / r)


def fold(x, ln):
    """ループ長 ln で末尾の余韻を先頭へ重ね、完全に周期的なバッファにする"""
    out = x[:ln].copy()
    k = ln
    while k < len(x):
        seg = x[k:k + ln]
        out[:len(seg)] += seg
        k += ln
    return out


def circ(fx, x):
    """エフェクトを周期信号として掛ける（3周つないで真ん中だけ使う）"""
    y = fx(np.concatenate([x, x, x]))
    return y[len(x):2 * len(x)]


def master(st, peak_db=-1.0, drive=1.15):
    st = np.tanh(st * drive) / np.tanh(drive)
    return st * (10 ** (peak_db / 20) / (np.abs(st).max() + 1e-12))


def write_mp3(st, path, kbps=160):
    with tempfile.TemporaryDirectory() as td:
        wav = os.path.join(td, 'x.wav')
        wavfile.write(wav, SR, (np.clip(st, -1, 1) * 32767).astype(np.int16))
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', wav, '-c:a', 'libmp3lame', '-b:a', f'{kbps}k', path], check=True)


# ---------------------------------------------------------------- 楽器
def kick(dur=0.32, f0=125, f1=44, tau=0.17):
    n = int(dur * SR)
    t = t_of(n)
    f = f1 + (f0 - f1) * np.exp(-t / 0.035)
    x = sine(f, n) * expdec(n, tau, 0.001)
    click = hp(noise(n), 2500) * expdec(n, 0.004)
    return x + click * 0.35


def snare(dur=0.25, tone=190):
    n = int(dur * SR)
    body = sine(tone * (1 + 0.6 * np.exp(-t_of(n) / 0.01)), n) * expdec(n, 0.05)
    nz = bp(noise(n), 1200, 9000) * expdec(n, 0.07)
    return body * 0.55 + nz


def clap(dur=0.3):
    n = int(dur * SR)
    nz = bp(noise(n), 900, 6000)
    e = np.zeros(n)
    for k, o in enumerate([0, 0.011, 0.022]):
        s = int(o * SR)
        e[s:] += expdec(n - s, 0.006 if k < 2 else 0.09)
    return nz * e


def hat(open_=False):
    dur = 0.28 if open_ else 0.05
    n = int(dur * SR)
    metal = sum(square(f, n) for f in [3140, 4210, 5330, 6870, 8100])
    x = hp(metal * 0.3 + noise(n), 7000)
    return x * expdec(n, 0.09 if open_ else 0.014)


def crash(dur=1.8):
    n = int(dur * SR)
    return hp(noise(n), 4500) * expdec(n, 0.55)


def tom(f=160, dur=0.35):
    n = int(dur * SR)
    t = t_of(n)
    return sine(f * (1 + 0.5 * np.exp(-t / 0.03)), n) * expdec(n, 0.12)


def ep(m, dur, vel=1.0):
    """エレピ（FM）"""
    n = int((dur + 0.45) * SR)
    f = mtof(m)
    t = t_of(n)
    idx = 0.25 + 2.2 * np.exp(-t / 0.12)
    mod = np.sin(2 * np.pi * f * t) * idx
    car = np.sin(2 * np.pi * f * t + mod)
    tine = np.sin(2 * np.pi * f * 14 * t) * np.exp(-t / 0.02) * 0.08
    env = adsr(n, 0.002, 0.55, 0.35, 0.3, gate=dur)
    return (car + tine) * env * vel * (1 + 0.08 * np.sin(2 * np.pi * 4.5 * t))


def marimba(m, dur=0.4, vel=1.0):
    n = int((dur + 0.1) * SR)
    f = mtof(m)
    x = sine(f, n) * expdec(n, 0.22) + sine(f * 3.93, n) * expdec(n, 0.03) * 0.35 + sine(f * 9.2, n) * expdec(n, 0.008) * 0.15
    return x * vel


def bass(m, dur, vel=1.0):
    n = int((dur + 0.06) * SR)
    f = mtof(m)
    raw = saw(f, n) * 0.7 + sine(f / 2, n) * 0.0 + sine(f, n) * 0.5
    bright = lp(raw, 1800)
    dark = lp(raw, 420)
    w = np.exp(-t_of(n) / 0.06)
    x = bright * w + dark * (1 - w)
    return x * adsr(n, 0.003, 0.25, 0.55, 0.05, gate=dur) * vel


def lead(m, dur, vel=1.0, bright=3800):
    n = int((dur + 0.12) * SR)
    f = mtof(m)
    t = t_of(n)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.12) / 0.2, 0, 1)
    raw = saw(f * vib, n) * 0.5 + square(f * vib * 1.003, n, 0.42) * 0.5
    return lp(raw, bright) * adsr(n, 0.006, 0.12, 0.75, 0.1, gate=dur) * vel


def brass(m, dur, vel=1.0):
    n = int((dur + 0.15) * SR)
    f = mtof(m)
    t = t_of(n)
    raw = sum(saw(f * d, n) for d in (0.995, 1.0, 1.006)) / 3
    cut = 900 + 2600 * np.clip(t / 0.05, 0, 1)
    x = lp(raw, 3400) * 0.6 + lp(raw, 1200) * 0.4
    return x * adsr(n, 0.02, 0.2, 0.8, 0.12, gate=dur) * vel * (cut / cut.max())


def strings_stab(m, dur=0.13, vel=1.0):
    n = int((dur + 0.12) * SR)
    f = mtof(m)
    raw = sum(saw(f * d, n) for d in (0.993, 1.0, 1.008)) / 3
    return lp(raw, 4200) * adsr(n, 0.004, 0.08, 0.5, 0.08, gate=dur) * vel


def pad(m, dur, vel=1.0):
    n = int((dur + 0.6) * SR)
    f = mtof(m)
    raw = sum(saw(f * d, n) for d in (0.99, 1.0, 1.011)) / 3
    return lp(raw, 1600) * adsr(n, 0.35, 0.5, 0.8, 0.5, gate=dur) * vel


def pluck(m, dur=0.12, vel=1.0):
    n = int((dur + 0.15) * SR)
    f = mtof(m)
    raw = square(f, n, 0.3)
    w = np.exp(-t_of(n) / 0.05)
    return (lp(raw, 5000) * w + lp(raw, 1200) * (1 - w)) * expdec(n, 0.11) * vel


# ---------------------------------------------------------------- 和音
PC = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'G': 7, 'Ab': 8, 'A': 9, 'Bb': 10, 'B': 11}
Q = {'maj7': [0, 4, 7, 11], 'm7': [0, 3, 7, 10], '7': [0, 4, 7, 10], 'm6': [0, 3, 7, 9], 'm': [0, 3, 7], 'M': [0, 4, 7]}


def voicing(root, q, lo=52, hi=67):
    pcs = [(PC[root] + i) % 12 for i in Q[q]]
    return sorted(m for m in range(lo, hi + 1) if m % 12 in pcs)


def bass_root(root, lo=31, hi=42):
    m = 36 + PC[root]
    return m if m <= hi else m - 12


def chord_at(chords, pos):
    cur = chords[0]
    for c in chords:
        if c[0] <= pos:
            cur = c
    return cur


def below_harmony(note, root, q):
    pcs = [(PC[root] + i) % 12 for i in Q[q]]
    for m in range(note - 3, note - 10, -1):
        if m % 12 in pcs:
            return m
    return note - 4


# ---------------------------------------------------------------- 曲1：島の日常（ファンク寄りの明るい曲、ちょっとだけ不穏）
def song_island():
    bpm = 112
    s16 = 60 / bpm / 4
    bars = 16
    L = bars * 16 * s16
    reps = 1
    ln = int(round(L * SR))
    n = ln + int(3 * SR)
    stems = {k: np.zeros((n, 2)) for k in ['kick', 'snare', 'hat', 'bass', 'ep', 'lead', 'mar', 'harm']}

    prog = [
        [(0, 'F', 'maj7')], [(0, 'E', 'm7'), (8, 'A', '7')], [(0, 'D', 'm7')], [(0, 'C', 'm7'), (8, 'F', '7')],
        [(0, 'Bb', 'maj7')], [(0, 'Bb', 'm6')], [(0, 'A', 'm7'), (8, 'D', '7')], [(0, 'G', 'm7'), (8, 'C', '7')],
    ] * 2
    mel8 = [
        [(0, 2, 72), (2, 2, 69), (4, 3, 76), (8, 2, 74), (10, 2, 72), (12, 4, 69)],
        [(0, 2, 74), (2, 2, 76), (4, 2, 79), (6, 2, 76), (8, 3, 73), (11, 1, 74), (12, 4, 76)],
        [(0, 4, 77), (4, 2, 76), (6, 2, 74), (8, 4, 69), (12, 2, 72), (14, 2, 74)],
        [(0, 2, 75), (2, 2, 74), (4, 4, 72), (8, 2, 69), (10, 2, 72), (12, 4, 75)],
        [(0, 3, 74), (3, 1, 77), (4, 4, 81), (8, 2, 79), (10, 2, 77), (12, 4, 74)],
        [(0, 4, 73), (4, 2, 77), (6, 2, 73), (8, 8, 72)],
        [(0, 2, 76), (2, 2, 72), (4, 4, 69), (8, 2, 78), (10, 2, 76), (12, 4, 74)],
        [(0, 2, 70), (2, 2, 74), (4, 2, 77), (6, 2, 74), (8, 3, 76), (11, 1, 77), (12, 4, 79)],
    ]
    K, S, H, HO = kick(), snare(), hat(), hat(True)
    comp = [(0, 3, 0.95), (6, 2, 0.7), (10, 2, 0.75), (14, 2, 0.6)]
    bpat_full = [(0, 3, 0), (3, 1, 12), (4, 2, 7), (7, 1, 0), (8, 3, 0), (11, 1, 12), (12, 2, 10), (14, 2, 7)]
    bpat_half = [(0, 3, 0), (3, 1, 12), (4, 2, 7), (6, 2, 12)]
    for rep in range(reps):
        for b in range(bars):
            t0 = rep * L + b * 16 * s16
            secB = b >= 8
            # drums
            for p in [0, 7, 10] + ([14] if secB else []):
                add(stems['kick'], pan(K, 0), t0 + p * s16)
            for p, v in [(4, 1.0), (12, 1.0), (15, 0.25)]:
                add(stems['snare'], pan(S * v, 0.05), t0 + p * s16)
            for p in range(16):
                if secB and p == 14:
                    add(stems['hat'], pan(HO * 0.8, 0.3), t0 + p * s16)
                    continue
                v = 0.9 if p % 4 == 2 else (0.6 if p % 2 == 0 else 0.35)
                add(stems['hat'], pan(H * v, 0.3), t0 + p * s16)
            # chords / bass
            chords = prog[b]
            for ci, (pos, root, q) in enumerate(chords):
                span = 16 if len(chords) == 1 else 8
                for cp, cl, v in comp:
                    if cp >= span:
                        continue
                    for k, m in enumerate(voicing(root, q)):
                        add(stems['ep'], pan(ep(m, cl * s16 * 0.95, v), -0.25 + 0.15 * k), t0 + (pos + cp) * s16 + k * 0.004)
                br = bass_root(root)
                for bp_, bl, iv in (bpat_full if span == 16 else bpat_half):
                    add(stems['bass'], pan(bass(br + iv, bl * s16 * 0.9), 0), t0 + (pos + bp_) * s16)
                if secB:
                    vs = voicing(root, q, 64, 84)
                    for k in range(span // 2):
                        m = vs[(k if k < len(vs) else len(vs) - 1 - (k - len(vs)) % len(vs)) % len(vs)]
                        add(stems['mar'], pan(marimba(m, 0.3, 0.8), 0.45), t0 + (pos + k * 2) * s16)
            # melody
            for p, l, m in mel8[b % 8]:
                mm = m + (12 if (secB and b in (8, 9)) else 0)
                add(stems['lead'], pan(lead(mm, l * s16 * 0.92), -0.05), t0 + p * s16)
                if secB:
                    root, q = chord_at(prog[b], p)[1:]
                    add(stems['harm'], pan(lead(below_harmony(mm, root, q), l * s16 * 0.92, 0.8, 2600), 0.25), t0 + p * s16)
    lvl = {'kick': -19, 'snare': -24, 'hat': -33, 'bass': -20.5, 'ep': -25, 'lead': -23, 'mar': -30, 'harm': -29}
    stems = {k: norm_rms(fold(x, ln), lvl[k]) for k, x in stems.items()}
    mix = np.zeros((ln, 2))
    for k, x in stems.items():
        if k == 'lead':
            x = circ(lambda y: delay(y, s16 * 3, 0.35, 0.28), x)
        mix += x
    send = stems['ep'] + stems['lead'] + stems['snare'] * 0.5
    mix += circ(lambda y: reverb(y, 1.6, 0.35, 5000, 3) - y, send)
    return master(mix, -1.0, 1.2), ln


# ---------------------------------------------------------------- 曲2：模擬学級裁判（緊張感のある四つ打ち）
def song_trial():
    bpm = 140
    s16 = 60 / bpm / 4
    bars = 16
    L = bars * 16 * s16
    reps = 1
    ln = int(round(L * SR))
    n = ln + int(3 * SR)
    stems = {k: np.zeros((n, 2)) for k in ['kick', 'clap', 'hat', 'bass', 'stab', 'arp', 'lead', 'pad', 'fx']}
    prog = [('D', 'm'), ('D', 'm'), ('Bb', 'M'), ('C', 'M'), ('D', 'm'), ('D', 'm'), ('G', 'm'), ('A', 'M'),
            ('G', 'm'), ('A', 'M'), ('D', 'm'), ('F', 'M'), ('Bb', 'M'), ('C', 'M'), ('G', 'm'), ('A', 'M')]
    melB = [
        [(0, 4, 74), (4, 2, 70), (6, 2, 74), (8, 4, 79), (12, 4, 77)],
        [(0, 6, 76), (6, 2, 73), (8, 4, 76), (12, 4, 81)],
        [(0, 4, 77), (4, 4, 76), (8, 4, 74), (12, 2, 76), (14, 2, 77)],
        [(0, 8, 81), (8, 4, 79), (12, 4, 77)],
        [(0, 4, 77), (4, 2, 74), (6, 2, 77), (8, 4, 82), (12, 4, 81)],
        [(0, 6, 79), (6, 2, 76), (8, 4, 79), (12, 4, 84)],
        [(0, 4, 82), (4, 4, 81), (8, 4, 79), (12, 4, 77)],
        [(0, 8, 76), (8, 4, 73), (12, 4, 69)],
    ]
    K, C, H, HO, CR = kick(0.3, 140, 46, 0.14), clap(), hat(), hat(True), crash()
    for rep in range(reps):
        for b in range(bars):
            t0 = rep * L + b * 16 * s16
            root, q = prog[b]
            secB = b >= 8
            if b in (0, 8):
                add(stems['fx'], pan(CR, 0), t0)
            fill = b in (7, 15)
            for p in (0, 4, 8, 12):
                if fill and p == 12:
                    continue
                add(stems['kick'], pan(K, 0), t0 + p * s16)
            for p in (4, 12):
                if fill and p == 12:
                    continue
                add(stems['clap'], pan(C, 0), t0 + p * s16)
            for p in range(16):
                if p % 4 == 2:
                    add(stems['hat'], pan(HO * 0.7, -0.2), t0 + p * s16)
                elif secB or p % 2 == 1:
                    add(stems['hat'], pan(H * (0.55 if p % 2 else 0.4), 0.25), t0 + p * s16)
            if fill:
                for k, f in enumerate([220, 185, 150, 120]):
                    add(stems['fx'], pan(tom(f), -0.4 + 0.25 * k), t0 + (12 + k) * s16)
            br = bass_root(root, 33, 44)
            for p in range(0, 16, 2):
                iv = 12 if p in (4, 12) else 0
                add(stems['bass'], pan(bass(br + iv, s16 * 1.6), 0), t0 + p * s16)
            vs = voicing(root, q, 60, 74)
            for p in (2, 6, 10, 14):
                for k, m in enumerate(vs[:4]):
                    add(stems['stab'], pan(strings_stab(m, 0.12), -0.35 + 0.23 * k), t0 + p * s16)
            av = voicing(root, q, 70, 88)
            seq = av + av[-2:0:-1]
            for p in range(16):
                add(stems['arp'], pan(pluck(seq[p % len(seq)], 0.1, 0.9 if p % 4 == 0 else 0.65), 0.4 if p % 2 else -0.4), t0 + p * s16)
            if not secB:
                for m in voicing(root, q, 48, 62):
                    add(stems['pad'], pan(pad(m, 16 * s16 * 0.98), 0), t0)
            else:
                for p, l, m in melB[b - 8]:
                    add(stems['lead'], pan(brass(m, l * s16 * 0.95), -0.05), t0 + p * s16)
                    add(stems['lead'], pan(brass(m - 12, l * s16 * 0.95, 0.5), 0.1), t0 + p * s16)
    lvl = {'kick': -17.5, 'clap': -24, 'hat': -32, 'bass': -21, 'stab': -27, 'arp': -30, 'lead': -22.5, 'pad': -31, 'fx': -27}
    # キックに合わせてベースとパッドを少し引っ込める（ダッキング）
    beat = 4 * s16
    tt = np.arange(ln) / SR
    duck = 1 - 0.45 * np.exp(-((tt % beat) / 0.07))
    stems = {k: norm_rms(fold(x, ln), lvl[k]) for k, x in stems.items()}
    mix = np.zeros((ln, 2))
    for k, x in stems.items():
        if k in ('bass', 'pad', 'stab'):
            x = x * duck[:, None]
        if k == 'arp':
            x = circ(lambda y: delay(y, s16 * 3, 0.3, 0.25), x)
        mix += x
    send = stems['lead'] + stems['stab'] + stems['clap'] * 0.6
    mix += circ(lambda y: reverb(y, 1.4, 0.3, 6000, 5) - y, send)
    return master(mix, -1.0, 1.3), ln


# ---------------------------------------------------------------- 効果音
def st(x):
    return np.stack([x, x], axis=1)


def fit(x, dur):
    n = int(dur * SR)
    out = np.zeros(n)
    out[: min(n, len(x))] = x[:n]
    return out


def se_slam():
    d = 0.7
    n = int(d * SR)
    t = t_of(n)
    thump = sine(38 + 80 * np.exp(-t / 0.04), n) * expdec(n, 0.16, 0.001)
    knock = bp(noise(n), 350, 1600) * expdec(n, 0.035)
    rattle = np.zeros(n)
    for _ in range(22):
        s = int(RNG.uniform(0.02, 0.28) * SR)
        k = hp(noise(400), 2500) * expdec(400, 0.002) * RNG.uniform(0.1, 0.4)
        rattle[s:s + 400] += k[: n - s]
    body = sine(150 + 90 * np.exp(-t / 0.02), n) * expdec(n, 0.07)   # スマホのスピーカーでも聞こえる中域の「ドン」
    wood = bp(noise(n), 600, 2600) * expdec(n, 0.05)
    x = thump * 0.9 + body * 0.9 + knock * 1.2 + wood * 0.7 + rattle * 0.6
    return reverb(st(x), 0.45, 0.18, 4000, 7)


def glass_layer(n, count=40, spread=0.6, level=1.0):
    x = np.zeros(n)
    for i in range(count):
        s = int((RNG.random() ** 1.8) * spread * SR)
        f = RNG.uniform(2400, 9500)
        ln = int(RNG.uniform(0.05, 0.3) * SR)
        p = sine(f, ln) * expdec(ln, RNG.uniform(0.02, 0.09)) * RNG.uniform(0.2, 1.0)
        x[s:s + ln] += p[: max(0, n - s)][: ln]
    crackle = hp(noise(n), 3500) * expdec(n, 0.12) * 0.8
    grains = hp(noise(n), 5000) * (RNG.random(n) < 0.004) * 3
    return (x * 0.5 + crackle + lp(grains, 12000) * 0.5) * level


def se_glass():
    n = int(0.8 * SR)
    x = glass_layer(n, 18, 0.25, 0.8) + bp(noise(n), 800, 3000) * expdec(n, 0.02) * 0.6
    return reverb(st(x), 0.8, 0.25, 7000, 9)


def se_break():
    d = 2.4
    n = int(d * SR)
    t = t_of(n)
    impact = sine(36 + 110 * np.exp(-t / 0.05), n) * expdec(n, 0.3, 0.001) + lp(noise(n), 2200) * expdec(n, 0.12) * 0.9
    gl = glass_layer(n, 60, 0.9, 1.0)
    chord = np.zeros(n)
    for m in (62, 65, 69, 76, 50):
        b = brass(m, 0.9, 0.55 if m != 50 else 0.7)
        chord[int(0.03 * SR): int(0.03 * SR) + len(b)] += b[: n - int(0.03 * SR)]
    x = impact * 1.1 + gl * 0.9 + chord * 0.75
    return reverb(st(x), 1.6, 0.3, 6000, 11)


def se_shoot():
    d = 0.7
    n = int(d * SR)
    t = t_of(n)
    crack = hp(noise(n), 900) * expdec(n, 0.03, 0.0005)
    body = sine(55 + 140 * np.exp(-t / 0.02), n) * expdec(n, 0.09)
    zip_ = bp(noise(n), 3000, 9000) * np.exp(-((t - 0.0) / 0.05) ** 2) * 0.5
    x = crack * 1.0 + body * 0.8 + zip_
    s = st(x)
    s = delay(s, 0.085, 0.3, 0.35, 3)
    return reverb(s, 0.9, 0.2, 5000, 13)


def se_wrong():
    n = int(0.75 * SR)
    a = square(330, int(0.17 * SR), 0.5) * adsr(int(0.17 * SR), 0.002, 0.1, 0.8, 0.03)
    b = square(233, int(0.4 * SR), 0.5) * adsr(int(0.4 * SR), 0.002, 0.2, 0.7, 0.1)
    x = np.zeros(n)
    x[: len(a)] += a
    s0 = int(0.19 * SR)
    x[s0: s0 + len(b)] += b
    x = lp(np.tanh(x * 2.2), 3200) * (1 + 0.25 * np.sin(2 * np.pi * 22 * t_of(n)))
    return reverb(st(x), 0.4, 0.12, 4000, 15)


def se_cutin():
    d = 1.1
    n = int(d * SR)
    t = t_of(n)
    sw = noise(n)
    nseg = 24
    out = np.zeros(n)
    edges = np.linspace(0, int(0.38 * SR), nseg + 1).astype(int)
    for i in range(nseg):
        a, b = edges[i], edges[i + 1]
        f = 500 * (12 ** (i / nseg))
        out[a:b] = bp(sw, f, f * 1.8)[a:b]
    out[: edges[-1]] *= np.linspace(0.05, 1, edges[-1]) ** 2
    out[edges[-1]:] *= np.exp(-(t[edges[-1]:] - t[edges[-1]]) / 0.04)
    stab = np.zeros(n)
    s0 = int(0.36 * SR)
    for m in (57, 60, 64, 67, 45):
        b1, b2 = strings_stab(m, 0.22, 0.6), brass(m, 0.2, 0.4)
        b = np.zeros(max(len(b1), len(b2)))
        b[:len(b1)] += b1
        b[:len(b2)] += b2
        stab[s0: s0 + len(b)] += b[: n - s0]
    hit = np.zeros(n)
    kk = kick(0.4, 120, 45, 0.12)
    hit[s0: s0 + len(kk)] += kk[: n - s0]
    x = out * 0.8 + stab * 0.9 + hit * 0.7
    return reverb(st(x), 1.0, 0.25, 6000, 17)


def se_select():
    n = int(0.25 * SR)
    a = sine(1568, n) * expdec(n, 0.025)
    b = np.zeros(n)
    s = int(0.035 * SR)
    b[s:] = sine(2093, n - s) * expdec(n - s, 0.04)
    return reverb(st((a + b) * 0.8), 0.4, 0.15, 8000, 19)


def se_clear():
    d = 2.6
    n = int(d * SR)
    x = np.zeros(n)
    for k, m in enumerate([65, 69, 72, 77]):
        b = brass(m, 0.12, 0.7)
        s = int(k * 0.09 * SR)
        x[s:s + len(b)] += b[: n - s]
    s = int(0.38 * SR)
    for m in (53, 65, 69, 72, 77, 81):
        b = brass(m, 1.2, 0.5)
        x[s:s + len(b)] += b[: n - s]
    kk = kick(0.6, 90, 40, 0.3)
    x[s:s + len(kk)] += kk[: n - s] * 0.8
    gl = glass_layer(n - s, 20, 0.6, 0.3)
    x[s:] += gl
    return reverb(st(x), 1.8, 0.3, 7000, 21)


def se_start():
    d = 2.8
    n = int(d * SR)
    t = t_of(n)
    riser = noise(n) * np.clip(t / 0.7, 0, 1) ** 3 * (t < 0.7)
    riser = bp(riser, 1200, 7000) * 0.6
    s = int(0.7 * SR)
    boom = np.zeros(n)
    m = n - s
    tt = t_of(m)
    boom[s:] = sine(34 + 60 * np.exp(-tt / 0.08), m) * expdec(m, 0.8, 0.002)
    gong = np.zeros(n)
    for r, a in zip([1, 2.32, 3.67, 5.1, 6.9, 8.4], [1, 0.6, 0.45, 0.3, 0.2, 0.12]):
        gong[s:] += sine(146.8 * r, m) * expdec(m, 1.4 / r ** 0.5, 0.003) * a
    x = riser + boom * 1.1 + gong * 0.35
    return reverb(st(x), 2.2, 0.35, 5000, 23)


def finish_se(x, peak_db=-1.0):
    x = x * (10 ** (peak_db / 20) / (np.abs(x).max() + 1e-12))
    fade = int(0.03 * SR)
    x[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return x


def main():
    os.makedirs(OUT, exist_ok=True)
    loops = {}
    for name, fn in [('bgm_island', song_island), ('bgm_trial', song_trial)]:
        cyc, ln = fn()
        L = ln / SR
        x = np.concatenate([cyc, cyc, cyc[:SR]])
        write_mp3(x, os.path.join(OUT, name + '.mp3'), 160)
        a, b = int((L + 0.2) * SR), int((2 * L + 0.2) * SR)
        seam = float(np.abs(x[a:a + 2000] - x[b:b + 2000]).max())
        loops[name] = {'loopStart': round(L + 0.2, 4), 'loopEnd': round(2 * L + 0.2, 4), 'length': round(L, 4)}
        print(f'{name}: loop {L:.3f}s, file {len(x) / SR:.2f}s, seam diff {seam:.6f}, peak {np.abs(x).max():.3f}, rms {20 * np.log10(np.sqrt(np.mean(x ** 2))):.1f} dBFS')
    for name, fn in [('se_slam', se_slam), ('se_glass', se_glass), ('se_break', se_break), ('se_shoot', se_shoot),
                     ('se_wrong', se_wrong), ('se_cutin', se_cutin), ('se_select', se_select), ('se_clear', se_clear), ('se_start', se_start)]:
        x = finish_se(fn())
        write_mp3(x, os.path.join(OUT, name + '.mp3'), 128)
        print(f'{name}: {len(x) / SR:.2f}s')
    with open(os.path.join(OUT, 'loops.json'), 'w') as f:
        json.dump(loops, f, indent=1)
    print(json.dumps(loops))


if __name__ == '__main__':
    sys.exit(main())

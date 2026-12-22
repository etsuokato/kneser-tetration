#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Etsuo Kato
"""Regenerate the seven TikZ definitions in Figure 2, or check an Abel manuscript.

Python 3.9+ and mpmath (tested with 1.3.0). No input data or network required.
  python reproduce_figure_2.py --check abel.tex
  python reproduce_figure_2.py --output figure_2_paths.tex
  python reproduce_figure_2.py --compare
The manuscript embeds the coordinates. The calculations illustrate Section 4.3.
"""

import argparse
from pathlib import Path
import re
import sys
import mpmath as mp


def sample(steps, precision):
    """Compute chord, left and right boundary traces, and the section marker."""
    with mp.workdps(precision):
        # L = Log L in the upper half-plane. At b=e, mu=Log L=L.
        L = -mp.lambertw(-1, -1)
        a, v, q = L.real, L.imag, abs(L)
        if v <= 0 or not mp.almosteq(mp.log(L), L):
            raise ArithmeticError("Unexpected fixed point or logarithm branch")

        def xi(z):
            # For a negative real iterate take the limit of Log from above.
            z = mp.mpc(z)
            diff = z - L
            alpha = mp.arg(diff)
            for _ in range(steps):
                if z == 0:
                    raise ValueError("The trace is undefined at this real orbit point")
                z = mp.log(z)
                nxt = z - L
                turn = mp.arg(nxt / diff)
                if not -mp.pi < turn < 0:
                    raise ArithmeticError("Lifted argument left its prescribed branch")
                alpha += turn
                diff = nxt
            # Equation (2.4) with the first-order expansion of B at L.
            log_chi = mp.log(abs(diff)) + 1j * alpha - diff / (2 * (L - 1))
            return steps + log_chi / L

        chord = [xi(a + 1j*v*(1-mp.exp(-mp.mpf("2.6")*j/44))) for j in range(45)]
        # Approach 1 from both sides, without sampling the singular trace at 1.
        factors = [mp.exp(-14*(mp.mpf(j)/84)**2) for j in range(85)]
        left = [xi(1+(a-1)*h) for h in factors]
        right = [xi(1+(q-1)*h) for h in factors]
        Y = mp.mpf("0.55")
        def height(y):
            return xi(a+1j*y).imag - Y
        y0 = mp.findroot(height, (v*mp.mpf("0.75"), v*mp.mpf("0.82")))
        mark = xi(a+1j*y0)
        if not (0 < y0 < v and abs(mark.imag-Y) < mp.mpf("1e-24")):
            raise ArithmeticError("Section marker did not converge")
        if not (left[-1].imag < -1.28 and right[-1].imag < -1.28 and chord[-1].imag > 1.035):
            raise ArithmeticError("Sampled paths do not cover the drawing window")
        if abs((right[0]-left[0])-1) > mp.mpf("1e-12"):
            raise ArithmeticError("The boundary traces fail the unit translation test")
        return dict(chordpath=chord, traceleft=left, traceright=right,
                    chordrev=chord[::-1], tracerev=right[::-1],
                    xmark=[mark], rightchord=[z+1 for z in chord])


def definitions(paths):
    result = []
    for key, values in paths.items():
        if key == "xmark":
            body = f"{float(values[0].real):.6f}"
        else:
            pairs = [f"({float(z.real):.6f},{float(z.imag):.6f})" for z in values]
            body = " --\n".join(" -- ".join(pairs[j:j+4]) for j in range(0,len(pairs),4))
        result.append(r"\def" + "\\" + key + "{" + body + "}")
    return "\n".join(result) + "\n"


def check(tex_path, generated):
    source = tex_path.read_text(encoding="utf-8")
    pattern = r"\\def\\([a-z]+)\{([^{}]+)\}"
    supplied = dict(re.findall(pattern,source))
    expected = dict(re.findall(pattern,generated))
    if len(expected) != 7:
        raise RuntimeError("Seven path definitions expected")
    mismatches = [k for k, v in expected.items() if supplied.get(k,"").split()!=v.split()]
    if mismatches:
        raise SystemExit("Coordinate mismatch: " + ", ".join(mismatches))
    print("All seven Figure 2 definitions match the embedded data.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",type=Path,metavar="MANUSCRIPT.tex")
    parser.add_argument("--output",type=Path,metavar="NEW_FILE.tex")
    parser.add_argument("--compare",action="store_true",help="Repeat at 90 iterations and 80 digits")
    args = parser.parse_args()
    paths = sample(70,55)
    generated = definitions(paths)
    print("w_Y =",mp.nstr(paths["xmark"][0],16),file=sys.stderr)
    if args.compare:
        finer = sample(90,80)
        with mp.workdps(50):
            error = max(abs(z-w) for k in paths for z,w in zip(paths[k],finer[k]))
        print("Largest change at sampled points:",mp.nstr(error,7),file=sys.stderr)
        if generated != definitions(finer):
            raise SystemExit("Six-decimal coordinates differ on refinement")
    if args.check:
        check(args.check,generated)
    if args.output:
        # Never overwrite the manuscript or an existing file.
        with args.output.open("x",encoding="utf-8") as out:
            out.write(generated)
    elif not args.check and not args.compare:
        sys.stdout.write(generated)


if __name__ == "__main__":
    main()

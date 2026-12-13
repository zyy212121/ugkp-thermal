"""Fit the cuttingDeformation law for one particle, substrate and diameter."""
import argparse
import csv
import math
from statistics import fmean
import sys


def fit(pairs, reference_speed):
    """Each tuple contains speed [m/s] and mass yields at 90 and 30 degrees."""
    if not (math.isfinite(reference_speed) and reference_speed > 0):
        raise ValueError("reference speed must be positive")
    if not pairs or not all(math.isfinite(v) and v > 0 for row in pairs for v in row):
        raise ValueError("positive speeds and yields required")
    if any(oblique <= .25 * normal for _, normal, oblique in pairs):
        raise ValueError("cannot identify a positive cutting term from E30 <= E90/4")
    speeds = [v for v, _, _ in pairs]
    if len(set(speeds)) != len(speeds):
        raise ValueError("average repeat measurements at each speed first")
    if not min(speeds) <= reference_speed <= max(speeds):
        raise ValueError("choose a reference speed inside the measured range")
    # At 30 degrees subtract the known deformation before fitting the
    # cutting power. Least squares in log space weights relative errors.
    x = [math.log(v / reference_speed) for v in speeds]
    mean_x = fmean(x)
    xc = [v - mean_x for v in x]
    den = math.fsum(v*v for v in xc)

    def power(values, default):
        if len(x) == 1:
            return values[0], default
        if den == 0:
            raise ValueError("insufficient variation in speeds")
        y = [math.log(v) for v in values]
        mean_y = fmean(y)
        exponent = math.fsum(dx*(v-mean_y) for dx, v in zip(xc, y)) / den
        if not (math.isfinite(exponent) and exponent > 0):
            raise ValueError("nonpositive fitted exponent, check the applicable speed range")
        return math.exp(mean_y - exponent*mean_x), exponent

    normal, p = power([n for _, n, _ in pairs], 2.35)
    cutting, q = power([o - .25*n for _, n, o in pairs], 2.)
    if not normal > 0 or not cutting > 0:
        raise ValueError("unrepresentable fitted yields")
    ratio = .25 + cutting / normal
    if not (math.isfinite(ratio) and ratio > .25):
        raise ValueError("unrepresentable cutting contribution")
    return dict(referenceYield=normal, referenceSpeed=reference_speed,
                velocityExponent=p, cuttingVelocityExponent=q, yieldRatio30=ratio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', help='columns speed_m_s,yield90,yield30 with yields in kg/kg')
    parser.add_argument('--diameter', type=float, required=True, help='reference diameter [m]')
    parser.add_argument('--speed', type=float, required=True, help='reference speed [m/s]')
    args = parser.parse_args()
    if not (math.isfinite(args.diameter) and args.diameter > 0):
        parser.error('positive diameter required')
    try:
        with open(args.csv, newline='', encoding='utf-8-sig') as stream:
            pairs = [(float(r['speed_m_s']), float(r['yield90']), float(r['yield30']))
                     for r in csv.DictReader(stream)]
        values = fit(pairs, args.speed)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))
    if len(pairs) == 1:
        print('Single speed. Velocity exponents remain at solver defaults.', file=sys.stderr)
    print('particleErosion\n{\n    model cuttingDeformation;')
    for name, value in dict(referenceDiameter=args.diameter, **values).items():
        print(f'    {name} {value:.15g};')
    print('}')


if __name__ == '__main__':
    main()

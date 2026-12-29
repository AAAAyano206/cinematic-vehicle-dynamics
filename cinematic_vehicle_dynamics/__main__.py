"""Command line interface for the fixed two-car research case."""

import argparse
import json

from .engine import Config, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="output")
    parser.add_argument("--case", choices=["rollover", "rear"], default="rollover")
    parser.add_argument("--rear-mode", choices=["coupled", "fixed", "off"])
    parser.add_argument("--mild", action="store_true", help="use the lower-energy rear case")
    parser.add_argument("--substeps", type=int, choices=[4, 8, 16, 32], default=4)
    parser.add_argument("--no-curb", action="store_true")
    parser.add_argument("--elastic-feedback", action="store_true")
    parser.add_argument("--roof-mu", type=float, default=0.2)
    parser.add_argument("--roof-yield", type=float, default=27500)
    parser.add_argument("--roof-damping", type=float, default=15000)
    parser.add_argument("--steering-gain", type=float, default=0.38726)
    parser.add_argument(
        "--dataset", action="store_true", help="export 120 Hz states and eight-frame labels"
    )
    parser.add_argument(
        "--video", action="store_true", help="render diagnostic videos via OpenCV and FFmpeg"
    )
    opts = parser.parse_args()
    if opts.case == "rear":
        if (
            opts.dataset
            or opts.video
            or opts.no_curb
            or opts.elastic_feedback
            or any(
                getattr(opts, k) != parser.get_default(k)
                for k in ("substeps", "roof_mu", "roof_yield", "roof_damping", "steering_gain")
            )
        ):
            parser.error("rollover options or --video do not apply to rear impact")
        from .rear import export_rear

        print(
            json.dumps(export_rear(opts.out, opts.rear_mode or "coupled", not opts.mild), indent=2)
        )
        return
    if opts.rear_mode or opts.mild:
        parser.error("rear options need --case rear")
    config = Config(
        substeps=opts.substeps,
        curb=not opts.no_curb,
        roof_mu=opts.roof_mu,
        roof_yield_n=opts.roof_yield,
        roof_damping=opts.roof_damping,
        steering_gain=opts.steering_gain,
        elastic_feedback=opts.elastic_feedback,
    )
    result = simulate(config)
    result.save(opts.out)
    print(json.dumps(result.metrics, indent=2, allow_nan=False))
    if opts.dataset:
        from .dataset import export

        export(result, opts.out)
    if opts.video:
        from .viewer import render

        render(result, opts.out)


if __name__ == "__main__":
    main()

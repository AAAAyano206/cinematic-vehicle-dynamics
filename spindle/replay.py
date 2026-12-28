"""Replay the selected Spindle case and its single-variable control."""
import argparse
import json
from pathlib import Path

from . import solver


def replay(output: Path, kerb_x: float) -> dict:
    """Run the fixed historical configuration, varying only the kerb position."""
    lateral_speed = 6.5
    vault_x = .33 - .50 * (lateral_speed - 3.8)
    xml = solver.scene()
    xml = xml.replace('pos=".33 .2', f'pos="{vault_x} .2')
    xml = xml.replace('5.93 13.4 .135', f'{kerb_x} 13.4 0.16')
    xml = xml.replace('.15 5 .135', '.15 5 0.16')
    xml = xml.replace(
        '<freejoint name="box"/>',
        '<freejoint name="box"/><inertial pos="0 0 -0.6" '
        'mass="8700" diaginertia="7221.0 8961.0 8439.0"/>',
    )
    for initial_x in (-1.6, 3.9):
        xml = xml.replace(
            f'pos="{initial_x} 11 .81"', f'pos="{initial_x - .55} 11.0 .81"'
        )
    return solver.run(xml, vx=lateral_speed, mu=.46, output=output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    active = replay(args.output / "active", 5.96)
    control = replay(args.output / "without-kerb", 30)
    print(json.dumps({"active": active, "without_kerb": control}, indent=2))


if __name__ == "__main__":
    main()

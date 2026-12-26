"""How well is a stiff area found in synthetic ultrasound video?

    pip install "biomedcv[video]"
    python stiff_area.py
"""
import numpy as np

import biomedcv
from biomedcv.synth import make_case
from biomedcv.video import StiffnessMap

EDGE = 16


def main(seeds=range(700, 720)):
    inner = (slice(EDGE, -EDGE), slice(EDGE, -EDGE))
    lines = ["| Strongest press | Noise | AUC | Dice of the outline, mean (lowest) |", "|---|---|---|---|"]
    for pressed in (0.03, 0.01):
        for noise in (20, 10, 5):
            found = []
            for seed in seeds:
                strains = pressed * (0.5 - 0.5 * np.cos(np.linspace(0, 4 * np.pi, 40)))
                case, state = make_case(seed, noise, strains=strains), StiffnessMap()
                for frame in case.frames:
                    relative = state.update(frame)
                found.append((biomedcv.auc(-relative[inner], case.inclusion[inner]),
                              biomedcv.dice(biomedcv.outline(relative), case.inclusion)))
            area, dice = np.array(found).T
            lines.append(f"| {pressed:.0%} | {noise} dB | {area.mean():.2f} | {dice.mean():.2f} ({dice.min():.2f}) |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

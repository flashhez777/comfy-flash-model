#!/usr/bin/env python3
"""Build a consistent cinematic prompt brief for Flash Omni engines."""
from __future__ import annotations
import argparse

STYLE = ("photorealistic cinematic image, physically plausible lighting, natural skin and material response, "
         "filmic highlight roll-off, controlled contrast, nuanced color grade, atmospheric depth, "
         "intentional composition, realistic lens rendering, fine natural detail")
GUIDANCE = {
 "h3": "Describe a coherent audiovisual event: subject identity, action, setting, camera movement, temporal progression, ambient sound and dialogue only when needed.",
 "wan": "Describe one clearly staged continuous shot: subject action, camera path, motion speed, environment movement and a stable visual composition.",
 "sdxl": "Describe one still frame: subject, pose, setting, lens, framing, light direction, depth of field and photographic detail."
}
def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine",choices=sorted(GUIDANCE),required=True)
    p.add_argument("--scene",required=True)
    p.add_argument("--camera",default="cinematic 35mm lens, deliberate camera movement, balanced composition")
    p.add_argument("--lighting",default="motivated practical lighting, soft atmospheric depth, detailed highlights and shadows")
    p.add_argument("--motion",default="natural physically plausible movement")
    p.add_argument("--mood",default="grounded, immersive, dramatic")
    p.add_argument("--negative",default="waxy skin, plastic texture, oversharpening, oversaturated colors, flicker, jitter, warped anatomy, text, watermark")
    a=p.parse_args()
    print(f"FLASH OMNI / {a.engine.upper()} PROMPT\n")
    print(f"SCENE: {a.scene}\nSTYLE: {STYLE}\nCAMERA: {a.camera}\nLIGHTING: {a.lighting}")
    print(f"MOTION: {a.motion}\nMOOD: {a.mood}\nENGINE NOTES: {GUIDANCE[a.engine]}\nNEGATIVE / AVOID: {a.negative}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())

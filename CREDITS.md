# Credits

tex2ldraw's own code is under the [MIT licence](LICENSE). It includes or builds on work by others:

- **LDraw parts library**, by the LDraw.org community, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  `tex2ldraw/data/lego_parts.json` and `flat_parts.json` hold lines and measures from its parts, some of them
  changed. The library itself is not included. Parts made with tex2ldraw refer to its files, and what
  they take over from a part of the library stays under the library's licence. LDraw is a trademark of the
  Estate of James Jessiman.
- **[three.js](https://threejs.org)** r128, MIT, copyright 2010-2021 Three.js Authors
  (`tex2ldraw/ui/static/three.min.js`).
- **[Rebrickable](https://rebrickable.com)**: which LDraw part a LEGO part is
  (`tex2ldraw/data/rebrickable_ldraw.json`), and part names and pictures while the app runs.
- Python packages, each under its own licence: NumPy, SciPy, Pillow, OpenCV, Shapely, mapbox_earcut,
  ONNX Runtime, fontTools, keyring, truststore, pywebview, and PyInstaller for the packaged apps.

LEGO is a trademark of the LEGO Group, which does not sponsor, authorize or endorse tex2ldraw.

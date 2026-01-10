This folder contains the browser-side dependencies for `viz.html` so the viewer can run without loading any libraries from CDNs.

Expected layout (pinned versions):
- `viz_libs/pako/2.1.0/pako.min.js`
- `viz_libs/dat.gui/0.7.7/dat.gui.min.js`
- `viz_libs/three/0.132.2/three.min.js`
- `viz_libs/three/0.132.2/examples/js/controls/OrbitControls.js`
- `viz_libs/three/0.132.2/examples/js/lines/LineSegmentsGeometry.js`
- `viz_libs/three/0.132.2/examples/js/lines/LineGeometry.js`
- `viz_libs/three/0.132.2/examples/js/lines/LineMaterial.js`
- `viz_libs/three/0.132.2/examples/js/lines/LineSegments2.js`
- `viz_libs/three/0.132.2/examples/js/lines/Line2.js`

`tapip3d_viz.py` copies this directory next to the served `index.html` (and next to `--static-html` output) so relative script paths work.

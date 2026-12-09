# World label inspector

A local viewer for `WorldMeshExporter` schema version 2 output. It reads
`manifest.json` and the GLB named by its `scene` field. No conversion, Python world
imports, ORM, or provenance collection is involved. Exported files are never changed.

From the repository root, serve the files with the project's interpreter:

```bash
/home/pmania/venvs/cram-env/bin/python -m http.server 8000 --bind 127.0.0.1
```

Open this URL to inspect the November 4 kitchen export:

<http://localhost:8000/experiments/src/experiments/warsaw/evaluation/world_mesh_viewer/?export=../world_meshes/kitchen_environment_2026-11-04/&label=CounterTop>

For another export, use **Open export folder** and select its directory, or change
the `export` query parameter to a directory served by the same local server.
The optional `label` parameter selects an initial class.
The folder picker reads files locally in the browser; it does not upload them.
The viewer needs HTTP serving for JavaScript modules; double-clicking the HTML
file is not supported. No internet connection is needed after downloading the viewer.

## Inspecting labels

- Search or step through classes. Counts refer to bodies, including those without geometry.
- Enable **Directly labelled**, **Carrying label as context**, or both.
- Direct matches are cyan; context matches are amber. If a body matches both and both
  controls are enabled, cyan takes precedence. Both relations remain listed.
- Highlights use unlit, saturated colours and dark edges. They are drawn over the
  surrounding geometry, so walls cannot wash out or hide a match. Depth between
  highlighted objects is preserved.
- **Hide unrelated objects** isolates the current matches. Otherwise the background
  opacity slider helps reveal objects behind walls.
- Click an object in the scene or list to select it in pink and inspect its direct
  annotations and context annotations, including each annotation's owner name and ID.
  A selected object remains visible even if it does not match the current filter;
  close its details to clear the selection.
- **Fit highlighted** frames the matches; **Show whole world** clears selection,
  restores unrelated objects, and frames the whole scene.

Membership comes exclusively from `direct_semantic_annotation_ids` and
`context_semantic_annotation_ids` in the manifest. Class text in object names is
never parsed. `mesh.npz` and the individual body meshes are not needed because
the GLB provides geometry and the manifest provides the same label mappings.

## Bundled dependency

Three.js 0.180.0 is bundled in `vendor/` under its MIT license (see
`vendor/LICENSE`), from the official npm `three` package. Included files are
`build/three.module.js`, `build/three.core.js`, `OrbitControls.js`, `GLTFLoader.js`,
and `BufferGeometryUtils.js`. The GLTF loader's utility import was adjusted to
the local directory layout. There are no CDN requests or build steps.

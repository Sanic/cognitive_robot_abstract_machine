Current apartment export, 2026-11-07. Includes cabinet1 drawer handles re-aligned to cabinet5/cabinet6 middle and bottom rows after the 50 mm oven cabinet rise. Retains cooktop size/placement, full-depth right waterfall and all previous refinements. Provider: scan_previews.apartment.apartment_world:RefinedApartment. Visuals with collision fallback. 115 bodies, 90 annotations. Open viewer/?export=../ through HTTP.


Viewing this shared export
--------------------------
Extract the archive and change into apartment_refined_2026-11-07/. Run:

    python3 -m http.server 8000 --bind 127.0.0.1

Then open http://localhost:8000/viewer/?export=../ in your browser.
The bundled viewer works without ROS, SemDT, or internet access. Python is used
only to serve the files; another static HTTP server works too.

Contents: scene.glb, manifest.json (body identities and semantic annotations),
labelled mesh.npz, individual body meshes in bodies/, and the bundled viewer/.
This is an exported mesh snapshot; it does not include the source URDF or laser
scan. For inspection or mesh import, no original mesh assets are required.

Latest correction: upper door handle above oven restored to world centre height 1.408 m (down 50 mm), confirmed against dense scan. Cabinet1 itself remains raised; its lower handles remain aligned to cabinet5/cabinet6 rows.

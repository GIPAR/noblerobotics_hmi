# Approved source

Imported from `Menu_de_seleção_3D.html`. SHA-256: `f212252193871c530df106e860aa8c618332a80da11e15bb631ebb372ba3f808`.

The original file is untouched. Its CSS, panorama treatment, 30-degree camera,
studio lighting, planar reflection, platform geometry, model importers,
fitting and circular carousel are reused with Three.js r128. The panorama follows the carousel; a two-platform case receives a distinct
settled background position. The photo is wide (16366 × 3736), not a full
360-degree equirectangular environment or a reconstructed room.

`lab_panorama.jpg` preserves the image data and decoded pixels from
`IMG_5593.jpeg`. Private APP1 (EXIF/XMP), APP13 (IPTC) and COM metadata
was removed on 2026-10-16 without re-encoding or changing quantization, color,
ICC profiles, entropy-coded scans or resolution.
Source: 9,429,737 bytes, SHA-256 `7c3b3d2d8b416bee184ffc0381447bed3a9a4c819651ddc2ecdf3bd0d662f4b6`.
Distributed asset: 9,424,414 bytes, SHA-256 `7923ee0673dd4bbce8bc0d88beb06f67f752202ed8d710901df0aa0719e06f70`.
The HTML's 465 KB embedded preview is not used. The user-supplied original is
untouched; no resizing or AI-generated substitution occurs.
`lab_panorama.jpg.json` records separate source/asset hashes and metadata cleanup.
`tools/panorama_asset.py` repeats the cleanup whenever the prototype is imported.
The transparent planar reflection
uses alpha × 0.50 to keep the silver NARA visible against the photographed floor.

NARA colors come from URDF materials and bypass generic wheel enhancement.
The embedded demo models are omitted; actual registry profiles supply the platforms.

Integration adaptations: role-gated + slot; persistent registration with ROS
fields in the author's placeholder; activation of a selected robot; local
Three.js/font assets; focus trap; parent integration; an empty-carousel guard; cache-versioned assets.
`tools/build_selection_revision.py` versions the iframe and all its local CSS/scripts
before every frontend build; the panorama URL also includes its content hash.

Regenerate base files with `python3 tools/import_selection_prototype.py`.
`integration.js` and `integration.css` are maintained separately.
Third-party Three.js license: `vendor/LICENSE`; Rajdhani: `vendor/Rajdhani-OFL.txt`.

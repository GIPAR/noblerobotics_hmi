---
name: NobleNARA HMI
description: User-pinned panoramic Rajdhani/orange 3D selection alongside the preserved GIPAR login and operation.
colors:
  selection-accent: "#ff5a1f"
  selection-bg: "#eef1f5"
  selection-ink: "#1b2230"
  selection-dim: "#7b8696"
  selection-help: "#526073"
  selection-field-border: "#b4bcc8"
  platform-neutral: "#c3cad4"
  platform-surface: "#fafbfc"
  platform-base: "#1b2330"
  selection-error: "#c0341a"
  white: "#fff"
  control-green: "#18483a"
  muted-green: "#365e50"
  control-border: "#547f70"
  panel-mint: "#f7fcf9"
  operation-mint: "#edf7f2"
  hover-mint: "#e0f4eb"
  focus-green: "#177f63"
  stop-red: "#a62238"
  login-green: "#1ff82a"
typography:
  selection-body:
    fontFamily: "Rajdhani, system-ui, sans-serif"
  selection-display:
    fontFamily: "Rajdhani, system-ui, sans-serif"
    fontSize: "34px"
    fontWeight: 700
    lineHeight: 1.1
    letterSpacing: ".07em"
  selection-display-mobile:
    fontFamily: "Rajdhani, system-ui, sans-serif"
    fontSize: "24px"
    fontWeight: 700
    lineHeight: 1.1
    letterSpacing: ".07em"
  selection-title:
    fontSize: "28px"
    fontWeight: 700
    letterSpacing: ".07em"
  selection-label:
    fontSize: "13px"
    fontWeight: 700
    letterSpacing: ".15em"
  selection-index:
    fontSize: "13px"
    fontWeight: 700
    letterSpacing: ".32em"
  selection-control:
    fontSize: "17px"
    fontWeight: 700
    letterSpacing: ".06em"
  operation-body:
    fontFamily: "Trebuchet MS, Lucida Sans Unicode, Lucida Grande, Lucida Sans, Arial, sans-serif"
  operation-supporting:
    fontSize: "13px"
rounded:
  selection-field: "8px"
  selection-control: "12px"
  selection-drop: "16px"
  selection-dialog: "22px"
  circle: "50%"
  operation-control: "6px"
spacing:
  compact: "8px"
  small: "12px"
  gutter: "16px"
  fields: "18px"
  section: "24px"
components:
  selection-button-primary:
    backgroundColor: "{colors.selection-accent}"
    textColor: "{colors.white}"
    rounded: "{rounded.selection-control}"
    padding: "12px 24px"
    typography: "{typography.selection-control}"
  selection-button-ghost:
    backgroundColor: "transparent"
    textColor: "{colors.selection-dim}"
    rounded: "{rounded.selection-control}"
    padding: "12px 24px"
    typography: "{typography.selection-control}"
  selection-arrow:
    backgroundColor: "rgba(255,255,255,.72)"
    textColor: "{colors.selection-ink}"
    rounded: "{rounded.circle}"
    width: "54px"
    height: "54px"
  selection-field:
    backgroundColor: "{colors.white}"
    textColor: "{colors.selection-ink}"
    rounded: "{rounded.selection-field}"
    padding: "9px 12px"
  selection-drop:
    backgroundColor: "rgba(238,241,245,.6)"
    rounded: "{rounded.selection-drop}"
    padding: "28px 18px"
  selection-dialog:
    backgroundColor: "rgba(255,255,255,.94)"
    rounded: "{rounded.selection-dialog}"
    padding: "26px 26px 22px"
    width: "min(460px,100%)"
  operation-button:
    backgroundColor: "{colors.panel-mint}"
    textColor: "{colors.control-green}"
    rounded: "{rounded.operation-control}"
    padding: "9px 16px"
  operation-button-hover:
    backgroundColor: "{colors.hover-mint}"
  operation-stop:
    backgroundColor: "{colors.stop-red}"
    textColor: "{colors.white}"
    rounded: "{rounded.operation-control}"
    padding: "9px 16px"
  operation-battery:
    backgroundColor: "{colors.operation-mint}"
    textColor: "{colors.control-green}"
    padding: "8px 12px"
    typography: "{typography.operation-supporting}"
---

# Design System: NobleNARA HMI

## Overview

**Creative North Star: "The user's 3D selection in the GIPAR laboratory"**

The selection's visual authority is the complete `~/Downloads/Menu_de_seleção_3D.html`, explicitly chosen by the user on 2026-10-07 to replace the preceding selection composition and kept untouched. Its panoramic treatment, native 30° camera, studio lighting, transparent floor reflection, Rajdhani typography, orange accent, circular platforms, carousel, bottom controls and import modal define this surface. The shipped background preserves the user's full-resolution `IMG_5593.jpeg` image data and identical decoded pixels (16366×3736). Private JPEG metadata was removed on 2026-10-16 without re-encoding; `lab_panorama.jpg` is 9,424,414 bytes, SHA-256 `7923ee0673dd4bbce8bc0d88beb06f67f752202ed8d710901df0aa0719e06f70`. The untouched source is 9,429,737 bytes, SHA-256 `7c3b3d2d8b416bee184ffc0381447bed3a9a4c819651ddc2ecdf3bd0d662f4b6`; `lab_panorama.jpg.json` records the source and asset separately. The embedded preview is not used. The user rejected the reduced photograph and insufficient reflection: rendered mirror alpha is now × .50, and the two-platform NARA/+ carousel receives a distinct 50%–90% backdrop slide. Actual registered robot profiles supply the models; embedded demonstrations are omitted and NARA retains its CAD model and authoritative URDF RGBA materials. These are precise-source repairs within the pinned composition.

Login and operation preserve their existing GIPAR compositions, Trebuchet identity, green/turquoise framing and light/dark treatments. Login retains its original `fotodaporta.jpg`; selection uses the full user-supplied laboratory photograph with the HTML's authored crop and blur. The operation battery strip provides its previously recorded native expandable details and explicit unknown/disconnected states. The documentation HTML, PDF and code map in `docs/interface/` are separate reading artifacts, without HMI navigation or a menu. This record reconciles the panorama/reflection repair with confirmed incumbent decisions in AULO-LLM; this repair changes no camera, battery, login or operation behavior.

**Key Characteristics:**

- Full-screen Rajdhani/orange selection following the user's complete HTML.
- Original circular 3D platforms with the authored 30° camera and studio lighting.
- Full user-supplied laboratory panorama sliding with the carousel, with authored transparent shadows and a visible RGBA reflection.
- Original bottom arrows, robot name, count, dots and interaction hint.
- Administrator registration through the real + platform and original modal.
- Preserved GIPAR login and operation, with documentation outside the HMI.
- Native operation battery disclosure with unknown telemetry kept distinct from disconnection.

## Colors

Selection uses the source's orange against cool pale neutrals; login and operation retain their independent green/turquoise palette.

### Primary

- **Selection Orange:** selected platform rings and glow, index, active position marker, primary import action and selection focus.
- **Operation Focus Green:** the existing visible outline on operation, camera, configuration and map controls.
- **Login Green:** the original login action and its luminous hover treatment, local to the preserved introduction.

### Secondary

- **Stop Red:** the explicit operation stop action.
- **Selection Error:** model import, registry and frame-load feedback, always accompanied by text.

### Neutral

- **Selection Background / Ink / Dim:** the source's foreground ground, primary type and muted modal/control text.
- **Selection Help:** the integration's darker supporting text for form help and the bottom interaction hint.
- **Selection Field Border:** upload and form boundaries, including ROS registration fields.
- **Platform Neutral / Surface / Base:** inactive rings and track, the new source's pale glossy raised discs and dark cylindrical bases.
- **White:** field interiors and primary-action text; the source uses translucent white for arrows and the modal.
- **Control Green / Muted Green:** existing operation labels, connection status and explanatory text.
- **Panel Mint / Operation Mint / Hover Mint / Control Border:** existing operation controls and toolbar, separate from selection.

**The Surface Authority Rule.** Keep orange/Rajdhani within the pinned selection and green/turquoise/Trebuchet within the preserved login and operation. Shared photography does not imply a shared control palette.

**The State Before Decoration Rule.** The orange rings and position marker identify the selected carousel item. Errors and stop feedback include explicit text; color alone does not communicate a robot state.

## Typography

**Display Font — selection:** locally served Rajdhani with system-ui/sans-serif fallbacks; the shipped font assets provide weights 500 and 700.

**Body Font — login and operation:** the inherited Trebuchet MS/Lucida/Arial/sans-serif stack. The existing configuration panel keeps its local Georgia/Times serif declaration; this exception is preserved rather than generalized.

**Character:** Selection retains the source's condensed uppercase names and widely tracked indices and labels. Operation retains the familiar incumbent interface type. These are two established surface identities, not one global type ramp.

### Hierarchy

- **Display:** bold uppercase robot name with the source's tight line height; switches to the recorded mobile role at the selection breakpoint.
- **Title:** bold uppercase import-modal heading; mobile uses the same size as the mobile robot name.
- **Index:** bold orange count or `NOVO`, with the source's wide tracking.
- **Label:** bold uppercase registration labels; the integration uses the recorded label tracking while the original modal label uses wider tracking (.24em).
- **Control:** bold uppercase import actions; form inputs use Rajdhani at the same size with weight 500 and ordinary tracking.
- **Supporting selection:** upload help and errors use 14.5px; form help uses 14–15px; the bottom hint uses 14px on desktop and 12px on mobile.
- **Operation:** inherited body sizing and existing bold robot/status headings; explanatory camera text uses the recorded supporting role.

**The Reference Type Rule.** Preserve the source's Rajdhani sizing, tracking and case in selection; do not inherit the outer React application's Trebuchet into its scene or modal.

## Layout

Selection is a viewport-filling iframe containing a fixed canvas and the source's fixed bottom control group. There is no selection header, registration header action, documentation link or new descriptive footer. The small `Sair` integration action stays at the bottom left on desktop and top left on mobile. The original bottom group uses safe-area padding, two circular arrows and the centered name/count/dots/hint; the name also activates the selected item. Long registered names wrap within the integration's bounded center area.

The new source uses 30° vertical perspective FOV, targeting y=1.05. For viewport aspect ratio a, camera distance is clamp((a < 1 ? 4.6 : 6.6) / (tan(15°) × a), 12.5, 44) scene units; camera height is .15 + .1 × distance. This is the authored composition, with no claim of calibrated photographic perspective. The carousel's track radius (16), angular step (.295 radians), platform top (.22) and cylindrical form remain source geometry. Side items remain visible as context and wrap around the circle.

`lab_panorama.jpg` is the full user photograph identified in Overview, with provenance in `lab_panorama.jpg.json`. It is a flat wide photograph, with no resizing, generated replacement or spherical 360° reprojection. At every viewport its fixed layer keeps the authored `auto 118%` sizing, initial `50% 100%` positioning and `blur(2.2px) brightness(.9) saturate(.95)`. With exactly two platforms, the background's horizontal position is `50 + 20 × (1 - cos(π × pos))`, reaching 50% at the registered NARA and 90% at the administrator +. Other list sizes retain the original sinusoidal formula over the interpolated carousel position; the calculation waits for a nonempty list. The source fade starts with .10 background alpha, becomes transparent at 35%–62%, and reaches .92 at the bottom. At the selection breakpoint (700px), the bottom group reduces its gap from 28px to 16px and the central name and modal title use their mobile sizes. The panorama treatment remains the source's at desktop and mobile.

The original modal remains centered with 16px outer clearance and its recorded maximum width. Registration fills the author's existing field placeholder. It scrolls within a maximum height of `100dvh - 32px`, with contained overscroll. Mobile padding becomes 22px 20px. Fields use the shared field spacing and ROS groups use native details/summary controls.

Operation preserves its 90%-width dashboard and desktop 3:1 main/side grid. At its existing 650px breakpoint, the main view becomes a full-width 4:3 region followed by two side columns, with connection status spanning both. The toolbar stacks and wraps; map containers retain their 210px mobile minimum height and normal page flow.

The operation battery status row has a 44px minimum height and does not shrink in the side column. Its full-width native button grows with content, and values may wrap. The operating side column scrolls vertically with horizontal overflow hidden; battery details expand within the same row instead of being clipped into a viewport-height strip.

Current selection evidence is `.impeccable/review/full-panorama/desktop.png` (1920×1080), `user-1870.png` (1870×940), `mobile.png` (390×844) and `plus-desktop.png` (1920×1080), with `evidence.json` and `reflection-pixels.json` in the same directory. These use persistent `nara-alfa` and the administrator + on the native AMD Radeon RX 9060 XT, without fixture profiles, commands or registration. Those captures predate the metadata cleanup on 2026-10-16. Decoded pixels and JPEG image data were verified identical during cleanup; the HTTP test now checks the repository asset's dimensions, byte count, hash and provenance and has not been rerun for this metadata change; the RGBA mirror is active, WebGL reports error 0 and the capture records no JavaScript errors. `without-reflection.png` is a test-only countercapture, not a product state. Old selection captures including `.impeccable/review/desktop.png` and `panorama-source-*.png` use the reduced preview and serve only as historical composition references; earlier `approved-reference-*` images describe the superseded composition. The 14 browser contracts in `functional.json` and four API tests passed in an earlier cycle and were not rerun in this repair. Earlier `operation-*.png`, `battery-expanded.png`, `operation-user-size.png` (1870×940), `camera-reference.json` and `camera-*-original-mount.png` retain their prior operation/battery/camera evidence. The detector ran once with degraded regex-only evidence; its remaining original-modal bounce warning is intentionally retained, with no clean-audit claim.

Active selection files are `frontend/public/assets/selection/{index.html,prototype.css,prototype.js,integration.css,integration.js}` and `SOURCE.md`; the direction contract is the first HTML comment. `tools/build_selection_revision.py` hashes the incorporated repository assets before a frontend build and generates `frontend/src/selectionRevision.ts`; the resulting content revision versions the iframe and local CSS/scripts, while the photograph URL carries its own content hash. Builds do not depend on Downloads. This is a code-led repair of the pinned source, without a new concept or approved comp. `RobotSelection.tsx` hosts the iframe/session/API; `App.tsx` owns selection/operation routing. The prior `laboratory.js` compositor was removed; preserved `RobotModel.tsx` and `ArchitecturePage.tsx` are inactive and are not design evidence for the current HMI.

## Elevation & Depth

Selection keeps the new source's cylindrical platforms, dark bases, double selected rings and radial orange glow. Lighting uses its procedural studio softbox PMREM environment and white directional key (.8) at (5, 14, 8). NARA mesh colors come from authoritative URDF RGBA, including silver [.7, .7, .7, 1], and bypass generic name-based material enhancement, including the wheel treatment. The pale platform disc uses roughness .22; ACES exposure is 1.05. The renderer is transparent over the panorama. The planar reflector uses an RGBA render target and multiplies rendered alpha by .50; this deliberately replaces the original .26 after the user rejected the insufficiently visible NARA reflection. The transparent shadow receiver keeps ShadowMaterial opacity .4. The source's white floor veil remains hidden so the full photograph supplies the visible floor. Native GPU captures and the reflection pixel comparison corroborate the actual registered NARA's mirror image. The original login keeps its luminous effects and photographic reveal; ordinary operation controls remain outlined and mostly flat.

### Shadow Vocabulary

- **Selection arrows:** `0 8px 22px rgba(27,34,48,.1)` beneath translucent circular controls.
- **Selection primary action:** `0 8px 20px rgba(255,90,31,.3)`; removed when disabled.
- **Original import modal:** `0 30px 80px rgba(27,34,48,.22), 0 2px 6px rgba(27,34,48,.06)` above the blurred scrim.
- **Panoramic-floor contact:** the source's soft renderer shadows with ShadowMaterial opacity .4, a radial model shadow on each platform and the repaired transparent planar reflection with rendered alpha × .50; these are scene effects, not generic card shadows.

Carousel interpolation, selected rings/glow, model rotation and subtle pointer-driven camera parallax follow the source. Reduced motion disables model rotation, parallax, CSS transitions and the modal animation, and speeds carousel convergence; it does not instantaneously remove carousel interpolation. The source's modal pop animation is retained exactly. It belongs only to that pinned modal and does not establish a reusable easing preset.

**The Photograph Floor Rule.** Preserve the full user photograph with the new HTML's native crop, camera, studio light, platform materials, visible transparent RGBA reflection and shadow receiver. Keep the panorama visible as the floor and sliding with the carousel. These scene effects belong to selection; they do not establish card-elevation rules for other surfaces.

## Shapes

The selection's defining form is the source's circular platform with two fine rings. Its UI arrows are circular, form fields modestly rounded, import actions more rounded, the upload well broader, and the modal broadest. These are the recorded source component forms, not a reason to round all operation panels. Operation keeps its existing rectangular camera/map boundaries and modest toolbar-control radius. Native operation icon controls have 44px targets with 22px SVGs.

## Components

### Buttons

Selection arrows retain the original 54px target, translucent white fill, fine neutral border and backdrop blur. Hover turns the boundary and arrow orange, makes the fill white and raises the control slightly; active returns it to rest. Import actions retain the source's uppercase typography, orange primary and muted ghost variants. Disabled primary actions reduce opacity to .4 and remove their shadow. Selection buttons and form controls use a three-pixel orange focus outline offset by 3px. The close control keeps its source circle and integration's 44px minimum target.

Operation actions retain pale mint fill, green text, thin green borders and 44px minimum height. Hover uses the incumbent mint treatment, disabled opacity is .48, and focus is a three-pixel green outline with a 4px offset. Stop retains its red fill and explicit status text. Camera/configuration actions remain native buttons with accessible names; camera icons use inline SVG and a 3px focus offset.

### Cards / Containers

The selection import modal preserves its source translucent white material, rounded silhouette, layered shadow and blurred scrim. Added registration fields extend its interior and scrolling behavior rather than create a separate editor screen. The uploaded-file well uses the source's dashed boundary; hover/focus and an accepted file change it to orange, with the accepted state using a solid border. Its cube icon is the original inline SVG.

Operation camera and map frames retain the original bright green/turquoise strokes. Camera media uses containment; empty/unconfigured views describe the absent source with explicit text rather than duplicate the main feed.

### Inputs / Fields

Selection text inputs and native selects are white, full width and at least 44px high, with the recorded field padding, radius and neutral stroke. Tracked uppercase labels sit above them. Native details/summary groups expose model alternatives and ROS connection/topics; the integration uses a small plus/minus disclosure marker and visible focus. Import errors use `role="alert"`, discovery/save feedback uses status text, and busy submission disables the relevant action. File support meshes/textures accompany one robot import; the integration persists one self-contained GLB and one profile rather than add each supporting file as a carousel item.

### Navigation

Selection navigation is the original bottom arrows/name/count/dots/hint and scene interaction. Arrow keys or A/D, wheel, horizontal swipe and side-platform clicks move through the same circular carousel. Clicking the center robot or activating its name enters operation; activating the real + platform opens the original import modal. Common users see registered robot profiles only. Administrator registration is role-gated in the integration and verified by the server. There is no `Adicionar robô`/`Como funciona` selection header or documentation menu.

Operation retains its wrapping toolbar with robot/connection context, robot switching, connection/control actions and stop. Switching robots returns to selection without repeating the login or introduction. Separate documentation files are opened as artifacts outside this navigation.

### Robot model viewer

Registered models replace the new HTML's embedded demonstrations while retaining its platform geometry, fitting, camera, studio lighting and floor effects. NARA preserves its CAD geometry and authoritative URDF colors. Original URDF/GLB/glTF/DAE/OBJ/STL import behavior and support-file handling remain the import basis. Loading and failure are reported in the existing status region. Names and counts identify selection independently of the canvas; an empty registry explicitly reports that no robots are registered. The admin + is real 3D geometry on the same platform system, not a substitute header button.

### Battery status and details

The operation battery strip is a native button with `aria-expanded`, an inline battery SVG, text value and disclosure chevron. It uses the operation mint/green palette, a 44px minimum target, inset three-pixel green focus, tabular numbers and wrapping values. Expanded text and a definition list show charge and voltage when present; weak/critical states use warm warning colors and explicit status text. The .2s chevron transition is disabled under reduced motion.

Unknown charge and voltage are `null`. Disconnection shows `Sem conexão`; a connected transport without valid battery data shows `Sem dados` and explains that it is waiting for a reading. Unknown readings never become 0%. Changing profile or connection clears previous readings and closes details. The verified 64% and 24.20 V sample came from an isolated ROSBridge fixture; the NARA gateway still does not forward BatteryState telemetry, as recorded in `docs/interface/README.md`.

### Camera identity and feedback

The local NARA profile uses ZED frontal `/noblenara/alfa/camera_link/image` (640×480) and user-facing `/noblenara/alfa/camera_user` (800×800), corroborated by actual bridged Gazebo Image headers and browser intrinsic dimensions. A physical tablet identity is not asserted. Source labels follow the feed when views swap; selecting a robot resets main/side to its configured primary/secondary. Main media uses containment and side media keeps automatic height, preserving each image's intrinsic aspect ratio. Camera errors carry profile/URL/slot identity and are retired only when that source loads successfully or its source/profile is replaced; unrelated logs are retained.

The simulator's original mounting was verified read-only against `origin/development` commit `924fc5f166918d0a89cd6fa48887f9d86dc6c598`. Only the AULO-LLM HMI copy restored ZED `camera_joint` to XYZ (-.41, 0, 1.34) m and RPY (3.14, 3.14, 3.14) rad, which can include the chair in its frontal image. The user-camera mounting remains original and points toward the seat. The corrected REP-103 optical frame remains in place. `docs/interface/camera-reference.md`, `camera-reference.json` and `camera-*-original-mount.png` preserve the evidence; original repositories and branches remain read-only.

### Operational map

The map remains sensor-derived and displays an explicit waiting state without data. Its focused viewport has an inset focus outline, turquoise cursor and arrow/Enter instructions. Pointer and keyboard interaction share destination selection. A sent stop command is reported as sent; the interface does not infer that the robot has physically stopped.

## Do's and Don'ts

### Do:

- **Do** follow the complete new pinned HTML for selection composition, panorama treatment, native camera and light, Rajdhani, orange, platform geometry, carousel and modal.
- **Do** preserve the full user-supplied panorama, the repaired two-platform backdrop slide and visible RGBA reflection, alongside the authored crop, blur and transparent shadows at desktop and mobile.
- **Do** preserve the existing GIPAR login and operation identity, compositions, themes and animations within those surfaces.
- **Do** use the real administrator + slot and original modal for persistent robot/model/connection registration.
- **Do** keep the original bottom controls, visible keyboard focus, modal focus trap and scrollable mobile registration.
- **Do** keep documentation HTML/PDF/code-map artifacts separate from HMI navigation.
- **Do** describe loading, missing configuration, disconnection and command-sending states honestly.
- **Do** keep missing battery readings unknown, show explicit connection/data states and retain expandable details with a 44px minimum target.

### Don't:

- **Don't** add selection header menus, a header registration action, a documentation menu or an invented descriptive footer.
- **Don't** replace the selection's Rajdhani/orange reference with Trebuchet/green or impose the selection styling on login and operation.
- **Don't** restore the superseded fotodaporta selection compositor or replace the new panorama's native camera, light and floor composition.
- **Don't** present prototype demonstration assets or support meshes as registered robots.
- **Don't** treat inactive RobotModel or ArchitecturePage components as the current selection or documentation route.
- **Don't** treat a sent stop command as proof of physical stopping or repeat a missing secondary camera as a main-camera duplicate.
- **Don't** promote selection's platforms, modal animation or camera composition into requirements for every HMI surface.

Not canonized: the pinned modal's overshooting `cubic-bezier(.2,.9,.3,1.15)` is retained as a reference-specific animation, not a general motion token; the detector's bounce warning does not authorize changing that original. Inherited Bootstrap icon-font glyphs, extreme container-relative type clamps, and the existing white-text stop button's mint hover override remain source details/defects rather than reusable icon, typography or stop-hover rules. The rejected selection header/footer, old mint editor and removed documentation route are not incumbent design rules.

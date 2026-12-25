# Move2Grab

**Shape a mesh with brush strokes while staying in Blender's Edit Mode.**

Move2Grab puts Grab, Grab 2D, Project and Relax in the 3D Viewport. Use a selection to protect nearby vertices, soften the edge of the selection, and undo individual strokes before leaving the brush.

**Version 3.6.0** · Blender 5.1+ declared by the add-on · [Test coverage](TESTING.md) · [GPL-3.0-or-later](LICENSE)

## Install

1. Download **Move2Grab-3.6.0.zip** from the release assets. Keep it zipped. GitHub's automatic source archive has a different layout.
2. If an older Move2Grab or Object Mode Grab Brush is enabled, disable it first. Remove duplicate installations after backing up your settings.
3. In Blender, open **Edit → Preferences → Add-ons**. Choose **Install from Disk…** from the menu at the top right, select the ZIP and enable **Move2Grab**.
4. Select a mesh, enter **Edit Mode** and open the **Move2Grab** tab in the viewport sidebar (N).

This is a Python add-on using Blender's legacy add-on format. No additional Python packages, account or network connection are needed.

## First stroke

Try a subdivided plane in a new scene. Switch to vertex selection, deselect everything with **Alt+A** and hover over the middle of the plane. Tap **G** without dragging, then drag with the left mouse button. Press **Ctrl+Z** to compare the result with the original. Press **Esc** between strokes to leave the brush.

To adjust only a few vertices, select them first and press **Ctrl+Shift+G**. For example, select a row along an eyelid to adjust its silhouette without dragging the surrounding cheek. When combining **Selected Only** with symmetry, select both sides if you want both sides to move.

## Controls

These shortcuts assume the default Blender keymap and a pointer over the 3D Viewport.

| Before the brush starts | Action |
| --- | --- |
| Tap G with nothing selected | Start Grab 2D |
| Hold G and drag with nothing selected | Open the brush pie |
| G with geometry selected | Leave the normal move binding available |
| Ctrl+Shift+G with a selection | Start Grab 2D with Selected Only |

| During a brush session | Action |
| --- | --- |
| 1 / 2 / 3 / 4 | Grab / Grab 2D / Project / Relax |
| G / Tab | Settings pie / brush pie |
| F, then move and left-click | Adjust and confirm radius |
| [ / ] | Decrease / increase radius |
| S | Toggle Selected Only |
| C | Box select, then resume |
| Ctrl + plus / minus | Grow / shrink the selection |
| Ctrl + left-click / Ctrl+Alt + left-click | Blur / sharpen the selection on the mesh |
| T / Z | Toggle topology automasking / viewport overlays |
| Ctrl+Z / Ctrl+Shift+Z | Undo / redo a brush stroke |
| Esc or right-click between strokes | Exit while keeping completed strokes |

## Practical limits

- Work on the active mesh. In multi-object Edit Mode, a selection on another mesh can prevent the empty-selection G shortcut.
- **Surface Distance** measures paths along visible edges in world space. Try a feather width larger than the local edge spacing. Uneven topology can affect the transition.
- Brush settings are stored per scene. The internal undo budget defaults to 256 MiB and covers estimated stroke history, not total Blender memory. Save before long sessions.
- If a shortcut fails, check for duplicate copies and conflicting Mesh bindings in Preferences → Keymap. If a stroke does nothing, check selection, hidden geometry, radius and strength.

## Build from source

From the repository root, run `python package_addon.py`. The resulting ZIP contains the complete Python source and license. See [TESTING.md](TESTING.md) for reproducible checks.

## Feedback

For bug reports, include Blender version, operating system, graphics backend, input device, active brush, selection state and steps to reproduce on a simple mesh. Share only assets you have permission to distribute.

## License

Move2Grab is distributed under the [GNU General Public License, version 3 or later](LICENSE), without warranty. Keep the license and notices with redistributed copies and identify your changes when distributing modified versions.

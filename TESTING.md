# Move2Grab 3.6.0 | Test record

Windows x64 · Blender 5.3.1 (6dba84d904e6) · 2026-12-25

## Results

| Check | Observed result |
| --- | --- |
| Install ZIP with Blender preferences operator in a fresh scripts directory | Enabled move2grab, verified installed source against the ZIP, read default radius 80, disabled successfully |
| Background test | Registered twice across disable cycles. Selection growth stayed on connected geometry. Distance feathering respected a hidden path. Per-mode radius restored. |
| Viewport test, two passes | Four shortcuts registered. Tapping G on a deselected grid started a session. Keys 1, 3, 4 and 2 switched to the expected modes. |
| Grab 2D | A simulated 36-pixel drag moved 49 vertices. Undo restored initial coordinates and redo restored the edited positions within 0.00001 Blender units. |
| Selection | With a vertex selected, the empty-selection shortcut declined activation. Ctrl+Shift+G started Selected Only. Exactly that vertex moved. Esc ended the session. |
| Disable | Scene property removed and add-on keymap tracking cleared. |

## Open observation

Both viewport runs exited with status 0 but Blender reported **5 unfreed memory blocks (0.000504 MB)** at shutdown. Waiting an extra second after disabling did not eliminate the warning. A startup-and-quit control without the add-on did not show it. The control omitted simulated strokes and mesh edits as well, so the cause is undetermined. A long-session memory test remains open.

## Reproduce

Use a disposable, separate Blender process with factory settings. The viewport test removes objects in its test scene, simulates keyboard and mouse events, and quits. Never execute it inside a working session. Set BLENDER_USER_RESOURCES to a fresh temporary directory. Run these commands from the repository root with Python and Blender on PATH.

```sh
python package_addon.py
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python tests/check.py -- Move2Grab-3.6.0.zip
blender --enable-event-simulate -p 0 0 1024 768 --factory-startup --disable-autoexec --python-exit-code 1 --python tests/check.py -- Move2Grab-3.6.0.zip
```

Look for **BASIC PASS** and **VIEWPORT PASS**. A timer error may leave a zero exit status, so inspect the console. Vertex count can vary by viewport scaling. The script loads the ZIP in a temporary folder. The independent installer check used Blender's preferences operators. To repeat manually, follow README.md in a clean profile, then disable the add-on.

## Scope

The test uses Blender's actual viewport event system with simulated input. It verifies mode selection for all four brushes and geometry changes for Grab 2D only. Physical pen input, custom keymaps, other add-ons, symmetry on production meshes, sustained use and other Blender versions have not been validated in this run.

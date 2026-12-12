# B-remesh

B-remesh retopologizes Blender meshes into quads. It follows shape contours to plan rows, gives tight bends more resolution and uses larger quads on flatter areas where the layout allows.

## Install on Windows x64

1. Open [Releases](https://github.com/TorusXO/B-remesh/releases). Run the Windows engine setup EXE. It installs for your account without requiring administrator privileges.
2. In Blender, open **Edit → Preferences → Add-ons**, choose **Install from Disk** and select the release's Blender ZIP. Enable **B-remesh** if Blender leaves it disabled.
3. Select a mesh in Object or Sculpt Mode. Press **N** in the 3D View, open the **B-remesh** tab, set **Quad Count** and choose **Remesh It**.

The add-on finds the default engine installation in `%LOCALAPPDATA%\Programs\B-remesh`. Use the add-on preferences to point to a different engine installation. The release is an early Windows test build verified with Blender 5.2.5. The setup is unsigned.

The release also includes [Sculpt Panel Sets](sculpt_panel_sets/README.md), a standalone Blender 5.2+ extension. Install its ZIP separately with **Install from Disk**. Use **Panel Sets** in Sculpt Mode to create or refine Face Sets, then enable **Face Set Loops** in B-remesh to guide the quad layout.

To remove the engine, close Blender and the standalone editor, then remove the `B-remesh` folder under `%LOCALAPPDATA%\Programs`. Remove the add-on separately in Blender Preferences.

For feedback, [open an issue](https://github.com/TorusXO/B-remesh/issues) with your Blender version, input face count, quad target, and steps to reproduce the issue. Only attach a mesh you have permission to share.

## Build from source

Configure a Release build with CMake, a C++17 compiler, Qt 6 Widgets, Eigen and Boost headers. CMake fetches the pinned QuadriFlow revision. For the Windows package, use Qt 6.11.2 for MinGW 13.1 x64. Set `BREMESH_EIGEN_INCLUDE` and `BREMESH_BOOST_INCLUDE` to the directories containing `Eigen` and `boost` if CMake cannot locate them.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="<Qt root>/6.11.2/mingw_64"
cmake --build build
```

The [engine notes](README.txt) cover remeshing modes and benchmarks. The [packaging script](packaging/build.ps1) produces the installer and Blender ZIP from an existing Windows Release build.

With OpenMP available, large source-projection batches and the guided solver use up to eight CPU threads by default. Set the `BREMESH_THREADS` environment variable before launching Blender or the engine to change the limit. Use `BREMESH_THREADS=1` for a serial run of these stages. Small jobs use fewer threads, and builds without OpenMP run these stages serially.

For dense, unconstrained quad meshes using contour-guided rows, B-remesh can reverse up to two levels of quad subdivision before Blender decimates the working mesh. It checks the grid connectivity and the positions of the discarded samples at each level. A failed grid or layout check sends the mesh through the full-resolution path. Final fitting and attribute transfer use the original surface.


## Licensing

The engine and installer use the [MIT license](LICENSE). The Blender add-on uses GPL-3.0-or-later. [Blender add-on license](blender/COPYING) · [Engine dependency notices](packaging/THIRD-PARTY.md)

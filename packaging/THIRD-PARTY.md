# Windows engine dependencies

The Windows installer includes the open-source Qt Base 6.11.2 runtime
(Qt Core, GUI, Widgets and the Windows platform plugin). Qt is dynamically
linked under LGPL-3.0. Its license texts and unmodified corresponding source
are available in the same GitHub release. The installed DLLs and platform
plugin are ordinary files. You can replace them with compatible Qt builds and
run the engine directly, including to debug changes to the libraries.

Other components include the GCC runtime libraries and MinGW-w64 winpthreads
from the Qt MinGW 13.1.0 toolchain, meshoptimizer (MIT), QuadriFlow (BSD),
LEMON (Boost), Eigen (MPL-2.0), Boost, PCG32 (Apache-2.0) and Intel's parallel
stable sort (BSD). Their notices are in the installed engine's notices folder.
QuadriFlow and its included headers are fetched at the revision specified
in guided.cmake. Meshoptimizer source is included in this repository.

To reproduce the installer, put the runtime dependencies' notices in a
directory and pass it to packaging/build.ps1 as -NoticesDir. Supply the stock
Qt and MinGW directories with -QtDir and -MinGWDir. Publish the unmodified
qtbase-everywhere-src archive alongside any Windows installer using those
prebuilt Qt DLLs. Component builds and source can be found through the Qt
package archive, GCC source releases and the MinGW-w64 source repository.

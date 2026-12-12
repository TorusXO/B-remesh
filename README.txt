B-remesh
==============

Run build/B-remesh.exe to open the beveled housing demo. Open OBJ accepts
polygon meshes. Drag the preview to orbit. Lower the face target to preview
eligible triangle pairs as quads. Mark crease and Mark guide edge switch on
the input wireframe. Click source edges to protect them, then turn off Show
input edges to inspect the output. Export OBJ saves the current result.

Mesh representation
-------------------
SurfaceMesh holds source vertex positions, corner references and edge adjacency.
MeshFace stores the polygon's material and OBJ object/group/smoothing context.
MeshEdge identifies a pair of position indices independent of orientation.
Corner keeps the vertex, texture-coordinate and normal indices together.
RemeshResult records which pairs become quads and the achieved face count.

Creases use a project-specific OBJ comment. For example, '# crease 3 5 7'
marks the edges 3–5 and 5–7. OBJ line records specify guides. 'l 3 5 7 3'
closes a guide loop. Both use OBJ vertex numbering and follow existing edges.
The importer reports an invalid constraint if any segment has no matching edge.
Wavefront usemtl assignments define material borders. The preview uses orange
for creases, teal for guides and purple for material borders. A mesh edge may
have multiple constraints.

Raising Quad Count refines source faces into welded grids. Opposite edges of
each patch share a segment count and neighboring patches reuse each boundary
vertex. A six-face cube at 5000 produces 5000 quads on its six flat sides.
On mixed polygon input, only connected components requiring corner patches
are split. Simple concave quads are decomposed before gridding.
Triangulate concave polygons with more than four corners before refining. Adaptive size weights grid
spacing by edge length. In the curvature-aware solve, Adaptive Size at 0%
aims for even quad sizes. At 100% tight bends get smaller quads and broad
flat areas get larger ones. Quad Count is the requested total. During grid
refinement, the slider moves from equal strip weights to weights proportional
to edge length. Contour cages and fixed marked rows choose their own spacing.
Use Vertex Color sets spacing from the active
color attribute. Red increases density, cyan reduces it and white is neutral.
Quads density (paint) sets the strength. Refinement symmetry couples matching mirrored
source edges in object-local space. Adapt Quad Count accepts an approximate
count when the grid cannot reach the requested count. Refinement currently
supports up to one million target quads and requires a mesh without shape keys.

The standalone engine can retarget its exported planar grids from the patch
and boundary records in the OBJ. Ordinary triangle pairing preserves the
shared corner attributes. The Blender add-on also recovers four-sided planar
patches from the current mesh and can use Blender's QuadriFlow solver on
other surfaces. Reduce the quad target on the selected result to run again.

Direction field
---------------
BRemeshField.dll is built from direction_field.cpp. Its quarter-turn matching
and unit-weight edge equations were ported from the xremeshlib 1.4.1.3852
decompilation (0x1807a4c20 and 0x1807a48f0). B-remesh supplies the surface
frames, guide anchors and conjugate-gradient solver. The native triangle
pairer uses the solved directions to rank eligible quads. Blender uses the
same library to orient the cells around a painted patch and to fit the
direction field on general painted results. Place this library
beside B-remesh.exe if you move the build. Patch construction, sizing and
quad extraction still use B-remesh's own implementations.

Blender integration
-------------------
In Blender, select a mesh in Object or Sculpt Mode and open the 3D View sidebar (N).
The B-remesh tab opens with << REMESH IT >> and Quad Count (5000 by
default), followed by Quad Size Settings, Edge Loops Control and Misc.
In Object Mode, Retopology Transfer uses the original of a separate remesh
result or the source mesh retained by Replace Input Mesh. For an existing
retopology, select the aligned source first and Shift-select the result.
Separate B-remesh results can be moved aside and still use their original.

Reapply Textures projects source UV maps and material assignments and reuses
the original shaders and images. Transfer Weights interpolates rest-pose
weights by vertex group name and preserves groups unique to the result.
B-remesh results inherit the source object's armature modifier.

Bake to New UV Layout unwraps the result and projects five maps from source
materials with a Principled BSDF connected to Material Output. It assigns
the baked material and packs base color, roughness, metallic, alpha and
tangent-space normals into the blend file when saved. Map Size controls
resolution. Projection Distance controls how far the rays reach. Reduce it
for thin overlapping panels or increase it where the surfaces are farther
apart. Repeating the bake reuses the result's bake UV layer.

In Edge Flow, Select Crowded Constraints enters Edit Mode and selects visible
faces where marked edges or region borders concentrate in a small surface area.
The status message gives the types of edges touching the selection. Use F9 to
change the densest percentage or restrict it to explicit marks or face-set
borders. Select Dense Geometry instead ranks input triangles per unit of local
surface area. Both measurements use the active mesh before cage simplification.

Select Seam Issues highlights open boundaries, branching edges and pinched
vertices. Review the selection in Edit Mode before using Repair Selected Seam.
Exclude intentional openings. The tool can split touching vertex fans and
fill small selected holes. Leave Trim Extra Faces off to avoid removing faces.

For dense painted meshes, enable Face Set Loops and then Fast Panel Cage.
This can change the quad layout. The solver still fits the result to the
original surface. Repeat runs in the same Blender session can reuse a
decimated cage when the geometry, budget and constraints match. Large
tracked meshes transfer UVs, normals, masks and colors in batches.

The sidebar shows the active solver stage and spacing iterations during a direct
remesh. Press Esc to cancel before the result is applied.
Use << REMESH IT >> for a direct run. Face target 0 in Blender uses half
of the input faces. Adaptive Size is fixed at 100 percent. Row planning,
shape contour following, hard-edge detection above 45 degrees and approximate
quad count are always enabled, including when loading older scene settings.
The solver aims for small quads on detailed bends and larger quads on flats.
Contour cages and fixed marked rows use their own spacing constraints.
Assign seams, sharp edges, bevel weights and positive edge creases with Blender
or other modeling tools; B-remesh honors those marks automatically. Use Materials
protects material borders. Use Normals Splitting also honors corner normals.
On the general quad-row solver, sculpt face sets guide the layout directly.
Use Materials applies the same treatment to material-slot boundaries. Both
sides share the border edges, and simple closed borders can carry a parallel
row on each side. Densely sampled painted borders can be simplified to fit
the quad budget.
For rows wrapping around eyes, lips or other painted islands on a closed
sculpt, enable Face Set Loops in Edge Flow. Paint a closed face set for
each feature. A second face set inside it creates a band for concentric
rows. At junctions, incident patches share a single vertex and sample
each border between junctions together. Tapered three-sided regions
drop columns toward their tips. Small repeated
stair steps in the paint can be rounded at the requested quad spacing.
Material conversion is optional. When Use Materials is enabled, material
borders also divide patches. Very fragmented face sets, such as sets
initialized by normals on a detailed sculpt, are merged at the requested
quad spacing. The remaining borders guide flow and the status reports
how many undersized patches were merged on the remesh. For closed sculpts
with more than four painted border edges per requested quad, Face Set Loops
can fit a shared curve between neighboring panels. It merges islands smaller
than one target quad in area, anchors explicit edge marks, then projects
the quads back onto the input surface. The result reports the retained
face-set count. With Mirror enabled, dense face-set borders are planned on
the half selected in the viewport. The solver
welds matching rows at the mirror plane and copies face sets from the
planning side. Quad Count applies to the whole object. Shared panel curves
use Adapt Quad Count with flow guides, vertex-color density and material
constraints turned off. The status
message identifies a switch to the
standard solver when a patch cannot fit the budget or shape, or other
active constraints require it.
The sidebar provides automatic flow without a curve picker, edge editing tools
or a Qt editor button. Cap Grid remains available for rounded painted caps.

Replace Input Mesh updates the selected object by default. Its transform,
collection membership and modifier stack are retained. Blender Undo restores
the previous mesh. Turn this option off to keep one separate output. Re-running
either member of that pair updates the same output object.

For old scenes with nested “• Remesh” names, select the newest result and
choose Archive Previous Results to review the hidden older outputs. The
archive is a collection stored in the file outside the scene; link it back
from the Blender File view of the Outliner to recover its objects.

For a painted island on a four-sided patch with a planar outer frame, use a sculpt face set, a
sculpt mask, or an enclosed material region with Use Materials enabled.
Face sets take precedence over masks. Masks use a 50 percent threshold.
The solver fits an area-preserving guide at the scale of the input edges.
It spaces samples along the guide, then fits neighboring quads together across
the interior, the surrounding rings and the straight outer grid. On a raised
or recessed sculpt, it projects that layout back onto the source surface.
This radial layout supports one enclosed island per patch and relief with
a single surface height at each point of the frame.

On all-quad painted surfaces with several regions, B-remesh samples shared
borders once, keeps their junctions, and builds rows toward each region's
center. Adaptive size controls the target edge length inside each region.
At 0 percent the square fit uses a uniform target in each face set. Higher
values favor smaller quads on bends and larger ones on flatter areas. The
solver samples the detailed surface and holds the shared borders and marked
edges in place while fitting the interior. This also rebuilds the topology when the requested count matches the input.
On a painted surface with two nearly circular rims, the planner fits an axis
to those rims and matches row counts across opposing borders. Rows wrap
around the ring and continue across adjoining wall sectors. A tapered
material sector can have shorter rows where its borders converge.
Cap Grid (under Edge Loops Control) sets the direction of the rectangular
center in a rounded painted end cap. Object Axes uses the mesh's local frame.
World Axes uses the object's evaluated transform, including scale. The solver
selects the coordinate plane closest to the rim plane and aligns the rows
and columns in that projection. The surrounding rows connect to the painted
rim, and the vertices follow the source relief. Border Only uses the original
rim-driven orientation. Fully aligned centers require a regular grid, an
unobstructed interior and a single surface height in the selected projection.
Marked creases, seams and guides can interrupt a row. The angle option
uses the target quad area to distinguish resolved sharp sheets from small
facets sampled as relief. Painted grids retain marked seams, UV island borders
and significant open UV cuts. Small corner-coordinate discrepancies within
a UV island are resampled as texture data. The planner can adjust core grid
dimensions and shared border sample counts to meet the target with intact rows. Material slots from Face Sets 2 Materials follow the paint.
A completed general surface or multi-region run retains one source mesh datablock for target
changes. Editing the result's shape, face sets, UVs or marks establishes
a fresh source on the next run. The reference adds no scene object.
Use the viewport wire overlay to inspect the flow. With Adapt Quad Count
enabled, the achieved count may differ from the request. The solver reports
when a protected edge layout or a painted region cannot be represented.

General surface solver
----------------------
The Blender Remesh It operator keeps the structured patch solver for compatible
painted grids and planar charts. Mixed painted topology that cannot form those
charts and dense sculpt meshes use a field-aligned QuadriFlow solve. The mesh is
normalized in a working copy. Dense meshes use an error-bounded triangle proxy
from meshoptimizer, and the solver fits the returned quads to the full-resolution
surface. The proxy starts with a budget of eight triangles per requested quad
(at least 24,000). The simplifier can keep extra triangles to respect its
geometric error limit. It uses no voxel conversion.

On general surfaces BRemeshGuided estimates dominant directions and spacing
from signed changes in surface normals. Existing mesh flow-guide attributes
supply direction control at the default strength. External Blender curve
objects are ignored by the automatic remesh operator.
Soft guides steer nearby loops and can be resampled. Protected guides and creases
keep their existing edge verification. Use Vertex Color samples the original
surface before solving grid positions. At full paint strength, pure red and
cyan request 1/4 and 4 times the neutral edge length respectively. The final
spacing is normalized across the object to approach the requested count.

For automatic curvature or inferred borders, a candidate that misses validation
or the target can be retried with Blender's QuadriFlow. If a painted grid folds,
a second solver fits the painted edge lengths to a temporary copy. Open rims
slide along their tangents and keep corners. The extracted quads lift back
through corresponding source triangles. Turn off symmetry to use the general
surface solver.

The proxy and result must retain the connected shells and boundary loops.
Reprojection matches the output shells to the original shells so nearby
disconnected sheets are sampled independently.
Marked creases, seams and guides must have matching output edges. Material IDs
and sculpt face sets are sampled from the input. On the general solver these
regions can follow the nearest output edges, so narrow painted regions and exact
edge-loop placement depend on the target resolution. The structured solver
supports exact painted borders, paint-density control and cap-axis alignment.
The general solver supports an approximate target with Adapt Quad Count enabled.
For large imported triangle meshes, exact-coordinate stitching can reconstruct
geometry split at UV and normal seams. Touching vertex fans are kept separate.
Duplicate and collapsed triangles, and single-triangle flaps on otherwise
two-sided edges, can be removed from the working surface. For edges shared
by three or more triangles, the solver first uses original polygon and edge
ownership. It then considers connected sheets, winding and the angle between
the faces. Each paired sheet gets its own edge, and unpaired faces keep an
open border. During simplification the solver protects small open components,
including disconnected pieces in painted quad meshes, and checks each
shell's topology.
Original corner attributes remain available for sampling from the retained sculpt.

For high quad counts on dense unmarked surfaces, or dense inputs with several
handles in one component, B-remesh also has a topology-preserving construction.
It pairs triangles by corner quality, dihedral angle and agreement with a
smoothed curvature direction field. A shared midpoint grid connects the pairs
and the remaining triangles. Source-projected spacing adjustments improve
elongated faces. This route preserves narrow handles at the cost of additional
poles where triangle patches meet. On large grids it can try a coarser layout
and subdivide it before projection. If a candidate fails the fitting checks,
the engine can solve at the full grid resolution.

Plan Quad Rows in Edge Loops Control builds a coarse patch grid for dense
unmarked surfaces at targets of 65,536 quads and above, and for soft-guided
surfaces at targets of 256 and above. It requires Adapt Quad Count. Adjacent
patches share edge samples. Simple closed feature paths can receive a ring
of quads on either side. A native triangle walk fits vertices to the retained
input and supplies triangle indices for corner attribute transfer. The result
stores b_remesh_feature_rail on edges and b_remesh_source_triangle on vertices.
These indices refer to the input mesh's loop triangles at solve time.

Follow Shape Contours is enabled by default under Edge Loops Control. It uses
Plan Quad Rows, Adapt Quad Count and Detect Hard Edges by angle. For unmarked
surfaces, the contour route starts at 1,024 quads and requires more than two
input triangles per target quad. With one symmetry axis on, it also accepts
an input with at least half as many polygons as the target. On closed
surfaces the solver builds the chosen half, reflects the rows about the
selected local object axis, and welds the seam. The origin must lie on the
intended mirror plane. The result must preserve the source shell topology
and stay within one target edge length at its vertices. If a mirror pair
misses that tolerance, the solver tries moving the pair together while
keeping the seam welded and checking nearby quads for folds.

Turn on Mirror and click Remesh to see six handles at the object origin.
Click +X, -X, +Y, -Y, +Z or -Z to select the local axis and the side to
keep. The job starts on that click. Esc or right-click cancels the picker.
The one-edge distance limit applies to the
planning half and the seam. Detail on the opposite half takes the mirrored
shape. When the sides differ in topology, the solver checks the cage against
the original planning half and its reflection. Islands and holes unique to
the opposite half can disappear. In this case surface layers, including UVs,
are sampled on the planning half and reflected along with the geometry.
Leave symmetry off to retain independently shaped details on both sides.
Painted-region, vertex-color density and explicit guide modes have their own
layout rules.

A Hard Ops Mark can carry sharp, UV seam, crease and bevel weight on the
same edge. When Plan Quad Rows builds a marked cage, it locks those paths
during simplification and carries their values to each child edge. The
output must cover each source segment. A single symmetry axis mirrors the
marked rows on a closed surface. Mirror takes the marks on the chosen
half, clips crossing edges at the mirror plane and reflects their flags
and weights. Protecting a dense network
can require a higher quad count. Explicit flow guides, painted density and multiple symmetry
axes continue to use their own solve routes.

On broad panels, overly long edges in the triangle cage receive shared
midpoints before strip counts are assigned. When these splits stretch rows,
the planner compares them with the original cage. If one continuous row
would consume a disproportionate share of the target relative to its area,
the automatic contour solver can retry with a finer cage. It can redirect short
rows around a pinched quad using a fixed-boundary patch. The edit checks
rail edges, valence, strip widths and the sampled surface after one
Catmull-Clark subdivision. Difficult pinches can remain.

The planner proposes coarse edge chains and checks the bend at two points
against normals on the original sculpt, including a wider sample across a
bevel. Strong bends start chains. A continuation must stay on connected
proxy edges, keep the fold direction and turn smoothly. Short isolated chains
are discarded. Their tangents propagate across nearby smooth triangles before
the solver pairs them into quads. On either side of an outline the cage
planner follows opposite edges of neighboring quads to find supporting rows.
These traces stop at a competing front, a protected edge, or the end of the
local search. Joined segments steer the outer cage controls once the shared
row counts are set. Before subdivision the planner checks the predicted
edge lengths at those counts and redistributes free controls in pinched
corners. After projection it measures the width of neighboring quad rows
from their area and side lengths and smooths abrupt jumps near contours.
Follow Shape Contours can close short gaps in detected outlines along connected
cage edges. On smooth panels with one boundary, it tries a grid that connects
opposite sides. A tapered or irregular rim can use parallel interior rows and
a band of transitions where those rows meet the existing border vertices.
When several guide directions meet, the planner counts the quad rows in
each corner. It can redirect a row by exchanging an interior edge and
place a three- or five-edge pole on the panel side of the turn. On
compatible three- and five-sided panels it builds a grid around one
central pole. On four-sided tapers it can reduce a row by one or two
intervals at a time. It tests possible pole positions against the angles
and stretch of the surrounding quads after projection.
The planner projects new samples onto the triangles of that panel and checks
the fit and corner orientation. Where a grid fails these checks, the existing
contour planner handles the region. Explicitly marked edges use the marked
edge workflow.
On broad smooth panels, contour directions propagate through connected faces
until they reach another rail, a sharp bend or a boundary. The planner favors
connections with fewer irregular junctions where those directions agree.
When two unmatched triangles can form good quads with a neighboring pair,
the planner joins them to avoid starting two extra rows. On a smooth panel
it favors four-way junctions and tests how a proposed connection continues
into the edges on either side. Crossing strips share subdivision counts based
on their relative lengths. The final fit adjusts row direction and spacing
using nearby quads. It keeps feature rails and open borders fixed, projects
onto the source sheet and checks the corners of each affected quad for folds.
Conforming strips are added where there is room, and samples are fitted back
to connected source triangles. The Boolean edge attribute b_remesh_contour
identifies the traced edges that survived in the output. Invalid candidates
retry through the ordinary solver. Run blender/verify_contours.py in
background Blender to check a curved open ridge, end caps and a flat control.
Pass -- --dense-ridge for a three-million-triangle ridge and flow measurements.

Disable Plan Quad Rows to compare the previous layout on the same input.
Symmetry, protected edges, varying painted density and region boundaries use
the existing constraint-aware paths. Rejected patch layouts retry through the
previous solver. Run blender/verify_patch_guides.py to exercise a closed guide
and blender/verify_surface.py with -- --patch-scale for dense sculpt and
parallel-sheet regressions.

The guided executable builds from hjwdzh/QuadriFlow at the revision pinned in
guided.cmake. Its license is copied beside the executable as QuadriFlow-LICENSE.txt.
CMake needs Git, Eigen and Boost headers when configuring this target.
Run blender/verify_guides.py in background Blender with the add-on enabled
to check closed guide alignment and a painted density transition.

The native proxy uses meshoptimizer v0.25 by Arseny Kapoulkine under the MIT
license. The license is in third_party/meshoptimizer/LICENSE.md.

For a general surface verification, run the following after installing the add-on.
Omit the final arguments to skip the million-face benchmarks.
& blender --background --factory-startup --addons feature_remesh --python-exit-code 1 --python blender/verify_surface.py -- --dense

Run this from the project directory to install or update the Python add-on
for the local Blender user. The add-on preferences can point to a moved build.
& blender --background --python-exit-code 1 --python blender/install.py
& blender --background --python-exit-code 1 --python blender/verify_bridge.py

In Blender Python, select the source mesh, make it active in Object Mode, then run
  bpy.context.scene.feature_remesh_target = 5000
  bpy.ops.object.feature_remesh()
In background Blender the operator waits for the result. In the interactive
app the operator returns RUNNING_MODAL while the editor or engine is running.

Batch use
---------
build/B-remesh.exe --remesh input.obj output.obj 500
The final argument is the desired face count. Material-library references are
resolved relative to the original OBJ and rebased when exporting elsewhere.

See README.md for the Windows installation and source build instructions.

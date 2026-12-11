# Sculpt Panel Sets

A Blender 5.2+ Sculpt Mode extension for selecting connected panels, rounded bevels, grooves and corners. It writes ordinary Sculpt Face Sets and uses Blender's bundled NumPy. The mesh stays in Blender throughout.

In **Sculpt Mode → N → Panel Sets**, the home menu follows the sculpting workflow.

1. **Initialize by Normals** previews the initial Face Sets across all visible faces. Adjust **Normals Threshold**, then **Apply**. Expand **Refine Area** to paint the mask or protect existing sets before applying.
2. **Edit Existing Face Set** lets you sample a set and change its boundary. Choose **Paint Area and Fill** before sampling to fill a cavity instead.
3. **Pick Panel** starts a new selection from the panels, bevels, or grooves under the brush.

## Clean up the normals preview

Once the normals preview has the panel edges you want, choose either cleanup button before applying.

| Tool | Area threshold | Result |
|---|---|---|
| **Merge Between Panels** | **Fragment Area (%)** sets the maximum area of each contributing fragment. | In a connected band of small sets touching two or more larger panels, touching painted fragments share the label of their largest contributing set. Separate paint patches are processed independently. |
| **Clean Panel Islands** | **Island Area (%)** sets the maximum combined area of an enclosed cluster. | Painted faces inside the island take the surrounding panel's label. Clusters touching two panels, an open edge, hidden geometry, or the edge of the initialization scope are skipped. |

Each threshold is a percentage of the largest connected Face Set on the same connected part of the normals preview, measured by surface area. Increasing it admits larger features. For example, **1.0000%** admits an enclosed island up to one hundredth of that reference panel's area.

Each pass starts with an empty mask. Drag to include faces, **Ctrl-drag** to erase, or choose **Mask All in Preview**. The teal overlay marks the cleanup mask and the counter reports how many faces would change. **Keep Pass** returns to the normals preview with the result staged. **Discard Pass** or **Esc** drops just the current pass. You can run the other tool, paint another area, or **Undo Last Cleanup**. Adjusting the normals threshold replays the kept passes on the updated preview. **Apply** commits the initialization and its cleanup passes together. Faces outside a cleanup mask keep their normals-preview assignment for that pass.

## Pick a region

1. In Sculpt Mode, open the 3D View sidebar with **N**, then open **Panel Sets**. The same commands appear in the **Face Sets** menu and in **F3** search under **Panel Sets**.
2. Choose **Pick Panel**. The brush previews touched features in green. Click to pick or drag across several features to select them in one stroke. Each plain stroke starts a new pick. **Shift-click/drag** adds to it and **Ctrl-click/drag** subtracts from it.
3. For a specific bevel size, press **W** and click its two shoulders. The tool takes the straight-line distance between those surface points in world space. While Pick Panel is active, adjust **Feature Width** and **Minimum Turn** in the sidebar to update the preview. Zero uses 2% of the object's bounding-box diagonal.
4. Press **Enter** to create the Face Set. To label multiple regions in one pass, press **Space** after each pick. Queued regions appear blue. **Enter** applies them together, **Esc** discards the preview and queue, and Blender Undo reverses an application. When queued regions overlap, the latest pick owns the overlap.

| Control | Action |
|---|---|
| R · Pick Panel | Pick whole connected panels, bevels or grooves touched by the brush. Reduce the radius to isolate a narrow feature |
| F · Face Brush | Click or drag to add individual faces under the brush. Ctrl-click or Ctrl-drag subtracts. Switch back to the region brush with R |
| Alt-[ / Alt-] | Lower or raise the minimum bend in Pick Panel mode. Lower values capture gentler bends |
| B, then drag | Paint a red mask across a leaking selection. Ctrl-drag erases only under the brush. Release to recalculate. Masked faces stay outside the pick |
| B / C | Return to picking / clear the entire mask |
| Brush Radius / [ / ] | Set the brush radius in screen pixels. The brackets resize it while painting |
| Show Wireframe / V | Toggle visible polygon edges over the tool's colors during the session |
| Keep Existing Borders | Constrain new selections to the existing Face Set boundaries |
| Face Sets menu → Panel Sets — Group All Visible Faces | Generate one new ID per detected region across the visible mesh. This replaces the visible assignments. Hidden faces retain their IDs |

## Edit an existing Face Set

Open **Edit Existing Face Set** to use **Merge Between Panels** or **Clean Panel Islands** directly on the mesh's current Face Sets, before sampling a color. Paint the cleanup mask, adjust the area threshold, then choose **Apply Cleanup**. **Back** discards the preview and returns to the sampler. Blender Undo restores the previous assignments after applying.

Choose **Edit Existing Face Set** and click a face to sample its set. Green shows the target. The editor starts with **Face Brush** for local touch-ups. Choose **Pick Panel** or press **R** to add whole panels, bevels or grooves with a click or sweep. Hold **Ctrl** to release the touched regions. Switch back with **F** to refine individual faces. Released original faces appear blue in the preview.

Press **B** for **Mask Brush**. Click or drag to protect faces in red and **Ctrl-click/drag** to erase protection locally. Masked faces keep their original set on Apply. Press **B** again to resume your previous brush, or **C** to clear the mask. **[** and **]** resize all three brushes.

**Grow One Ring** and **Shrink One Ring** move the boundary one edge-connected face layer per click. The keyboard equivalents are **+** and **−**. **Apply** keeps the sampled ID. A face added and erased during the same session retains its original ID. Released original faces go to the nearest touching neighboring set by edge hops. A released island entirely surrounded by the target receives a fresh ID.

## Fill a cavity between finished panels

1. Open **Edit Existing Face Set → Paint Area and Fill**. The fill starts with an empty mask and **One Face Set** selected.
2. **Shift-click** each finished panel. Protected IDs appear blue. Shift-click again to unprotect. The **Protect Sets** button switches ordinary clicks to the same action.
3. Brush over the cavity. Green previews the faces that will receive the new ID. You can paint across a protected panel's edge. **Ctrl-drag** to trim the mask or **C** to clear it.
4. Choose **Apply** or press **Enter** in the viewport. The eligible painted area gets one new Face Set, including any disconnected painted islands. Faces outside the mask, hidden faces, and protected IDs retain their previous assignments.

For a normal-based split of the painted area, switch **Fill Result** to **By Normals** and adjust **Normals Threshold** from **0.9000** to **1.0000**. A higher value requires closer face-plane alignment. The preview shows each connected result in a different color after a stroke. **Escape** discards the session. Blender Undo reverses an application.

Brush masks belong to the current Panel Sets session. The circular brush samples visible faces of the active mesh using projected face centers and the cursor hit. Face Sets follow whole polygons at every brush size.

## Detection and scope

The detector integrates signed normal changes across shared mesh edges, estimates directional bending and filters those measurements using face area and the selected feature width. A surface curving mainly across one axis can form a bevel or groove strip. On dense meshes, a second measurement checks whether nearby face normals also vary in a second direction before treating a strip as a rounded or saddle junction. The detector separates touching strips near confirmed corners. Where two runs share a wall, a change of panel along the opposite shoulder can also separate them. Sharp marks, hard turns of 40° or more, nonmanifold edges and inconsistent winding act as borders.

The measurements are cached during a pick session. Use **Space** for repeated selections on dense meshes. The diffusion work is bounded, so very dense, noisy surfaces can need a different feature width or local stop strokes. A broad curved plate and a broad fillet can be geometrically identical. The sampled width and seed guide that choice. Shallow planar chamfers can appear as panels.

Use an editable base mesh in Sculpt Mode with Dyntopo off and viewport modifiers disabled. Multires at sculpt level zero is supported with other viewport modifiers disabled. Face Sets follow polygon edges. Grooves finer than the mesh resolution require more geometric detail. On meshes with inverted normals, raised and recessed classifications swap. Linked objects sharing a mesh also share its Face Sets.

## Package and verification

Install the ZIP through **Preferences → Add-ons → Install from Disk**. Source is under `extension/`. From this directory, the following commands rebuild the ZIP and run the geometry and viewport checks in Blender.

```text
blender --factory-startup --command extension build --source-dir extension --output-dir .
blender -b --factory-startup --python-exit-code 1 --python verify.py
blender --factory-startup --enable-event-simulate --python-exit-code 1 --python verify_viewport.py
```

The geometry checks cover signed bends, scale and reflection, hidden faces, existing borders, stop strokes, curved noisy ribbons, a closed beveled cube and three voxel remesh resolutions. The viewport check uses simulated events for picking, width sampling, stop strokes, staging, cancellation, apply and undo.

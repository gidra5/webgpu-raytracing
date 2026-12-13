"""Blender 4.3.2 importer: preserve hierarchy/instances and normalize ORCA materials.

Source .pyscene files are reference data and are never executed.
"""
import bpy
import sys
import math
import numpy as np
from pathlib import Path

source, output, scene_id, profile = sys.argv[sys.argv.index('--') + 1:]
source = Path(source)
texture_limit = 512 if profile == 'preview' else 2048
bpy.ops.wm.read_factory_settings(use_empty=True)
if source.suffix.lower() == '.fbx':
    bpy.ops.import_scene.fbx(filepath=str(source), use_anim=True)
elif source.suffix.lower() == '.obj':
    bpy.ops.wm.obj_import(filepath=str(source))
elif source.suffix.lower() == '.ply':
    # The Stanford catalog uses Y-up. Convert to Blender Z-up before glTF exports Y-up again.
    bpy.ops.wm.ply_import(filepath=str(source), forward_axis='NEGATIVE_Z', up_axis='Y')
else:
    raise RuntimeError(f'Unsupported conversion input: {source}')

images = {p.stem.lower(): p for p in source.parent.rglob('*.png')}
if scene_id == 'san-miguel':
    # Changing the color space reloads the original pixels, so do it before resizing.
    for material in bpy.data.materials:
        if not material.use_nodes:
            continue
        for node in material.node_tree.nodes:
            if node.type == 'NORMAL_MAP':
                for link in node.inputs['Color'].links:
                    link.from_node.image.colorspace_settings.name = 'Non-Color'

for image in list(bpy.data.images):
    stem = Path(image.filepath.replace('\\', '/')).stem.lower()
    if stem in images:
        image.filepath = str(images[stem])
        image.reload()
        if max(image.size) > texture_limit:
            scale = texture_limit / max(image.size)
            image.scale(max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale)))

orca = scene_id.startswith(('bistro-', 'emerald-'))
for material in bpy.data.materials:
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    shader = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if shader is None:
        continue
    shader.inputs['Roughness'].default_value = .65
    material.use_backface_culling = False
    if scene_id == 'san-miguel':
        # The OBJ has no map_d entries. Plant cutouts are embedded in map_Kd.
        for link in shader.inputs['Base Color'].links:
            base = link.from_node
            if base.type == 'TEX_IMAGE' and base.image and base.image.depth in (32, 64):
                links.new(base.outputs['Alpha'], shader.inputs['Alpha'])
                material['renderer_alpha_mask'] = True
    if not orca:
        continue
    # ORCA uses BaseColor, DirectX Normal, and packed AO/Roughness/Metalness maps.
    name = material.name.lower().removesuffix('_material')
    matching = {kind: images.get(name + suffix) for kind, suffix in [
        ('base', '_basecolor'), ('normal', '_normal'),
        ('mr', '_specular'), ('emission', '_emissive')]}
    for texture in [n for n in nodes if n.type == 'TEX_IMAGE' and n.image]:
        path = Path(texture.image.filepath.replace('\\', '/'))
        key = path.stem.lower()
        for kind, suffix in [('base', '_basecolor'), ('normal', '_normal'), ('mr', '_specular'), ('emission', '_emissive')]:
            if key.endswith(suffix) and key in images:
                matching[kind] = images[key]
    # Replaced importer nodes retain large unused images unless explicitly released.
    for node in list(nodes):
        if node.type not in ['BSDF_PRINCIPLED', 'OUTPUT_MATERIAL']:
            nodes.remove(node)
    def texture(path, color=False):
        node = nodes.new('ShaderNodeTexImage')
        node.image = bpy.data.images.load(str(path), check_existing=True)
        node.image.colorspace_settings.name = 'sRGB' if color else 'Non-Color'
        return node
    if matching['base']:
        base = texture(matching['base'], True)
        links.new(base.outputs['Color'], shader.inputs['Base Color'])
        # MASK is encoded below after export; do not turn opaque materials transparent.
        if any(word in name for word in ['leaf', 'leaves', 'foliage', 'plant', 'fence', 'chain', 'grate']):
            links.new(base.outputs['Alpha'], shader.inputs['Alpha'])
            material['renderer_alpha_mask'] = True
    if matching['mr']:
        packed = texture(matching['mr'])
        separate = nodes.new('ShaderNodeSeparateColor')
        links.new(packed.outputs['Color'], separate.inputs['Color'])
        links.new(separate.outputs['Green'], shader.inputs['Roughness'])
        links.new(separate.outputs['Blue'], shader.inputs['Metallic'])
    if matching['normal']:
        # Convert DirectX green-down maps to glTF green-up once during preparation.
        image = bpy.data.images.load(str(matching['normal']), check_existing=False)
        image.colorspace_settings.name = 'Non-Color'
        if max(image.size) > texture_limit:
            scale = texture_limit / max(image.size)
            image.scale(max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale)))
        pixels = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        pixels[1::4] = 1 - pixels[1::4]
        pixels[2::4] = np.sqrt(np.maximum(0, 1 - (pixels[0::4]*2-1)**2 - (pixels[1::4]*2-1)**2))*.5+.5
        image.pixels.foreach_set(pixels)
        image.filepath_raw = str(matching['normal'].with_name(matching['normal'].stem + '_gl.png'))
        image.file_format = 'PNG'
        image.save()
        normal = texture(Path(image.filepath_raw))
        normal_map = nodes.new('ShaderNodeNormalMap')
        links.new(normal.outputs['Color'], normal_map.inputs['Color'])
        links.new(normal_map.outputs['Normal'], shader.inputs['Normal'])
    if matching['emission']:
        emission = texture(matching['emission'], True)
        links.new(emission.outputs['Color'], shader.inputs['Emission Color'])
        shader.inputs['Emission Strength'].default_value = 1000 if scene_id == 'bistro-interior' else 1

for image in list(bpy.data.images):
    if image.users == 0:
        bpy.data.images.remove(image)

# ORCA Bistro provides both emissive geometry and duplicate analytic lights.
if scene_id.startswith('bistro-'):
    for obj in list(bpy.data.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)

meshes = [obj for obj in bpy.data.objects if obj.type == 'MESH']
print(f'Profile {profile}: source geometry is {sum(sum(max(0,len(f.vertices)-2) for f in obj.data.polygons) for obj in meshes):,} instanced triangles; texture cap {texture_limit}px', flush=True)
if profile == 'preview':
    for image in bpy.data.images:
        if image.size[0] > 512 or image.size[1] > 512:
            image.scale(min(image.size[0], 512), min(image.size[1], 512))
    triangles = sum(sum(max(0, len(face.vertices) - 2) for face in obj.data.polygons) for obj in meshes)
    ratio = min(1, 250000 / max(1, triangles))
    handled = set()
    for obj in meshes:
        if obj.data.as_pointer() in handled or len(obj.data.polygons) < 16:
            continue
        handled.add(obj.data.as_pointer())
        linked = [other for other in meshes if other.data == obj.data]
        if len(linked) > 1:
            obj.data = obj.data.copy()
        bpy.context.view_layer.objects.active = obj
        modifier = obj.modifiers.new('Prepared preview', 'DECIMATE')
        modifier.ratio = max(ratio, 4 / len(obj.data.polygons))
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        for other in linked:
            other.data = obj.data
        handled.add(obj.data.as_pointer())

if scene_id in ['bunny', 'dragon', 'buddha', 'armadillo']:
    for obj in meshes:
        for face in obj.data.polygons:
            face.use_smooth = True

bpy.ops.export_scene.gltf(filepath=output, export_format='GLB', export_animations=True,
    export_cameras=True, export_lights=True, export_extras=True, export_yup=True,
    export_image_format='AUTO', export_texcoords=True, export_normals=True)
print(f'Prepared {scene_id}: {output}')

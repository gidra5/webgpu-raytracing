"""Time the DIRT demo's ADS construction shaders on a benchmark-dirt.mjs export."""

import argparse
import json
import re
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import glfw
import numpy as np
from OpenGL import GL as gl
from OpenGL.GL.shaders import compileProgram, compileShader

ROOT = Path(".cache/dirt")
NV_CONSERVATIVE = 0x9346
LEVELS = 4  # reductions above the base
IDENTITY = np.eye(4, dtype=np.float32)


def program(name, reuse, buckets):
    # Only expand includes and the engine's compile-time parameters.
    with ZipFile(ROOT / "DIRTDemo.zip") as archive:

        def include(match):
            f = match[1]
            folder = "" if "/" in f else "Global/"
            return archive.read("DIRTDemo/Shaders/Include/" + folder + f).decode(
                "latin1"
            )

        def stage(ext, kind):
            path = "DIRTDemo/Shaders/Tracing/Primitive/Construction/DIRT_" + name
            src = archive.read(path + "." + ext).decode("latin1")
            src = re.sub(r'#include "([^"]+)"', include, src)
            if reuse and "struct NodeTypePrimitive" in src:
                # Optional vertex reuse from section 3. Position-only VBO, three
                # aligned vec4s per triangle. No extra attributes for shading.
                start = src.index("vec4 normal2_tangent1x;")
                src = src[:start] + src[src.index("};", start) :]
                if name == "FillDepth" and ext == "geom":
                    src, count = re.subn(
                        r"(?m)^[ \t]*nodes_primitives\[primitive_id\].*$", "", src
                    )
                    if count != 12:
                        raise ValueError("Unexpected vertex writer")
            for key, value in {
                "NUM_FACES": 6,
                "BUCKET_SIZE": buckets,
                "CONSERVATIVE": 1,
                "MAX_SAMPLES_PER_RAY": 0,
                "BINARY_SEARCH": 0,
                "THICKNESS": 0,
            }.items():
                src = src.replace("__" + key + "__", str(value))
            return compileShader(src, kind)

        stages = [
            stage("vert", gl.GL_VERTEX_SHADER),
            stage("frag", gl.GL_FRAGMENT_SHADER),
        ]
        if name != "FillDepthMipmap":
            stages.append(stage("geom", gl.GL_GEOMETRY_SHADER))
        return compileProgram(*stages, validate=False)


def vao(vertices, reuse=False):
    handle = gl.glGenVertexArrays(1)
    gl.glBindVertexArray(handle)
    buffer = gl.glGenBuffers(1)
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, buffer)
    if reuse:
        vertices = np.pad(vertices.reshape(-1, 3), ((0, 0), (0, 1)))
        gl.glBindBufferBase(gl.GL_SHADER_STORAGE_BUFFER, 3, buffer)
    gl.glBufferData(gl.GL_ARRAY_BUFFER, vertices.nbytes, vertices, gl.GL_STATIC_DRAW)
    gl.glEnableVertexAttribArray(0)
    gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, False, 16 if reuse else 12, None)
    return handle


def storage(binding, size, target=gl.GL_SHADER_STORAGE_BUFFER):
    if target == gl.GL_SHADER_STORAGE_BUFFER and size > gl.glGetIntegerv(
        gl.GL_MAX_SHADER_STORAGE_BLOCK_SIZE
    ):
        raise ValueError("Scene exceeds GL shader storage block limit")
    handle = gl.glGenBuffers(1)
    gl.glBindBuffer(target, handle)
    gl.glBufferData(target, size, None, gl.GL_DYNAMIC_DRAW)
    gl.glBindBufferBase(target, binding, handle)
    return handle


def texture(w, h, layers, fmt):
    handle = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, handle)
    gl.glTexStorage3D(gl.GL_TEXTURE_2D_ARRAY, 1, fmt, w, h, layers)
    for param in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
        gl.glTexParameteri(gl.GL_TEXTURE_2D_ARRAY, param, gl.GL_NEAREST)
    return handle


def framebuffer(tex, face=None):
    handle = gl.glGenFramebuffers(1)
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, handle)
    args = gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, tex, 0
    if face is None:
        gl.glFramebufferTexture(*args)
    else:
        gl.glFramebufferTextureLayer(*args, face)
    if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError("Incomplete framebuffer")
    return handle


def cameras(pose, views):
    # cacheViewPoint operates with positive forward Z. Convert both sides to GL.
    basis = [(1, 2, 3), (-1, 2, -3), (3, 2, -1), (-3, 2, 1), (1, 3, -2), (1, -3, 2)]
    base = np.reshape(pose, (4, 4)).T
    matrices, clips, corners = [], [], []
    for axes, view in zip(basis, views):
        m = np.array([np.sign(i) * base[abs(i) - 1] for i in (*axes, 4)])
        matrices.append(m)
        n, f, u, v = (view[k] for k in ("near", "far", "u", "v"))
        proj = np.array(
            [
                [1 / u, 0, 0, 0],
                [0, 1 / v, 0, 0],
                [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)],
                [0, 0, -1, 0],
            ]
        )
        clips.append(proj @ m)
        inv = np.linalg.inv(m)
        for z in (f, n):
            for y in (v, -v):
                for x in (-u, u):
                    corners.append((inv @ [x * z, y * z, -z, 1])[:3])
    return [np.array(values, np.float32) for values in (matrices, clips, corners)]


def uniform(p, key):
    return gl.glGetUniformLocation(p, "uniform_" + key)


def run(folder, tile, capacity, reuse, cube, buckets):
    data = json.loads((folder / "stack.json").read_text())
    views = data["views"]
    if cube:
        # Fixed square 90-degree faces, independent of the camera image.
        # Use the front clip range on all axes, keeping the exported poses.
        views = [dict(views[0], width=cube, height=cube, u=1, v=1)] * 6
    positions = np.fromfile(folder / "positions.bin", np.float32)
    if positions.size != data["triangles"] * 9 or not np.isfinite(positions).all():
        raise ValueError("Invalid mesh")
    mesh = vao(positions, reuse)
    fullscreen = vao(np.array([-1, -1, 0, 3, -1, 0, -1, 3, 0], np.float32))
    depth, fill, mip = [
        program(name, reuse, buckets)
        for name in ("FillDepth", "FillPrimitives", "FillDepthMipmap")
    ]
    if not reuse:
        storage(3, data["triangles"] * 192)
    storage(2, capacity * 8)
    storage(4, 4, gl.GL_ATOMIC_COUNTER_BUFFER)
    ports = np.array(
        [[0, 0, v["width"] // tile, v["height"] // tile] for v in views], np.float32
    )
    ranges = np.array([[v["near"], v["far"]] for v in views], np.float32)
    width, height = map(int, ports[0, 2:])
    heads = texture(width, height, 1 + 6 * buckets, gl.GL_R32UI)
    gl.glBindImageTexture(0, heads, 0, True, 0, gl.GL_READ_WRITE, gl.GL_R32UI)
    # Pad the bounds texture to keep the last row/column through 2x2 reductions.
    align = 1 << LEVELS
    w, h = [(x + align - 1) // align * align for x in (width, height)]
    bounds = texture(w, h, 6, gl.GL_RG32F)
    layers = framebuffer(bounds)
    empty = gl.glGenFramebuffers(1)
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, empty)
    gl.glFramebufferParameteri(
        gl.GL_FRAMEBUFFER, gl.GL_FRAMEBUFFER_DEFAULT_WIDTH, width
    )
    gl.glFramebufferParameteri(
        gl.GL_FRAMEBUFFER, gl.GL_FRAMEBUFFER_DEFAULT_HEIGHT, height
    )
    gl.glDrawBuffer(gl.GL_NONE)
    gl.glReadBuffer(gl.GL_NONE)
    if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError("Cannot rasterize without attachments")
    reductions = []
    prev = bounds
    for level in range(1, LEVELS + 1):
        w, h = w // 2, h // 2
        dest = texture(w, h, 6, gl.GL_RG32F)
        reductions.append((prev, w, h, [framebuffer(dest, i) for i in range(6)]))
        prev = dest

    gl.glUseProgram(mip)
    gl.glUniformMatrix4fv(uniform(mip, "mvp"), 1, True, IDENTITY)
    face_index = uniform(mip, "cube_index")
    for p in (depth, fill):
        gl.glUseProgram(p)
        gl.glUniformMatrix4fv(uniform(p, "m"), 1, True, IDENTITY)
        gl.glUniform4fv(uniform(p, "viewports"), 6, ports)
        gl.glUniform2fv(uniform(p, "near_far"), 6, ranges)
    gl.glBlendEquation(gl.GL_MAX)
    gl.glActiveTexture(gl.GL_TEXTURE11)
    gl.glViewportArrayv(0, 6, ports)
    stamps = gl.glGenQueries(4)
    clear = np.array([-np.finfo(np.float32).max, 0, 0, 0], np.float32)
    samples = []
    path = [cameras(p, views) for p in data["poses"]]
    for sweep in range(4):
        for step, (matrices, clips, corners) in enumerate(path):
            for p in (depth, fill):
                gl.glUseProgram(p)
                gl.glUniformMatrix4fv(uniform(p, "view_array"), 6, True, matrices)
                gl.glUniformMatrix4fv(uniform(p, "mvp"), 6, True, clips)
                gl.glUniform3fv(uniform(p, "plane_points_wcs"), 48, corners)
            gl.glQueryCounter(stamps[0], gl.GL_TIMESTAMP)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, layers)
            gl.glClearBufferfv(gl.GL_COLOR, 0, clear)
            gl.glEnable(NV_CONSERVATIVE)
            gl.glEnable(gl.GL_BLEND)
            gl.glUseProgram(depth)
            gl.glBindVertexArray(mesh)
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, positions.size // 3)
            gl.glDisable(gl.GL_BLEND)
            gl.glDisable(NV_CONSERVATIVE)
            gl.glMemoryBarrier(gl.GL_SHADER_STORAGE_BARRIER_BIT)
            gl.glQueryCounter(stamps[1], gl.GL_TIMESTAMP)

            gl.glUseProgram(mip)
            gl.glBindVertexArray(fullscreen)
            for src, w, h, targets in reductions:
                gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, src)
                gl.glViewportIndexedf(0, 0, 0, w, h)
                for face, target in enumerate(targets):
                    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, target)
                    gl.glUniform1i(face_index, face)
                    gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
            gl.glQueryCounter(stamps[2], gl.GL_TIMESTAMP)

            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, empty)
            gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, bounds)
            gl.glViewportArrayv(0, 6, ports)
            gl.glEnable(NV_CONSERVATIVE)
            gl.glUseProgram(fill)
            gl.glClearTexImage(heads, 0, gl.GL_RED_INTEGER, gl.GL_UNSIGNED_INT, None)
            gl.glClearBufferData(
                gl.GL_ATOMIC_COUNTER_BUFFER,
                gl.GL_R32UI,
                gl.GL_RED_INTEGER,
                gl.GL_UNSIGNED_INT,
                None,
            )
            gl.glBindVertexArray(mesh)
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, positions.size // 3)
            gl.glDisable(NV_CONSERVATIVE)
            gl.glMemoryBarrier(gl.GL_ALL_BARRIER_BITS)
            gl.glQueryCounter(stamps[3], gl.GL_TIMESTAMP)
            times = np.empty(4, np.uint64)
            for i, query in enumerate(stamps):
                gl.glGetQueryObjectui64v(query, gl.GL_QUERY_RESULT, times[i : i + 1])
            issued = int(
                np.frombuffer(
                    gl.glGetBufferSubData(gl.GL_ATOMIC_COUNTER_BUFFER, 0, 4), np.uint32
                )[0]
            )
            if not 0 < issued < capacity:
                raise RuntimeError(
                    f"Invalid allocation count {issued} for {capacity} slots"
                )
            if sweep and step:
                a, b, c = np.diff(times.astype(np.int64)) / 1e6
                samples.append(
                    {
                        "step": step,
                        "depth": a,
                        "mip": b,
                        "fill": c,
                        "ms": a + b + c,
                        "issued": issued,
                    }
                )
    # Check that the atomics actually populated the lists in each face.
    counts = []
    plane = np.empty((height, width), np.uint32)
    for face in range(6):
        occupied = np.zeros(plane.shape, bool)
        for bucket in range(buckets):
            gl.glGetTextureSubImage(
                heads,
                0,
                0,
                0,
                1 + face * buckets + bucket,
                width,
                height,
                1,
                gl.GL_RED_INTEGER,
                gl.GL_UNSIGNED_INT,
                plane.nbytes,
                plane,
            )
            if plane.max() > issued:
                raise RuntimeError("Invalid head pointer")
            occupied |= plane > 0
        counts.append(int(occupied.sum()))
    if not sum(counts):
        raise RuntimeError("No populated buckets")
    result = {
        "renderer": gl.glGetString(gl.GL_RENDERER).decode(),
        "version": gl.glGetString(gl.GL_VERSION).decode(),
        "tile": tile,
        "buckets": buckets,
        "cube": cube,
        "levels": LEVELS,
        "capacity": capacity,
        "occupied": counts,
        "samples": samples,
    }
    variant = "reuse" if reuse else "dirt"
    suffix = f"cube{cube}-b{buckets}" if cube else str(tile)
    print(
        folder,
        variant,
        suffix,
        counts,
        {
            k: round(float(median(s[k] for s in samples)), 3)
            for k in ("depth", "mip", "fill", "ms", "issued")
        },
    )
    (folder / f"{variant}-{suffix}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("tile", type=int, choices=(1, 2, 4, 8))
    parser.add_argument("capacity", type=int)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--cube", type=int, choices=(256, 512))
    parser.add_argument("--buckets", type=int, choices=(8, 12, 16), default=8)
    args = parser.parse_args()
    if args.cube and args.tile != 1:
        parser.error("--cube sets the actual raster dimensions and requires tile 1")
    if not args.cube and args.buckets != 8:
        parser.error("Non-default bucket counts require --cube")
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    try:
        glfw.window_hint(glfw.VISIBLE, False)
        window = glfw.create_window(32, 32, "DIRT", None, None)
        glfw.make_context_current(window)
        if not glfw.extension_supported("GL_NV_conservative_raster"):
            raise RuntimeError("Need GL_NV_conservative_raster")
        run(
            ROOT / args.scene,
            args.tile,
            args.capacity,
            args.reuse,
            args.cube,
            args.buckets,
        )
    finally:
        glfw.terminate()

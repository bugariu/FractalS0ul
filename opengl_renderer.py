"""OpenGL renderer for the procedural scenes (Mandala, Perlin Noise, Cymatics).

The shaders do the same math as render_engine_tensor in Mandala_Hz_toimg.py,
which renders the scenes with PyTorch; change both together.
"""

import sys

import moderngl
import numpy as np

REQUIRED_GL_VERSION = 330  # OpenGL 3.3 core

VERTEX_SHADER = """
#version 330 core
// one triangle that covers the whole viewport, needs no vertex buffer
void main() {
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}
"""

FRAGMENT_SHADER_HEADER = """
#version 330 core
uniform vec2 resolution;
uniform float t;
uniform float petals;
uniform float frequency;
uniform float folds;
uniform float zoom;
uniform float color_shift;
out vec3 frag_color;

const float PI = 3.14159265358979;

vec3 scene(vec2 position);

// mirror the angle into one of the kaleidoscope's sectors
float fold_angle(float theta, float rotation) {
    if (folds == 0.0) return theta;
    float sector = PI / folds;
    return abs(mod(theta + rotation, sector) - sector * 0.5);
}

void main() {
    // -1..1 vertically, first row is y = -1; same grid as torch.linspace
    vec2 unit = (gl_FragCoord.xy - 0.5) / (resolution - 1.0) * 2.0 - 1.0;
    vec2 position = unit * vec2(resolution.x / resolution.y, 1.0);
    // round down to 8 bit like the torch renderer
    frag_color = floor(clamp(scene(position), 0.0, 1.0) * 255.0) / 255.0;
}
"""

MANDALA_SHADER = """
vec3 scene(vec2 position) {
    float r = length(position) / zoom;
    float theta = fold_angle(atan(position.y, position.x), t * 0.15);
    float wave1 = sin(r * frequency - t * 2.0) * cos(theta * petals + t);
    float wave2 = cos(r * frequency * 0.6 + t * 1.5)
        * sin(theta * petals * 2.0 - t);
    float rings = sin(r * frequency * 1.5 - cos(theta * petals) * 3.0);
    float field = (wave1 + wave2 + rings * 0.5) * exp(-r * 1.35);
    vec3 rgb = vec3(
        sin(field * 3.2 + color_shift),
        cos(field * 4.1 + color_shift + 1.5),
        sin(field * 5.0 + r * 2.5 - color_shift)
    ) * 0.5 + 0.5;
    return pow(clamp(rgb, 0.0, 1.0), vec3(1.3));
}
"""

PERLIN_SHADER = """
// sin() with full float precision: the hash below multiplies it by 43758, so
// the precision of the driver's own sin() would change the whole pattern
float precise_sin(float x) {
    float n = floor(x / PI + 0.5);
    // subtract n * PI in three parts to keep the low bits
    float r = ((x - n * 3.140625) - n * 9.67502593994140625e-4)
        - n * 1.50995799097837643e-7;
    float r2 = r * r;
    float series = r + r * r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0
        + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362880.0 - r2 / 39916800.0))));
    return mod(n, 2.0) == 0.0 ? series : -series;
}

float gradient_dot(vec2 corner, vec2 delta) {
    float angle = fract(precise_sin(dot(corner, vec2(127.1, 311.7))) * 43758.5453)
        * 2.0 * PI;
    return dot(vec2(cos(angle), sin(angle)), delta);
}

float perlin_noise(vec2 point) {
    vec2 cell = floor(point);
    vec2 d = point - cell;
    float n00 = gradient_dot(cell, d);
    float n10 = gradient_dot(cell + vec2(1.0, 0.0), d - vec2(1.0, 0.0));
    float n01 = gradient_dot(cell + vec2(0.0, 1.0), d - vec2(0.0, 1.0));
    float n11 = gradient_dot(cell + vec2(1.0, 1.0), d - vec2(1.0, 1.0));
    vec2 fade = d * d * d * (d * (d * 6.0 - 15.0) + 10.0);
    return mix(mix(n00, n10, fade.x), mix(n01, n11, fade.x), fade.y);
}

vec3 scene(vec2 position) {
    float radius = length(position);
    float theta = fold_angle(atan(position.y, position.x), t * 0.08);
    vec2 direction = vec2(cos(theta), sin(theta))
        + 0.12 * vec2(cos(theta * petals), sin(theta * petals));
    vec2 point = radius / zoom * direction * frequency * 0.08;
    vec2 offset = vec2(t * 0.12, -t * 0.09);

    float noise = 0.0;
    float amplitude = 0.55;
    float amplitude_total = 0.0;
    for (int octave = 0; octave < 4; octave++) {
        noise += perlin_noise(point + offset) * amplitude;
        amplitude_total += amplitude;
        point *= 2.0;
        amplitude *= 0.5;
    }
    noise /= amplitude_total;

    vec3 rgb = vec3(
        sin(noise * 7.0 + color_shift),
        sin(noise * 9.0 + color_shift + 2.1),
        cos(noise * 6.0 - color_shift + radius * 1.5)
    ) * 0.5 + 0.5;
    return clamp(rgb, 0.0, 1.0) * clamp(1.0 - radius * 0.22, 0.45, 1.0);
}
"""

CYMATICS_SHADER = """
vec3 scene(vec2 position) {
    float mode_frequency = max(frequency, 5.0);
    vec2 plate = position / zoom;
    float u = (plate.x + 0.18 * plate.y - 0.08) / 1.52;
    float v = (plate.y + 0.04 * plate.x + 0.02) / 0.78;
    float plate_radius = length(vec2(u, v));

    // standing waves on the plate
    float mode_x = 2.2 + (mode_frequency - 5.0) * 0.11;
    float mode_y = 1.6 + (mode_frequency - 5.0) * 0.065;
    float warp_x = 0.06 * sin(v * 4.0 + sin(u * 3.0));
    float warp_y = 0.05 * sin(u * 3.0 - v * 2.0);
    float primary_mode = cos(PI * mode_x * (u + warp_x))
        * cos(PI * mode_y * (v + warp_y));
    float secondary_mode =
        cos(PI * (mode_x * 0.78 * u + mode_y * 0.34 * v) + 1.2)
        * cos(PI * (mode_y * 0.82 * v - mode_x * 0.2 * u) - 0.65);
    float surface = primary_mode * 0.68 + secondary_mode * 0.32;

    // moving light and its reflections
    vec2 light = vec2(0.48 * cos(t * 0.22), 0.3 * sin(t * 0.17));
    vec2 light_distance = (vec2(u, v) - light) / vec2(0.42, 0.24);
    float reflected_light = exp(-dot(light_distance, light_distance) * 2.0);
    float reflection_phase = u * (12.0 + mode_frequency * 0.35)
        + v * (7.0 + mode_frequency * 0.22) + sin(v * 4.0 + t * 0.3) - t * 1.4;
    float specular = pow(
        clamp((cos(reflection_phase) - 0.72) / 0.28, 0.0, 1.0), 10.0);
    float caustics = pow(
        clamp(0.5 + 0.5 * cos(surface * 8.0 + u * 2.0 - v * 1.5 - t * 0.65),
              0.0, 1.0), 7.0);
    float nodal_glow = exp(-abs(surface) * 26.0);
    float illumination = 0.08 + abs(surface) * 0.12 + caustics * 0.25
        + specular * 0.8 + nodal_glow * 0.22 + reflected_light * 0.2;

    vec3 tint = vec3(0.35, 0.72, 0.83) + vec3(0.25, 0.23, 0.17)
        * (0.5 + 0.5 * sin(color_shift + vec3(0.0, 2.1, 4.2)));
    vec3 rgb = illumination * tint + specular * vec3(0.35, 0.42, 0.5);

    float edge_distance = (plate_radius - 0.955) / 0.014;
    float plate_edge = exp(-edge_distance * edge_distance);
    float plate_mask = clamp((1.0 - plate_radius) * 70.0, 0.0, 1.0);
    return (rgb + plate_edge * vec3(0.2, 0.48, 0.58)) * plate_mask;
}
"""

# in the order of PROCEDURAL_SCENE_NAMES
SCENE_SHADERS = (MANDALA_SHADER, PERLIN_SHADER, CYMATICS_SHADER)


class OpenGLRenderer:
    """Renders the procedural scenes offscreen with fragment shaders."""

    def __init__(self):
        """Create the context and compile the shaders.

        Raises Exception (from moderngl) without OpenGL 3.3.
        """
        # the default X11 backend resets the X error handler, after which X
        # errors that Tk normally ignores end the app; EGL does not touch it
        backend = {"backend": "egl"} if sys.platform == "linux" else {}
        self.context = moderngl.create_context(
            standalone=True, require=REQUIRED_GL_VERSION, **backend
        )
        # Mesa appends driver details in brackets, too long for the status bar
        self.device_name = self.context.info["GL_RENDERER"].split(" (")[0]
        self.vertex_arrays = [
            self.context.vertex_array(
                self.context.program(
                    vertex_shader=VERTEX_SHADER,
                    fragment_shader=FRAGMENT_SHADER_HEADER + shader,
                ),
                [],
            )
            for shader in SCENE_SHADERS
        ]
        self.framebuffer = None

    def render(self, engine, width, height, t, parameters):
        """Render a procedural scene as an 8 bit RGB array (height, width, 3).

        `engine` is the scene's index in PROCEDURAL_SCENE_NAMES. Raises
        RuntimeError if the GPU cannot provide a framebuffer of this size.
        """
        self.resize_framebuffer(width, height)
        uniforms = {
            "resolution": (width, height),
            "t": t,
            "petals": parameters["petals"],
            "frequency": parameters["frequency"],
            "folds": parameters["folds"],
            "zoom": max(parameters["zoom"] / 100.0, 0.1),
            "color_shift": parameters["color"] * 0.0628,
        }
        vertex_array = self.vertex_arrays[engine]
        for name, value in uniforms.items():
            if name in vertex_array.program:  # unused ones are optimized away
                vertex_array.program[name].value = value
        self.framebuffer.use()
        vertex_array.render(moderngl.TRIANGLES, vertices=3)

        pixels = np.empty((height, width, 3), np.uint8)
        # alignment 1: no padding at the end of a row
        self.framebuffer.read_into(pixels, components=3, alignment=1)
        return pixels

    def resize_framebuffer(self, width, height):
        """Make sure the framebuffer has this size; keeps it if it fits."""
        if self.framebuffer is not None:
            if self.framebuffer.size == (width, height):
                return
            self.framebuffer.color_attachments[0].release()
            self.framebuffer.release()
            self.framebuffer = None
        try:
            # not simple_framebuffer: its depth buffer is not needed
            self.framebuffer = self.context.framebuffer(
                [self.context.renderbuffer((width, height))]
            )
        except moderngl.Error as error:
            # the exports report a RuntimeError to the user
            raise RuntimeError(f"OpenGL: {error}") from error

struct Vertex {
    @builtin(position) pos: vec4f,
    @location(0) color: vec4f,
}
@vertex fn vs(@location(0) xy: vec2f, @location(1) color: vec4f) -> Vertex {
    return Vertex(vec4f(xy, 0., 1.), color);
}
@fragment fn fs(v: Vertex) -> @location(0) vec4f {
    return v.color;
}

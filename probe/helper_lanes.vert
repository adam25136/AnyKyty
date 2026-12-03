#version 460
layout(location = 0) in vec2 position;
void main() {
	gl_Position = vec4(position, gl_InstanceIndex == 1 ? 0.2 : 0.5, 1.0);
}

#!/bin/sh
set -e
cd "$(dirname "$0")"
G=${GLSLANG:-glslang}
CC=${CC:-gcc}
VK=${VULKAN_HEADERS:-../3rdparty/Vulkan-Headers/include}
"$G" -V --target-env vulkan1.2 -S vert helper_lanes.vert -o vs.spv
fs() {
	"$G" -V --target-env vulkan1.2 -S frag -DMR=$1 -DFQ=$2 -DEXEC=$3 -DKILL=$4 -DEARLY=$5 -DDIV=$6 -DCTRL=$7 helper_lanes.frag -o fs_mr$1_fq$2_e$3_k$4_z$5_d$6_c$7.spv
}
for mr in 0 1; do
	for fq in 0 1; do
		for ex in 0 1 2; do fs $mr $fq $ex 0 0 0 0; done
		fs $mr $fq 0 0 1 0 0
		fs $mr $fq 0 0 0 1 0
	done
done
fs 0 0 0 1 0 0 0
for ex in 0 1 2; do fs 0 0 $ex 0 0 0 1; done
case "$(uname -s)" in
	Linux) "$CC" -O2 -I"$VK" helper_lanes.c -o helper_lanes -lm -ldl ;;
	*) "$CC" -O2 -I"$VK" helper_lanes.c -o helper_lanes.exe -lm ;;
esac

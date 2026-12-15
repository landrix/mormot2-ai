#!/usr/bin/env bash
# LandrixAI - compiles tools/vk/*.comp to SPIR-V and writes them as Pascal
# constants into src/infer/mormot.ai.infer.vulkan.spv.inc (checked in: the
# build and the run time need no shader compiler)
# - needs glslangValidator (package glslang-tools; without root:
#   apt-get download glslang-tools && dpkg -x glslang-tools_*.deb ~/.local/opt/vk/root)
set -eu
cd "$(dirname "$0")"
GLSLANG=${GLSLANG:-$(command -v glslangValidator || echo ~/.local/opt/vk/root/usr/bin/glslangValidator)}
OUT=../../src/infer/mormot.ai.infer.vulkan.spv.inc
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
ARGS=()
for f in *.comp; do
  n=${f%.comp}
  # matvec8.comp, attndec.comp: only the builds below
  [ "$n" = matvec8 ] && continue
  [ "$n" = attndec ] && continue
  # coopmat16.comp, flashcm.comp: the matrix units, only the builds below
  [ "$n" = coopmat16 ] && continue
  [ "$n" = flashcm ] && continue
  # tohalf.comp: half floats (shaderFloat16, enabled with the matrix units)
  [ "$n" = tohalf ] && continue
  # Vulkan 1.0 SPIR-V: every driver takes it; -Os keeps the constants small
  "$GLSLANG" -V --target-env vulkan1.0 -Os -o "$TMP/$n.spv" "$f" > "$TMP/$n.log" ||
    { cat "$TMP/$n.log"; exit 1; }
  ARGS+=("SPV_$(echo "$n" | tr a-z A-Z)=$TMP/$n.spv")
done
# variants: linear8.comp with subgroup reductions, for Vulkan 1.1 devices
"$GLSLANG" -V --target-env vulkan1.1 -Os -DSUBGROUP -o "$TMP/linear8_sg.spv" linear8.comp   > "$TMP/linear8_sg.log" || { cat "$TMP/linear8_sg.log"; exit 1; }
ARGS+=("SPV_LINEAR8_SG=$TMP/linear8_sg.spv")
# linear8.comp for the experts chosen on the device (-DIDS), plain and subgroup
"$GLSLANG" -V --target-env vulkan1.0 -Os -DIDS -o "$TMP/linear8_ids.spv" linear8.comp > "$TMP/linear8_ids.log" || { cat "$TMP/linear8_ids.log"; exit 1; }
"$GLSLANG" -V --target-env vulkan1.1 -Os -DSUBGROUP -DIDS -o "$TMP/linear8_ids_sg.spv" linear8.comp > "$TMP/linear8_ids_sg.log" || { cat "$TMP/linear8_ids_sg.log"; exit 1; }
ARGS+=("SPV_LINEAR8_IDS=$TMP/linear8_ids.spv" "SPV_LINEAR8_IDS_SG=$TMP/linear8_ids_sg.spv")
# attndec.comp: subgroup arithmetic (Vulkan 1.1), a float or a half-float cache
"$GLSLANG" -V --target-env vulkan1.1 -Os -o "$TMP/attndec.spv" attndec.comp > "$TMP/attndec.log" || { cat "$TMP/attndec.log"; exit 1; }
"$GLSLANG" -V --target-env vulkan1.1 -Os -DKVF16 -o "$TMP/attndec_f16.spv" attndec.comp > "$TMP/attndec_f16.log" || { cat "$TMP/attndec_f16.log"; exit 1; }
ARGS+=("SPV_ATTNDEC=$TMP/attndec.spv" "SPV_ATTNDEC_F16=$TMP/attndec_f16.spv")
# attndec.comp -DFAST (NVIDIA, B22 2e): 2 queries, 4 keys per pass
"$GLSLANG" -V --target-env vulkan1.1 -Os -DFAST -o "$TMP/attndec2.spv" attndec.comp > "$TMP/attndec2.log" || { cat "$TMP/attndec2.log"; exit 1; }
"$GLSLANG" -V --target-env vulkan1.1 -Os -DFAST -DKVF16 -o "$TMP/attndec2_f16.spv" attndec.comp > "$TMP/attndec2_f16.log" || { cat "$TMP/attndec2_f16.log"; exit 1; }
ARGS+=("SPV_ATTNDEC2=$TMP/attndec2.spv" "SPV_ATTNDEC2_F16=$TMP/attndec2_f16.spv")
# variants: the KV cache in half floats (TQwen3Vulkan.KvF16)
for n in qkrope attention flash; do
  "$GLSLANG" -V --target-env vulkan1.0 -Os -DKVF16 -o "$TMP/${n}_f16.spv" $n.comp > "$TMP/${n}_f16.log" || { cat "$TMP/${n}_f16.log"; exit 1; }
  ARGS+=("SPV_$(echo "$n" | tr a-z A-Z)_F16=$TMP/${n}_f16.spv")
done
# attention.comp for heads of up to 512 values (Gemma 4, slice D6e2): blocks
# of 4 queries with 4 output values per invocation, a float or a half-float cache
"$GLSLANG" -V --target-env vulkan1.0 -Os -DMAXQ=4 -DNV=4 -o "$TMP/attention512.spv" attention.comp > "$TMP/attention512.log" || { cat "$TMP/attention512.log"; exit 1; }
"$GLSLANG" -V --target-env vulkan1.0 -Os -DMAXQ=4 -DNV=4 -DKVF16 -o "$TMP/attention512_f16.spv" attention.comp > "$TMP/attention512_f16.log" || { cat "$TMP/attention512_f16.log"; exit 1; }
ARGS+=("SPV_ATTENTION512=$TMP/attention512.spv" "SPV_ATTENTION512_F16=$TMP/attention512_f16.spv")
# the row norms with work groups of 512 and 1024 (backlog B20), where the
# device has them - addnorm.comp of 256 and 512, two columns per invocation
for g in 512 1024; do
  "$GLSLANG" -V --target-env vulkan1.0 -Os -DLOCAL=$g -o "$TMP/rmsnorm$g.spv" rmsnorm.comp > "$TMP/rmsnorm$g.log" || { cat "$TMP/rmsnorm$g.log"; exit 1; }
  ARGS+=("SPV_RMSNORM$g=$TMP/rmsnorm$g.spv")
done
for g in 256 512; do
  "$GLSLANG" -V --target-env vulkan1.0 -Os -DLOCAL=$g -o "$TMP/addnorm$g.spv" addnorm.comp > "$TMP/addnorm$g.log" || { cat "$TMP/addnorm$g.log"; exit 1; }
  ARGS+=("SPV_ADDNORM$g=$TMP/addnorm$g.spv")
done
# matvec8.comp once per weight type (2 Q8_0, 3 Q4_K, 4 Q6_K, 5 Q5_0, 7 Q4_0,
# 8 Q5_1), with one or two features per 32 invocations (suffix _F2), with and
# without subgroup reductions
for t in 2:Q8 3:Q4K 4:Q6K 5:Q50 7:Q40 8:Q51; do
  d=${t%%:*}
  # Q4_K: the weights as 16-byte words (matvec8.comp, W4)
  w4=
  [ $d = 3 ] && w4=-DW4
  for f in 1 2; do
    n=${t#*:}
    [ $f = 2 ] && n=${n}_F2
    "$GLSLANG" -V --target-env vulkan1.0 -Os $w4 -DDTYPE=${d}u -DFEAT=${f}u -o "$TMP/mv_$n.spv" matvec8.comp > "$TMP/mv_$n.log" || { cat "$TMP/mv_$n.log"; exit 1; }
    "$GLSLANG" -V --target-env vulkan1.1 -Os -DSUBGROUP $w4 -DDTYPE=${d}u -DFEAT=${f}u -o "$TMP/mv_${n}_sg.spv" matvec8.comp > "$TMP/mv_${n}_sg.log" || { cat "$TMP/mv_${n}_sg.log"; exit 1; }
    ARGS+=("SPV_MATVEC8_$n=$TMP/mv_$n.spv" "SPV_MATVEC8_${n}_SG=$TMP/mv_${n}_sg.spv")
  done
done
# coopmat16.comp (backlog B31 P0): cooperative matrices, half floats and the
# Vulkan memory model need SPIR-V 1.3 at least
"$GLSLANG" -V --target-env vulkan1.1 -Os -o "$TMP/coopmat16.spv" coopmat16.comp > "$TMP/coopmat16.log" || { cat "$TMP/coopmat16.log"; exit 1; }
ARGS+=("SPV_COOPMAT16=$TMP/coopmat16.spv")
# gemm8.comp on the matrix units (backlog B31 P1), the same SPIR-V 1.3;
# CM_FLAGS (e.g. '-DNSG=4 -DCK=64') tries other tiles - with GEMM_CM_* of
# mormot.ai.infer.backend.vulkan.pas set to match
"$GLSLANG" -V --target-env vulkan1.1 -Os -DCOOPMAT ${CM_FLAGS:-} -o "$TMP/gemm8_cm.spv" gemm8.comp > "$TMP/gemm8_cm.log" || { cat "$TMP/gemm8_cm.log"; exit 1; }
ARGS+=("SPV_GEMM8_CM=$TMP/gemm8_cm.spv")
# its build on activations in half floats (B31 P2), and their conversion
"$GLSLANG" -V --target-env vulkan1.1 -Os -DCOOPMAT -DXHALF ${CM_FLAGS:-} -o "$TMP/gemm8_cm_xh.spv" gemm8.comp > "$TMP/gemm8_cm_xh.log" || { cat "$TMP/gemm8_cm_xh.log"; exit 1; }
"$GLSLANG" -V --target-env vulkan1.1 -Os -o "$TMP/tohalf.spv" tohalf.comp > "$TMP/tohalf.log" || { cat "$TMP/tohalf.log"; exit 1; }
ARGS+=("SPV_GEMM8_CM_XH=$TMP/gemm8_cm_xh.spv" "SPV_TOHALF=$TMP/tohalf.spv")
# the kernels that make the inputs of those products, writing them in half
# floats too (B31 P2): float16_t, so SPIR-V 1.3 and shaderFloat16 as above
for g in "" 256 512; do
  l=
  [ -n "$g" ] && l=-DLOCAL=$g
  "$GLSLANG" -V --target-env vulkan1.1 -Os -DXHALF $l -o "$TMP/addnorm${g}_xh.spv" addnorm.comp > "$TMP/addnorm${g}_xh.log" || { cat "$TMP/addnorm${g}_xh.log"; exit 1; }
  ARGS+=("SPV_ADDNORM${g}_XH=$TMP/addnorm${g}_xh.spv")
done
for n in swiglu attnmerge; do
  "$GLSLANG" -V --target-env vulkan1.1 -Os -DXHALF -o "$TMP/${n}_xh.spv" $n.comp > "$TMP/${n}_xh.log" || { cat "$TMP/${n}_xh.log"; exit 1; }
  ARGS+=("SPV_$(echo "$n" | tr a-z A-Z)_XH=$TMP/${n}_xh.spv")
done
# flashcm.comp: the prefill attention on the matrix units (backlog B31 P2), a
# half-float cache only; FA_FLAGS (e.g. '-DNSG=8 -DKT=64') tries other tiles -
# with FLASH_CM_* of mormot.ai.infer.model.qwen3.vulkan.pas to match
"$GLSLANG" -V --target-env vulkan1.1 -Os -DKVF16 ${FA_FLAGS:-} -o "$TMP/flashcm_f16.spv" flashcm.comp > "$TMP/flashcm_f16.log" || { cat "$TMP/flashcm_f16.log"; exit 1; }
ARGS+=("SPV_FLASH_CM_F16=$TMP/flashcm_f16.spv")
python3 spv2pas.py "$OUT" "${ARGS[@]}"
echo "written: $OUT (${#ARGS[@]} shaders)"

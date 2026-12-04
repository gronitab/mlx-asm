#ifndef MLX_ASM_QWEN4_H
#define MLX_ASM_QWEN4_H

#include <stddef.h>
#include <stdint.h>

#ifdef AI_HAS_METAL
/* Run Qwen4-35B-A3B-Q8_0 (multi-shard GGUF) on Apple Silicon Metal GPU.
   Returns 0 on success. */
int mlxasm_run_qwen4(const char *shard0_path, const char *shader_path,
                     const char *spec_shader_path, const char *draft_path,
                     int n_draft, const char *prompt, int max_new, int raw);
#endif

#endif

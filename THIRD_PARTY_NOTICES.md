# Third-party notices

vkllm is Copyright (C) 2026 Pasquale Nicola Popolizio, licensed under the GNU
Affero General Public License v3.0 or later (see `LICENSE`). Parts of it are
derived from, or include material from, the projects below. Their licenses
are compatible with the AGPL; this file keeps the notices those licenses ask
for.

The Rust crates that vkllm links are not listed here: their licenses go in
`THIRD-PARTY-LICENSES.md`, which is generated for each binary release (see
`release-tools/README.md`).

vkllm ships no model weights, tokenizer files or images. Models are
downloaded by the user and keep their own licenses (the server's
`/api/show` returns a model's license).

## llama.cpp / ggml (MIT)

https://github.com/ggml-org/llama.cpp

- Pre-tokenizer regular expressions in `crates/engine/src/tokenizer.rs`
  (from `src/llama-vocab.cpp`).
- Tokenizer test vectors `crates/engine/tests/data/gemma4-vocab.inp` and
  `gemma4-vocab.out` (from `models/ggml-vocab-gemma-4.gguf.inp` / `.out`).
- Model graphs and kernels written following llama.cpp (Gemma 3 and 4, the
  Gemma 4 multi-token-prediction draft model, Nemotron-H / Mamba2 and
  Nemotron 3.5's multi-token prediction head, Qwen 4's `qwen4exp` graph in
  `crates/engine/src/model/qwen4.rs` and its kernels: hyper-connections,
  Gated DeltaNet, QSA block selection and the Engram n-gram hash; Qwen 3.5
  and 3.6's `qwen35` and `qwen35moe` graphs in
  `crates/engine/src/model/qwen35.rs`, from `src/models/qwen35.cpp`,
  `qwen35moe.cpp` and `delta-net-base.cpp`, with the Gated DeltaNet and
  gated attention they share with Qwen 4 in `model/gdn.rs` and
  `model/gated_attn.rs`, and their multi-token prediction head in
  `model/mtp.rs`, from `graph_mtp` in `qwen35.cpp` and `qwen35moe.cpp` and
  the `draft-mtp` driver in `common/speculative.cpp`; MoE routing, sampler
  order), the GGUF file format and the ggml quantization block layouts
  (with IQ4_NL's level table `kvalues_iq4nl`, IQ4_XS's scales and the NVFP4 block, in
  `crates/gguf/src/dequant.rs` and `crates/engine/shaders/quant*/`).
- Inkling 2's `inkling2` and `inkling2_loop` graph in
  `crates/engine/src/model/inkling.rs` and its kernels (the `ink_*.wgsl`
  shaders), from `src/models/inkling2.cpp` and `inkling2-loop.cpp`; its
  DSpark draft model in `crates/engine/src/model/spark.rs` and the
  `spark_*.wgsl` shaders, from `src/models/dflash.cpp`, `dspark.cpp` and the
  `draft-dspark` driver in `common/speculative.cpp`; its image encoder in
  `crates/engine/src/inkling_vision.rs`, from
  `tools/mtmd/models/inkling2v.cpp` and the `inkling2v` preprocessing in
  `tools/mtmd/mtmd-image.cpp`.
- Qwen 3.5 and 3.6's image encoder in `crates/engine/src/qwen_vision.rs`,
  from `tools/mtmd/models/qwen3vl.cpp`, with the image preprocessing of
  `tools/mtmd/mtmd-image.cpp` (`calc_size_preserved_ratio` and
  `resize_pillow`, llama.cpp's port of Pillow's bicubic filter); the image
  tokens' multi-axis rotary positions in
  `crates/engine/src/model/qwen_images.rs`, from `tools/mtmd/mtmd.cpp` and
  `mtmd-helper.cpp`; ggml's interleaved M-RoPE (`GGML_ROPE_TYPE_IMROPE`)
  in `crates/engine/shaders/qk_rope_store.wgsl` and its vision rotary
  embedding (`GGML_ROPE_TYPE_VISION`) in the encoder.
- Gemma 4 E2B and E4B's per-layer embeddings and shared key/value caches
  (`crates/engine/src/model/ple.rs`, `crates/engine/shaders/ple_mul.wgsl`),
  from `src/models/gemma4.cpp`.
- MiniCPM5's output format in `crates/engine/src/output.rs`
  (`MiniCpm5Tools`, `may_be_string`) and the test of its template's
  detection in `crates/engine/src/prompt.rs`, from
  `common/parsers/minicpm5.cpp`, `common/chat.cpp` and
  `common/json-schema.cpp`; the Python-style `tojson` filter in
  `crates/engine/src/chat.rs`, written to match `common/jinja/value.cpp`.
- Amazon Ergo's `ergo` graph in `crates/engine/src/model/ergo.rs` and the
  shaders `rms_resid.wgsl` and `rms_expert.wgsl`, from
  `src/models/ergo.cpp`; its DSpark draft model in
  `crates/engine/src/model/spark.rs`, from `src/models/dflash.cpp` and
  `dspark.cpp`.
- The IQ2_XXS codebook (`iq2xxs_grid`, from `ggml/src/ggml-common.h`) in
  `crates/gguf/src/iq2.rs` and `crates/engine/shaders/iq2_xxs_grid.wgsl`,
  and the block layout read by `crates/engine/shaders/quant/iq2_xxs.wgsl`.
- The naming of split GGUF files and their metadata keys, read by
  `crates/gguf/src/reader.rs` and `lib.rs`.
- Gemma 4 E2B and E4B's audio input in `crates/engine/src/gemma_audio.rs`
  and the shaders `audio_attn.wgsl` and `glu_dwconv.wgsl`: decoding as
  `tools/mtmd/mtmd-helper.cpp` does, the log-mel features of
  `tools/mtmd/mtmd-audio.cpp` (its Gemma 4 preprocessor and 30-second
  segments) and the conformer encoder of `tools/mtmd/models/gemma4a.cpp`.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Ollama (MIT)

https://github.com/ollama/ollama

- `crates/engine/src/prompt/nemotron.rs`: a port of Ollama's
  `model/renderers/nemotron3nano.go` (its `nemotron-3-nano` and
  `nemotron-3.5-nano` variants).
- `crates/engine/src/prompt/qwen4.rs`: a port of Ollama's
  `model/renderers/qwen4.go` (the `qwen4` renderer).
- `crates/engine/src/prompt/qwen35.rs`: a port of Ollama's
  `model/renderers/qwen35.go` (the `qwen3.5` renderer, used by the Qwen 3.5
  and 3.6 tags), with Go's `json.Marshal` escaping and `%v` number format
  from `model/renderers/json.go` and `qwen3coder.go`.
- `crates/engine/src/prompt/inkling2.rs`: a port of Ollama's
  `model/renderers/inkling2.go` (the `inkling2` renderer), and Inkling 2's
  output parser (`Inkling2` in `crates/engine/src/output.rs`), a port of
  `model/parsers/inkling2.go`.
- Speculative decoding with Nemotron 3.5's multi-token prediction head
  (`crates/engine/src/model/mtp.rs`) pairs hidden states and tokens the way
  Ollama's runner does.
- Qwen 3.5 and 3.6 images: the `[img-N]` tags of the `qwen3.5` renderer
  (`RenderImgTags`) in `crates/engine/src/prompt/qwen35.rs`, which vkllm
  then swaps for the images as Ollama's runner does, and the model's vision
  projector layer in the store.
- The gpt-oss "harmony" fallback template in `crates/engine/src/prompt.rs`.
- The choice of the GGUF's chat template over Ollama's
  (`ollama_prefers_chat_template` in `crates/engine/src/prompt.rs`, from
  `shouldPreferChatTemplate` and the capability checks beside it in
  `server/images.go`, and `thinking/template.go`), and the key order of tools given to Jinja templates
  (`tool_value` in `crates/engine/src/chat.rs`, from `api.Tool` in
  `api/types.go`).
- Behaviour reproduced for compatibility: the Go `text/template` functions
  and data Ollama gives templates (`crates/engine/src/gotmpl.rs`), message
  collation, request options such as `draft_num_predict`, the native `/api`
  routes and their streaming formats, the
  registry protocol and the on-disk model store layout.

```
MIT License

Copyright (c) Ollama

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## miniaudio (public domain or MIT No Attribution)

https://github.com/mackron/miniaudio, Copyright 2026 David Reid.

- `crates/engine/src/gemma_audio.rs`: the resampler (`resample_linear` and
  its `Biquad` low-pass sections) is a port of miniaudio's
  `ma_linear_resampler`, `ma_lpf` and `ma_biquad` (its output length that
  of `ma_calculate_frame_count_after_resampling`), and its sample format
  conversions follow `ma_pcm_*_to_f32`, so that vkllm decodes audio as
  llama.cpp does (llama.cpp vendors miniaudio in
  `vendor/miniaudio/miniaudio.h`). vkllm uses miniaudio under MIT No
  Attribution:

```
MIT No Attribution

Copyright 2026 David Reid

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Hugging Face Transformers (Apache-2.0)

https://github.com/huggingface/transformers, Copyright 2018- The Hugging Face team.

- Llama 3.2 Vision (`mllama`) image preprocessing and vision encoder in
  `crates/engine/src/vision.rs` and the CPU reference in
  `crates/engine/src/reference.rs`, written in Rust from
  `MllamaImageProcessor`, `MllamaVisionModel` and `multi_modal_projector`.
- Chat template rendering settings in `crates/engine/src/chat.rs`.
- Qwen 4 (`crates/engine/src/model/qwen4.rs` and its kernels): the forward
  pass was checked against Transformers' `qwen4_exp` modelling code.
- Qwen 3.5 and 3.6 (`crates/engine/src/model/qwen35.rs`, `gdn.rs`,
  `gated_attn.rs`): the forward pass was checked against Transformers'
  `qwen3_5` and `qwen3_5_moe` modelling code (`Qwen3_5GatedDeltaNet`, whose
  gated norm uses SiLU, `Qwen3_5Attention`, the sparse MoE block with its
  sigmoid-gated shared expert).
- Qwen 3.5 and 3.6's image encoder (`crates/engine/src/qwen_vision.rs`) and
  image positions (`crates/engine/src/model/qwen_images.rs`): checked
  against Transformers' `Qwen3_5VisionModel`, `smart_resize` and
  `get_rope_index`.

No Transformers source file is included; the credit covers the Rust
re-implementation. License text: see "Apache License 2.0" below.

## Hugging Face Diffusers (Apache-2.0)

https://github.com/huggingface/diffusers, Copyright The HuggingFace Team.

- `crates/engine/src/image/`: the Z-Image and FLUX.2 [klein] pipelines, the
  `AutoencoderKL` decoder with tiled decoding, and the flow-matching
  scheduler, written in Rust from `ZImagePipeline`,
  `ZImageTransformer2DModel`, `Flux2KleinPipeline`, `AutoencoderKL` and
  `FlowMatchEulerDiscreteScheduler`.

No Diffusers source file is included; the credit covers the Rust
re-implementation. License text: see "Apache License 2.0" below.

## Gemma 4 chat template (Apache-2.0)

`crates/engine/tests/data/gemma4.jinja` is Google's Gemma 4 chat template
(author: Google Gemma Engineering Team, see the file's header), used as test
data only and not built into the programs. Gemma 4 is released under the
Apache License 2.0 (see below).

## MiniCPM5 chat template (Apache-2.0)

`crates/engine/tests/data/minicpm5.jinja` is OpenBMB's MiniCPM5 chat
template, as embedded in the MiniCPM5 1B GGUF (`tokenizer.chat_template`),
used as test data only and not built into the programs. MiniCPM5 is
released under the Apache License 2.0 (see below).

## Fonts built into vkllm-ui

- **Cantarell Regular**, embedded on Linux by the `sctk-adwaita` crate for
  Wayland window title bars. SIL Open Font License 1.1:

  Copyright (c) 2009-2011, Understanding Limited (dave@understandinglimited.com),
  Copyright (c) 2010-2011, Jakub Steiner (jimmac@gmail.com).

- **Iced-Icons**, the icon font of the `iced` GUI toolkit (glyphs generated
  with Fontello), under iced's MIT license (listed with the crates in
  `THIRD-PARTY-LICENSES.md`).

### SIL Open Font License 1.1

```
SIL OPEN FONT LICENSE

Version 1.1 - 26 February 2007

PREAMBLE

The goals of the Open Font License (OFL) are to stimulate worldwide development of collaborative font projects, to support the font creation efforts of academic and linguistic communities, and to provide a free and open framework in which fonts may be shared and improved in partnership with others.

The OFL allows the licensed fonts to be used, studied, modified and redistributed freely as long as they are not sold by themselves. The fonts, including any derivative works, can be bundled, embedded, redistributed and/or sold with any software provided that any reserved names are not used by derivative works. The fonts and derivatives, however, cannot be released under any other type of license. The requirement for fonts to remain under this license does not apply to any document created using the fonts or their derivatives.

DEFINITIONS

"Font Software" refers to the set of files released by the Copyright Holder(s) under this license and clearly marked as such. This may include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the copyright statement(s).

"Original Version" refers to the collection of Font Software components as distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting, or substituting — in part or in whole — any of the components of the Original Version, by changing formats or by porting the Font Software to a new environment.

"Author" refers to any designer, engineer, programmer, technical writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS

Permission is hereby granted, free of charge, to any person obtaining a copy of the Font Software, to use, study, copy, merge, embed, modify, redistribute, and sell modified and unmodified copies of the Font Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components, in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled, redistributed and/or sold with any software, provided that each copy contains the above copyright notice and this license. These can be included either as stand-alone text files, human-readable headers or in the appropriate machine-readable metadata fields within text or binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font Name(s) unless explicit written permission is granted by the corresponding Copyright Holder. This restriction only applies to the primary font name as presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font Software shall not be used to promote, endorse or advertise any Modified Version, except to acknowledge the contribution(s) of the Copyright Holder(s) and the Author(s) or with their explicit written permission.

5) The Font Software, modified or unmodified, in part or in whole, must be distributed entirely under this license, and must not be distributed under any other license. The requirement for fonts to remain under this license does not apply to any document created using the Font Software.

TERMINATION

This license becomes null and void if any of the above conditions are not met.

DISCLAIMER

THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM OTHER DEALINGS IN THE FONT SOFTWARE.
```

## Apache License 2.0

```

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

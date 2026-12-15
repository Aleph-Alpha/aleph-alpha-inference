# Changelog

## [4.0.0](https://github.com/Aleph-Alpha/aleph-alpha-inference/compare/v3.1.0...v4.0.0) (2026-12-15)


### ⚠ BREAKING CHANGES

* support vLLM 0.35 ([#27](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/27))

### Features

* support vLLM 0.35 ([#27](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/27)) ([fd23ecd](https://github.com/Aleph-Alpha/aleph-alpha-inference/commit/fd23ecd159a77efab78065d766d5f00914cccb94))

## [3.1.0](https://github.com/Aleph-Alpha/aleph-alpha-inference/compare/v3.0.1...v3.1.0) (2026-12-12)


### Features

* serve Bienenelfe 1.1 with a tensor parallel size of 2 ([#24](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/24)) ([ff75eb6](https://github.com/Aleph-Alpha/aleph-alpha-inference/commit/ff75eb673c56f08f2f215116b54c474be916516c))
* serve Bienenelfe 1.1 with an FP8 KV cache ([#23](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/23)) ([b002bfe](https://github.com/Aleph-Alpha/aleph-alpha-inference/commit/b002bfe39f16755abd607939d5e73675757b1741))


### Documentation

* add Bienenelfe Mini to the README ([#26](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/26)) ([1a3f41f](https://github.com/Aleph-Alpha/aleph-alpha-inference/commit/1a3f41feb7e5d736600a747450ba5c32013ab7e4))

## [3.0.1](https://github.com/Aleph-Alpha/aleph-alpha-inference/compare/v3.0.0...v3.0.1) (2026-12-10)


### Bug Fixes

* Update readme ([#21](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/21)) ([9fb6721](https://github.com/Aleph-Alpha/aleph-alpha-inference/commit/9fb6721481ac51e66b817a944be292eea371f5a7))

## [3.0.0](https://github.com/Aleph-Alpha/aleph-alpha-inference/compare/v2.0.0...v3.0.0) (2026-12-03)


### ⚠ BREAKING CHANGES

* The plugin registers the new names only.
    - HF `model_type`: `bienenelfe1`, `bienenelfe1_1` (was `kolibri1`,
    `kolibri1_1`)
    - vLLM architectures: `Bienenelfe1ForCausalLM`,
    `Bienenelfe1_1ForCausalLM`
    - reasoning and tool call parsers: `bienenelfe1`, `bienenelfe`
    - environment variables: `BIENENELFE_VLLM_*` (was `KOLIBRI_VLLM_*`)
    - module `aleph_alpha_inference.bienenelfe1` (was `.kolibri1`)
    Checkpoints need a `config.json` with the new `model_type` and
    `architectures`.

### Miscellaneous Chores

* rename Kolibri to Bienenelfe ([#16](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/16)) ([#18](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/18)) ([9c50ed5](https://github.com/Aleph-Alpha/aleph-alpha-inference/commit/9c50ed5a67116ead722ccfcd18a80deb15970455))

## [2.0.0](https://github.com/Aleph-Alpha/aleph-alpha-inference/compare/v1.0.0...v2.0.0) (2026-11-23)


### ⚠ BREAKING CHANGES

* Add Kolibri 1.1 support ([#11](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/11))

### Features

* Add Kolibri 1.1 support ([#11](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/11)) ([86625b4](https://github.com/Aleph-Alpha/aleph-alpha-inference/commit/86625b45b3a7ad3e54848c495fb875b4610d9b0d))

## [1.0.0](https://github.com/Aleph-Alpha/aleph-alpha-inference/compare/v0.0.1...v1.0.0) (2026-10-02)


### Features

* serve Kolibri 1 with vLLM ([707dd85](https://github.com/Aleph-Alpha/aleph-alpha-inference/commit/707dd8567d54775b56cd936d0955199f46a3733a))

## 0.0.1 (2026-09-29)


### Miscellaneous Chores

* release 0.0.1 ([#2](https://github.com/Aleph-Alpha/aleph-alpha-inference/issues/2)) ([db9be80](https://github.com/Aleph-Alpha/aleph-alpha-inference/commit/db9be80c242a025279599541cd6a7cc410928d51))

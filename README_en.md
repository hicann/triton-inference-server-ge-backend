# README

English | [简体中文](./README.md)

## New Version Features v2.4.0

1. Supports directly loading **OM offline models**: the `.om` file compiled by ATC no longer needs to be compiled online by GE, saving the first graph building time and significantly accelerating the startup of large models.
2. **OM dynamic batch gears**: after gears are configured with `--dynamic_batch_size` at compilation, the gear is automatically selected for execution based on the actual batch of each request at runtime.
3. **Multi-input OM**: one OM can contain multiple inputs, all of which can properly participate in computation.
4. **Strict validation during OM loading**: an error with the cause is immediately reported for unsupported data types, H/W dynamic gears, dynamic dimensions not on axis 0 and other cases, preventing initialization from continuing with incorrect metadata.
5. Configuration parsing errors are no longer swallowed: invalid `data_type` in `config.pbtxt` immediately reports an error and exits instead of silently degrading (issue #89).

* Confirm the version when downloading the image from AscendHub. If an old-version image is used, manually download the source code and compile a new backend to support the new features.

## Version Features v2.3.0

1. Supports adding options for global, session and graph to further tune the model. For related cases, see [Performance tuning methodology](#performance-tuning-methodology).
2. Supports converting eligible models into static graphs in gear mode to improve throughput performance.
3. Describes how to further improve performance by combining gear mode, core locking and precision adjustment.

* Confirm the version when downloading the image from AscendHub. If an old-version image is used, manually download the source code and compile a new backend to support the new features.

## Version Features v2.2.0

1. Supports reading model input and output information from the onnx file. If input and output are not specified in config, they are automatically read from the file;
2. Adjusts the dynamic graph to use the multi-Session mode under multiple instances, improving concurrent throughput (memory usage increases);
3. Supports the small-batch dynamic merging feature in dynamic batch scenarios and improves throughput together with multi-Session;
4. Supplements the tuning methodology and the best practices of the cnclip model;
5. Supports the multi-model feature and can start multiple models simultaneously to improve memory utilization;
6. Supports dynamic shape scenarios where the dynamic dimension is not on axis 0;
7. Supports pb files of TensorFlow.

## Introduction

ge-backend connects to the NPU ecosystem based on the triton inference server framework, quickly serving traditional CV\NLP models.
For details about the triton inference server, see:
<https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html>

### Implementation Principles

The triton inference server provides Custom backend APIs, allowing the NPU device to be connected through a custom backend.

1. Install the backend file libtriton_npu_ge.so compiled in this project to {Triton-server source code installation directory}/backends/npu_ge/ and start the triton-inference-server. When loading models, the server selects the npu_ge backend to distribute inference requests based on the model settings.
2. ge_backend performs inference in GE graph building mode and is implemented in C++. It supports GE graph optimization, UB fusion and multi-stream parallelism, providing higher throughput for serving models.
3. To use this framework, convert the model into the ONNX format, a TensorFlow frozen graph (`.pb`) or an ATC-compiled offline model (`.om`), and configure the model-related config and version information following the triton-inference-server specifications. Inputs and outputs of a TensorFlow model must be explicitly configured in config. The input and output information of an OM is read by the backend from the model descriptor, and `dims` in config must be written as the complete shape including batch (see the description below).

### Feature Support

|  Feature | Description |Support Status |
|  ------  | ------   |------   |
|  Multi-model |Supports starting multiple models on one server| √ |
|  Multi-instance |The model can process multiple requests simultaneously. This feature must be used with multi-stream parallelism or multiple devices| √ |
|  Multi-device support |One model can run on multiple devices simultaneously, and each device can be configured with more than 1 instance| √ |
|  Multi-device load balancing|Requests are dynamically allocated based on the number of tasks on each device when multiple devices are used | Currently only the scenario where all requests have the same shape is supported  |
|  Dynamic batch|Supports scenarios where axis 0 of input and output is variable| √ |
|  GE static graph |Fixes the shape to allocate all memory during graph initialization, improving graph execution efficiency| √ |
|  Multi-stream parallelism |The NPU supports multiple streams in multi-instance scenarios, improving NPU utilization| √ |
|  Core locking |Configures the number of Cube and Vector cores used by each stream to improve throughput in multi-stream scenarios| √ |
|  Non-axis-0 dynamics |Supports dynamic shapes where the dynamic dimension is not on axis 0| √ * |
|  Automatic configuration | Automatically reads input and output from the onnx model without configuration| √ |
|  Output shape resolved at runtime | When a dimension of the output can be determined only after graph execution (such as NonZero, CTC decoding and Unique), the shape and byte count are parsed from the real NPU output | √ ** |
|  OM offline model | Directly loads ATC compilation artifacts, skipping GE online compilation for faster startup | √ *** |
|  OM dynamic batch | Configures multiple batch gears during OM compilation, and the gear is selected for execution based on the actual batch at runtime | √ *** |
|  Multi-input OM | One OM can contain multiple inputs | √ |

* If the output contains dynamic axes, specify the relationship between the axes and those in input when exporting onnx. For details, see [Converting a Torch model to onnx](docs/en/quick_start.md#executing-inference)
** If a dynamic output axis neither appears in input nor can be computed from input (such as the number of non-zero elements or decoding time steps), you do not need to provide a specific value: write `-1` for the dimension in config (or write only `name`/`data_type` for the whole entry), and the backend parses the output based on the real output after execution. Within the same request, the shapes of this output across samples must be consistent, and they can differ between requests.
*** OM usage points and restrictions: ① The shape is fixed during ATC conversion. Use `max_batch_size: 0` in config and write the batch into `dims` (such as `[1,4]`). ② When dynamic batch gears are enabled, use `max_batch_size: N` in config. The request batch must match a compiled gear (such as 1/4/8); otherwise, a clear error is reported. ③ H/W dynamic gears and dynamic dimensions not on axis 0 are not supported currently. The loading is directly rejected and the reason is described in the log. ④ An OM is bound to the SoC model and CANN version. The model must be converted again after the device is changed or CANN is upgraded.

## Quick Start

For details, see the [Quick start](docs/en/quick_start.md) document to learn how to quickly connect to the NPU using this backend from 0 to 1 and serve small models.

### Compilation Dependency Versions

Compilation requires **CANN toolkit**, **onnxruntime 1.23.2** (the official C++ distribution package containing `include/` and `lib/`) and an installed **Triton Inference Server**. The header files and dynamic libraries of onnxruntime must be of the same version. Compiling with header files of an earlier version (such as 1.12) fails because `Session::GetInputNames()` and the parameterless `GetSymbolicDimensions()` are missing. Do not use `libonnxruntime.so` from the `pip` wheel to match header files of another version. For complete requirements and installation methods, see [Compilation environment requirements](docs/en/quick_start.md#compilation-environment-requirements).

## Troubleshooting and Tools

If you encounter problems during service startup or inference, see the [Troubleshooting](docs/en/troubleshooting.md) document to locate the specific problem.

## Performance Tuning Methodology

For this document, see [Performance tuning methodology](docs/en/performance_tuning_methodology.md) to improve model throughput step by step and achieve the best performance. At the end of the document, cnclip model migration is used as an example to describe the complete process from conversion and integration to running and tuning.

## Related Information

* [Contributing guide](CONTRIBUTING_en.md)
* [License](LICENSE)
* [SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ge)

## Contact Us

The functions and documents of this project are continuously updated and improved. Paying attention to the latest version is recommended.

* **Feedback**: submit issues through GitCode [Issues](https://gitcode.com/cann/triton-inference-server-ge-backend/issues).
* **Community interaction**: join the discussion through GitCode [Discussions](https://gitcode.com/cann/triton-inference-server-ge-backend/discussions).
* **WeChat group**: add [GE小助手] and mention that you need to join the [triton-ge-backend交流群]. The assistant will add you to the corresponding group:
![](docs/en/figures/geas.jpg)

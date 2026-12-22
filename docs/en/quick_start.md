# Quick Start

This document uses examples to describe the complete process of model file preparation, service startup, trial inference and performance testing, helping you quickly familiarize yourself with and use this plugin.

## Environment Preparation

For 910B or 310P, obtain and run the related container directly from AscendHub. For other models, create the container by following the tutorial below.

### Obtaining the AscendHub Image

Log in to the Ascend image repository at <https://www.hiascend.com/developer/ascendhub>

Search for "triton-inference-server-ge-backend"

Select the corresponding image version based on the Ascend device information. (Currently only the 910B and 310P versions based on cann8.3.rc1 have been uploaded. For other versions, you need to create the image by yourself.)

### Creating an Image by Yourself

The project provides the image creation file for 910B. Create the image by referring to the 'Dockerfile' in the project. If a different model or a different cann version is used, replace the base image by yourself.

### Entering the Container

Run the following commands to enter the container:

```bash
docker run -itd --privileged --name=triton_npu --net=host --shm-size=500g \

    --device /dev/davinci1 \

    --device /dev/davinci_manager \

    --device /dev/devmm_svm \

    --device /dev/hisi_hdc \

    -v /usr/local/dcmi:/usr/local/dcmi \

    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \

    -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \

    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \

    -v /etc/ascend_install.info:/etc/ascend_install.info \

    -v /data/:/data/ \

    -v /home/:/home/ \

    -it {*image name*} bash



docker exec -it triton_npu bash

```

## Compiling the ge backend

If the AscendHub image is used, the related binaries have been placed in the /opt/tritonserver related directories and no recompilation is required.

If you compile the code by yourself, configure the environment by referring to the Dockerfile and then run the following commands:

```bash
git clone https://gitcode.com/cann/triton-inference-server-ge-backend.git

cd triton-inference-server-ge-backend

bash build.sh

```

After the execution is complete, the npu_ge folder and related .so files are created in the backends directory of `TRITON_HOME_PATH` (default `/opt/tritonserver`).

### Compilation Environment Requirements

Before compilation, ensure that the following dependencies have been properly installed and the environment variables have been configured:

| Dependency | Installation Path | Description |

| --- | --- | --- |

| CANN toolkit | `/usr/local/Ascend/ascend-toolkit/latest` | Run `source set_env.sh` before compilation |

| onnxruntime | `/opt/onnxruntime` | **Version 1.23.2**. The official C++ distribution package (`onnxruntime-linux-x64-1.23.2.tgz` / `onnxruntime-linux-aarch64-1.23.2.tgz`, containing `include/` and `lib/`) must be used. See the description below. |

| Triton Inference Server | `$TRITON_HOME_PATH` (for example `/opt/tritonserver`) | Must have been installed. Build artifacts are placed in its `backends/` directory |

| Python3 + torch | — | `build.sh` automatically determines the CXX11 ABI through `torch.compiled_with_cxx11_abi()`. If torch is missing or detection fails, a WARNING is printed and the setting falls back to `USE_CXX11_ABI=OFF`. The compilation is not interrupted |

<font color="#dd0000"> Note:</font> The **header files and dynamic libraries of onnxruntime must come from the same release version**, and the version must not be earlier than the 1.23.2 series. Tests show that compilation with ORT 1.12 header files fails (that version has neither `Session::GetInputNames()` nor the parameterless `GetSymbolicDimensions()`):

```text
error: no matching function for call to 'Ort::Unowned<Ort::TensorTypeAndShapeInfo>::GetSymbolicDimensions()'

error: 'struct Ort::Session' has no member named 'GetInputNames'

error: 'struct Ort::Session' has no member named 'GetOutputNames'

```

Do not take `libonnxruntime.so` from the wheel of `pip download onnxruntime` to match header files elsewhere. The wheel contains no C++ headers, and a header-library version mismatch also causes compilation failures or abnormal runtime behavior. The correct practice is to download the official C++ distribution package and decompress it to `/opt/onnxruntime` following the `Dockerfile` approach, and add `/opt/onnxruntime/lib` to `LD_LIBRARY_PATH`.

### Build Parameter Description

`build.sh` supports the following parameters. View them using `bash build.sh --help`:

| Parameter | Default Value | Description |

| --- | --- | --- |

| `--build-type <*type*>` | `Release` | Build type. The value can be `Release` or `Debug` |

| `--incremental` | Disabled (full build) | Incremental compilation. By default, the `build/` directory is cleared first |

| `--tritonserver-version <*version*>` | `r24.02` | Triton Inference Server version, which is also the git tag of the common/core/backend repositories |

| `--tritonserver-home-path <*path*>` | `/opt/tritonserver` | Triton installation path. It can also be specified by the environment variable `TRITON_HOME_PATH` |

| `--onnxruntime-path <*path*>` | `/opt/onnxruntime` | onnxruntime installation path |

| `--cxx11-abi <*mode*>` | `auto` | PyTorch C++ ABI value. The value can be `on`, `off` or `auto`. `auto` means detecting torch, and `on`/`off` can explicitly override the detection result |

| `--help` | — | Displays help information |

<font color="#dd0000"> Note:</font>

- `--tritonserver-version` specifies the version of the entire Triton Inference Server (such as `r24.02`), corresponding to the git tags of the official repositories (common/core/backend), not the version of the `tritonserver` binary.

- Parameters with values (`--build-type`, `--tritonserver-version`, `--tritonserver-home-path`, `--onnxruntime-path`, `--cxx11-abi`) must be followed by a non-empty valid value (the first four items cannot start with `-`). Otherwise, the script reports an error, prints the help information and exits.

### Compilation Examples

```bash

# Compile with default parameters (r24.02, Release)

bash build.sh



# Compile with a specified Triton version

bash build.sh --tritonserver-version r24.02



# Incremental Release compilation

bash build.sh --build-type Release --incremental

```

## Executing Inference

Currently, this project requires models to be converted into onnx or TensorFlow frozen graph pb files for online compilation.

### Converting a Torch Model to onnx

Ascend adaptation does not support the latest onnx versions. To run a model on the NPU, you need to export the model by yourself. Do not use the onnx file downloaded from the official website; otherwise, model compilation or inference errors may occur!!!

You can export the model using the built-in torch capability. Export:

``` python

import torch.onnx

torch.onnx.export(model,

            (image, text),

            'model.onnx',

            input_names=['image','text'],

            output_names=['unnorm_image_features',"unnorm_text_features"],

            dynamic_axes={

                'image':{0:"bs", 2:"width", 3:"height"},

                'text':{0:"bs"},

                'unnorm_image_features':{0:"bs", 2:"width", 3:"height"},

                'unnorm_text_features':{0:"bs", 2:"width", 3:"height"}

            },

            export_params=True,

            do_constant_folding=False,

            opset_version=14,

            verbose=True)

```

Descriptions:

model.onnx is the name of the generated onnx file.

input_names is the names of the input parameters.

output_names is the names of the output parameters.

opset_version is the compilation version used. Version 14 is recommended by default. For details, see the Ascend documents.

dynamic_axes specifies dynamic axes. For example, if axis 0 of image is the batch size, declare {0:"bs"}.

For questions about other fields, see the official document [torch.onnx.export API description](https://docs.pytorch.org/docs/stable/onnx.html).

<font color="#dd0000"> Note:</font>

The current version supports only axis 0 as bs, and non-0 axes support dynamics. To support the NPU computation process, it is recommended that the axis names appearing in output exist in input, or the axis names in output are computation expressions that can be computed from existing values in input.

- Example 1: all dynamic axis names appearing in the output value 'unnorm_text_features':{0:"bs", 2:"width", 3:"height"} exist in input;

- Example 2: axis 2 in the output value 'unnorm_text_features':{0:"bs", 2:"width*3600/2+height"} is a computation expression, and the corresponding axis size can be obtained by computation. Currently only the +-*/() operators are supported.

If an output axis neither comes from input nor can be obtained by computation (typically the number of non-zero elements of `NonZero`, the time steps of CTC/CRNN decoding and the number of deduplicated elements of `Unique`), the shape of the axis can be determined only after the graph is executed. In such scenarios, **you do not need to provide a specific value in config**. Write `-1` for the dimension (or do not configure dims, see the table below). The backend parses the shape and byte count from the real tensors output by the NPU after execution and then splits and backfills the responses by request.

After the execution is complete, the model.onnx model file is generated in the current path.

The generated onnx file can be optimized using the onnxsim tool.

```bash
pip install onnxsim

onnxsim  model.onnx new_model.onnx

```

After the execution is complete, the comparison between nodes before and after the optimization is output.

#### Appendix: Shape Types Supported by the Plugin

| onnx File Shape | Example | config Configuration | Support Status |

| ------ | ------ | ------ | ------ |

| Fully static | [1, 3, 224, 224] | Manually configured as [1,3,224,224] | Dynamic and static graphs supported |

| Fully static | [1, 3, 224, 224] | Not configured | Dynamic and static graphs supported |

| Axis 0 is the batch axis and other axes have fixed shapes | [bs, 3, 224, 224] | Manually configured as [1,3,224,224] | Dynamic and static graphs supported |

| Axis 0 is the batch axis and other axes have fixed shapes | [bs, 3, 224, 224] | Manually configured as [-1,3,224,224] | Dynamic and static graphs supported (multiple batches are split into multiple one-batch items for computation) |

| Axis 0 is the batch axis and other axes have fixed shapes | [bs, 3, 224, 224] | Not configured | Dynamic and static graphs supported (multiple batches are split into multiple one-batch items for computation) |

| Axis 0 is the batch axis and other axes contain -1 | [bs, 3, width, height] | Manually configured as [1,3,224,224] | Dynamic and static graphs supported |

| Axis 0 is the batch axis and other axes contain -1 | [bs, 3, width, height] | Manually configured as [-1,3,224,224] | Dynamic and static graphs supported (multiple batches are split into multiple one-batch items for computation) |

| Axis 0 is the batch axis and other axes contain -1 | [bs, 3, width, height] | Manually configured as [-1,3,-1, -1] | Dynamic graph supported; static graph not supported |

| No batch axis and -1 exists | input0[m,k], input1[k,n], output[m,n] | Manually configured as static [2,3] and [3,4] | Dynamic graph and static graph supported |

| No batch axis and -1 exists | input0[m,k], input1[k,n], output[m,n] | Manually configured as [-1, -1] and [-1, -1] | Dynamic graph supported; static graph not supported |

| No batch axis and -1 exists | input0[m,k], input1[k,n], output[m,n] | Not configured | Dynamic graph supported; static graph not supported |

| Output axes cannot be derived from input (NonZero/CTC and so on) | [bs, 4] → [bs, 2, -1] | Output manually configured as [2,-1] | Dynamic graph supported (shapes parsed after execution) |

| Output axes cannot be derived from input (NonZero/CTC and so on) | [bs, 4] → [bs, 2, -1] | Output not configured | Dynamic graph supported (automatically completed and parsed after execution) |

- According to the specifications, if max_batch_size>0 is configured in config, axis 0 is the BS axis by default and does not need to be configured. For example, for input0 with the shape [-1, 3, 224, 224], if max_batch_size: 8 is configured, the shape of input0 is configured as [3, 224, 224]. If max_batch_size=0 or is not configured, you need to specify whether the bs axis is a fixed value or -1.

- "Not configured" in the table means that the `input`/`output` entries in config contain only `name` and `data_type` without `dims`. In this case, the backend reads the real shapes from the onnx graph and automatically completes them (axis 0 is automatically removed when `max_batch_size > 0`), so no manual filling is required. If an entry has neither `dims` nor a determinate shape in the onnx graph, the dimension is processed as a dynamic dimension.

- In scenarios where the output shape can be determined only after execution, the backend parses the shape and byte count from the real tensors returned by the NPU. The output lengths of requests in the same merged batch can differ, but **within the same request (including all its batch samples), the output shape must be consistent**. Otherwise, the request returns an error.

### Converting a TensorFlow Model to pb

The process of saving the graph and weights in TensorFlow is called freezing, which generates a protobuf file, referred to as a pb file. Exporting and saving the pb file uses the native TensorFlow framework capabilities. Only some step examples are briefly provided below.

1. Save the SavedModel model.

```python
tf.saved_model.save(network, "save_path")

```

The following files/folders are generated in the save_path folder:

```text
|--- save_model.pb     # Saves the network structure

|--- variables         # Storage directory of weight parameters

|--- assets            # Storage directory of required external files, such as the initialized vocabulary file

```

1. Freeze the pb model.

Load the SavedModel model exported in the preceding step and freeze the SavedModel model into a pb model with weights. The code example is as follows.

``` python

import tensorflow as tf

from tensorflow import keras

from tensorflow.keras import models

from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from tensorflow.python.framework import graph_util



# Load the SavedModel model

saved_model_dir = "save_path"

model = tf.saved_model.load(saved_model_dir)

# Initialize signatures

infer = model.signatures["serving_default"]

# Freeze the pb file with weights

frozen_func = convert_variables_to_constants_v2(infer)

tf.io.write_graph(graph_or_graph_def=frozen_func.graph,

                     logdir="./",

                     name="frozen_graph.pb",

                     as_text=False)

```

For details about TensorFlow migration, see [TensorFlow model migration](https://www.hiascend.com/document/detail/zh/TensorFlowCommunity/850/migration/tfmigr2/tfmigr2_000077.html).

### Trial Run

After the model files are obtained, try the inference service using the triton inference server.

Following the triton inference server specifications, create the corresponding description files for the model as follows.

#### Model Directory Creation

Create a model folder with a structure similar to the following:

```text
models

└── cnclip

    ├── 1

    │   └── model.onnx # Or model.pb

    └── config.pbtxt

```

Descriptions:

cnclip is the model name.

1 is the model version.

model.onnx or model.pb is the model file for inference.

config.pbtxt is the model description. The content is as follows:

```json
name: "cnclip"

backend: "npu_ge"

max_batch_size: 128

input [

  {

    name: "image"

    data_type: TYPE_FP32

    dims: [3, 224, 224  ]

  }

]

output [

  {

    name: "unnorm_image_features"

    data_type: TYPE_FP32

    dims: [512 ]

  }

]

instance_group [{

  count: 1

}

]

parameters: [

{

  key: "device_ids",

  value: {string_value: "2"}

}

]



```

Descriptions:

name is the model name, which must be the same as the folder name in models.

backend: set it to npu_ge to instruct the server to use this backend for model inference.

max_batch_size is the maximum bs. Set it when axis 0 is bs. If a static graph is used, delete this field.

input and output contain the model input and output names, types and other information. dims has three writing styles: filling specific values, filling `-1` for dynamics, or omitting it. Filled specific values must be consistent with onnx; otherwise, an error is reported. If `-1` is filled or the field is omitted, the backend completes or derives the values by itself.

If input and output are omitted entirely, or only name/data_type is written without dims, the program reads them from the onnx file and automatically completes them (axis 0 is automatically removed when max_batch_size > 0), supporting the dynamic axis mode. If an output axis can neither be derived from input nor be computed (such as NonZero and CTC decoding), write `-1` for the dimension or omit it, and the value is parsed from the real output after execution. For details about restrictions, see [Converting a Torch Model to onnx](#converting-a-torch-model-to-onnx). <font color="#dd0000">Tensorflow does not support automatic obtaining currently.</font>

instance_group.count is the number of instances. Set it to 1 during testing. If the multi-stream parallelism solution or multi-device inference is used later, adjust the number of instances as required.

parameters.device_ids are the device IDs used by the model. For multiple devices such as two or three devices, enter 2,3.

The current version supports dynamic bs and the fully static mode. Static graphs usually deliver better performance. Choose as required by the service:

1. If bs is dynamic, limit the maximum batch by configuring max_batch_size.

    Axis 0 in input and output does not need to be declared. For example, in the preceding example, image is 4-dimensional with axis 0 as bs and does not need to be declared. Follow the triton inference server specifications.

2. If bs is static, remove max_batch_size and declare the size of axis 0 in input and output, such as dims: [1, 3, 224, 224] in the preceding example. Static graphs also support omitting dims, which is automatically completed by onnx, provided that the corresponding shape in onnx is a fixed value. If the model in onnx contains dynamic axes, the static graph cannot be enabled.

When the shapes of all inputs and outputs are fixed, add the following parameter to enable static graph inference:

```json
parameters: [

{

  key: "static_model",

  value: {string_value: "1"}

}

]

```

#### Model Startup

Note: Do not run the server with the working directory inside the models folder, because meta files generated during execution cause errors when the server reads and executes models.

After the model folder is created, run the following command to try the inference service:

```bash
/opt/tritonserver/bin/tritonserver --model-repository {/path/to/models} \

--http-port=9000 --grpc-port=9002 \

--backend-config=npu_ge,ge.aicoreNum="12|10" \

--backend-config=npu_ge,static_model="1" \

--backend-config=npu_ge,profiling="dynamic" \

--backend-config=npu_ge,dump_graph="1"

```

--model-repository is the model folder path. As described in the preceding section, enter the path of models.

For available parameters, see the documents related to the triton inference server.

Based on the official version, this plugin adds the following parameters:

--backend-config=npu_ge,ge.aicoreNum configures the number of cube and vector cores used by a single stream when the static graph is enabled. The value on the left of | is the number of cube cores and the value on the right is the number of vector cores. It is recommended that you adjust the values based on the cv usage of the model. Disabled by default.

--backend-config=npu_ge,static_model: whether to enable the GE static graph. It can be enabled only when all shapes are fixed values. It can also be configured in config.pbtxt. Configure only one of them. Disabled by default.

--backend-config=npu_ge,profiling: whether to enable profiling. If the value is true, static collection is used and starts immediately after the program runs. If the value is dynamic, another thread is required. For details, see the Ascend documents. After profiling is enabled, the profiling folder is generated in the current directory. Disabled by default.

--backend-config=npu_ge,dump_graph: whether to dump the GE graph. Disabled by default.

<font color="#dd0000"> Note: ge parameters are classified into global, session and graph parameters. If ge.xxx is directly entered, it is used as a global parameter. If session.ge.xxx or graph.ge.xxx is added, it is used as a session or graph parameter respectively. For the supported parameters, see [Huawei Ascend Graph construction API options](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendgraphapi/atlasgeapi_07_0150.html).   </font>

After the startup is complete, the corresponding HTTP port information is displayed in the output.

```text
I1113 03:06:28.108960 4560 grpc_server.cc:2519] Started GRPCInferenceService at 0.0.0.0:9002

I1113 03:06:28.109231 4560 http_server.cc:4637] Started HTTPService at 0.0.0.0:9000

I1113 03:06:28.150615 4560 http_server.cc:320] Started Metrics Service at 0.0.0.0:8002

```

#### Client Invocation

The service in this section uses the `cnclip` model, HTTP port `9000`, input `image` and output `unnorm_image_features`. After dependencies are installed in the client environment, directly run the following commands:

```bash

pip install 'tritonclient[http]' numpy

python - <<'PY'

import numpy as np

import tritonclient.http as httpclient



image = np.random.rand(1, 3, 224, 224).astype(np.float32)

inputs = [httpclient.InferInput("image", image.shape, "FP32")]

inputs[0].set_data_from_numpy(image)

outputs = [httpclient.InferRequestedOutput("unnorm_image_features")]

with httpclient.InferenceServerClient("localhost:9000") as client:

    response = client.infer("cnclip", inputs, outputs=outputs)

    print(response.as_numpy("unnorm_image_features"))

PY

```

`example/client.py` in the repository is used for the standalone ResNet example and accesses the `resnet` model and HTTP port `8000` by default. For the running steps, see [ResNet example](../../example/README_en.md).

## Performance Test

Use the NVIDIA official tool perf_analyzer to test the performance of the triton-inference-server.

Pull the image:

```bash
export RELEASE=23.02

docker pull nvcr.io/nvidia/tritonserver:${RELEASE}-py3-sdk

docker run --rm --privileged -it --net=host nvcr.io/nvidia/tritonserver:${RELEASE}-py3-sdk

```

After entering the container, call the tool to test the model:

```bash
perf_analyzer -m cnclip \

-x 1 \

-i http \

-u localhost:9000 \

-b 1 \

--shape image:3,224,224 \

--concurrency-range 16

```

Parameters:

-m sets the model name, such as cnclip \

-x sets the model version. Set the actual version of the model to test, such as 1 \

-i sets the communication protocol. The value can be http|grpc \

-u sets the communication URL, such as localhost:9000 \

-b sets the batch size. If the shape is static, this parameter is not required \

--shape specifies the model inputs by input name, such as image:3,224,224. If -b is set, the bs dimension does not need to be written \

--concurrency-range sets the concurrency. Set it to a single value such as 16, or a range with a step such as 1:16:1 (start:end:step) \

-v -v enables verbose logs

After the execution succeeds, the corresponding throughput information is printed.

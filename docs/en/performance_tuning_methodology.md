# Performance Tuning Methodology

Model optimization has a general process. This document first describes the general optimization methods and then uses the cnclip model as an example to describe the complete process of model integration, running and optimization.

## Summary of Optimization Steps

### 1. Enabling Automatic Small-Batch Merging

The triton server supports merging multiple small-batch requests into one large batch within the interval set by you in high-throughput mode, improving NPU utilization. Taking the image process of the cnclip model as an example, configure the dynamic batch parameters in config.pbtxt:

``` json

dynamic_batching {

  max_queue_delay_microseconds: 10000  # Maximum waiting delay before merging (microseconds), adjustable

  preferred_batch_size: [4, 8]    # Preferred batch sizes for merging (optional)

}

```

* Note: This mode supports only the case where axis 0 is the dynamic bs axis and other axes are fixed!!!

The parameters are described as follows: within 10ms, if multiple requests can be merged into a batch of 4 or 8, they are merged and then computed.

If all requests are 1bs: execution starts when 4bs is reached and 8bs is never reached, so adjust the values based on the request status. If tests show that the throughput is the best at 8bs, it is recommended that preferred_batch_size keep only 8.

If the requests are random: requests are concatenated in the request order, and those reaching 4 or 8 bs are merged to accelerate computation.

In the ideal case, for example, with 8 concurrent requests each of 1bs, if the 8 concurrent requests arrive at the server within 10ms, they are merged into one 8bs inference task, and responses are split and returned after inference. This practice is beneficial only when processing 8 1bs inference tasks takes longer than processing one 8bs task. Therefore, test the affinity batch by yourself before filling in the values.

Since 8 requests are ideally merged into one inference task and each NPU is recommended to have no more than 8 streams, 8 streams can process 8*8 requests, that is, 64 concurrent tasks, in the ideal case. Modify count and other information in config as follows:

``` json

instance_group [{

  count: 8

}

]



parameters: [

{

  key: "device_ids",

  value: {string_value: "2"}

}

]



parameters: [

{

  key: "device_exec_blocks",

  value: {string_value: "8"}

}

]

```

count determines the number of created instances, and each instance corresponds to a stream. Setting count to 8 keeps it consistent with the recommended number of streams on a single device (no more than 8), so no more streams need to be started. The device_exec_blocks parameter limits the number of pipelines supported on each device. Set it to 8 here as well.

On one device, the 8 instances each dynamically merge 8 requests into one inference task in the ideal case, supporting up to 8*8=64 concurrent requests. When the throughput is high, requests are merged into exactly 8 streams for processing, achieving the optimal throughput. If count is set to a value greater than 8, the extra instances do not improve throughput but only increase the waiting queue and occupy idle streams immediately. Therefore, set count to 8.

Test data:

Test with 1bs and concurrency 1 without enabling dynamic small-batch merging:

```text
Request concurrency: 1

  Client:

    Request count: 3445

    Throughput: 191.355 infer/sec

    Avg latency: 5224 usec (standard deviation 306 usec)

    p50 latency: 5220 usec

    p90 latency: 5393 usec

    p95 latency: 5677 usec

    p99 latency: 6408 usec

    Avg HTTP time: 5218 usec (send/recv 110 usec + response wait 5108 usec)

  Server:

    Request count: 0

Inferences/Second vs. Client Average Batch Latency

Concurrency: 1, throughput: 191.355 infer/sec, latency 5224 usec

```

Because the tiling computation of each node in the dynamic graph is performed on the CPU side and can be sent to the NPU for execution only after the computation is complete, the performance is poor in the single-stream 1bs case.

Test with 1bs and 64 concurrent requests after enabling small-batch merging:

```text
Request concurrency: 64

  Client:

    Request count: 23940

    Throughput: 1329.13 infer/sec

    Avg latency: 48084 usec (standard deviation 13285 usec)

    p50 latency: 47319 usec

    p90 latency: 49055 usec

    p95 latency: 49707 usec

    p99 latency: 51560 usec

    Avg HTTP time: 48075 usec (send/recv 319 usec + response wait 47756 usec)

  Server:

    Request count: 0

Inferences/Second vs. Client Average Batch Latency

Concurrency: 64, throughput: 1329.13 infer/sec, latency 48084 usec

```

The performance improvement is obvious. Analyze through profiling:

![](./figures/dynamic_batch_combine.png)

It can be seen that under 64 concurrent requests, the NPU utilization is significantly improved and bubbles are significantly reduced.

This optimization can also be combined with core locking to improve the p99 metrics.

<font color="#dd0000"> Note:
Although this method significantly improves throughput, properly plan resources in overall consideration. This method trades CPU for NPU performance. Currently a single device under test alone uses 64 cores. If a server has 8 devices and all use this method, the performance can never reach 8*single-device throughput. Therefore, comprehensively consider the usage scenario and adjust the concurrency.
</font>

#### 1.1 Using the Gear Mode

When bs in the requests is determined to be less than or equal to the maximum affinity bs, for example, max_batch_size <= max [2, 4, 8] in the preceding example, generate static graphs for different bs values through gears, so that inference is performed in graph sinking mode to further improve throughput.

For example, with preferred_batch_size: [2, 4, 8], requests are ideally merged into 2, 4 or 8 bs for inference. However, in some periods, the number of requests is too small to concatenate into 2, 4 or 8, and requests of 1, 3, 5, 6 or 7 bs may be formed. Therefore, ensure that the gears cover all bs values when configuring gears.

Enable the mode through config.pbtxt or command line parameters. In the preceding example, the model has one input with the shape image:[-1,3,224,224]. The configuration example is as follows:

```json
parameters: [

{

  key: "graph.ge.inputShape",

  value: {string_value: "image:-1,3,224,224"}

}

]



parameters: [

{

  key: "graph.ge.dynamicDims",

  value: {string_value: "1;2;3;4;5;6;7;8"}

}

]



parameters: [

{

  key: "graph.ge.dynamicNodeType",

  value: {string_value: "1"}

}

]

```

Alternatively, append parameters to the command line to enable the mode:

```bash
--backend-config=npu_ge,graph.ge.inputShape="image:-1,3,224,224" \

--backend-config=npu_ge,graph.ge.dynamicDims="1;2;3;4;5;6;7;8"  \

--backend-config=npu_ge,graph.ge.dynamicNodeType="1"

```

If there are multiple inputs, see [Huawei Ascend Graph construction API options](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendgraphapi/atlasgeapi_07_0150.html) for detailed configuration.

* Note: Too many dynamicDims values prolong the model compilation process.

#### 1.2 Trying Core Locking

In small-batch scenarios, using full cores per stream for a small model incurs high startup overhead. Improve the throughput by reducing the startup overhead through controlling a smaller number of cores. The enabling methods support config.pbtxt and command line parameters:

``` bash

parameters: [

{

  key: "ge.aicoreNum",

  value: {string_value: "12|10"}

}

]

```

Or

``` bash

--backend-config=npu_ge,ge.aicoreNum="12|10"

```

12|10 means that each stream uses 12 cube cores and 10 vector cores. The maximum numbers of AICore-CubeCores and AICore-VectorCores contained in Ascend AI processors of different product models can be viewed in the "${INSTALL_DIR}/\<arch\>-linux/data/platform_config/xxx.ini" file.

Adjust the specific values based on the CV core usage of the model itself. Both excessively large and small values affect throughput. Approach the optimal value step by step through performance tests after adjustment.

For details, see [Huawei Ascend Graph construction API options](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendgraphapi/atlasgeapi_07_0150.html) for detailed configuration.

### 2. Converting a Dynamic Graph to a Static Graph

If the inference scenario has no dynamic batch, consider using a static graph for inference. (If bs is always 1, consider using small-batch merging for optimization, which delivers better throughput than directly using this section.) After the onnx model is compiled, the dynamic graph mode is used by default. In this mode, because input may contain dynamic shapes, the memory required by each node cannot be fully computed at the compilation stage and must be dynamically computed based on the real input. The memory computation is performed on the CPU side, so HostBound caused by the CPU side may occur. To achieve the best performance, if input can be changed to static shapes, the memory required by each node can be directly computed at the compilation stage, and the execution can sink to the NPU. The CPU no longer participates in computation during execution, maximizing NPU utilization.

The GE static graph supports the gear scenario and the fully static scenario:

#### 2.1 Gear Scenario

If non-bs axes in input contain dynamic axes and the specific shapes are fixed gears, for example, the image shape [1,3,-1,1] of the cnclip model where the last two axes have only the values 224,224 or 336,336, convert the execution graph into a static graph through gears.

```json
parameters: [

{

  key: "graph.ge.inputShape",

  value: {string_value: "image:1,3,-1,-1"}

}

]



parameters: [

{

  key: "graph.ge.dynamicDims",

  value: {string_value: "224,224;336,336"}

}

]



parameters: [

{

  key: "graph.ge.dynamicNodeType",

  value: {string_value: "1"}

}

]

```

Alternatively, append parameters to the command line to enable the mode:

```bash
--backend-config=npu_ge,graph.ge.inputShape="image:1,3,-1,-1" \

--backend-config=npu_ge,graph.ge.dynamicDims="224,224;336,336"  \

--backend-config=npu_ge,graph.ge.dynamicNodeType="1"

```

For details, see [Huawei Ascend Graph construction API options](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendgraphapi/atlasgeapi_07_0150.html) for detailed configuration.

#### 2.2 Fully Static Scenario

The non-dynamic gear scenario means that all model input shapes are specific values.

Add the configuration through config:

```json

parameters:

{

  key: "static_model"

  value: {string_value: "1"}

}

```

Or configure through the startup parameter

```bash

--backend-config=npu_ge,static_model="1"

```

This enables the static graph. Choose which method to use by yourself.

To check whether it takes effect, collect Profiling data and check whether all nodes are static. For the collection tool, see [How to Use Profiling](tools/Profiling.md)

### 3. Model Optimization

After converting the dynamic graph to a static graph, use Netron to check whether nodes do not need computation. After conversion to a static graph, some nodes may cause the static graph to fall back to the dynamic graph. The locating method is to collect Profiling data. Taking the CN_CLIP model as an example, after enabling the static graph mode directly with the original model, analyze the Profiling results together with Netron to determine whether the whole graph can sink and which nodes can be deleted. As with deleting the Mod node in the preceding section, the goal is to sink the whole graph.

After conversion to a static graph, some models may contain large blocks of nodes that become fixed values but cannot be automatically optimized by the compiler, requiring manual analysis. Some can be handled by manually editing the onnx graph or by using auxiliary tools. In practice, we found that onnxsim can downward merge some fixed nodes and eliminate nodes whose inputs are all fixed, such as Mod, thereby optimizing the model.

The optimization result of CN_CLIP using the onnxsim tool is as follows:

![](./figures/cnclip_7.png)

It can be seen that after optimization, CN_CLIP optimizes fixed computation nodes such as Mod and has far fewer nodes than the original graph.

*Note: MindStudio can be used for model and computation graph visualization. Download and install it from the Ascend community (<https://www.hiascend.com>). Netron can be used online (<https://netron.app>) or obtained from <https://github.com/lutzroeder/netron>. For other debugging tools in the repository, see [docs/tools](./tools/).*

### 4. Multi-Stream Parallelism + Core Locking

When the value of instance_group.count in config is greater than 1, multi-stream parallelism is used for execution in either the dynamic graph mode or the static graph mode. It is recommended that count not be too large; otherwise, the stability of a single inference is affected and p99 increases. It is recommended that the value not exceed 8.

In the dynamic graph mode, the CPU side needs to dynamically compute the input shape of each node and the maximum throughput cannot be achieved. If the throughput target cannot be met by adjusting count in the dynamic graph mode, convert to a static graph and observe the throughput.

The GE graph mode currently implements core locking, which limits a Stream to using only part of the Vector cores and part of the Cube cores, leaving the remaining resources for other Streams. The more cores an operator uses when starting cores, the higher the consumption. For small models, especially small-shape scenarios, using all cores wastes resources. If the cores are properly split so that multiple streams use the CV cores at the same time, the effect is better than that of a single Stream.

Common core locking parameters (C|V) include "12|10" and "7|10". These parameters are empirical values. You can also find the best core locking values by testing the actual model. Enable the core locking function of this framework through the following command parameter:

```bash

--backend-config=npu_ge,ge.aicoreNum="12|10"

```

* Note: The number of CV cores varies with the chip model. The number of CV cores cannot exceed that of the current chip. For the number of CV cores of a specific chip, see [Huawei Ascend Graph construction API options](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendgraphapi/atlasgeapi_07_0150.html).

### 5. AutoFusion

AutoFusion brings performance benefits in some scenarios and is simple to use. It can be activated through environment variables and is already included in the CANN version. Formal environment variable usage examples:

1. Function control

    ```bash

    export AUTOFUSE_FLAGS="--enable_autofuse=true;--autofuse_disable_pass=reduce,concat,slice;--autofuse_enable_pass=transpose;--autofuse_att_algorithm=xx"

    ```

2. DFX control

    ```bash

   export AUTOFUSE_DFX_FLAGS="--att_accuracy_level=1;--att_profiling=true;  --autofuse_enable_dump_orign_graph=true"

    ```

For details, see [AutoFuse automatic fusion](https://www.hiascend.com/document/detail/zh/canncommercial/850/graph/autofuse/autofuse_1_0001.html)

### 6. Trying float16 Inference

When a model is converted from onnx to om for inference, atc uses float16 for optimization by default. To ensure accuracy, the current framework uses the original graph precision (origin) for inference by default. float16 inference significantly improves inference performance. After float16 is enabled, systematically test whether the accuracy meets the requirement. If the accuracy satisfies the requirement, keep the setting.

The enabling methods support config.pbtxt and command line parameters:

```bash

parameters: [

{

  key: "session.ge.exec.precision_mode_v2",

  value: {string_value: "fp16"}

}

]

```

Or

```bash

--backend-config=npu_ge,session.ge.exec.precision_mode_v2="fp16"

```

For details, see [Huawei Ascend Graph construction API options](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendgraphapi/atlasgeapi_07_0150.html) for detailed configuration.

### 7. ENSEMBLE

During model inference, the data volume after preprocessing may be greater than the original data volume, increasing the data time cost and even causing transmission Bound, which affects the end-to-end throughput.

The Triton Inference Server natively supports the python backend and Ensemble capabilities, so multiple different models (which may use different backends) can be chained into one inference pipeline. Encapsulating the model preprocessing and postprocessing into a python model reduces the transmitted data volume and prevents transmission Bound. The transformation is as follows:

![](./figures/ensemble_1.png)

For details, see the optimization example below.

### 8. Fusion PASS

If the performance still does not meet the target after all optimization methods are used, analyze the time-consuming operators in detail or check which operators can be fused. This is costly: open the specific model graph, analyze which operator execution processes can be fused, and replace some nodes in the GE graph by writing fused operators and fusion passes to optimize the performance of the whole network. This method is generally used for models with high performance requirements, or in scenarios where the current NPU has weaknesses (such as poor int64 support), requiring new operators to be manually written for global replacement and optimization.

*Note: For related documents, see the official Ascend document: [Custom pass development](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/graph/graphdevg/atlasag_25_0027.html).*

## Optimization Example

For performance optimization, see [CN_CLIP model optimization example](cn_clip_optimization_example.md)

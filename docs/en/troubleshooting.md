# Troubleshooting Approach

![](figures/process.svg)

If you encounter problems when running a model, locate the problems using related tools by referring to the preceding troubleshooting process. Common problems are summarized as follows.

## Common Problems

### Accuracy Problems

The plugin uses fp16 for inference by default. If the inference result accuracy is abnormal after the service runs, try to start the service with the following parameter added to check whether the accuracy improves:

```bash
--backend-config=npu_ge,session.ge.exec.precision_mode_v2="origin"

```

If the accuracy problem persists with this method, compare operator accuracy one by one.

### Model File Not Found or Incorrectly Located

The program first searches for the `.onnx` file in the model folder. If the file is not found, the program then searches for the TensorFlow frozen graph `.pb` file. If the folder contains both formats, ONNX is selected preferentially. If multiple files of the same format exist, a file inconsistent with expectations may be selected. Check the logs to confirm the actually selected model:

```text
find onnx path: xxxx/xxxx/xxx.onnx

find tensorflow pb path: xxxx/xxxx/xxx.pb

```

Only one of the preceding two log entries is displayed. If neither is displayed, check whether supported files exist in the model version directory and verify the model repository path.

### Graph Parsing Problems

If the Log contains the following field:

```text
aclgrphParseONNX execute failed, ret is: xxxxx

```

The onnx parsing fails. Enable plog logs to locate the specific error cause. For how to use plog, see [How to Use Plog](tools/Plog.md)

Common causes of this problem include failure to export the model by yourself, use of the official image and inconsistent input/output fields.

## Compilation Problems

If the Log contains the following field:

```text
session_->CompileGraph failed, ret is:  xxxxx

```

The onnx compilation fails. Enable plog logs to locate the specific error cause. For how to use plog, see [How to Use Plog](tools/Plog.md)

## Inference Problems

If no exception occurs when the server starts and the program starts successfully but an error is reported when you use client.py to verify the inference service, locate the problem as follows:

1. Check the specific error cause in the client log. If the problem is the called model name, version, input or output, modify the client.

2. If the model and other configurations are correct during the invocation and the error occurs on the server

```text
execute model failed, ret is: xxxxx

```

The model encounters a problem during inference execution. Enable plog to locate the specific cause

## Troubleshooting Tools

### Using plog

Before running, use environment variables to modify the Plog log level and print logs to standard input/output:

```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=1

export ASCEND_GLOBAL_LOG_LEVEL=1

```

For the specific function description, see the related Ascend documents.

After plog is enabled, save the logs and search for the 'ERROR' field to view the specific error cause.

* For details, see [Plog.md](tools/Plog.md)

### dump_graph

After the GE graph is generated, deep optimization and fusion are performed based on the nodes in the graph. To view the specific fusion and optimization process, view each fusion step through dump_graph.

In the model script for running the server, add the following field to dump the GE graph:

```bash
--backend-config=npu_ge,dump_graph="1"

```

Related GE graphs are dumped to the dump_graph directory in the execution directory.

### dump_data

During inference problem locating, you sometimes need to store the input and output information of each node. Retain the inputs and outputs during execution through the dump data function to locate problems.

In the model script for running the server, add the following field to dump GE graph data:

```bash
--backend-config=npu_ge,dump_data="1"

```

Related tensors are dumped to the dump_data directory in the execution directory.

Note: The dump_data folder must be manually created in the working directory before the service is started.

### profiling

During model tuning, the profiling tool is usually used to collect operator execution details for further analysis on whether optimization space exists.

The current framework has integrated the profiling function. You can perform profiling collection by enabling the switch.

There are two collection methods:

Dynamic collection: collection is not performed when the program starts. When collection is required, send a command to the main process using msprof to start collection. Benefit: profiling collection can be performed on demand after a problem occurs or inference starts, preventing excessively large data caused by full-period collection.

Normal collection: collection starts after the program starts, and data is sorted and packaged after the main process exits. Benefit: it is simple to use and can be used when inference is controllable.

For details, see [How to Use Profiling](tools/Profiling.md)

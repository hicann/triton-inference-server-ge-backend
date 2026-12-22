# Profiling Collection

During model tuning, the profiling tool is usually used to collect operator execution details for further analysis on whether optimization space exists. The current framework has integrated the profiling function. You can perform profiling collection by enabling the switch.

## Collection Method Types

### Dynamic Collection

Collection is not performed when the program starts. When collection is required, send a command to the main process using msprof to start collection.

**Advantage:** Profiling collection can be performed on demand after a problem occurs or inference starts, preventing excessively large data caused by full-period collection.

### Normal Collection

Collection starts after the program starts, and data is sorted and packaged after the main process exits.

**Advantage:** It is simple to use and can be used when inference is controllable.

## Enabling Method

The current framework has integrated the related capability and supports two enabling methods, corresponding to the two configurations **"dynamic"** and **"true"**. **"dynamic"** indicates dynamic collection and **"true"** indicates normal collection.

### Configuring Through config

Configure the following parameters in config.pbtxt:

```json
parameters:
{
  key: "profiling",
  value: {string_value: "dynamic"}
}
```

### Configuring Through Startup Parameters

Configure the following parameter in the startup command:

```bash
--backend-config=npu_ge,profiling="dynamic"
```

## Collection Process

### Static Collection

In static collection, the profiling folder and collected data are generated in the current working directory after the main process starts.
![](../figures/Profiling_1.png)
After the process stops, run the following commands to generate the final result:

```bash
cd profiling/PROF_*
msprof --export=on --output=./
```

After the commands are executed, the output file is generated in the current profiling folder
![](../figures/Profiling_2.png)
You can perform the analysis using MindStudio Insight or excel.

### Dynamic Collection

After the main process starts, msprof is in the waiting-for-collection state. Start another shell and run the following command to connect to the main process and control its collection behavior:

```bash
msprof --dynamic=on --output=./profiling --model-execution=on --runtime-api=on --aicpu=on --sys-hardware-mem=on --sys-hardware-mem-freq=100 --aic-metrics=PipeUtilization --ai-core=on --pid={*main process ID*}
```

In dynamic collection, you can specify related parameters when collection is required, such as adjusting aic-metrics and the collection position. **pid is the triton main process ID**. It is printed in the log when profiling is enabled by default and can also be viewed using the ps command.
![](../figures/Profiling_3.png)
After the command is executed successfully, the preceding prompt is displayed. When you need to perform collection, enter **start**. The corresponding profiling files are then generated.
![](../figures/Profiling_4.png)
Run the related inference tasks. After the execution is complete, enter **stop** to stop collection.
![](../figures/Profiling_5.png)
Enter **quit** to exit.
![](../figures/Profiling_6.png)
Same as static collection, enter the corresponding Prof result folder and run the following commands:

```bash
cd profiling/PROF_*
msprof --export=on --output=./
```

After the execution is complete, the corresponding output file is generated
![](../figures/Profiling_7.png)

### Profiling Analysis

Transfer the profiling files to the local host and open them using MindStudio Insight to analyze the model execution process. For the specific analysis method, see the related Ascend documents.

* For how to download the MindStudio Insight tool, see the 'Downloading MindStudio Insight' section in [CN_CLIP model optimization example](../cn_clip_optimization_example.md#appendix).

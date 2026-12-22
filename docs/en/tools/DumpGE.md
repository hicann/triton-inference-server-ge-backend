# GE Graph DUMP

During performance optimization, especially final GE graph optimization, you usually need to dump the graph compiled by GE and view the GE graphs at different stages to check whether optimization space exists, and then perform further optimization by writing fusion passes or replacing operators. The current framework has integrated the GE graph DUMP function. You can perform the dump by enabling the switch.

## Enabling Method

The current framework has integrated the related capability and supports two enabling methods, corresponding to the two values **0** and **1**. **0** means disabled and **1** means enabled.

### Configuring Through config

Add the following parameters in config.pbtxt:

```json
parameters:
{
  key: "dump_graph",
  value: {string_value: "1"}
}
```

### Configuring Through Startup Parameters

Configure the following parameter in the startup command:

```bash
--backend-config=npu_ge,dump_graph="1"
```

## Viewing DUMP Files

By default, the dump_graph folder is generated in the working directory. GE graphs at different stages are generated in the folder based on **{main process ID}_{device ID}**.
![](../figures/DumpGE_1.png)

## DUMP Graph Analysis

Open the corresponding pbtxt file for viewing using Netron.

# Plog Printing

When a model fails to run and the cause cannot be determined from existing logs, enable plog logs to view the detailed cause.

## Plog Introduction

Logs record the system running process and exception information, helping you quickly locate problems that occur during system running and program debugging during development. You can control the log dump path, log level and other information through the environment variables described in this section.

The default log storage path is ($HOME/ascend/log). For debugging convenience, plog can be printed to standard output.

For details, see the [official Ascend documentation](https://www.hiascend.com/document/detail/zh/canncommercial/850/maintenref/envvar/envref_07_0121.html).

## Enabling Method

Redirect logs to standard output through environment variables and adjust the log level:

```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=1

export ASCEND_GLOBAL_LOG_LEVEL=1

```

Add the redirection >plog.log after the startup script

```bash
/opt/tritonserver/bin/tritonserver --model-repository {/path/to/models} >plog.log

```

Search for ERROR information in plog.log

## Successful Startup Result

After plog is successfully enabled, the output contains plog logs as follows:

![](../figures/Plog_1.png)

*Note: Plog logs are numerous. It is recommended that you redirect the output to a file when starting the main process.*

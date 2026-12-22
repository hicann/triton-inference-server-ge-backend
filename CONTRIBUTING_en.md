# Contributing Guide

This project welcomes all developers to try it out and contribute. Before participating in community contribution, see [cann-community](https://gitcode.com/cann/community) to learn about the code of conduct, sign the CLA agreement and learn about the contribution process of the source code repository.

Pay attention to the following points when you prepare local code and submit a PR:

1. When you submit a PR, carefully fill in the business background, purpose and solution of the PR following the PR template.
2. If your modification is not a simple bug fix but involves adding features, adding APIs, adding configuration parameters or modifying the code flow, be sure to discuss the solution through an Issue first to prevent your code from being rejected during merging. If you are not sure whether the modification can be classified as a "simple bug fix", you can also discuss the solution by submitting an Issue.

The main contribution scenarios include:

## 1. Contributing New Features

If you have completed the adaptation of a new feature based on this open-source repository, or found and fixed a BUG, submit a PR by referring to the following process:

### 1. Creating an Issue Requirement

Create a `Requirement|需求建议` type Issue and describe the design scheme of the new operator. An Issue generally contains the following content:

- **Background**
- **Value/Function**
- **Design scheme**

Comment `/assign @yourself` in the submitted Issue to claim the task.

### 2. PR Submission

PR submission requirements:

- Code deliverables: provide the related feature code and add detailed comments in appropriate positions.
- Self-test: provide related self-test screenshots to prove the integrity of the new feature.
- Document deliverables: supplement usage instructions and other content on the current basis to ensure that the new feature is visible.
- Compliance checks:
  - Whether the code complies with the [C++ Coding Standards](https://gitcode.com/cann/community/blob/master/contributor/coding-standards/C++%20Coding%20standards.md)
  - Whether the code can be compiled
  - Whether the Markdown document syntax complies with the specifications
- PR submission: submit a PR to the target branch using `git` commands. Check whether the PR title is clear, the PR description is standardized (indicating the change content and reason and whether the related Issue is associated), and the CLA is signed.

### 3. CI Gate

Trigger the open-source repository gate by commenting the `compile` command and modify the code based on the CI check results. The CI gate currently contains the following check items:

- Code compilation
- Static check (if a codecheck false positive is involved, submit it to a SIG member for blocking)

After the gate is passed, @ the assigned Committer in the associated Issue.

### 4. Committer Review

The Committer provides review comments after the review. Modify the code based on the comments and @ the assigned Committer after the modification is complete.

### 5. Maintainer Merging

After the Committer review is passed, the `/lgtm` label is added. The Maintainer performs the final review within 1 day. If no problem is found, the `/approve` label is added and the PR is merged.

## 2. Bug Fixes

If you find operator BUGs in this project and want to fix them, create an Issue for feedback and tracking.

Create a `Bug-Report|缺陷反馈` type Issue to describe the BUG following the [Submit Issue/Handle Issue Task](https://gitcode.com/cann/community#提交Issue处理Issue任务) guide, enter "/assign" or "/assign @yourself" in the comment box and assign the Issue to yourself for handling.

## 3. Document Correction

If you find description errors in operator documents in this project, create an Issue for feedback and fixing.

Create a `Documentation|文档反馈` type Issue to point out the problems of the corresponding document following the [Submit Issue/Handle Issue Task](https://gitcode.com/cann/community#提交Issue处理Issue任务) guide, enter "/assign" or "/assign @yourself" in the comment box and assign the Issue to yourself to correct the corresponding document description.

## 4. Helping Others Resolve Issues

If you have proper solutions to problems encountered by others in the community, post comments in the Issue to exchange ideas, help others resolve problems and pain points, and jointly improve usability.

If the corresponding Issue requires code modification, enter "/assign" or "/assign @yourself" in the Issue comment box to assign the Issue to yourself, and track and help resolve the problem.

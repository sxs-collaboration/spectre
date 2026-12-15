<!--
Distributed under the MIT License.
See LICENSE.txt for details.
-->

# CSCS continuous integration

Each `.yml` file in this directory is the entry point of a pipeline that runs
on the Alps infrastructure of the
[Swiss National Supercomputing Centre (CSCS)](https://docs.cscs.ch/services/cicd/).
The pipelines run on every merge to `develop`, but not on pull requests,
because they are billed against a CSCS project allocation. To run a pipeline on
a PR, add the label `cscs-ci:<pipeline-name>`, e.g. `cscs-ci:device-tests`. The
GitHub workflow `.github/workflows/CscsCiTrigger.yaml` then triggers the
pipeline and removes the label. Alternatively, a trusted user (configured on the
[CSCS CI setup page](https://cicd-ext-mw.cscs.ch/ci/overview)) can comment
`cscs-ci run device-tests;CSCS_CI_FORCE_RUN=1`. The result is reported back to
GitHub as a commit status that appears in the list of "Checks" on the PR page
(but not in the "Checks" tab, which only shows GitHub actions). When a pipeline
starts failing on `develop`, the GitHub workflow
`.github/workflows/CscsCiFailures.yaml` adds a comment to the corresponding PR.

Things to know when writing a pipeline:

- The images are pushed under `$CSCS_REGISTRY_PATH/public/`, so they can be
  pulled from a CSCS login node to debug a failed run.
- A job's `timeout` includes the time waiting in the Slurm queue. The allocation
  itself is limited by `SLURM_TIMELIMIT`, which must be a quoted `"HH:MM:SS"`:
  unquoted, the runner converts it to seconds, but Slurm reads a bare integer as
  minutes.
- Test jobs run on the `debug` partition so they don't wait long in the queue.
  It allows at most 2 submitted jobs per user, so each test job sets a
  `resource_group`: GitLab then runs one job at a time and holds back the
  others instead of having Slurm reject them.

## Setting up the CI service

Everything except the pipeline definitions is configured on the
[CSCS CI setup page](https://cicd-ext-mw.cscs.ch/ci/overview), not in this
repository. Follow the
[CSCS instructions](https://docs.cscs.ch/services/cicd/#enable-ci-for-your-project)
to register the repository and set it up. Then create one pipeline per `.yml`
file in this directory, named after the file in kebab-case (e.g.
`regression-tests` for `RegressionTests.yml`). Set its CI-enabled branches to
`develop` and add the core developers to its trusted users. To trigger
pipelines with labels, add the repository ID and webhook secret from the setup
page as the GitHub repository secrets `CSCS_CI_REPOSITORY_ID` and
`CSCS_CI_WEBHOOK_SECRET`, and create a label `cscs-ci:<pipeline-name>` for
each pipeline.

The CI-enabled branches decide whether a pipeline runs at all. The
`workflow: rules:` in each `.yml` file can only narrow that further: they are a
second line of defense for pull requests opened from a branch of the main
repository. So to try a pipeline out on a branch, add it in both places. Note
that `CI_PIPELINE_SOURCE` is always "trigger" on this service and that
`rules: changes` does not work, but matching on the branch name does.

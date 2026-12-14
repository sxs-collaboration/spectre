\cond NEVER
Distributed under the MIT License.
See LICENSE.txt for details.
\endcond

# Coding agents and LLMs {#coding_agents_llms}

\tableofcontents

# Overview {#coding_agents_llms_intro}

SpECTRE ships infrastructure for running coding agents (Claude Code, OpenAI
Codex, GitHub Copilot): a container image
(`containers/CodingAgents.def`), custom skills (e.g., `spectre-review`,
`spectre-fix-pr`, `spectre-fix-ci`, `spectre-fix-issue`), coding-standard rules
in `.claude/rules/`, and lifecycle hooks in `.claude/hooks/`. This page explains
how to build and run the container, configure the GitHub CLI, use the skills,
understand and extend the rules and hooks, and adopt an effective agentic
workflow.

This page assumes general familiarity with coding agents. As a quick refresher,
agents run in one of a few modes:

- **Plan mode** — the agent researches and writes a plan but makes no edits.
- **Normal ("no" / ask) mode** — the agent proposes each action and asks
  before editing; useful for discussion and exploration.
- **Accept-edits mode** — edits are applied without per-edit confirmation.
- **Auto mode** — the agent runs most tools without prompting, while a safety
  check still blocks or asks about risky actions.
- **Bypass mode** — the agent runs every tool without prompting or checks.
  Only use it inside a container (see \ref coding_agents_llms_container).

Skills are invoked as slash (Claude Code) or dollar (OpenAI Codex) commands,
e.g. `/spectre-review` or `$spectre-review`. You can see a list
of spectre-related skills by typing `/spectre-` on an empty prompt.

There are plenty of great intro resources for using coding agents, e.g.
https://code.visualstudio.com/docs/agents/best-practices

# Building and running the container {#coding_agents_llms_container}

Running agents in a container limits what they can touch to the directories
you explicitly mount, which makes the less interactive modes reasonably safe.
The container definition `containers/CodingAgents.def` bootstraps from the
`sxscollaboration/spectre:agents` image, which is built from the `agents` stage
of `containers/Dockerfile.buildenv`, and installs the latest agent CLIs
(`@anthropic-ai/claude-code`, `@openai/codex`, and `@github/copilot`) on top.
The `agents` image contains everything an agent needs:

- the full SpECTRE development environment of the `dev` image (compilers,
  `clang-tidy`, and all dependencies);
- `clangd` and debugging and profiling tools;
- the CUDA compiler (`nvcc`) and Kokkos' `nvcc_wrapper`; Kokkos itself is
  fetched automatically by SpECTRE's CMake (`SPECTRE_KOKKOS=ON`,
  `SPECTRE_FETCH_MISSING_DEPS=ON`), not pre-installed;
- SpEC dependencies (MPI, PETSc, ParaView, `bear`, `git-annex`), so you can
  also compile and run SpEC in the container;
- Node.js and a `/usr/local/bin/claude` wrapper that auto-installs the
  `clangd-lsp` and `pyright-lsp` plugins and sets `ENABLE_LSP_TOOL=1`, so the
  agent has C++ and Python code intelligence out of the box.

See the `agents` stage of `containers/Dockerfile.buildenv` for the exact
versions.

## Building the image {#coding_agents_llms_container_build}

Build the image with Apptainer (the help section of the definition file
documents this):

```bash
apptainer build --fakeroot SpectreAi.sif ./containers/CodingAgents.def
```

To pin a specific Claude Code version instead of the latest, pass it as a
build argument (Apptainer does not pass host environment variables into the
build):

```bash
apptainer build --fakeroot --build-arg CLAUDE_CODE_VERSION=1.2.3 \
  SpectreAi.sif ./containers/CodingAgents.def
```

The image is read-only, so the agent CLIs cannot update themselves. Rebuild the
image to pick up new versions.

## Running on Linux (Apptainer) {#coding_agents_llms_container_linux}

It is convenient to define a shell function that launches the container with
all the right binds. For example, the following shell function launches the
container and binds various directories. You can place it in
your `~/.bashrc` (or `~/.zshrc`):

```bash
function claude-anthropic() {
    if [[ -z $1 ]]; then
        echo "Usage: claude-anthropic <number> [other_args]" >&2
        echo "The <number> binds the container's \$HOME/spectre to the" >&2
        echo "host's \$HOME/spectre_claude<number>, enabling multiple" >&2
        echo "simultaneous nonoverlapping sessions." >&2
        return 1
    fi
    local num=$1
    shift
    local checkout="$HOME/spectre_claude${num}"
    if [[ ! -d "$checkout/.git" ]]; then
        echo "$checkout must be a git clone (not a worktree). Create it:" >&2
        echo "  git clone https://github.com/sxs-collaboration/spectre.git" \
             "$checkout" >&2
        return 1
    fi
    # Create the persistent agent configuration if it doesn't exist yet
    local claude_dir="$HOME/Claudes/Anthropic"
    mkdir -p "$claude_dir/.claude"
    if [[ ! -f "$claude_dir/.claude.json" ]]; then
        echo '{}' > "$claude_dir/.claude.json"
    fi
    # Create a GitHub CLI config template if it doesn't exist yet
    local gh_hosts="$HOME/.config/gh/hosts.yml"
    mkdir -p "$HOME/.config/gh"
    if [[ ! -f "$gh_hosts" ]]; then
        touch "$gh_hosts"
        chmod 600 "$gh_hosts"
        printf '%s\n' \
               'github.com:' \
               '    user: YOUR_USER_NAME' \
               '    git_protocol: https' \
               '    users:' \
               '        YOUR_USER_NAME: {}' \
               '    oauth_token: YOUR_CLASSIC_TOKEN' > "$gh_hosts"
        echo "Created $gh_hosts. Replace YOUR_USER_NAME and" \
             "YOUR_CLASSIC_TOKEN in it with your GitHub user name and" \
             "classic token. Create a token at" \
             "https://github.com/settings/tokens" >&2
    fi
    local container_tmp="$(mktemp -d "/tmp/$USER-claude-anthropic-XXXXXX")"
    # Pass the host git identity (exported only for this function's scope)
    local git_name="$(git config --global user.name)"
    local git_email="$(git config --global user.email)"
    if [[ -n $git_name ]]; then
        local -x APPTAINERENV_GIT_AUTHOR_NAME="$git_name"
        local -x APPTAINERENV_GIT_COMMITTER_NAME="$git_name"
    fi
    if [[ -n $git_email ]]; then
        local -x APPTAINERENV_GIT_AUTHOR_EMAIL="$git_email"
        local -x APPTAINERENV_GIT_COMMITTER_EMAIL="$git_email"
    fi
    apptainer shell --contain \
              -B "$container_tmp":/tmp \
              -B "$checkout":"$HOME/spectre" \
              -B "$claude_dir/.claude":"$HOME/.claude" \
              -B "$claude_dir/.claude.json":"$HOME/.claude.json" \
              -B "$HOME/.config/gh":"$HOME/.config/gh":ro \
              --add-caps CAP_NET_RAW "$HOME/SpectreAi.sif" "$@"
    rm -rf "$container_tmp"
}
```

You then launch an agent on, say, your second checkout with
`claude-anthropic 2`. The function checks that `~/spectre_claude2` is a git
clone. Since bind mounts require their sources to exist, it then creates
`~/Claudes/Anthropic/.claude`, `~/Claudes/Anthropic/.claude.json` (an empty
JSON object), and `~/.config/gh/hosts.yml` if they are missing. The `hosts.yml`
template is created with permissions 600 because it holds your GitHub token.
Edit it to replace `YOUR_USER_NAME` with your GitHub user name and
`YOUR_CLASSIC_TOKEN` with a classic token (see
\ref coding_agents_llms_gh_token).

Each clone also needs your git-ignored personal files, such as
`CMakeUserPresets.json` and `AGENTS.local.md` (personal agent instructions that
`AGENTS.md` imports). Copy them into each new clone. Git worktrees you create
*inside* a clone get them automatically through the git hooks (see
`USE_GIT_HOOKS` in \ref spectre_build_system).

The flags do the following:

- `APPTAINERENV_GIT_AUTHOR_NAME=...` etc. — pass your host git identity into
  the container as the environment variables git reads. `--contain` hides your
  host `~/.gitconfig`, so without these git has no user name or email inside
  the container. The `APPTAINERENV_` prefix makes Apptainer set the variables
  inside the container even when the host environment is not passed through.
  Variables whose host value is empty are not set, so a repository-level
  `user.name`/`user.email` still applies.
- `--contain` — isolate the container from the host filesystem and
  environment; only the directories you explicitly bind are visible inside.
  This prevents an agent from touching anything you did not deliberately
  expose.
- `-B "$container_tmp":/tmp` — bind a freshly `mktemp`'d, per-session scratch
  directory as `/tmp`. The container sets `TMPDIR=/tmp`, so this gives each
  agent its own writable temp space, which is removed when the function
  returns.
- `-B "$checkout":"$HOME/spectre"` — mount one of several numbered SpECTRE
  clones as the repo. Keeping separate clones (`~/spectre_claude1`,
  `~/spectre_claude2`, ...) lets several agents work in parallel without
  clobbering each other's build trees or branches. They must be clones, not
  git worktrees: a worktree's `.git` is a file pointing to the main checkout's
  `.git` directory, which `--contain` hides, so git fails inside the container.
- `-B "$claude_dir/.claude":"$HOME/.claude"` and
  `-B "$claude_dir/.claude.json":"$HOME/.claude.json"` — persist the agent's
  configuration, credentials, and history across runs. Without these,
  `--contain` would hide them and you would re-authenticate every session.
- `-B "$HOME/.config/gh":"$HOME/.config/gh":ro` — share your host GitHub CLI
  authentication read-only (see \ref coding_agents_llms_gh_token).
- `--add-caps CAP_NET_RAW` — grant the raw-socket capability so tools like
  `ping` work for network diagnostics inside the container.
- `"$@"` — forward any extra arguments (e.g. an initial prompt or flags) to
  `apptainer shell`.

## Running on macOS (Apple Container) {#coding_agents_llms_container_macos}

On macOS with Apple's `container` tool, the following shell function is
convenient for launching the container. You may add it to your `~/.zshrc`:

```bash
function claude-anthropic() {
    if [[ -z $1 || -z $2 ]]; then
        echo "Usage: claude-anthropic <number> <image> [other_args]" >&2
        echo "The <number> mounts the host's \$HOME/spectre_claude<number>" >&2
        echo "as the container's /home/claude/work/spectre, enabling" >&2
        echo "multiple simultaneous nonoverlapping sessions." >&2
        return 1
    fi
    local num=$1
    shift
    local checkout="$HOME/spectre_claude${num}"
    if [[ ! -d "$checkout/.git" ]]; then
        echo "$checkout must be a git clone (not a worktree). Create it:" >&2
        echo "  git clone https://github.com/sxs-collaboration/spectre.git" \
             "$checkout" >&2
        return 1
    fi
    # Create the persistent agent configuration if it doesn't exist yet
    local claude_dir="$HOME/Claudes/Anthropic"
    mkdir -p "$claude_dir/.claude"
    if [[ ! -f "$claude_dir/.claude.json" ]]; then
        echo '{}' > "$claude_dir/.claude.json"
    fi
    # Create a GitHub CLI config template if it doesn't exist yet
    local gh_hosts="$HOME/.config/gh/hosts.yml"
    mkdir -p "$HOME/.config/gh"
    if [[ ! -f "$gh_hosts" ]]; then
        touch "$gh_hosts"
        chmod 600 "$gh_hosts"
        printf '%s\n' \
               'github.com:' \
               '    user: YOUR_USER_NAME' \
               '    git_protocol: https' \
               '    users:' \
               '        YOUR_USER_NAME: {}' \
               '    oauth_token: YOUR_CLASSIC_TOKEN' > "$gh_hosts"
        echo "Created $gh_hosts. Replace YOUR_USER_NAME and" \
             "YOUR_CLASSIC_TOKEN in it with your GitHub user name and" \
             "classic token. Create a token at" \
             "https://github.com/settings/tokens" >&2
    fi
    # Pass the host git identity
    local git_name="$(git config --global user.name)"
    local git_email="$(git config --global user.email)"
    local git_env=()
    if [[ -n $git_name ]]; then
        git_env+=(-e "GIT_AUTHOR_NAME=$git_name"
                  -e "GIT_COMMITTER_NAME=$git_name")
    fi
    if [[ -n $git_email ]]; then
        git_env+=(-e "GIT_AUTHOR_EMAIL=$git_email"
                  -e "GIT_COMMITTER_EMAIL=$git_email")
    fi
    container run --rm -ti --cpus 8 --memory 16g \
              -v "$checkout":/home/claude/work/spectre \
              -v "$claude_dir/.claude":/home/claude/.claude \
              -v "$claude_dir/.claude.json":/home/claude/.claude.json \
              -v "$HOME/.config/gh":/home/claude/.config/gh:ro \
              "${git_env[@]}" \
              "$@"
}
```

You then launch an agent on, say, your second checkout with
`claude-anthropic 2 <image>`, where `<image>` is the container image to run.
Like the Linux function, it first checks that the clone exists and creates the
agent configuration and the `gh` `hosts.yml` template if they are missing;
edit the template and set up your personal files as described in
\ref coding_agents_llms_container_linux. The flags mirror the Linux setup:

- `container run --rm -ti` — run an ephemeral, interactive container that is
  removed (`--rm`) when you exit. Each session gets its own fresh filesystem,
  including `/tmp`, so no separate temporary directory needs to be bound.
- `--cpus 8 --memory 16g` — set the container's CPUs and memory. Compiling
  SpECTRE needs several GB of memory per parallel compile job, so adjust these
  to your machine.
- `-v "$checkout":/home/claude/work/spectre` — mount one of several numbered
  SpECTRE clones as the repo, so several agents can work in parallel (the
  Apple-Container equivalent of Apptainer's `-B`). As on Linux, these must be
  clones, not git worktrees.
- `-v "$claude_dir/.claude":...` and `-v "$claude_dir/.claude.json":...` —
  persist the agent's configuration, credentials, and history across runs,
  separately from the Claude Code configuration you use on the host.
- `-v "$HOME/.config/gh":/home/claude/.config/gh:ro` — share your GitHub CLI
  authentication read-only (see \ref coding_agents_llms_gh_token).
- `"${git_env[@]}"` — pass your host git identity into the container as the
  environment variables git reads (`GIT_AUTHOR_NAME`, `GIT_COMMITTER_EMAIL`,
  etc.). Apple Container does not inherit your host git config, so this
  ensures commits are attributed correctly. Variables whose host value is empty
  are not set, so a repository-level `user.name`/`user.email` still applies.
- `"$@"` — forward the image and any extra arguments to `container run`.

The cross-platform pattern is the same on both systems: keep the agent
configuration persistent, mount the repo read-write, mount the `gh` config
read-only, and give each session an isolated `/tmp`.

\note You could add `--ssh claude-spectre` to forward the SSH key/agent named
  `claude-spectre` so the agent can `git push` and perform signed git
  operations. However, since these operations may be destructive, it is
  discouraged.

# Authenticating GitHub CLI with a token {#coding_agents_llms_gh_token}

For agent/headless use, authenticating with a Personal Access Token is
recommended. Create a **classic** token at GitHub → Settings → Developer
settings → Personal access tokens → **Tokens (classic)**, then place it in
`~/.config/gh/hosts.yml`.

If you already use `gh` on the host, `hosts.yml` exists, so the launch
functions don't create the template. In that case `gh` usually keeps your token
in the system keyring, which the container cannot access. Add an
`oauth_token: <token>` line under `github.com:` in `hosts.yml`, or log in again
on the host with `gh auth login --insecure-storage` so that the token is stored
in `hosts.yml`.

Grant the **minimum** scopes:

- `repo` — read/write access to pull requests, issues, comments, and CI logs
  on both private and public repositories. This is the core scope the skills
  need.
- `read:org` — read organization membership (needed for `sxs-collaboration`).
- `workflow` — **only** add this if the agent will edit files under
  `.github/workflows/`.

Do **not** grant broader scopes such as `admin:*`, `delete_repo`,
`write:packages`, or user/gist scopes. Set an expiration, rotate the token
periodically, and never commit it to the repository or share it publicly.

# Skills {#coding_agents_llms_skills}

The four SpECTRE skills are pre-approved in `.claude/settings.json`, so they
run without a permission prompt.

- **`/spectre-review [PR#] [clang-tidy] [coverage]`** — an orchestrated code
  review of a pull request or of local commits. It runs formatting checks, CI
  pre-checks, parallel style and bug-finding agents, optional `clang-tidy` and
  coverage passes, and produces a pruned final report. With **no** PR number it
  reviews the local commits on your current branch (the "local" option), and
  you can scope it to a specific commit in natural language, e.g.
  `/spectre-review local only review commit abc123`, `/spectre-review 1234`,
  `/spectre-review 1234 clang-tidy coverage`.
- **`/spectre-fix-pr PR_NUMBER [--repo OWNER/REPO]`** — fetch a PR's metadata
  and inline review threads (unresolved threads first) so the agent can work
  through reviewer feedback. Example: `/spectre-fix-pr 1234`.
- **`/spectre-fix-ci JOB_ID [--owner OWNER]`** — fetch a failed GitHub Actions
  job log with context windows around each failure. `JOB_ID` is the last
  number in the Actions URL (in `runs/24319442407/job/71002790711` it is
  `71002790711`). Example: `/spectre-fix-ci 71002790711`.
- **`/spectre-fix-issue ISSUE_NUMBER [--repo OWNER/REPO] [--full]`** — fetch a
  GitHub issue. It automatically detects "random failure" issues and emits the
  failing seeds, pointing the agent at the `RANDOM_FAILURE.md` investigation
  workflow (which prioritizes fixing the underlying numerical bug over
  loosening tolerances). Example: `/spectre-fix-issue 1727`.

# Rules and hooks {#coding_agents_llms_rules_hooks}

## Rules {#coding_agents_llms_rules}

Files in `.claude/rules/` are coding-standard documents that Claude Code loads
when the agent reads or edits a file matching the globs in the rule's `paths`
frontmatter:

- `Cxx.md` — applies to `**/*.{hpp,cpp,tpp}`. Covers banned patterns (e.g.
  `#include <iostream>`, `std::enable_if`, logical operators), prefer-library
  guidance (use the existing `EagerMath` utilities instead of hand-rolled
  tensor loops), naming and style conventions, and test requirements.
- `CMake.md` — applies to `**/CMakeLists.txt`. Requires alphabetically ordered
  entries in `spectre_target_sources()`/`spectre_target_headers()` and use of
  the `${LIBRARY}` variable instead of hardcoded library names.
- `InputFiles.md` — applies to `**/*.yaml`. Explains how to find, build, and
  run the executable for an input file.

Add a new rule file when a language or area of the code has conventions an
agent repeatedly gets wrong, or when a review nit keeps recurring and is worth
encoding once rather than correcting every time. Scope it with `paths`
frontmatter, for example:

```markdown
---
paths:
  - "**/*.py"
---
```

Claude Code ignores any other frontmatter field, and loads a rule without
`paths` into every session, so keep unscoped rules short.

## Hooks {#coding_agents_llms_hooks}

Scripts in `.claude/hooks/` run at points in the agent lifecycle. One hook is
enabled by default in `.claude/settings.json`:

- **`PostFormat.sh`** (`PostToolUse`, after `Edit`/`Write`/`NotebookEdit`) —
  auto-formats the
  modified file: `git-clang-format`/`clang-format` for C++, `black` and `isort`
  for Python.

Three more hooks live in the repo but are **off by default**; enable them in
your own `.claude/settings.local.json` (see below):

- **`SnapshotState.sh`** (`PreToolUse`) — records a baseline of the repository
  state on the first code-modifying tool call of a session.
- **`WarnCapture.sh`** (`PostToolUse`, after `Bash`) — scans command output
  for compiler warnings and blocks, forcing the agent to fix them before
  continuing.
- **`StopVerify.sh`** (`Stop`) — when the agent tries to finish, compares the
  current state against the baseline and, if there are changes, prompts the
  agent to run the unit and non-unit test suites before stopping. It uses the
  shared helper `Common.sh`.

Add a new hook when you want to enforce a project invariant *mechanically* —
running a formatter, blocking on warnings, requiring tests — rather than
relying on the prompt to remember it.

# Enabling the optional hooks {#coding_agents_llms_settings_local}

`.claude/settings.local.json` holds per-user, machine-local settings that merge
over the shared `.claude/settings.json`. To turn on the snapshot/warn/verify
hooks, create `.claude/settings.local.json` with:

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Edit|Write|NotebookEdit|Bash",
        "hooks": [
          {
            "type": "command",
            "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/SnapshotState.sh"
          }
        ]
      }
    ],
    "PostToolUse": [
      {
        "matcher": "Bash",
        "hooks": [
          {
            "type": "command",
            "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/WarnCapture.sh"
          }
        ]
      }
    ],
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/StopVerify.sh",
            "timeout": 30000
          }
        ]
      }
    ]
  }
}
```

Each `hooks` block wires one of the optional hooks from
\ref coding_agents_llms_hooks to its lifecycle event. Hook `timeout`s are in
seconds, so the `Stop` hook's `timeout` of 30000 gives it about 8 hours before
Claude Code cancels it, i.e., effectively no limit (the default is 600
seconds). The `$CLAUDE_PROJECT_DIR` placeholder is quoted so that the commands
also work when the repository path contains spaces.

# Effective agentic workflow {#coding_agents_llms_workflow}

A few practices make agentic coding in SpECTRE productive:

- **Use Plan mode for any non-trivial change.** Have the agent research the
  code and produce a written plan first, then read it carefully and iterate on
  it until it is correct *before* any edits are made. Getting the plan right is
  where most of the value lies — a wrong plan executed quickly just wastes a
  build.
- **Use normal ("no" / ask) mode to explore.** It is ideal for discussing
  design, asking the agent to trace code paths, and understanding the
  repository without making changes.
- **Reserve accept-edits and auto modes for small, well-scoped adjustments.**
  For larger work, keep a human in the loop. Only use them, and especially
  bypass mode, inside the container.
- **Let the hooks and skills do the mechanical enforcement** (formatting,
  warnings, tests, reviews) and keep your personal `AGENTS.local.md` tight and
  high-signal.
- **You are responsible.** The agent may produce the code, but you are still
  responsible for it. You must review it carefully, think about what it is
  doing, consider tradeoffs, etc. Before submitting a PR, make sure to review
  agent-generated code yourself first. Don't waste other people's time.

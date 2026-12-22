# AgentPM™ Python SDK

[![CI](https://github.com/agentpm-dev/sdk-python/actions/workflows/ci.yml/badge.svg)](https://github.com/agentpm-dev/sdk-python/actions/workflows/ci.yml)

**AgentPM is the Agent Package Manager for AI agents.**

An Agent Package is a versioned software artifact describing one complete authored agent system: its definition, the parts it depends on and the requirements a compatible consumer needs to understand it.

The AgentPM Python SDK lets you invoke installed Tools, inspect Agent Packages and their reusable Components, and host AgentPM Harness from your Python application.

[Website](https://agentpackagemanager.com) · [Documentation](https://agentpackagemanager.com/docs/latest) · [Explore packages](https://agentpackagemanager.com/explore) · [Examples](https://github.com/agentpm-dev/agentpm-examples) · [APDS 1.0.0](https://agentpackagemanager.com/standards/agentpm/1.0.0)

## Installation

The SDK requires Python 3.11 or later and includes type information.

Install the SDK from [PyPI](https://pypi.org/project/agentpm/) in an active virtual environment:

```bash
python -m pip install agentpm
```

You can also use `uv pip install agentpm` in a virtual environment.

Install the [AgentPM CLI](https://agentpackagemanager.com/docs/latest/reference/cli/install-cli) separately and verify it with `agentpm --version`. The language package manager installs the SDK; `agentpm install` installs Agent Packages and their Components.

The SDK does not bundle the CLI or Tool runtimes. Install the runtime needed by each Tool you intend to execute.

## Run your first Tool

When your application calls an installed Tool, the SDK starts the AgentPM CLI as a subprocess using `agentpm run --machine`. The CLI executes the Tool and the SDK returns its JSON result to your application. You do not need to invoke the CLI yourself in your application code.

This example uses a Python Tool and requires a compatible Python 3.11+ interpreter. Create a new workspace and install the SDK and the published Tool:

```bash
mkdir python-consumer
cd python-consumer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install agentpm
agentpm install @zack/json-transform@0.1.2
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it using `.venv\Scripts\Activate.ps1`.

Save the following as `tool.py`:

```python
import json

from agentpm import load

transform = load("@zack/json-transform@0.1.2")
output = transform(
    {
        "input": {"user": {"name": "Ada", "role": "admin"}},
        "operations": [{"op": "pluck", "path": "user.name", "as": "name"}],
    }
)
if not output["ok"]:
    raise RuntimeError(str(output.get("error")))
print(json.dumps(output["result"]))
```

Run it:

```bash
python tool.py
```

Expected output:

```json
{ "name": "Ada" }
```

This example does not require an AgentPM account or model credentials. A Tool's application error is returned as ordinary JSON; execution failures raise an error.

A Python application can invoke Node Tools as well as Python Tools. To access a Tool's description and input/output schemas along with its callable, use `with_meta=True` when loading it.

## Inspect Agent Packages and Components

Install an Agent Package in the same workspace:

```bash
agentpm install @zack/devwork-copilot@0.1.11
```

Save the following as `inspect_package.py`:

```python
import json

from agentpm import load_agent

agent = load_agent("@zack/devwork-copilot@0.1.11")


def spec(ref):
    return f'{ref["name"]}@{ref["version"]}'


refs = {
    "tools": [spec(ref) for ref in agent["resolvedTools"]],
    "skills": [spec(ref) for ref in agent["resolvedSkills"]],
    "knowledge": [spec(ref) for ref in agent["resolvedKnowledge"]],
    "memory": [spec(ref) for ref in agent["resolvedMemory"]],
    "profiles": [spec(ref) for ref in agent["resolvedProfiles"]],
    "loop": spec(agent["resolvedLoop"]) if agent["resolvedLoop"] else None,
}
print(json.dumps(refs, indent=2))
```

Run it with `python inspect_package.py` to see the exact Component versions selected in `agent.lock`. Loading an Agent Package gives your application access to its authored definition and resolved Components without starting an agent.

Use the Agent Package loader and the Component-specific loaders to access the installed content:

| Artifact            | Loader           | What it provides                                                 |
| ------------------- | ---------------- | ---------------------------------------------------------------- |
| Agent Package       | `load_agent`     | Authored definition and exact resolved Component references.     |
| Tool                | `load`           | Callable and, with metadata enabled, input/output schemas.       |
| Skill               | `load_skill`     | Instructions, references, scripts and inherited Tool references. |
| Knowledge           | `load_knowledge` | Mode, document paths and corpus/vector paths when declared.      |
| Memory Blueprint    | `load_memory`    | Spaces and resolved record contracts.                            |
| Instruction Profile | `load_profile`   | Identity, objectives and communication guidance.                 |
| Loop                | `load_loop`      | Entry phase, phases and transitions.                             |

An Agent Package uses only the Components it needs. Reference arrays can be empty and a Loop can be absent. Definition loaders do not execute Skills or Loops, perform retrieval or create Memory storage. Your application decides how to use the content, including with other agent frameworks.

See [Use AgentPM with Python](https://agentpackagemanager.com/docs/latest/run/python) for a complete inspection example that reads every Component kind, including Memory record contracts.

## Host Harness

AgentPM includes a Runner called Harness. Use `HarnessClient` from `agentpm` to run a supported Agent Package from your application via the CLI's machine interface.

Your host can manage Sessions, start or cancel Runs, receive events and Run reports, register host services, and participate in Hooks and approvals. Harness requires a compatible CLI, a supported Agent Package with a Loop, installed dependencies, and the necessary runtime/model configuration.

Start with the [Python SDK-hosted Harness example](https://github.com/agentpm-dev/agentpm-examples/tree/main/app-harness-sdk-host-python), which uses a deterministic host-provided model with no external model request. See the [Harness SDK API](https://agentpackagemanager.com/docs/latest/reference/sdk/harness) for the client lifecycle and available callbacks.

## Runtime and compatibility

The SDK resolves installed packages locally. The CLI owns Tool execution, runtime selection and managed Tool environments. Harness hosting uses `agentpm harness --machine`.

- Use the latest releases of the AgentPM CLI and SDK together.
- Keep `agent.lock` in source control and local `.agentpm/` install state out of it.
- Use `agentpm install` to provision packages and `agentpm install --refresh` to repair damaged installs. SDK calls do not install or repair packages automatically.
- If the CLI is not on `PATH`, set `AGENTPM` to its absolute executable path.

See the [SDK API reference](https://agentpackagemanager.com/docs/latest/reference/sdk/python) for compatibility details, [SDK package discovery](https://agentpackagemanager.com/docs/latest/reference/sdk/discovery) for resolution behavior, and [runtime troubleshooting](https://agentpackagemanager.com/docs/latest/run/troubleshooting) for execution issues.

## Documentation and examples

- [Python SDK guide](https://agentpackagemanager.com/docs/latest/run/python) — invoke Tools, inspect installed definitions and host Harness.
- [Python SDK API reference](https://agentpackagemanager.com/docs/latest/reference/sdk/python) — loaders, options, results and public types.
- [Harness SDK API](https://agentpackagemanager.com/docs/latest/reference/sdk/harness) — run lifecycle, events, host services and callbacks.
- [Examples](https://agentpackagemanager.com/docs/latest/examples) — working examples and Templates organized by use case.
- [AgentPM APDS 1.0.0](https://agentpackagemanager.com/standards/agentpm/1.0.0) — the versioned definition contract.

## Telemetry and privacy

The SDK does not add separate telemetry instrumentation. Minimal anonymous CLI/Harness usage telemetry is enabled by default when the SDK invokes the CLI. Events contain CLI version, OS/architecture, a random installation ID and, where applicable, Harness surface and terminal outcome. They do not contain prompts, Tool inputs or outputs, paths, credentials or package identities.

Disable CLI telemetry with `AGENTPM_TELEMETRY=0` or update the existing CLI `config.toml` with:

```toml
[telemetry]
enabled = false
```

See [Telemetry and privacy](https://agentpackagemanager.com/docs/latest/security/telemetry) and the [Privacy Policy](https://agentpackagemanager.com/privacy).

## Contributing

From a checkout of this repository, install the development dependencies with uv (the full test environment also installs optional integrations):

```bash
uv sync --extra dev --extra langchain
```

Run the repository checks and build the distribution:

```bash
uv run black --check src tests
uv run ruff check src tests
uv run mypy src
uv run pytest
uv run python -m build
uv run twine check dist/*
```

For CLI-backed integration tests, build the compatible CLI from its matching revision. Set `AGENTPM` and `AGENTPM_TEST_CLI` to that executable. Set `AGENTPM_TEST_UV` to the pinned uv 0.13.5 binary and `AGENTPM_TEST_PYTHON` to a compatible Python 3.11+ interpreter to include the no-model native dependency test. Without these variables the explicitly marked native integration is skipped.

CI runs the shared SDK contract checks and native integration across Linux x64, macOS Apple Silicon/Intel and Windows x64. The local Registry fixture serves test archives only; these tests do not require publication or production Registry credentials. Use the workflow's `cli_ref` input or the `AGENTPM_CLI_REF` repository variable to verify against a proposed CLI revision. Release workflows use CLI main, so the CLI prerequisite must be merged before publishing SDK tags.

Report reproducible SDK bugs through [GitHub Issues](https://github.com/agentpm-dev/sdk-python/issues). For product feedback, use Feedback in the [website](https://agentpackagemanager.com) footer.

Shared community guidance: [Contributing](https://github.com/agentpm-dev/.github/blob/main/CONTRIBUTING.md) · [Security reporting](https://github.com/agentpm-dev/.github/blob/main/SECURITY.md) · [Support](https://github.com/agentpm-dev/.github/blob/main/SUPPORT.md).

## License

[MIT](LICENSE).

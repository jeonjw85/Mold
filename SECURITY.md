# Security Policy

## Supported versions

Security fixes are applied to the latest `0.1.x` release and the `main` branch.

## Reporting a vulnerability

Please do not open a public issue for security vulnerabilities.

Report vulnerabilities privately through GitHub Security Advisories:

<https://github.com/jeonjw85/Mold/security/advisories/new>

If you cannot use GitHub Security Advisories, contact the maintainer [@jeonjw85](https://github.com/jeonjw85) through GitHub.

Please include:

- affected version or commit,
- operating system and runtime details,
- steps to reproduce,
- impact and any proof-of-concept details.

You can expect an initial acknowledgement as soon as practical. Public disclosure should wait until a fix or mitigation has been released.

## Scope

Mold runs locally by default. Areas of particular interest include:

- the local Mold Studio FastAPI server and its API routes,
- file and path handling in data collection, curation, checkpoint import, and export,
- model code generation and safe execution boundaries,
- the Tauri desktop shell and frontend,
- dependency and release supply-chain issues.

Never include real secrets, credentials, or private dataset contents in a public issue or pull request.

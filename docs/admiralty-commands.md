# Ask Admiralty from ISR

These nine read-only questions query the installed Admiralty fleet observer. They use the same producer snapshot as Fleet detail. A connected reasoning model is unnecessary. Each command supports additional whole-phrase variants.

| Ask | Command | Reply |
|---|---|---|
| “Admiralty status” | `admiralty.status` | Age of the observation, number of projects and reachable hosts |
| “Show live work” | `admiralty.work` | In-progress tasks and how many projects supplied counts |
| “How many screens are running?” | `admiralty.screens` | Observed live GNU Screen sessions across the fleet, the server's own count if available and inventory coverage |
| “How many hosts are online?” | `admiralty.hosts` | Reachable hosts out of the observed host list |
| “How many projects are we tracking?” | `admiralty.projects` | Projects in the observer snapshot |
| “How many tasks are blocked?” | `admiralty.blocked` | Blocked tasks and reporting coverage |
| “Fleet backlog” | `admiralty.backlog` | Tasks explicitly marked open and reporting coverage |
| “How many tasks are done?” | `admiralty.done` | Tasks marked done by trackers and reporting coverage |
| “Fleet warnings” | `admiralty.warnings` | Resource warning count |

Active sessions can be idle. Use “Show live work” for the tracker count. “Zero tasks in progress, reported by two of ten projects” leaves the other eight projects unknown. The screen count uses live session IDs once per reachable host with a reported inventory. Agent lists and mirrored remote screens can overlap and are excluded. Ask “How many displays are connected to my Mac?” for physical displays.

## Connect an existing observer

Create `~/.config/isr/admiralty.toml` on the Mac using a trusted OpenSSH host alias and the console's loopback port. These are example settings.

```toml
host = "fleet-host"
port = 18891
```

Use an owner-controlled regular file. Keep account details in OpenSSH configuration. The host must already support non-interactive login with a verified host key. The server needs a shell supporting `pipefail`, `/usr/bin/curl`, `/usr/bin/jq` and existing loopback read access to `/legacy/status.json`. ISR leaves listener and authorization settings untouched. If that read is unavailable, this integration abstains. [The engineering hub](hub.md) documents the separate authenticated event stream and review workflow.

Removing the local file disables the connection on the next question. ISR never sends the recording, label, transcript, or chosen command ID to Admiralty. All nine questions use the same fixed SSH request. It projects the observer response into counts and timestamps on the server. Task text, screen tails, repository paths and project names stay there.

The first request can take an SSH round trip. Follow-up questions in the same process can reuse a snapshot for eight seconds. ISR rejects observations more than 180 seconds old and clocks in the future. Task answers exclude projects with missing, invalid or stale counters and report coverage. The transport deadline is five seconds. A timeout or malformed response yields an unavailable answer.

## Test the connection

From the TUI ask “Admiralty status”, “How many screens are running?” and “Show live work”. You can check the route and live read independently from a terminal.

```sh
isr commands match "how many screens are running"
isr commands ask "how many screens are running"
isr commands ask "show live work"
```

The first command prints the action name and makes no network request. The next two commands each run a fresh process and read the observer. Compare the host's local session count with `screen -ls` on that host after the next observer refresh. For offline fixture tests run `cargo test --locked -p isr-cli commands::admiralty`. Installing `jq` locally enables the additional projection test. No test connects to a production server.

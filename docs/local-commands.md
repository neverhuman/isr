# Ask about this Mac

Try the following whole phrases by voice or keyboard. ISR looks up the action locally and reads current system information on demand. Use `isr commands match` to check the route without dispatching it, or `isr commands ask` to get the answer.

```sh
./target/release/isr commands match 'How many files are in Downloads?'
./target/release/isr commands ask 'How much space is left on playground?'
```

| Ask | Action | What you hear |
|---|---|---|
| “Count files in Downloads” | `downloads.count` | File count |
| “Count folders in Downloads” | `downloads.folders` | Folder count |
| “How big is my Downloads folder?” | `downloads.size` | Combined top-level file sizes |
| “Largest file in Downloads” | `downloads.biggest` | One name and size |
| “Largest files in Downloads” | `downloads.largest` | Up to three names and sizes |
| “Latest download” | `downloads.latest` | Most recently modified file |
| “Recent downloads” | `downloads.recent` | Up to three recently modified files |
| “Downloads over a gigabyte” | `downloads.large` | Count above one billion bytes |
| “Count audio files in Downloads” | `downloads.audio` | Audio file count |
| “Count videos in Downloads” | `downloads.video` | Video file count |
| “Count images in Downloads” | `downloads.images` | Image file count |
| “Count PDFs in Downloads” | `downloads.pdf` | PDF count |
| “Count archives in Downloads” | `downloads.archives` | Archive file count |
| “How much storage do I have left?” | `storage.free` | Available space and capacity on the home volume |
| “Playground storage” | `storage.playground` | Available space and capacity on the mounted drive |
| “Is playground mounted?” | `storage.mounted` | Availability of a separate volume at `/Volumes/playground` |
| “How many cores do I have?” | `system.cores` | Available logical CPUs |
| “How much RAM do I have?” | `system.memory` | System memory in GiB |
| “What processor do I have?” | `system.chip` | Processor name |
| “What operating system am I running?” | `system.version` | macOS version |
| “System load” | `system.load` | One-minute load average |
| “System uptime” | `system.uptime` | Time since startup |
| “When did my Mac last restart?” | `system.boot` | Local date and time of the last boot |
| “How many displays are connected to my Mac?” | `system.displays` | Active displays on this Mac. For fleet sessions, ask [Admiralty](admiralty-commands.md) |
| “Battery status” | `power.battery` | Battery percentage and power source |
| “Am I plugged in?” | `power.source` | Power source |
| “Local time” | `clock.local` | Current local time |
| “Tell me the date” | `clock.date` | Day, month, date and year |
| “What time is it in UTC?” | `clock.utc` | UTC time and date |
| “What is my UTC offset?” | `clock.offset` | Local offset from UTC |

## Scope and limits

- Downloads queries examine only the top level of `~/Downloads`. They skip dotfiles and symbolic links. The scanner reads directory entries and metadata, never file contents. Counts by type use case-insensitive filename extensions. Files with multiple hard links can contribute more than once. Size means logical file length in decimal units. Recency uses modification time, which can differ from download time.
- Largest and recent file requests can speak filenames aloud. Names are shortened to 48 characters and stripped of terminal controls. A scan stops at 32,768 directory entries or when it observes a 500 ms budget overrun between entries. An interrupted scan reports a limitation instead of a partial count.
- Core Graphics supplies the active display count. Battery questions use a fixed `/usr/bin/pmset -g batt` query on macOS. Missing devices or denied access can make answers unavailable.
- The [catalog](../crates/isr-cli/src/commands/local.rs) includes common speech variants such as “down loads”. Exact matching still depends on the live transcript. If a phrase repeatedly misses, practice a personal phrase bound to its action.

## Measure local response preparation

This optional check reads the current Mac's metadata 31 times per action. It prints the first, median and p95 times in nanoseconds or reports an unavailable action. It never prints filenames or answers. Timings exclude recognition, routing and speech synthesis.

```sh
cargo test --release --locked -p isr-cli commands::local::tests::measure_local_reads -- --ignored --nocapture
```

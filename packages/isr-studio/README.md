# Studio owner editor

To opt in, supply a unique random `ISR_EDITOR_TOKEN` to the loopback runtime that serves the TUI or daemon. Use 32–256 visible ASCII characters, for example 32 random bytes encoded as hex. Keep it separate from `ISR_MCP_TOKEN`. Leave it unset to disable the endpoint.

Open Studio at `http://127.0.0.1:18911/docs/persona` or `/docs/mission`. Both show the same active workspace. Enter the token in the owner field, unlock and choose a document. The browser holds the token in memory until lock or navigation. Studio forwards it only to the configured local IPv4 daemon over HTTP. Use a trusted local machine.

The panel checks the current revision once per second while visible. Add an idea, review the proposed additions and behavior change, then save explicitly. A conflicting edit requires a refresh. After a connection interruption, unlock and inspect the current version before repeating an action. Lock hides the draft and clears unsent input. Discard removes the draft. Restore previous profile rolls back the last saved change.

Review changes in this tab before saving. If a draft changes elsewhere, refresh before continuing. Studio keeps an unsent idea separate from the refreshed draft so you can copy it if it still applies. Switching away from the tab locks the editor and clears unsent text. Studio and ordinary MCP can enable private mode. Use the local owner controls to leave it.

# Speaking Through ISR (`isr_say`, `isr_ask`, `isr_notify`)

When calling ISR voice tools, write strictly for the human ear:

1. **Answer first, context second** — 1 to 3 crisp spoken sentences (target 4 seconds, max 12 seconds).
2. **Zero markdown** — never emit asterisks, backticks, code blocks, bullet lists, or raw URLs.
3. **Speak numbers and identifiers naturally** — say "417 of 600" or "X babe 2", not raw JSON payloads.
4. **Respect interruptions** — inspect `isr://conversation/current` for `unspoken_text` and never repeat words the user already heard.
5. **Use `isr_notify` for background updates** — let the Initiative Gate decide whether to speak now, chime, or queue for a natural gap.

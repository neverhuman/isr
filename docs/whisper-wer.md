# Offline transcription on 25 short recordings

On an M4 Max, the full Whisper large-v3 model made **8 word edits in 141 reference words (5.67% WER)**. JSR made 29 (20.57%) when it used the live 320 ms endpoint. The four early endpoints accounted for the entire 21-edit gap. On the other 21 files each recognizer made eight edits. Preserving the end of the request matters because a second pass cannot recover samples that were never saved.

## Matched results

All rows compare the same utterance IDs and reference text. The first three rows include the initial latency warm-up. The last two split the total by JSR’s waveform-based early endpoint flag.

| Inputs | Clips | Reference words | JSR live | Whisper full clip | JSR exact clips | Whisper exact clips |
|---|---:|---:|---:|---:|---:|---:|
| Six synthesized macOS voices | 13 | 74 | 15 (20.27%) | 6 (8.11%) | 8 | 10 |
| LibriTTS-R, 12 readers | 12 | 67 | 14 (20.90%) | 2 (2.99%) | 8 | 10 |
| **Combined** | **25** | **141** | **29 (20.57%)** | **8 (5.67%)** | **16** | **20** |
| No early endpoint | 21 | 111 | 8 (7.21%) | 8 (7.21%) | 16 | 16 |
| Early endpoint | 4 | 30 | 21 (70.00%) | 0 (0.00%) | 0 | 4 |

WER sums the word-level Levenshtein distances per file and divides by the total number of reference words. We lowercase English text, remove straight and curly apostrophes, and replace other non-alphanumeric characters with spaces. The primary score keeps digits distinct. Mapping standalone digits 0–9 to English words removed two substitutions on synthetic clip 02. Whisper then scored **6/141 (4.26%)** overall, 4/74 (5.41%) on synthetic prompts and 6/111 (5.41%) on clips without early endpoints. JSR scores were unchanged.

The timed JSON and the earlier plain-text decode yielded identical normalized words on 25/25 files. These are short, clean, English prompts and read speech. A comparison on complete conversation recordings with echo, noise and overlap is still needed. The full-file results assume all samples are available. ISR can only process retained input.

## Can the TUI trust the timestamps and confidence?

- The JSON contained 167 segments. After dropping 25 empty segments, all 142 remaining segments matched one whitespace-delimited transcript word apiece. All 142 segment intervals had positive duration and were ordered, non-overlapping and inside their clips. One of 156 alphanumeric tokens had a zero-length interval. Use segment offsets for highlighting. The recordings have no manually aligned word boundaries, so these checks establish structural consistency only.
- ISR uses the minimum valid probability among each word’s alphanumeric tokens with IDs below 50257. It ignores control tokens and punctuation. After digit normalization, the three words with scores below 0.50 were all correct. All six errors scored between 0.53 and 0.88 in a minimum-edit alignment. Use the score as a review hint. A 0.50 cutoff would miss all six errors here. This small sample cannot calibrate confidence as a probability of correctness.

## Reproduce the comparison

Use the [Mac latency fixtures](mac-response-latency.md#reproduce) and run the direct 320 ms baseline. Keep `D` pointing at that temporary folder with `mixed/*.wav` and `direct.jsonl`. The original inputs were 16 kHz PCM for synthesized prompts and 24 kHz PCM for readers. Each complete WAV went to Whisper on stdin. ISR’s live recordings are 16 kHz. Voice synthesis can vary between generations.

Run [the installer](../ops/install-training-asr.sh) once for whisper.cpp v1.9.6 and the verified model. The test used a local copy of the verified bytes. Point `MODEL` at that file to avoid loading the full 3.1 GB from a removable drive for every invocation. The CLI ran with embedded Metal shaders on macOS 15.7.5.

```bash
set -e
cli="$HOME/.cache/isr/training-asr/bin/whisper-cli"
mkdir -p "$D/words"
for wav in "$D"/mixed/*.wav; do
  file="${wav##*/}"
  "$cli" -m "${MODEL:?Set MODEL to ggml-large-v3.bin}" -l en -bs 5 -t 4 \
    -np -ojf -ml 1 -sow -of "$D/words/${file%.wav}" -f - <"$wav" >/dev/null
done
```

The references were the original questions and the `text` column of the LibriTTS-R `test.clean` Parquet shards keyed by `utt_id`. From the ISR checkout, assemble two tab-separated columns with each clip’s filename stem and reference text. If you have those shards, set `LIBRITTS_DIR` and use [DuckDB’s tab-separated output](https://duckdb.org/docs/2.0/clients/cli/dot_commands) to extract the text. An existing two-column table of reader references works too.

```bash
awk -F'|' '/^[0-9][0-9]\|/ { print $1 "\t" $3 }' docs/mac-response-latency.md > "$D/refs.tsv"
(cd "$LIBRITTS_DIR" && duckdb -cmd '.mode tabs' -noheader -c \
  "SELECT utt_id, text FROM read_parquet('test.clean-*.parquet')") >> "$D/refs.tsv"
```

This offline scoring command uses Ruby with its standard JSON library. Concatenate the segment text **without inserting spaces** before collapsing whitespace. Each output row gives the group, digit handling, clip count, word count, JSR edits and Whisper edits.

```bash
ruby -rjson - "$D" <<'RUBY'
Dir.chdir(ARGV.fetch(0))
refs = File.readlines("refs.tsv").map { |line| line.chomp.split("\t", 2) }.to_h
def words(s, digits)
  names = %w[zero one two three four five six seven eight nine]
  s.downcase.delete("'’").scan(/[a-z0-9]+/).map do |w|
    digits && w.match?(/^[0-9]$/) ? names[w.to_i] : w
  end
end
def edits(a, b)
  prev = (0..b.size).to_a
  a.each_with_index do |x, i|
    row = [i + 1]
    b.each_with_index do |y, j|
      row << [row[j] + 1, prev[j+1] + 1, prev[j] + (x == y ? 0 : 1)].min
    end
    prev = row
  end
  prev.last
end
totals = Hash.new { |h, k| h[k] = [0, 0, 0, 0] }
File.foreach("direct.jsonl") do |line|
  r = JSON.parse(line)
  id = File.basename(r.fetch("wav_file"), ".wav")
  segments = JSON.parse(File.read("words/#{id}.json")).fetch("transcription")
  text = segments.map { |s| s.fetch("text") }.join.split.join(" ")
  groups = ["all", id.include?("_") ? "readers" : "synthetic",
            r.fetch("premature_cutoff") ? "early" : "complete"]
  [false, true].each do |digits|
    ref = words(refs.fetch(id), digits)
    counts = [1, ref.size, edits(ref, words(r.fetch("asr_text"), digits)),
              edits(ref, words(text, digits))]
    groups.each do |group|
      sums = totals[[group, digits]]
      counts.each_with_index { |v, i| sums[i] += v }
    end
  end
end
totals.each { |key, counts| puts (key + counts).join("\t") }
RUBY
```

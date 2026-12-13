//! JSON representation of the canonical read-only TOML card.
use serde_json::{json, Value};
pub fn schema() -> Value {
    let phrases = json!({"type":"array","items":{"type":"string","minLength":1},"maxItems":64});
    json!({"$schema":"https://json-schema.org/draft/2020-12/schema",
      "$id":"https://neverhuman.dev/schemas/isr.reflex.v1.schema.json",
      "type":"object","additionalProperties":false,"required":["schema","id","tier","status","match","state","render"],
      "properties":{"schema":{"const":"isr.reflex/v1"},"id":{"type":"string","pattern":"^[a-zA-Z0-9_.-]{1,128}$"},"tier":{"const":"read_only"},
        "status":{"enum":["active","candidate","shadow","demoted","quarantined"]},
        "match":{"type":"object","additionalProperties":false,"anyOf":[{"required":["exact"]},{"required":["slot_patterns"]},{"required":["semantic_exemplars"]}],
          "properties":{"exact":phrases,"slot_patterns":phrases,"semantic_exemplars":phrases,"hard_negatives":phrases,"veto_tokens":phrases,
            "min_score":{"type":"number","minimum":0.86,"maximum":1},"min_margin":{"type":"number","minimum":0.08,"maximum":1}}},
        "state":{"type":"object","additionalProperties":false,"required":["reads","max_staleness_ms"],"properties":{
          "reads":{"type":"array","minItems":1,"maxItems":16,"items":{"type":"string"}},"max_staleness_ms":{"type":"integer","minimum":1,"maximum":300000},"fallback_tool":{"type":"string"}}},
        "escape_to_llm":{"type":"object","additionalProperties":false,"properties":{"when_any":{"type":"array","maxItems":16,"items":{"type":"string"}}}},
        "render":{"type":"object","required":["variants"],"additionalProperties":false,"properties":{"variants":{"type":"array","minItems":1,"maxItems":8,"items":{"type":"string"}}}}
      }
    })
}

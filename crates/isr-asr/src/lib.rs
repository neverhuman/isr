//! Always-on JSR (`ultra-engine`) streaming INT8 ASR wrapper with fast conversational
//! endpointing, async non-blocking commit-pass refinement, and echo-overlap filtering.

pub mod model;
pub mod stream;

pub use model::AsrModelDir;
pub use stream::{is_echo_overlap, AsrEvent, AsrStreamer, CommitRefinement};

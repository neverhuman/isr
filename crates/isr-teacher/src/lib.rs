//! Async large-reasoning-model QA reviewer, append-only dataset ledger (`turns.jsonl`),
//! and `mlx_lm.lora` SFT / DPO preference dataset exporter.

pub mod export;
pub mod prompt;
pub mod providers;
pub mod store;

pub use export::{export_mlx_datasets, ExportSummary};
pub use providers::TeacherClient;
pub use store::{DatasetStore, TeacherWorker, TeacherWorkerEvent};

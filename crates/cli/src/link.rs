//! `vkllm link`: gives a GGUF file kept outside the model store a name in it,
//! without copying it.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use anyhow::Result;
use clap::Args;
use registry::{LinkFiles, ModelName, Store};

use crate::progress::PullProgress;

#[derive(Args)]
pub struct LinkArgs {
    /// Name to give the model, e.g. `ergo` or `ergo:q2`.
    name: String,
    /// The model's GGUF file (the first one of a split model, with the others beside it).
    /// It stays where it is; the store gets a link to it.
    file: PathBuf,
    /// Draft model for speculative decoding that goes with it.
    #[arg(long, value_name = "FILE")]
    draft: Option<PathBuf>,
    /// Vision projector that goes with it.
    #[arg(long, value_name = "FILE")]
    projector: Option<PathBuf>,
    /// The SHA-256 of the model file, if you know it (64 hex digits), instead of reading
    /// the whole file to compute it. It is not checked.
    #[arg(long, value_name = "SHA256")]
    digest: Option<String>,
}

/// `vkllm link`: links the files into the store under their digests and
/// writes the model's manifest (see [`registry::link`]).
pub fn cmd_link(store: &Store, a: LinkArgs) -> Result<()> {
    let name = ModelName::parse(&a.name)?;
    let shown = a.file.display().to_string();
    let files = LinkFiles { model: a.file, projector: a.projector, draft: a.draft, digest: a.digest };
    let mut bar = PullProgress::default();
    registry::link(store, &name, &files, &engine::check, &mut |p| bar.update(p), &AtomicBool::new(false))?;
    bar.finish();
    println!("linked '{}' to {shown}", name.display());
    Ok(())
}

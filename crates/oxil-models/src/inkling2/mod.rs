//! First-party Inkling 2 Mini (`inkling2_loop`) text backend.

pub mod attention;
pub mod cache;
pub mod chat;
mod decode_compiled;
pub mod keys;
pub mod loader;
mod loader_layer;
pub mod model;
pub mod weights;

pub use cache::{Inkling2Cache, Inkling2VisitCache};
pub use chat::{encode_inkling_chat, render_inkling_turn_segments};
pub use keys::{InklingLayout, NormalizedKeys};
pub use model::Inkling2Model;
pub use weights::Inkling2Weights;

#[cfg(test)]
mod tests;

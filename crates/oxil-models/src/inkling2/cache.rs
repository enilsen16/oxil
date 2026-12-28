//! Inkling 2 single-stream cache and continuation snapshots.

use oxil_backend::{MlxBackend, Tensor};

use crate::ModelError;
use crate::config::Inkling2LoopConfig;

/// State owned by one layer visit (one cache slot per loop pass).
#[derive(Clone)]
pub struct Inkling2VisitCache {
    /// Four convolution windows `[1, K-1, C]` FP32:
    /// key conv, value conv, post-attention conv, post-MLP conv.
    pub conv: [Tensor; 4],
    /// Chronological attention keys `[1, n_kv, S, head_dim]`.
    pub keys: Option<Tensor>,
    /// Chronological attention values `[1, n_kv, S, head_dim]`.
    pub values: Option<Tensor>,
    /// Physical start of a full sliding-window ring. Zero while the cache is
    /// chronological or still growing toward its window.
    pub ring_start: usize,
}

/// Per-stream Inkling 2 cache across every layer visit (loop passes included).
#[derive(Clone)]
pub struct Inkling2Cache {
    /// Number of tokens already processed (relative-position / log-scale state).
    pub pos: usize,
    /// Per-visit convolution and attention state.
    pub visits: Vec<Inkling2VisitCache>,
    /// Optional captured loop message bank for continuation snapshots.
    pub loop_messages: Vec<Option<Tensor>>,
}

impl Inkling2Cache {
    /// Allocates a fresh cache for the configured visit schedule.
    pub fn new(backend: &MlxBackend, config: &Inkling2LoopConfig) -> Result<Self, ModelError> {
        let schedule = config.layer_schedule();
        let k = config.sconv_kernel_size;
        let k_minus = i32::try_from(k.saturating_sub(1))
            .map_err(|_| ModelError::InvalidShape("conv kernel overflow".into()))?;
        let hidden = i32::try_from(config.hidden_size)
            .map_err(|_| ModelError::InvalidShape("hidden overflow".into()))?;
        let mut visits = Vec::with_capacity(schedule.len());
        for (layer_idx, _) in &schedule {
            let sliding = config.layer_is_sliding(*layer_idx);
            let (n_kv, head_dim) = if sliding {
                (config.swa_num_key_value_heads, config.swa_head_dim)
            } else {
                (config.num_key_value_heads, config.head_dim)
            };
            let dkv = i32::try_from(n_kv.saturating_mul(head_dim))
                .map_err(|_| ModelError::InvalidShape("dkv overflow".into()))?;
            let conv = [
                backend.zeros_f32(&[1, k_minus, dkv])?,
                backend.zeros_f32(&[1, k_minus, dkv])?,
                backend.zeros_f32(&[1, k_minus, hidden])?,
                backend.zeros_f32(&[1, k_minus, hidden])?,
            ];
            visits.push(Inkling2VisitCache {
                conv,
                keys: None,
                values: None,
                ring_start: 0,
            });
        }
        Ok(Self {
            pos: 0,
            visits,
            loop_messages: vec![None; schedule.len()],
        })
    }

    /// Returns a continuation snapshot. Tensor handles are immutable, so
    /// cloning them captures the exact state without copying buffers.
    #[must_use]
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    /// Restores a previously captured snapshot in place.
    pub fn restore(&mut self, snapshot: &Self) {
        *self = snapshot.clone();
    }

    /// Resets all visits to their initial zero state.
    pub fn reset(&mut self, backend: &MlxBackend) -> Result<(), ModelError> {
        for visit in &mut self.visits {
            for slot in &mut visit.conv {
                let shape: Vec<i32> = slot
                    .shape()
                    .iter()
                    .map(|&d| {
                        i32::try_from(d)
                            .map_err(|_| ModelError::InvalidShape("shape overflow".into()))
                    })
                    .collect::<Result<_, _>>()?;
                *slot = backend.zeros_like_dtype(&shape, slot)?;
            }
            visit.keys = None;
            visit.values = None;
            visit.ring_start = 0;
        }
        self.pos = 0;
        for item in &mut self.loop_messages {
            *item = None;
        }
        Ok(())
    }

    /// Number of tokens already processed.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.pos
    }

    pub(super) fn ring_starts(&self, config: &Inkling2LoopConfig) -> Vec<u32> {
        let schedule = config.layer_schedule();
        self.visits
            .iter()
            .enumerate()
            .map(|(i, visit)| {
                if schedule
                    .get(i)
                    .is_some_and(|(layer_idx, _)| config.layer_is_sliding(*layer_idx))
                {
                    u32::try_from(visit.ring_start).unwrap_or(0)
                } else {
                    0
                }
            })
            .collect()
    }

    pub(super) fn advance_ring_starts(
        &mut self,
        config: &Inkling2LoopConfig,
        old_lengths: &[usize],
    ) {
        let schedule = config.layer_schedule();
        for (i, visit) in self.visits.iter_mut().enumerate() {
            if schedule
                .get(i)
                .is_some_and(|(layer_idx, _)| config.layer_is_sliding(*layer_idx))
            {
                let window = config.sliding_window_size;
                visit.ring_start = if old_lengths.get(i).copied() == Some(window) {
                    (visit.ring_start + 1) % window
                } else {
                    0
                };
            } else {
                visit.ring_start = 0;
            }
        }
    }
}

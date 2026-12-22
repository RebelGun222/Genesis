//! Single-writer asynchronous driver for an ordered online learner.
use crate::{Brain, BrainReport, InputError, Origin};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

enum Request {
    Observe {
        event: String,
        input: Vec<f32>,
        observation: f32,
        result: oneshot::Sender<Result<BrainReport, InputError>>,
    },
    Derive {
        key: String,
        parents: Vec<usize>,
        result: oneshot::Sender<Result<usize, SubmitError>>,
    },
    Evidence {
        belief: usize,
        source: String,
        strength: f32,
        result: oneshot::Sender<Result<(), SubmitError>>,
    },
    Flush(oneshot::Sender<()>),
}

#[derive(Clone)]
pub struct Sender(mpsc::Sender<Request>);

#[derive(Debug, PartialEq, Eq)]
pub enum SubmitError {
    Closed,
    Invalid(InputError),
    InvalidEvidence,
    UnknownBelief,
}

impl Sender {
    async fn submit<T>(
        &self,
        build: impl FnOnce(oneshot::Sender<T>) -> Request,
    ) -> Result<T, SubmitError> {
        let (result, reply) = oneshot::channel();
        self.0
            .send(build(result))
            .await
            .map_err(|_| SubmitError::Closed)?;
        reply.await.map_err(|_| SubmitError::Closed)
    }

    /// Wait for capacity. Dropping the reply does not cancel an accepted request.
    pub async fn observe(
        &self,
        event: String,
        input: Vec<f32>,
        observation: f32,
    ) -> Result<BrainReport, SubmitError> {
        self.submit(|result| Request::Observe {
            event,
            input,
            observation,
            result,
        })
        .await?
        .map_err(SubmitError::Invalid)
    }

    pub async fn derive(&self, key: String, parents: Vec<usize>) -> Result<usize, SubmitError> {
        self.submit(|result| Request::Derive {
            key,
            parents,
            result,
        })
        .await?
    }

    /// Use the identity of the primary source. Acknowledges enqueueing a revision.
    pub async fn evidence(
        &self,
        belief: usize,
        source: String,
        strength: f32,
    ) -> Result<(), SubmitError> {
        self.submit(|result| Request::Evidence {
            belief,
            source,
            strength,
            result,
        })
        .await?
    }

    /// Wait until all revisions triggered by previous requests have been applied.
    pub async fn flush(&self) -> Result<(), SubmitError> {
        self.submit(Request::Flush).await
    }
}

async fn settle(brain: &mut Brain) {
    while brain.knowledge().pending() > 0 {
        brain.knowledge_mut().revise(16);
        tokio::task::yield_now().await;
    }
}

/// Call inside a Tokio runtime with positive capacity. Drop all senders and
/// await the handle to recover the brain after all accepted work has completed.
pub fn spawn(mut brain: Brain, capacity: usize) -> (Sender, JoinHandle<Brain>) {
    let (tx, mut rx) = mpsc::channel::<Request>(capacity);
    let task = tokio::spawn(async move {
        loop {
            if brain.knowledge().pending() > 0 {
                brain.knowledge_mut().revise(16);
                tokio::task::yield_now().await;
                if rx.is_empty() {
                    continue;
                }
            }
            let Some(request) = rx.recv().await else {
                break;
            };
            let count = brain.knowledge().beliefs().len();
            match request {
                Request::Observe {
                    event,
                    input,
                    observation,
                    result,
                } => {
                    let _ = result.send(brain.try_experience(&event, &input, observation));
                }
                Request::Derive {
                    key,
                    parents,
                    result,
                } => {
                    let answer = if parents.is_empty() || parents.iter().any(|&i| i >= count) {
                        Err(SubmitError::UnknownBelief)
                    } else {
                        Ok(brain
                            .knowledge_mut()
                            .remember(&key, Origin::Derived(parents)))
                    };
                    let _ = result.send(answer);
                }
                Request::Evidence {
                    belief,
                    source,
                    strength,
                    result,
                } => {
                    let answer = if belief >= count {
                        Err(SubmitError::UnknownBelief)
                    } else if source.trim().is_empty() || !(-1.0..=1.0).contains(&strength) {
                        Err(SubmitError::InvalidEvidence)
                    } else {
                        brain.knowledge_mut().evidence(belief, &source, strength);
                        Ok(())
                    };
                    let _ = result.send(answer);
                }
                Request::Flush(done) => {
                    settle(&mut brain).await;
                    let _ = done.send(());
                }
            }
        }
        settle(&mut brain).await;
        brain
    });
    (Sender(tx), task)
}

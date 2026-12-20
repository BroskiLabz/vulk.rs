//! A scheduler owns each request. Workers can only return the ticket they received.
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Waiting,
    Running,
    Finished,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ticket {
    request: u64,
    step: u64,
    inputs: usize,
}

#[derive(Debug, Error, PartialEq)]
pub enum RequestError {
    #[error("prefill needs a nonempty suffix to produce logits")]
    EmptySuffix,
    #[error("invalid, stale or overlapping step")]
    InvalidStep,
    #[error("result does not match the reserved inputs")]
    InvalidResult,
}

#[derive(Debug)]
pub struct Request {
    id: u64,
    prompt: Vec<u32>,
    valid_kv: usize,
    output: Vec<u32>,
    visible_bytes: usize,
    status: Status,
    last_step: Option<u64>,
    active: Option<Ticket>,
}

impl Request {
    /// An exact prefix hit without retained logits must replay at least the final input.
    pub fn new(id: u64, prompt: Vec<u32>, cached: usize) -> Result<Self, RequestError> {
        if cached >= prompt.len() {
            return Err(RequestError::EmptySuffix);
        }
        Ok(Self {
            id,
            prompt,
            valid_kv: cached,
            output: Vec::new(),
            visible_bytes: 0,
            status: Status::Waiting,
            last_step: None,
            active: None,
        })
    }
    pub fn status(&self) -> Status {
        self.status
    }
    pub fn valid_kv(&self) -> usize {
        self.valid_kv
    }
    pub fn output(&self) -> &[u32] {
        &self.output
    }
    pub fn visible_bytes(&self) -> usize {
        self.visible_bytes
    }
    pub fn remaining_prompt(&self) -> &[u32] {
        &self.prompt[self.valid_kv.min(self.prompt.len())..]
    }
    pub fn pending_input(&self) -> Option<(usize, u32)> {
        if self.status != Status::Running
            || self.valid_kv + 1 != self.prompt.len() + self.output.len()
        {
            return None;
        }
        self.output.last().map(|&id| (self.valid_kv, id))
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn prompt(&self) -> &[u32] {
        &self.prompt
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn restart(&mut self, cached: usize) -> Result<(), RequestError> {
        if self.active.is_some()
            || cached >= self.prompt.len()
            || !matches!(self.status, Status::Waiting | Status::Running)
        {
            return Err(RequestError::InvalidStep);
        }
        self.valid_kv = cached;
        Ok(())
    }

    // Pausing never rewinds the request. A host snapshot can only reattach to
    // the exact committed prefix, including decode inputs beyond the prompt.
    #[cfg(feature = "cuda")]
    pub(crate) fn restore(&self, id: u64, valid: usize) -> Result<(), RequestError> {
        if self.id != id
            || self.active.is_some()
            || self.status != Status::Running
            || valid == 0
            || self.valid_kv != valid
            || valid >= self.prompt.len() + self.output.len()
        {
            return Err(RequestError::InvalidStep);
        }
        Ok(())
    }

    /// Rebuild only previously processed inputs. The last sampled ID stays pending.
    #[cfg(feature = "cuda")]
    pub(crate) fn replay(&mut self, ticket: Ticket) -> Result<(), RequestError> {
        if self.active != Some(ticket)
            || self.output.is_empty()
            || self.valid_kv + ticket.inputs >= self.prompt.len() + self.output.len()
        {
            return Err(RequestError::InvalidStep);
        }
        self.valid_kv += ticket.inputs;
        self.active = None;
        Ok(())
    }

    pub fn begin(&mut self, step: u64, inputs: usize) -> Result<Ticket, RequestError> {
        if !matches!(self.status, Status::Running | Status::Waiting)
            || self.active.is_some()
            || self.last_step.is_some_and(|last| step <= last)
            || inputs == 0
            || self.valid_kv.checked_add(inputs).is_none()
            || (!self.remaining_prompt().is_empty() && inputs > self.remaining_prompt().len())
        {
            return Err(RequestError::InvalidStep);
        }
        let ticket = Ticket {
            request: self.id,
            step,
            inputs,
        };
        self.active = Some(ticket);
        self.last_step = Some(step);
        self.status = Status::Running;
        Ok(ticket)
    }

    /// Only verified, stop-trimmed outputs enter here. False means a stale delivery.
    /// The caller publishes safe text only after a successful commit.
    pub fn commit(
        &mut self,
        ticket: Ticket,
        ids: &[u32],
        safe_text: &str,
        finished: bool,
    ) -> Result<bool, RequestError> {
        if self.active != Some(ticket) {
            return Ok(false);
        }
        let remaining = self.remaining_prompt().len();
        let retained = if remaining > ticket.inputs {
            if !ids.is_empty() || !safe_text.is_empty() || finished {
                return Err(RequestError::InvalidResult);
            }
            ticket.inputs
        } else {
            let max = if remaining == 0 { ticket.inputs } else { 1 };
            if ids.is_empty() || ids.len() > max {
                return Err(RequestError::InvalidResult);
            }
            // Decode retains the old pending input and all but the last new ID.
            if remaining == 0 { ids.len() } else { remaining }
        };
        self.visible_bytes = self
            .visible_bytes
            .checked_add(safe_text.len())
            .ok_or(RequestError::InvalidResult)?;
        self.valid_kv += retained;
        self.output.extend_from_slice(ids);
        self.active = None;
        if finished {
            self.status = Status::Finished
        }
        Ok(true)
    }

    pub fn cancel(&mut self) -> bool {
        if !matches!(self.status, Status::Running | Status::Waiting) {
            return false;
        }
        self.active = None;
        self.status = Status::Cancelled;
        true
    }

    pub fn fail(&mut self, ticket: Ticket) -> bool {
        if self.active != Some(ticket) {
            return false;
        }
        self.active = None;
        self.status = Status::Failed;
        true
    }
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn restore_retains_only_committed_inputs_and_step_order() {
    let mut r = Request::new(4, vec![3, 5], 0).unwrap();
    assert!(r.restore(4, 0).is_err());
    let t = r.begin(1, 2).unwrap();
    assert!(r.restore(4, 2).is_err());
    r.commit(t, &[7], "a", false).unwrap();
    let t = r.begin(2, 4).unwrap();
    r.commit(t, &[2, 3], "b", false).unwrap();
    assert!(r.restore(4, 6).is_err());
    assert!(r.restore(5, 4).is_err());
    assert!(r.restart(4).is_err());
    assert!(r.restore(4, 4).is_ok());
    assert_eq!(r.pending_input(), Some((4, 3)));
    assert_eq!(r.visible_bytes(), 2);
    assert!(r.begin(2, 1).is_err());
    r.cancel();
    assert!(r.restore(4, 4).is_err());
}

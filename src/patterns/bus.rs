/// A borrowed view of one frame of signals, so several cells read it without copying.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalBus<'a> {
    signals: &'a [f64],
}

impl<'a> SignalBus<'a> {
    pub fn new(signals: &'a [f64]) -> Self {
        Self { signals }
    }

    pub fn signals(self) -> &'a [f64] {
        self.signals
    }

    pub fn len(self) -> usize {
        self.signals.len()
    }

    pub fn is_empty(self) -> bool {
        self.signals.is_empty()
    }
}

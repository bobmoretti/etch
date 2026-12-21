use std::time::{Duration, Instant};

const REPORT_PERIOD: Duration = Duration::from_secs(10);
const NAMES: [&str; 6] = [
    "between",
    "record+submit",
    "present",
    "fence",
    "present_wait",
    "acquire",
];

/// Accumulates per-phase CPU timings of `render_frame` and logs a summary (fps, avg/max
/// per phase) at debug level every `REPORT_PERIOD`.
///
/// `between` is the time spent outside `render_frame` (event loop, window message
/// handling) from the end of one frame to the start of the next.
pub(super) struct FrameTimings {
    window_start: Instant,
    last_end: Option<Instant>,
    n: u32,
    sum: [Duration; 6],
    max: [Duration; 6],
}

impl FrameTimings {
    pub fn new() -> Self {
        Self {
            window_start: Instant::now(),
            last_end: None,
            n: 0,
            sum: [Duration::ZERO; 6],
            max: [Duration::ZERO; 6],
        }
    }

    /// `start` is when the frame began; `phases` are record+submit, present, and the waits
    /// for the next frame's fence, display presentation, and swapchain image.
    pub fn record(&mut self, start: Instant, phases: [Duration; 5]) {
        let between = self.last_end.map_or(Duration::ZERO, |e| start - e);
        let all = [
            between, phases[0], phases[1], phases[2], phases[3], phases[4],
        ];
        for i in 0..all.len() {
            self.sum[i] += all[i];
            self.max[i] = self.max[i].max(all[i]);
        }
        self.n += 1;
        let end = Instant::now();
        self.last_end = Some(end);

        let elapsed = end - self.window_start;
        if elapsed < REPORT_PERIOD {
            return;
        }
        if log::log_enabled!(log::Level::Debug) {
            let ms = |d: Duration| d.as_secs_f64() * 1000.0;
            let mut line = format!("{:5.1} fps |", self.n as f64 / elapsed.as_secs_f64());
            for i in 0..NAMES.len() {
                line += &format!(
                    " {} avg {:.2} max {:.2} |",
                    NAMES[i],
                    ms(self.sum[i]) / self.n as f64,
                    ms(self.max[i])
                );
            }
            log::debug!("{line}");
        }
        *self = Self {
            last_end: self.last_end,
            ..Self::new()
        };
    }
}

"""Signal state machine shared by every policy."""


class SignalController:
    def __init__(self, engine, intersection_id, green_phases, min_green_ticks, yellow_ticks,
                 initial_signal=None):
        self.engine = engine
        self.intersection_id = intersection_id
        self.green_phases = tuple(green_phases)
        self.min_green_ticks = min_green_ticks
        self.yellow_ticks = yellow_ticks
        self.phase = 0
        self.pending_phase = None
        self.elapsed_ticks = 0
        self.switch_count = 0
        if initial_signal is not None:
            phase, elapsed, pending = initial_signal
            if (phase not in (0,) + self.green_phases or elapsed < 0
                    or (pending is not None and
                        (phase != 0 or pending not in self.green_phases or elapsed >= self.yellow_ticks))
                    or (phase == 0 and pending is None)):
                raise ValueError("Invalid initial signal state for {}".format(intersection_id))
            self.phase = phase
            self.elapsed_ticks = elapsed
            self.pending_phase = pending
        self.engine.set_tl_phase(intersection_id, self.phase)

    def _set_phase(self, phase):
        self.engine.set_tl_phase(self.intersection_id, phase)
        self.phase = phase
        self.elapsed_ticks = 0

    @property
    def available_actions(self):
        if self.pending_phase is not None:
            return (self.pending_phase,)
        if self.phase and self.elapsed_ticks < self.min_green_ticks:
            return (self.phase,)
        return self.green_phases

    def request(self, phase):
        if phase not in self.green_phases:
            raise ValueError("Invalid phase {} for {}".format(phase, self.intersection_id))
        if self.pending_phase is not None or phase == self.phase:
            return
        if self.phase == 0:
            self._set_phase(phase)
        elif self.elapsed_ticks >= self.min_green_ticks:
            self.switch_count += 1
            if self.yellow_ticks:
                self.pending_phase = phase
                self._set_phase(0)
            else:
                self._set_phase(phase)

    def after_tick(self):
        self.elapsed_ticks += 1
        if self.pending_phase is not None and self.elapsed_ticks >= self.yellow_ticks:
            phase = self.pending_phase
            self.pending_phase = None
            self._set_phase(phase)

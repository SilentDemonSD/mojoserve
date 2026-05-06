@fieldwise_init
struct SchedulerConfig(ImplicitlyCopyable, Movable):
    var worker_count: Int
    var queue_limit: Int


struct SchedulerState(Movable):
    var config: SchedulerConfig
    var queued: Int

    def __init__(out self, config: SchedulerConfig):
        self.config = config
        self.queued = 0

    def can_accept(self) -> Bool:
        return self.queued < self.config.queue_limit

    def enqueue(mut self) -> Bool:
        if not self.can_accept():
            return False
        self.queued += 1
        return True

    def complete(mut self):
        if self.queued > 0:
            self.queued -= 1


`DigitalTwin.feed(observation)` processes one reading immediately. The streaming loop is how a deployed twin is
driven — a stream fills the queue and the thread drains it — but a caller that already has the reading (a replay, a
test, an operator entering a value) had no reason to publish it to a queue to have it read back, so it had no public
way in.

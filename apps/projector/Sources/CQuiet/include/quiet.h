// Ends the process at a crash of any thread, after writing down where: a thread of its own is told by the kernel,
// so it works with a full stack too, and macOS puts no report on screen. For test runs only.
void quiet_crashes(void);

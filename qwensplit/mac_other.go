//go:build !darwin

package main

// The manager runs on macOS only. These let its tests run on Linux: a Mac that cannot be read
// is a Mac with no memory to give.
func thisMac() mac { return mac{FreePct: -1} }
func freePct() int { return -1 }
func swapMiB() int { return 0 }

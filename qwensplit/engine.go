package main

import (
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"time"
)

const firstShard = "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"

// engine describes one run of mlx-asm. It reads its shaders relative to dir.
type engine struct {
	dir, bin, models, q4 string
	bits, cacheMiB       int
	env, args            []string
}

func (e engine) start(out, errw io.Writer) (*exec.Cmd, error) {
	args := append([]string{filepath.Join(e.models, firstShard), "--backend", "metal",
		"--draft", filepath.Join(e.models, "dflash.gguf")}, e.args...)
	target := "0" // the 8-bit files as they are
	if e.bits == 4 {
		target = "1"
	}
	c := exec.Command(e.bin, args...)
	c.Dir, c.Stdout, c.Stderr = e.dir, out, errw
	c.Env = append(os.Environ(), append([]string{"MLXASM_TARGET_Q4=" + target, "MLXASM_Q4_CACHE=" + e.q4,
		"MLXASM_EXPERT_CACHE_MIB=" + itoa(e.cacheMiB), "MLXASM_NO_ADAPT_SKIP=1"}, e.env...)...)
	if err := c.Start(); err != nil {
		return nil, err
	}
	_ = syscall.Setpriority(syscall.PRIO_PROCESS, c.Process.Pid, 5) // the owner's own work goes first
	return c, nil
}

// watch runs until the engine ends, and stops it when stop closes or the Mac's memory gets tight.
// It returns why it stopped the engine, or "" if the engine ended by itself.
func watch(c *exec.Cmd, stop <-chan struct{}) string {
	done := make(chan struct{})
	go func() { _ = c.Wait(); close(done) }()
	end := func(why string) string {
		_ = c.Process.Signal(syscall.SIGTERM)
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			_ = c.Process.Kill()
			<-done
		}
		return why
	}
	swap := swapMiB()
	for t := time.NewTicker(time.Second); ; {
		select {
		case <-done:
			t.Stop()
			return ""
		case <-stop:
			t.Stop()
			return end("stopped")
		case <-t.C:
			if why := tight(freePct(), swapMiB()-swap); why != "" {
				t.Stop()
				return end(why)
			}
		}
	}
}

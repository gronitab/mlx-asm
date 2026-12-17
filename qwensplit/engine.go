package main

import (
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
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
	// The engine inherits a shared lock on each model file it reads. The lock lives exactly as long
	// as the engine, even when this program dies first, and removeModel refuses a locked file.
	files, _ := filepath.Glob(filepath.Join(e.models, "*.gguf"))
	if e.bits == 4 {
		files = append(files, e.q4)
	}
	for _, name := range files {
		if f, err := lockFile(name, syscall.LOCK_SH); err == nil {
			c.ExtraFiles = append(c.ExtraFiles, f)
		}
	}
	defer func() {
		for _, f := range c.ExtraFiles {
			_ = f.Close()
		}
	}()
	c.Env = append(os.Environ(), append([]string{"MLXASM_TARGET_Q4=" + target, "MLXASM_Q4_CACHE=" + e.q4,
		"MLXASM_EXPERT_CACHE_MIB=" + itoa(e.cacheMiB), "MLXASM_NO_ADAPT_SKIP=1"}, e.env...)...)
	if err := c.Start(); err != nil {
		return nil, err
	}
	engines.add(c)
	_ = syscall.Setpriority(syscall.PRIO_PROCESS, c.Process.Pid, 5) // the owner's own work goes first
	return c, nil
}

// watch runs until the engine ends, and stops it when stop closes or the Mac's memory gets tight.
// It returns why it stopped the engine, or "" if the engine ended by itself.
func watch(c *exec.Cmd, stop <-chan struct{}) string {
	done := make(chan struct{})
	go func() { _ = c.Wait(); engines.remove(c); close(done) }()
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

// lockFile opens a file and takes a flock on it, without waiting.
func lockFile(name string, how int) (*os.File, error) {
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), how|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		return nil, err
	}
	return f, nil
}

// engines are the engines that run now, so that a stop signal can end them before this program ends.
var engines = &running{cmds: map[*exec.Cmd]bool{}}

type running struct {
	mu   sync.Mutex
	cmds map[*exec.Cmd]bool
}

func (r *running) add(c *exec.Cmd)    { r.mu.Lock(); r.cmds[c] = true; r.mu.Unlock() }
func (r *running) remove(c *exec.Cmd) { r.mu.Lock(); delete(r.cmds, c); r.mu.Unlock() }

// stop ends every engine, and waits at most five seconds for them.
func (r *running) stop() {
	r.mu.Lock()
	for c := range r.cmds {
		_ = c.Process.Signal(syscall.SIGTERM)
	}
	r.mu.Unlock()
	for end := time.Now().Add(5 * time.Second); time.Now().Before(end); time.Sleep(100 * time.Millisecond) {
		r.mu.Lock()
		n := len(r.cmds)
		r.mu.Unlock()
		if n == 0 {
			return
		}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for c := range r.cmds {
		_ = c.Process.Kill()
	}
}

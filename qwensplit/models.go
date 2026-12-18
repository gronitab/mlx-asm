package main

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"syscall"
)

// modelOnDisk is one thing on this Mac that the owner can remove to get the disk back.
type modelOnDisk struct {
	ID    string // what `qwensplit remove` takes
	Name  string
	Bytes int64 // on the disk: a helper's copy is sparse, so this is less than the file sizes
	InUse bool  // an engine has it loaded, or the qwensplit that serves or downloads it runs
	files []string
}

// models lists what is on the disk of this Mac: the serving Mac's files in data (state is its
// state folder), and the part of the model that a helping Mac downloaded into share.
func models(data, state, share string) []modelOnDisk {
	var out []modelOnDisk
	controller, helper := isRunning(state), isRunning(filepath.Join(share, "state"))
	add := func(id, name string, files []string) {
		m := modelOnDisk{ID: id, Name: name, InUse: (id == "helper" && helper) || (id != "helper" && controller)}
		for _, f := range files {
			st, err := os.Stat(f)
			if err != nil || !st.Mode().IsRegular() {
				continue
			}
			m.files = append(m.files, f)
			m.Bytes += allocated(st)
			if !m.InUse {
				m.InUse = inUse(f)
			}
		}
		if len(m.files) > 0 {
			out = append(out, m)
		}
	}
	base, _ := filepath.Glob(filepath.Join(data, "models", "Qwen4-35B-A3B-Q8_0-0000?-of-00003.gguf"))
	add("base", "Qwen4 35B, 8-bit, and the draft model", append(base, filepath.Join(data, "models", "dflash.gguf")))
	add("q4", "4-bit experts", []string{filepath.Join(data, "q4a.bin")})
	var lent []string
	_ = filepath.WalkDir(filepath.Join(share, "model"), func(p string, d fs.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			lent = append(lent, p)
		}
		return nil
	})
	add("helper", "Model part lent to the controller", lent)
	return out
}

// allocated is the space a file takes on the disk.
func allocated(st os.FileInfo) int64 {
	if s, ok := st.Sys().(*syscall.Stat_t); ok {
		return s.Blocks * 512
	}
	return st.Size()
}

func inUse(name string) bool {
	f, err := lockFile(name, syscall.LOCK_EX)
	if err != nil {
		return errors.Is(err, syscall.EWOULDBLOCK)
	}
	_ = f.Close()
	return false
}

// removeModel deletes one model. It refuses a model that an engine has loaded: it holds an
// exclusive lock on every file while it deletes, so an engine cannot load one in between.
func removeModel(data, state, share, id string) (modelOnDisk, error) {
	for _, m := range models(data, state, share) {
		if m.ID != id {
			continue
		}
		if m.InUse {
			return m, fmt.Errorf("%s is in use now: set this Mac to Off first", m.Name)
		}
		var held []*os.File
		defer func() {
			for _, f := range held {
				_ = f.Close()
			}
		}()
		for _, name := range m.files {
			f, err := lockFile(name, syscall.LOCK_EX)
			if errors.Is(err, syscall.EWOULDBLOCK) {
				return m, fmt.Errorf("%s is in use now: set this Mac to Off first", m.Name)
			}
			if err != nil {
				return m, err
			}
			held = append(held, f)
		}
		for _, name := range m.files {
			if err := os.Remove(name); err != nil {
				return m, err
			}
		}
		if id == "helper" { // the ledger is gone too, so the next download starts clean
			_ = os.RemoveAll(filepath.Join(share, "model"))
		}
		return m, nil
	}
	return modelOnDisk{}, fmt.Errorf("there is no model %q on this Mac", id)
}

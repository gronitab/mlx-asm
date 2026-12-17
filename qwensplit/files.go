package main

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
)

// piece is a part of a model file that the far Mac needs.
type piece struct {
	File     string
	Off, Len int64
}

// parsePlan reads the engine's list of "<file> <offset> <bytes>".
func parsePlan(r io.Reader) ([]piece, error) {
	var ps []piece
	for sc := bufio.NewScanner(r); sc.Scan(); {
		var p piece
		if n, _ := fmt.Sscanf(sc.Text(), "%s %d %d", &p.File, &p.Off, &p.Len); n != 3 || p.Off < 0 || p.Len <= 0 {
			return nil, fmt.Errorf("the engine printed a plan line that is not one: %q", sc.Text())
		}
		ps = append(ps, p)
	}
	if len(ps) == 0 {
		return nil, errors.New("the engine printed no plan")
	}
	return ps, nil
}

// store keeps sparse copies of the model files. A piece is in the ledger only after it is on disk.
type store struct {
	dir  string
	mu   sync.Mutex
	have map[piece]bool
}

func openStore(dir, version string) (*store, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	s := &store{dir: dir, have: map[piece]bool{}}
	ledger, _ := os.ReadFile(filepath.Join(dir, "ledger"))
	lines := strings.Split(string(ledger), "\n")
	if lines[0] != version { // another model: the old pieces are worthless
		return s, os.WriteFile(filepath.Join(dir, "ledger"), []byte(version+"\n"), 0o644)
	}
	for _, l := range lines[1:] {
		var p piece
		if n, _ := fmt.Sscanf(l, "%s %d %d", &p.File, &p.Off, &p.Len); n == 3 {
			s.have[p] = true
		}
	}
	return s, nil
}

// missing returns what must still be downloaded, and how many bytes that is.
func (s *store) missing(plan []piece) (out []piece, bytes int64) {
	for _, p := range plan {
		if !s.have[p] {
			out, bytes = append(out, p), bytes+p.Len
		}
	}
	return
}

func (s *store) fetch(get func(p piece) (*http.Response, error), p piece, size int64) error {
	if p.File != filepath.Base(p.File) || p.Off+p.Len > size {
		return fmt.Errorf("bad piece %+v", p)
	}
	res, err := get(p)
	if err != nil {
		return err
	}
	defer func() { _ = res.Body.Close() }()
	if res.StatusCode != http.StatusPartialContent {
		return fmt.Errorf("%s: %s", p.File, res.Status)
	}
	f, err := os.OpenFile(filepath.Join(s.dir, p.File), os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()
	if err := f.Truncate(size); err != nil {
		return err
	}
	if n, err := io.Copy(io.NewOffsetWriter(f, p.Off), res.Body); err != nil || n != p.Len {
		return fmt.Errorf("%s: got %d of %d bytes: %w", p.File, n, p.Len, err)
	}
	if err := f.Sync(); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	l, err := os.OpenFile(filepath.Join(s.dir, "ledger"), os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer func() { _ = l.Close() }()
	if _, err := fmt.Fprintf(l, "%s %d %d\n", p.File, p.Off, p.Len); err != nil {
		return err
	}
	s.have[p] = true
	return nil
}

func diskFree(dir string) int64 {
	var st syscall.Statfs_t
	if syscall.Statfs(dir, &st) != nil {
		return 0
	}
	return int64(st.Bavail) * int64(st.Bsize)
}

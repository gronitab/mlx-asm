package main

import (
	"archive/tar"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// worker is the far Mac: it offers its spare memory to the mini and runs the layers it gets.
// The launcher starts it inside a sandbox, in its own folder.
type worker struct {
	base, host, token, id string
	log                   *tail
}

// tail passes the log on to the screen and keeps it for the next report to the mini.
type tail struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.buf.Len() < 1<<20 {
		t.buf.Write(p)
	}
	return os.Stdout.Write(p)
}

func (t *tail) take() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	s := t.buf.String()
	t.buf.Reset()
	return s
}

func (w *worker) do(method, path string, body, into any, hdr ...string) (*http.Response, error) {
	var rd io.Reader
	if body != nil {
		b, _ := json.Marshal(body)
		rd = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, w.base+path, rd)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+w.token)
	for i := 0; i+1 < len(hdr); i += 2 {
		req.Header.Set(hdr[i], hdr[i+1])
	}
	res, err := http.DefaultClient.Do(req)
	if err != nil || into == nil {
		return res, err
	}
	defer func() { _ = res.Body.Close() }()
	if res.StatusCode != 200 {
		b, _ := io.ReadAll(io.LimitReader(res.Body, 300))
		return nil, fmt.Errorf("the mini said %s: %s", res.Status, strings.TrimSpace(string(b)))
	}
	return res, json.NewDecoder(res.Body).Decode(into)
}

func (w *worker) bundle() error {
	res, err := w.do("GET", "/bundle.tar", nil, nil)
	if err != nil {
		return err
	}
	defer func() { _ = res.Body.Close() }()
	if res.StatusCode != 200 {
		return fmt.Errorf("bundle: %s", res.Status)
	}
	for tr := tar.NewReader(res.Body); ; {
		h, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if !filepath.IsLocal(h.Name) || h.Typeflag != tar.TypeReg {
			return fmt.Errorf("the bundle holds something odd: %q", h.Name)
		}
		dst := filepath.Join("engine", h.Name)
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return err
		}
		b, err := io.ReadAll(tr)
		if err != nil {
			return err
		}
		_ = os.Remove(dst) // macOS refuses a program that was changed in place
		if err := os.WriteFile(dst, b, os.FileMode(h.Mode)&0o755); err != nil {
			return err
		}
	}
}

func (w *worker) download(j joinReply) error {
	s, err := openStore("model", j.Version)
	if err != nil {
		return err
	}
	todo, total := s.missing(j.Plan)
	if total == 0 {
		return nil
	}
	if free := diskFree("."); free < total+20<<30 {
		return fmt.Errorf("the model part needs %.1f GB and leaves too little of the %.1f GB free disk", float64(total)/1e9, float64(free)/1e9)
	}
	log.Printf("downloading %.1f GB of the model from the mini", float64(total)/1e9)
	var mu sync.Mutex
	var first error
	var got int64
	ch, start := make(chan piece), time.Now()
	var wg sync.WaitGroup
	for range 3 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range ch {
				err := s.fetch(func(p piece) (*http.Response, error) {
					return w.do("GET", "/model/"+p.File, nil, nil, "Range", fmt.Sprintf("bytes=%d-%d", p.Off, p.Off+p.Len-1))
				}, p, j.Sizes[p.File])
				mu.Lock()
				if err != nil && first == nil {
					first = err
				}
				before := got * 10 / total
				got += p.Len
				if d := got * 10 / total; d > before {
					log.Printf("%d%%, %.0f MB/s", d*10, float64(got)/1e6/time.Since(start).Seconds())
				}
				mu.Unlock()
			}
		}()
	}
	for _, p := range todo {
		mu.Lock()
		bad := first != nil
		mu.Unlock()
		if bad {
			break
		}
		ch <- p
	}
	close(ch)
	wg.Wait()
	return first
}

// round is one time of joining, working and leaving.
func (w *worker) round(offerPct int) (why string, err error) {
	me := thisMac()
	b := budgetMiB(me.TotalMiB, me.FreePct) * offerPct / 100
	if most, _ := strconv.Atoi(os.Getenv("QWEN_MAX_MIB")); most > 0 {
		b = min(b, most)
	}
	var j joinReply
	if _, err := w.do("POST", "/join", joinRequest{Protocol: protocol, ID: w.id, Mac: me, BudgetMiB: b}, &j); err != nil {
		return "", err
	}
	if j.Share.Layer >= layers {
		return "", fmt.Errorf("this Mac can spare %d MiB now, which is too little to help", b)
	}
	log.Printf("%s, %d GB, %d%% free: this Mac takes layers %d-%d in %d-bit", me.Chip, me.TotalMiB/1024, me.FreePct, j.Share.Layer, layers-1, j.Share.Bits)
	if err := w.download(j); err != nil {
		return "", err
	}
	if _, err := w.do("POST", "/ready", j.Share, &struct{}{}); err != nil {
		return "", err
	}
	dir, _ := os.Getwd()
	e := engine{dir: filepath.Join(dir, "engine"), bin: filepath.Join(dir, "engine", "mlx-asm"), models: filepath.Join(dir, "model"),
		q4: filepath.Join(dir, "model", "q4a.bin"), bits: j.Share.Bits, cacheMiB: j.Share.FarCacheMiB,
		env:  []string{"MLXASM_SPLIT_CONNECT=" + w.host + ":" + enginePort, "MLXASM_SPLIT_FIRST=" + itoa(j.Share.Layer), "MLXASM_NO_PLE_WARM=1", "MLXASM_CTX=" + ctxTokens},
		args: []string{"--draft-n", "0", "-p", "x", "-n", "1"}}
	c, err := e.start(w.log, w.log)
	if err != nil {
		return "", err
	}
	return watch(c, nil), nil
}

func (w *worker) run() error {
	log.SetOutput(w.log)
	if err := w.bundle(); err != nil {
		return err
	}
	go func() { // the report is also the sign of life
		for ; ; time.Sleep(3 * time.Second) {
			if s := w.log.take(); true {
				if res, err := w.do("POST", "/report", report{ID: w.id, Mac: thisMac(), Log: s}, nil); err == nil {
					_ = res.Body.Close()
				}
			}
		}
	}()
	for offer := 100; ; {
		why, err := w.round(offer)
		switch {
		case err != nil:
			log.Printf("%v", err)
			time.Sleep(60 * time.Second)
		case why != "":
			offer = max(40, offer*3/4)
			log.Printf("gave the memory back: %s. The next offer is %d%% of the spare memory", why, offer)
			time.Sleep(60 * time.Second)
		default:
			log.Printf("the mini ended the work")
		}
		time.Sleep(15 * time.Second)
	}
}

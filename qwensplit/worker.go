package main

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// worker is the far Mac: it offers its spare memory to the mini and runs the layers it gets.
// The launcher starts it inside a sandbox, in its own folder.
type worker struct {
	host, port string // of the serving Mac's manager
	pin        string // of the serving Mac
	id         *identity
	find       finder
	run1       string // the id of this run of the worker
	log        *tail
	web        *http.Client
	state      string // where live.json goes for the app; "" writes nothing
	now        live
	reached    atomic.Value // the IP that the last connection to the serving Mac went to
	local      atomic.Value // and the IP of this Mac that it came from: the next helper reaches this Mac there
	loop       string       // where this Mac's engine finds the link to the Mac before it
}

// tell writes what this Mac does now, for the app.
func (w *worker) tell(doing string, sh share) {
	w.now.Role, w.now.Controller, w.now.Doing, w.now.Share = "helper", macName(w.pin), doing, sh
	if w.state != "" {
		publish(w.state, w.now)
	}
}

func newWorker(hostport, pin string, id *identity, find finder) *worker {
	w := &worker{pin: pin, id: id, find: find, log: &tail{}, loop: "127.0.0.1:" + enginePort}
	d := &net.Dialer{Timeout: 10 * time.Second}
	w.web = &http.Client{Transport: &http.Transport{TLSClientConfig: id.client(pin),
		DialContext: func(ctx context.Context, network, addr string) (net.Conn, error) {
			c, err := d.DialContext(ctx, network, addr)
			if err == nil {
				if h, _, err := net.SplitHostPort(c.RemoteAddr().String()); err == nil {
					w.reached.Store(h)
				}
				if h, _, err := net.SplitHostPort(c.LocalAddr().String()); err == nil {
					w.local.Store(h)
				}
			}
			return c, err
		}}}
	w.host, w.port, _ = net.SplitHostPort(hostport)
	return w
}

// locate asks Bonjour where the serving Mac is now. The address from the launcher stays when
// Bonjour does not know.
func (w *worker) locate() {
	hp, err := w.find.lookup(macName(w.pin))
	if err != nil {
		log.Printf("%v; trying %s", err, w.host)
		return
	}
	if h, p, err := net.SplitHostPort(hp); err == nil && (h != w.host || p != w.port) {
		log.Printf("Bonjour finds the serving Mac at %s", hp)
		w.host, w.port = h, p
	}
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
	req, err := http.NewRequest(method, "https://"+net.JoinHostPort(w.host, w.port)+path, rd)
	if err != nil {
		return nil, err
	}
	for i := 0; i+1 < len(hdr); i += 2 {
		req.Header.Set(hdr[i], hdr[i+1])
	}
	res, err := w.web.Do(req)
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
	w.tell(fmt.Sprintf("downloading %.1f GB of the model", float64(total)/1e9), j.Share)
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
					w.tell(fmt.Sprintf("downloading the model: %d%% of %.1f GB", d*10, float64(total)/1e9), j.Share)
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
	if _, err := w.do("POST", "/join", joinRequest{Protocol: protocol, ID: w.run1, Mac: me, BudgetMiB: b}, &j); err != nil {
		return "", err
	}
	if j.Share.Layer >= layers {
		return "", fmt.Errorf("the controller needs no part of the %d MiB that this Mac can spare now", b)
	}
	sh := j.Share
	log.Printf("%s, %d GB, %d%% free: this Mac takes layers %d-%d in %d-bit", me.Chip, me.TotalMiB/1024, me.FreePct, sh.Layer, sh.End-1, sh.Bits)
	if err := w.download(j); err != nil {
		return "", err
	}
	for asked := false; ; asked = true { // the chain starts when every Mac in it has its part
		res, err := w.do("POST", "/ready", sh, nil)
		if err != nil {
			return "", err
		}
		_ = res.Body.Close()
		if res.StatusCode == http.StatusOK {
			break
		}
		if res.StatusCode != http.StatusAccepted {
			log.Printf("the controller changed the plan (%s): this Mac joins again", res.Status)
			return "", nil
		}
		if !asked {
			log.Printf("waiting for the other helping Macs to get their parts")
			w.tell("waits for the other helping Macs", sh)
		}
		time.Sleep(3 * time.Second)
	}
	env, stop, err := w.links(sh)
	if err != nil {
		return "", err
	}
	defer stop()
	dir, _ := os.Getwd()
	e := engine{dir: filepath.Join(dir, "engine"), bin: filepath.Join(dir, "engine", "mlx-asm"), models: filepath.Join(dir, "model"),
		q4: filepath.Join(dir, "model", "q4a.bin"), bits: sh.Bits, cacheMiB: sh.FarCacheMiB,
		env:  append(env, "MLXASM_SPLIT_FIRST="+itoa(sh.Layer), "MLXASM_NO_PLE_WARM=1", "MLXASM_CTX="+ctxTokens),
		args: []string{"--draft-n", "0", "-p", "x", "-n", "1"}}
	c, err := e.start(w.log, w.log)
	if err != nil {
		return "", err
	}
	w.tell(fmt.Sprintf("runs layers %d-%d for the controller", sh.Layer, sh.End-1), sh)
	return watch(c, nil), nil
}

// links opens the engine links of this helper's part, and gives the engine's settings for them.
//
//	engine -> w.loop -> TLS -> the Mac before (the controller, or the helper at sh.Up)
//	the Mac after -> TLS -> <this Mac's address>:18111 -> engine, in a chain of more than two Macs
func (w *worker) links(sh share) (env []string, stop func(), err error) {
	up, upPin := w.engineAddr(), w.pin
	if sh.Up != "" {
		up, upPin = net.JoinHostPort(sh.Up, enginePort), sh.UpPin
	}
	ln, err := net.Listen("tcp", w.loop) // the sandbox allows this one port on localhost
	if err != nil {
		return nil, nil, err
	}
	go relay(ln, func() (net.Conn, error) {
		c, err := tls.DialWithDialer(&net.Dialer{Timeout: 10 * time.Second}, "tcp", up, w.id.client(upPin))
		if err != nil {
			log.Printf("engine link to %s: %v", up, err)
		}
		return c, err
	})
	env, stop = []string{"MLXASM_SPLIT_CONNECT=" + w.loop}, func() { _ = ln.Close() }
	if sh.DownPin == "" {
		return env, stop, nil
	}
	at, err := freeLoopback() // where the engine waits for the next Mac
	me, _ := w.local.Load().(string)
	var down net.Listener
	if err == nil {
		down, err = tls.Listen("tcp", net.JoinHostPort(me, enginePort), w.id.server(func(pin string) error {
			if pin != sh.DownPin {
				return fmt.Errorf("that Mac is not the one that runs layers %d-", sh.End)
			}
			return nil
		}))
	}
	if err != nil {
		stop()
		return nil, nil, fmt.Errorf("the link for the next Mac: %v", err)
	}
	go relay(down, func() (net.Conn, error) { return net.Dial("tcp", at) })
	closeUp := stop
	return append(env, "MLXASM_SPLIT_LISTEN="+at, "MLXASM_SPLIT_LAYER="+itoa(sh.End)),
		func() { closeUp(); _ = down.Close() }, nil
}

// engineAddr is where the engine link goes: the same IP as the manager's own connection. A Bonjour
// name can resolve to several addresses, and on one Mac to 127.0.0.1, where this worker's own relay
// listens. The rehearsal of 2026-12-18 hung that way: the link went round in a circle, silently.
func (w *worker) engineAddr() string {
	h, _ := w.reached.Load().(string)
	if h == "" {
		h = w.host
	}
	return net.JoinHostPort(h, enginePort)
}

func (w *worker) run() error {
	log.SetOutput(w.log)
	w.tell("looking for the controller", share{})
	w.locate()
	if err := w.pair(); err != nil {
		return err
	}
	if err := w.bundle(); err != nil {
		return err
	}
	go func() { // the report is also the sign of life
		for ; ; time.Sleep(3 * time.Second) {
			if s := w.log.take(); true {
				if res, err := w.do("POST", "/report", report{ID: w.run1, Mac: thisMac(), Log: s}, nil); err == nil {
					_ = res.Body.Close()
				}
			}
		}
	}()
	for offer := 100; ; {
		w.locate()
		why, err := w.round(offer)
		switch {
		case err != nil:
			log.Printf("%v", err)
			w.tell("waits a minute: "+err.Error(), share{})
			time.Sleep(60 * time.Second)
		case why != "":
			offer = max(40, offer*3/4)
			log.Printf("gave the memory back: %s. The next offer is %d%% of the spare memory", why, offer)
			w.tell("gave the memory back: "+why, share{})
			time.Sleep(60 * time.Second)
		default:
			log.Printf("the mini ended the work")
			w.tell("the controller ended the work; this Mac offers again soon", share{})
		}
		time.Sleep(15 * time.Second)
	}
}

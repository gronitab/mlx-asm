package main

import (
	"archive/tar"
	"cmp"
	"crypto/tls"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// The ports. The launcher's sandbox allows the first two. Tests on a Mac move them with
// QWEN_TEST_*_PORT, because a live service can hold these.
var (
	enginePort = testPort("QWEN_TEST_ENGINE_PORT", "18111") // engine to engine
	webPort    = testPort("QWEN_TEST_WEB_PORT", "18112")    // worker to mini
	chatPort   = testPort("QWEN_TEST_CHAT_PORT", "18113")   // the model itself, only on the mini
)

const ctxTokens = "8192"

func testPort(env, def string) string {
	if p := os.Getenv(env); p != "" {
		return p
	}
	return def
}

//go:embed launcher.sh
var launcher string

type joinRequest struct {
	Protocol  int
	ID        string // of this run of the worker
	Mac       mac
	BudgetMiB int
}
type joinReply struct {
	Share   share
	Version string
	Sizes   map[string]int64
	Plan    []piece
}
type report struct {
	ID  string
	Mac mac
	Log string
}

// mini serves the model: alone, or with the last layers on another Mac.
type mini struct {
	lan, dist, src, models, q4, state string
	maxMiB                            int // 0: as much as the free memory allows
	bits                              int
	id                                *identity
	book                              *peers
	find                              finder
	engineAt                          string // where this Mac's engine waits, on 127.0.0.1

	mu         sync.Mutex
	want       share  // what should run
	agreed     share  // the last offer to the other Mac
	partner    string // the worker that got that offer
	partnerPin string // and the key of its Mac: only that Mac may reach the engine
	partnerMac mac
	partnerAt  string
	doing      string // for the app
	lastSeen   time.Time
	stop       chan struct{} // closes to end the engine that runs now
	ended      chan struct{} // closes when it has ended
}

func (m *mini) budget() int {
	me := thisMac()
	b := budgetMiB(me.TotalMiB, me.FreePct)
	if m.maxMiB > 0 {
		b = min(b, m.maxMiB)
	}
	return b
}

// alone is the zero share when the mini has no room for the model now.
func (m *mini) alone() share {
	if b := m.budget(); enoughForMini(precisions[m.bits], b) {
		return negotiate(m.bits, b, 0)
	}
	return share{}
}

// change ends the running engine and runs f while no engine holds memory.
func (m *mini) change(f func()) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.stop != nil {
		close(m.stop)
		m.stop = nil
		<-m.ended
		time.Sleep(2 * time.Second) // until macOS counts the memory as free
	}
	f()
	m.launch()
}

// launch starts the engine for m.want. m.mu is held.
func (m *mini) launch() {
	e := engine{dir: m.src, bin: filepath.Join(m.src, "build", "mlx-asm"), models: m.models, q4: m.q4, bits: m.bits, cacheMiB: m.want.MiniCacheMiB,
		args: []string{"--draft-n", "3", "--serve", "--host", "127.0.0.1", "--port", chatPort, "--ctx", ctxTokens}}
	if m.want.Layer < layers {
		e.env = []string{"MLXASM_SPLIT_LISTEN=" + m.engineAt, "MLXASM_SPLIT_LAYER=" + itoa(m.want.Layer)}
	}
	stop, ended, split := make(chan struct{}), make(chan struct{}), m.want.Layer < layers
	m.stop, m.ended = stop, ended
	m.doing = "the model runs alone"
	if split {
		m.doing = fmt.Sprintf("the model runs with layers %d-%d on the other Mac", m.want.Layer, layers-1)
	}
	defer m.publish()
	if m.want.Layer == 0 {
		close(ended)
		why := "the mini has too little free memory for the model now"
		m.doing = "too little free memory for the model now; it tries again in a minute"
		log.Print(why)
		go m.recover(stop, false, why)
		return
	}
	go func() {
		defer close(ended)
		c, err := e.start(os.Stdout, os.Stderr)
		if err != nil {
			log.Fatalf("the engine does not start: %v", err)
		}
		log.Printf("engine started: %+v", m.want)
		why := watch(c, stop)
		if why == "stopped" {
			return
		}
		log.Printf("the engine ended: %s %s", why, c.ProcessState)
		go m.recover(stop, split, why)
	}()
}

// recover runs the model on the mini alone after the engine ended by itself or the memory got tight.
func (m *mini) recover(old chan struct{}, split bool, why string) {
	wait := 2 * time.Second
	if why != "" || !split {
		wait = 60 * time.Second
	}
	m.mu.Lock()
	if m.stop == old && m.want.Layer > 0 {
		m.doing = fmt.Sprintf("the engine ended (%s); it starts again in %v", cmp.Or(why, "by itself"), wait)
		m.publish()
	}
	m.mu.Unlock()
	time.Sleep(wait)
	m.mu.Lock()
	mine := m.stop == old
	m.mu.Unlock()
	if mine { // nobody started another engine in between
		m.change(func() { m.want = m.alone() })
	}
}

func (m *mini) plan(k int) ([]piece, error) {
	name := filepath.Join(m.state, fmt.Sprintf("plan-%s-%dbit-%d", m.version(), m.bits, k))
	if _, err := os.Stat(name); err != nil {
		f, err := os.Create(name + ".tmp")
		if err != nil {
			return nil, err
		}
		defer func() { _ = f.Close() }()
		e := engine{dir: m.src, bin: filepath.Join(m.src, "build", "mlx-asm"), models: m.models, q4: m.q4, bits: m.bits, cacheMiB: precisions[m.bits].minCache,
			env:  []string{"MLXASM_SPLIT_PLAN=1", "MLXASM_SPLIT_FIRST=" + itoa(k), "MLXASM_NO_PLE_WARM=1"},
			args: []string{"--draft-n", "0", "-p", "x", "-n", "1"}}
		c, err := e.start(f, os.Stderr)
		if err != nil {
			return nil, err
		}
		if why := watch(c, nil); why != "" || !c.ProcessState.Success() {
			return nil, fmt.Errorf("planning failed: %s %s", why, c.ProcessState)
		}
		if err := os.Rename(name+".tmp", name); err != nil {
			return nil, err
		}
	}
	f, err := os.Open(name)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	return parsePlan(f)
}

func (m *mini) path(file string) string {
	if file == filepath.Base(m.q4) {
		return m.q4
	}
	return filepath.Join(m.models, filepath.Base(file))
}

func (m *mini) version() string {
	st, err := os.Stat(m.q4)
	if err != nil {
		return "none"
	}
	return fmt.Sprintf("%d-%d", st.Size(), st.ModTime().Unix())
}

func (m *mini) join(w http.ResponseWriter, r *http.Request) {
	var q joinRequest
	if json.NewDecoder(r.Body).Decode(&q) != nil {
		http.Error(w, "bad request", 400)
		return
	}
	log.Printf("%s offers %d MiB: %+v", r.RemoteAddr, q.BudgetMiB, q.Mac)
	if q.Protocol != protocol {
		log.Printf("the other Mac runs an old program; it gets the new one when its launcher starts again")
	}
	if q.Protocol != protocol || !enoughForFar(precisions[m.bits], q.BudgetMiB) { // do not disturb the running engine for this
		_ = json.NewEncoder(w).Encode(joinReply{Share: share{Layer: layers}})
		return
	}
	var rep joinReply
	var err error
	m.change(func() { // measure and plan while no engine runs, then go on alone during the download
		b := m.budget()
		if !enoughForMini(precisions[m.bits], b) {
			err = fmt.Errorf("the mini has only %d MiB to spare now", b)
			return
		}
		rep.Share = negotiate(m.bits, b, q.BudgetMiB)
		rep.Plan, err = m.plan(rep.Share.Layer)
		m.agreed, m.partner, m.partnerPin, m.want = rep.Share, q.ID, peerPin(r.TLS), m.alone()
		m.partnerMac, m.partnerAt = q.Mac, r.RemoteAddr
	})
	if err != nil {
		http.Error(w, err.Error(), 500)
		return
	}
	rep.Version, rep.Sizes = m.version(), map[string]int64{}
	for _, p := range rep.Plan {
		if st, err := os.Stat(m.path(p.File)); err == nil {
			rep.Sizes[p.File] = st.Size()
		}
	}
	log.Printf("agreed: %+v", rep.Share)
	_ = json.NewEncoder(w).Encode(rep)
}

func (m *mini) ready(w http.ResponseWriter, r *http.Request) {
	var s share
	if json.NewDecoder(r.Body).Decode(&s) != nil || s != m.agreed || s.Layer >= layers {
		http.Error(w, "this is not what we agreed on; join again", http.StatusConflict)
		return
	}
	m.change(func() { m.want, m.lastSeen = s, time.Now() })
	_, _ = fmt.Fprintln(w, "{}")
}

func (m *mini) report(w http.ResponseWriter, r *http.Request) {
	var q report
	if json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20)).Decode(&q) != nil {
		http.Error(w, "bad request", 400)
		return
	}
	m.mu.Lock()
	if q.ID != "" && q.ID == m.partner { // another worker says nothing about this one
		m.lastSeen = time.Now()
	}
	m.mu.Unlock()
	for _, l := range strings.Split(strings.TrimSpace(q.Log), "\n") {
		if l != "" {
			log.Printf("[other Mac, %d%% free] %s", q.Mac.FreePct, l)
		}
	}
}

func (m *mini) bundle(w http.ResponseWriter, _ *http.Request) {
	tw := tar.NewWriter(w)
	defer func() { _ = tw.Close() }()
	shaders, _ := filepath.Glob(filepath.Join(m.src, "src", "metal", "*.metal"))
	for _, f := range append(shaders, filepath.Join(m.dist, "mlx-asm")) {
		b, err := os.ReadFile(f)
		if err != nil {
			log.Printf("bundle: %v", err)
			return
		}
		name, mode := "mlx-asm", int64(0o755)
		if strings.HasSuffix(f, ".metal") {
			name, mode = "src/metal/"+filepath.Base(f), 0o644
		}
		_ = tw.WriteHeader(&tar.Header{Name: name, Mode: mode, Size: int64(len(b)), Typeflag: tar.TypeReg})
		_, _ = tw.Write(b)
	}
}

func (m *mini) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /join", m.join)
	mux.HandleFunc("POST /ready", m.ready)
	mux.HandleFunc("POST /report", m.report)
	mux.HandleFunc("GET /bundle.tar", m.bundle)
	mux.HandleFunc("GET /paired", func(http.ResponseWriter, *http.Request) {})
	mux.HandleFunc("POST /pair/start", m.pairStart)
	mux.HandleFunc("POST /pair/finish", m.pairFinish)
	mux.HandleFunc("GET /worker", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, filepath.Join(m.dist, "qwensplit"))
	})
	mux.HandleFunc("GET /model/{file}", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, m.path(r.PathValue("file")))
	})
	mux.HandleFunc("GET /launcher", func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprint(w, strings.NewReplacer("@MINI@", m.lan+":"+webPort, "@PIN@", m.id.pin, "@NAME@", macName(m.id.pin)).Replace(launcher))
	})
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		pin := peerPin(r.TLS)
		switch {
		case r.URL.Path == "/launcher" || r.URL.Path == "/worker": // what curl fetches; it holds no secret
		case pin == "":
			http.Error(w, "this Mac shows no key", http.StatusForbidden)
			return
		case strings.HasPrefix(r.URL.Path, "/pair/"):
		case !m.book.paired(pin):
			if r.URL.Path != "/paired" { // the question that a Mac asks while it waits
				log.Printf("refused %s %s from %s: that Mac is not paired", r.Method, r.URL.Path, r.RemoteAddr)
			}
			http.Error(w, "this Mac is not paired with the serving Mac", http.StatusForbidden)
			return
		}
		mux.ServeHTTP(w, r)
	})
}

// publish tells the app what runs. m.mu is held.
func (m *mini) publish() {
	if m.state == "" {
		return
	}
	l := live{Role: "controller", Doing: m.doing, Share: m.want, Bits: m.bits, MaxMiB: m.maxMiB,
		Chat: "http://127.0.0.1:" + chatPort, Command: m.command()}
	if m.want.Layer > 0 && m.want.Layer < layers {
		l.Helper, l.HelperAt = &m.partnerMac, m.partnerAt
	}
	publish(m.state, l)
}

func (m *mini) command() string {
	return fmt.Sprintf("curl -fsSk --pinnedpubkey 'sha256//%s' https://%s:%s/launcher -o %s && sh %s", m.id.pin, m.lan, webPort, launcherName, launcherName)
}

// partnerLost says that the other Mac has a share and said nothing for 20 seconds.
// Layer 0 is no engine at all: there is no partner to lose.
func (m *mini) partnerLost() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.want.Layer > 0 && m.want.Layer < layers && time.Since(m.lastSeen) > 20*time.Second
}

// partnerOnly lets only the Mac that joined last reach the engine.
func (m *mini) partnerOnly(pin string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if pin == "" || pin != m.partnerPin || !m.book.paired(pin) {
		return errors.New("that Mac is not the paired Mac that joined")
	}
	return nil
}

func (m *mini) run() error {
	m.change(func() { m.want = m.alone() })
	go func() { // a MacBook that sleeps or leaves says nothing
		for range time.Tick(5 * time.Second) {
			if m.partnerLost() {
				log.Printf("the other Mac is silent: the mini goes on alone")
				m.change(func() { m.want = m.alone() })
			}
		}
	}()
	engines, err := tls.Listen("tcp", m.lan+":"+enginePort, m.id.server(m.partnerOnly))
	if err != nil {
		return err
	}
	go relay(engines, func() (net.Conn, error) { return net.Dial("tcp", m.engineAt) })
	web, err := tls.Listen("tcp", m.lan+":"+webPort, m.id.server(nil))
	if err != nil {
		return err
	}
	if stop, err := m.find.advertise(macName(m.id.pin), webPort); err != nil {
		log.Printf("Bonjour: %v. The other Mac finds this one by its address only", err)
	} else {
		defer stop()
		atStop(stop) // a stop signal skips the defer: dns-sd would advertise this Mac on and on
	}
	log.Printf("the model answers on 127.0.0.1:%s. To lend memory from another Mac, run this there:\n  %s", chatPort, m.command())
	return http.Serve(web, m.handler())
}

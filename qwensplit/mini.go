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
	"sort"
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
	engineAt                          string     // where this Mac's engine waits, on 127.0.0.1
	measure                           func() int // in tests, the budget of this Mac

	mu       sync.Mutex
	want     share              // what runs on this Mac
	next     share              // what runs here when every helper with a part is ready
	helpers  map[string]*helper // the Macs that joined, by pin
	measured int                // the budget of this Mac at the last plan
	doing    string             // for the app
	stop     chan struct{}      // closes to end the engine that runs now
	ended    chan struct{}      // closes when it has ended
}

// helper is a Mac that joined to lend memory (MLXASM-6: there can be more than one).
type helper struct {
	ID        string // of its run of the worker; only that run's reports count
	Pin       string
	Mac       mac
	At        string // its address as this Mac sees it: the next helper's engine link goes there
	BudgetMiB int
	seen      time.Time
	part      share // Layer == layers: no part now
	ready     bool  // it has its part on its disk
}

// silentFor is how long a helper may say nothing before the controller goes on without it.
const silentFor = 20 * time.Second

func (m *mini) budget() int {
	me := thisMac()
	b := budgetMiB(me.TotalMiB, me.FreePct)
	if m.measure != nil { // a test
		b = m.measure()
	}
	if m.maxMiB > 0 {
		b = min(b, m.maxMiB)
	}
	return b
}

// alone is the zero share when the mini has no room for the model now.
func (m *mini) alone() share {
	if b := m.budget(); enoughForMini(precisions[m.bits], b) {
		s, _ := negotiate(m.bits, b)
		return s
	}
	return share{}
}

// change ends the running engine and runs f while no engine holds memory.
func (m *mini) change(f func()) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.end()
	f()
	m.launch()
}

// end stops the running engine. m.mu is held.
func (m *mini) end() {
	if m.stop != nil {
		close(m.stop)
		m.stop = nil
		<-m.ended
		time.Sleep(2 * time.Second) // until macOS counts the memory as free
	}
}

// chain is the helpers with a part, in the order of the layers. m.mu is held.
func (m *mini) chain() []*helper {
	var c []*helper
	for _, h := range m.helpers {
		if h.part.Layer < layers {
			c = append(c, h)
		}
	}
	sort.Slice(c, func(i, j int) bool { return c[i].part.Layer < c[j].part.Layer })
	return c
}

// replan divides the model between this Mac, with budget b, and the helpers heard from lately. Each
// helper must then fetch its part and say that it is ready again. m.mu is held.
func (m *mini) replan(b int) {
	var hs []*helper
	for pin, h := range m.helpers {
		if time.Since(h.seen) > silentFor {
			delete(m.helpers, pin)
			continue
		}
		hs = append(hs, h)
	}
	sort.Slice(hs, func(i, j int) bool { return hs[i].Pin < hs[j].Pin })
	budgets := make([]int, len(hs))
	for i, h := range hs {
		budgets[i] = h.BudgetMiB
	}
	m.measured = b
	var parts []share
	m.next, parts = negotiate(m.bits, b, budgets...)
	for i, h := range hs {
		h.part, h.ready = parts[i], false
	}
	wire(m.chain())
}

// wire tells each helper of the chain where its engine link goes: to the Mac before it, and from the
// Mac after it. Each link checks the key of the other end.
func wire(c []*helper) {
	for j, h := range c {
		h.part.Up, h.part.UpPin, h.part.DownPin = "", "", ""
		if j > 0 {
			h.part.Up, h.part.UpPin = c[j-1].At, c[j-1].Pin
		}
		if j+1 < len(c) {
			h.part.DownPin = c[j+1].Pin
		}
	}
}

// fallBack ends every plan with helpers and runs the model here alone, as with a lost helper. The helpers
// that are left join again, and get a new plan without the one that went. m.mu is held, and no engine runs.
func (m *mini) fallBack() {
	for _, h := range m.helpers {
		h.part, h.ready = share{Bits: m.bits, Layer: layers, End: layers}, false
	}
	m.want = m.alone()
	m.next = m.want
}

// needless says that a helper would get no part, while a chain runs that it is not in. The chain then
// goes on: a helper that is not needed must not stop it each time it asks. m.mu is held.
func (m *mini) needless(pin string, budget int) bool {
	if h := m.helpers[pin]; m.want.Layer == 0 || m.want.Layer >= layers || (h != nil && h.part.Layer < layers) {
		return false
	}
	var budgets []int
	for p, h := range m.helpers {
		if p != pin && time.Since(h.seen) <= silentFor {
			budgets = append(budgets, h.BudgetMiB)
		}
	}
	_, parts := negotiate(m.bits, m.measured, append(budgets, budget)...)
	return parts[len(parts)-1].Layer >= layers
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
	if n := len(m.chain()); split && n == 1 {
		m.doing = fmt.Sprintf("the model runs with layers %d-%d on the other Mac", m.want.Layer, layers-1)
	} else if split {
		m.doing = fmt.Sprintf("the model runs with layers %d-%d on %d other Macs", m.want.Layer, layers-1, n)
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
		m.change(m.fallBack)
	}
}

// plan is the list of file ranges that a helper with layers k..end-1 downloads.
func (m *mini) plan(k, end int) ([]piece, error) {
	name := filepath.Join(m.state, fmt.Sprintf("plan-%s-%dbit-%d", m.version(), m.bits, k))
	env := []string{"MLXASM_SPLIT_PLAN=1", "MLXASM_SPLIT_FIRST=" + itoa(k), "MLXASM_NO_PLE_WARM=1"}
	if end < layers { // a middle: the engine plans as for a near side, which stops at layer end
		name += "-" + itoa(end)
		env = append(env, "MLXASM_SPLIT_LISTEN=127.0.0.1:1", "MLXASM_SPLIT_LAYER="+itoa(end))
	}
	if _, err := os.Stat(name); err != nil {
		f, err := os.Create(name + ".tmp")
		if err != nil {
			return nil, err
		}
		defer func() { _ = f.Close() }()
		e := engine{dir: m.src, bin: filepath.Join(m.src, "build", "mlx-asm"), models: m.models, q4: m.q4, bits: m.bits, cacheMiB: precisions[m.bits].minCache,
			env: env, args: []string{"--draft-n", "0", "-p", "x", "-n", "1"}}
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
	none := joinReply{Share: share{Bits: m.bits, Layer: layers, End: layers}}
	if q.Protocol != protocol || !enoughForFar(precisions[m.bits], q.BudgetMiB) { // do not disturb the running engine for this
		_ = json.NewEncoder(w).Encode(none)
		return
	}
	pin := peerPin(r.TLS)
	me := &helper{ID: q.ID, Pin: pin, Mac: q.Mac, At: r.RemoteAddr, BudgetMiB: q.BudgetMiB, seen: time.Now(), part: none.Share}
	if h, _, err := net.SplitHostPort(r.RemoteAddr); err == nil {
		me.At = h
	}
	m.mu.Lock()
	if m.helpers == nil {
		m.helpers = map[string]*helper{}
	}
	if m.needless(pin, q.BudgetMiB) {
		m.helpers[pin] = me // a later plan counts it
		m.mu.Unlock()
		log.Printf("the chain that runs needs no part of %s", r.RemoteAddr)
		_ = json.NewEncoder(w).Encode(none)
		return
	}
	m.mu.Unlock()
	var rep joinReply
	var err error
	m.change(func() { // measure and plan while no engine runs, then go on alone during the download
		b := m.budget()
		if !enoughForMini(precisions[m.bits], b) {
			err = fmt.Errorf("the mini has only %d MiB to spare now", b)
			m.fallBack()
			return
		}
		m.helpers[pin] = me
		m.replan(b)
		m.want = m.alone()
		if rep.Share = me.part; me.part.Layer < layers {
			rep.Plan, err = m.plan(me.part.Layer, me.part.End)
		}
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

// ready is the helper saying that it has its part. The chain starts when all of them have said so;
// until then the answer is 202, and the helper asks again.
func (m *mini) ready(w http.ResponseWriter, r *http.Request) {
	var s share
	err := json.NewDecoder(r.Body).Decode(&s)
	m.mu.Lock()
	h := m.helpers[peerPin(r.TLS)]
	ok := err == nil && h != nil && s == h.part && s.Layer < layers
	if ok {
		h.ready, h.seen = true, time.Now()
	}
	runs, all := ok && m.want == m.next, ok && m.allReady()
	m.mu.Unlock()
	switch {
	case !ok:
		http.Error(w, "this is not what we agreed on; join again", http.StatusConflict)
		return
	case !runs && !all:
		w.WriteHeader(http.StatusAccepted)
		_, _ = fmt.Fprintln(w, `{"Waiting":"the other Macs"}`)
		return
	case !runs:
		m.startChain()
	}
	_, _ = fmt.Fprintln(w, "{}")
}

// allReady says that the plan has a chain, and that every helper in it has its part. m.mu is held.
func (m *mini) allReady() bool {
	for _, h := range m.chain() {
		if !h.ready {
			return false
		}
	}
	return m.next.Layer > 0 && m.next.Layer < layers
}

// startChain runs the plan, unless it already runs or changed in the meantime.
func (m *mini) startChain() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.allReady() || m.want == m.next {
		return
	}
	m.end()
	m.want = m.next
	for _, h := range m.chain() {
		h.seen = time.Now() // each one gets its time to start
	}
	m.launch()
}

func (m *mini) report(w http.ResponseWriter, r *http.Request) {
	var q report
	if json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20)).Decode(&q) != nil {
		http.Error(w, "bad request", 400)
		return
	}
	m.mu.Lock()
	if h := m.helpers[peerPin(r.TLS)]; h != nil && q.ID != "" && q.ID == h.ID { // an old run says nothing about this one
		h.seen = time.Now()
	}
	m.mu.Unlock()
	for _, l := range strings.Split(strings.TrimSpace(q.Log), "\n") {
		if l != "" {
			log.Printf("[%s, %d%% free] %s", q.Mac.Chip, q.Mac.FreePct, l)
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
		for _, h := range m.chain() {
			l.Helpers = append(l.Helpers, helperLive{Mac: h.Mac, At: h.At, Layer: h.part.Layer, End: h.part.End})
		}
	}
	publish(m.state, l)
}

func (m *mini) command() string {
	return fmt.Sprintf("curl -fsSk --pinnedpubkey 'sha256//%s' https://%s:%s/launcher -o %s && sh %s", m.id.pin, m.lan, webPort, launcherName, launcherName)
}

// helperLost says that a helper with a part said nothing for 20 seconds. Layer 0 is no engine at all:
// there is no helper to lose.
func (m *mini) helperLost() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, h := range m.chain() {
		if m.want.Layer > 0 && time.Since(h.seen) > silentFor {
			return true
		}
	}
	return false
}

// firstOnly lets only the first helper of the chain that runs reach the engine.
func (m *mini) firstOnly(pin string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if h := m.helpers[pin]; pin == "" || h == nil || m.want.Layer >= layers || h.part.Layer != m.want.Layer || !m.book.paired(pin) {
		return errors.New("that Mac is not the paired Mac that runs the next layers")
	}
	return nil
}

// engineLink carries the engine link of the first helper through TLS to this Mac's engine.
func (m *mini) engineLink() (net.Listener, error) {
	ln, err := tls.Listen("tcp", net.JoinHostPort(m.lan, enginePort), m.id.server(m.firstOnly))
	if err == nil {
		go relay(ln, func() (net.Conn, error) { return net.Dial("tcp", m.engineAt) })
	}
	return ln, err
}

func (m *mini) run() error {
	m.change(m.fallBack)
	go func() { // a MacBook that sleeps or leaves says nothing
		for range time.Tick(5 * time.Second) {
			if m.helperLost() {
				log.Printf("a helping Mac is silent: the mini goes on alone, and the others join again")
				m.change(m.fallBack)
			}
		}
	}()
	if _, err := m.engineLink(); err != nil {
		return err
	}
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
